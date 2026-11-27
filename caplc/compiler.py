"""Top-level CAPL compilation driver orchestrating preprocessor, lexer, parser, DB loaders, and sema."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from .ast_nodes import IncludesBlock, TranslationUnit
from .db_loader import ExternalSymbols, load_cdd, load_dbc, load_symbol_manifest, load_vsysvar
from .diagnostics import Diagnostic, DiagnosticBag, Span
from .parser import Parser
from .preprocessor import LoadedFile, load_source_file, load_source_text, resolve_include_path
from .sema import SemanticAnalyzer


@dataclass
class CompilationOptions:
    include_dirs: List[str] = field(default_factory=list)
    dbc_files: List[str] = field(default_factory=list)
    sysvar_files: List[str] = field(default_factory=list)
    cdd_files: List[str] = field(default_factory=list)
    symbol_manifests: List[str] = field(default_factory=list)
    warnings_as_errors: bool = False
    strict_db: bool = False
    allow_c99_for: bool = False


@dataclass
class CompilationResult:
    ok: bool
    diagnostics: List[Diagnostic]
    units: List[TranslationUnit]
    sources: Dict[str, str]
    pragma_libraries: List[str]
    analyzer: Optional[SemanticAnalyzer] = None

    @property
    def error_count(self) -> int:
        return sum(1 for d in self.diagnostics if d.severity.value == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for d in self.diagnostics if d.severity.value == "warning")


class CAPLCompiler:
    """Standalone Vector CAPL compiler frontend."""

    def __init__(self, options: Optional[CompilationOptions] = None) -> None:
        self.options = options or CompilationOptions()

    def compile_file(self, entry_path: str) -> CompilationResult:
        diags = DiagnosticBag(warnings_as_errors=self.options.warnings_as_errors)
        ext = self._load_external_symbols(diags)

        sources: Dict[str, str] = {}
        units: List[TranslationUnit] = []
        pragma_libs: List[str] = []
        visited: Set[str] = set()
        active_stack: List[str] = []

        self._load_and_parse_recursive(
            path=entry_path,
            ref_span=None,
            diags=diags,
            sources=sources,
            units=units,
            pragma_libs=pragma_libs,
            visited=visited,
            active_stack=active_stack,
        )

        analyzer = SemanticAnalyzer(
            units=units,
            diags=diags,
            ext_symbols=ext,
            has_pragma_libs=len(pragma_libs) > 0,
            strict_db=self.options.strict_db,
        )
        analyzer.analyze()

        sorted_diags = diags.sorted_items()
        return CompilationResult(
            ok=not diags.has_errors,
            diagnostics=sorted_diags,
            units=units,
            sources=sources,
            pragma_libraries=pragma_libs,
            analyzer=analyzer,
        )

    def compile_source(self, source: str, filename: str = "<memory>.can") -> CompilationResult:
        diags = DiagnosticBag(warnings_as_errors=self.options.warnings_as_errors)
        ext = self._load_external_symbols(diags)

        loaded = load_source_text(source, filename, diags)
        sources = {filename: source}
        parser = Parser(
            loaded.tokens,
            filename=filename,
            diags=diags,
            encoding=loaded.encoding,
            allow_c99_for=self.options.allow_c99_for,
        )
        unit = parser.parse()

        units: List[TranslationUnit] = []
        pragma_libs: List[str] = []
        visited: Set[str] = {os.path.abspath(filename)}
        active_stack: List[str] = [os.path.abspath(filename)]

        # Resolve any `#include` directives in the in-memory unit using include_dirs
        for item in unit.items:
            if isinstance(item, IncludesBlock):
                for entry in item.entries:
                    if entry.kind == "pragma_library":
                        pragma_libs.append(entry.target)
                    elif entry.kind == "include":
                        inc_path = resolve_include_path(entry.target, filename, self.options.include_dirs)
                        if inc_path is None:
                            diags.error(
                                "E1006",
                                f"Cannot find included CAPL file `{entry.target}`.",
                                entry.span,
                                hint="Provide `-I <include_dir>` or verify the relative path.",
                                vector_code="1001",
                            )
                        else:
                            self._load_and_parse_recursive(
                                path=inc_path,
                                ref_span=entry.span,
                                diags=diags,
                                sources=sources,
                                units=units,
                                pragma_libs=pragma_libs,
                                visited=visited,
                                active_stack=active_stack,
                            )

        units.append(unit)

        analyzer = SemanticAnalyzer(
            units=units,
            diags=diags,
            ext_symbols=ext,
            has_pragma_libs=len(pragma_libs) > 0,
            strict_db=self.options.strict_db,
        )
        analyzer.analyze()

        sorted_diags = diags.sorted_items()
        return CompilationResult(
            ok=not diags.has_errors,
            diagnostics=sorted_diags,
            units=units,
            sources=sources,
            pragma_libraries=pragma_libs,
            analyzer=analyzer,
        )

    def _load_external_symbols(self, diags: DiagnosticBag) -> ExternalSymbols:
        ext = ExternalSymbols()
        for p in self.options.dbc_files:
            load_dbc(p, ext, diags)
        for p in self.options.sysvar_files:
            load_vsysvar(p, ext, diags)
        for p in self.options.cdd_files:
            load_cdd(p, ext, diags)
        for p in self.options.symbol_manifests:
            load_symbol_manifest(p, ext, diags)
        return ext

    def _load_and_parse_recursive(
        self,
        path: str,
        ref_span: Optional[Span],
        diags: DiagnosticBag,
        sources: Dict[str, str],
        units: List[TranslationUnit],
        pragma_libs: List[str],
        visited: Set[str],
        active_stack: List[str],
    ) -> None:
        abs_path = os.path.abspath(path)
        if abs_path in active_stack:
            cycle = " -> ".join(os.path.basename(p) for p in [*active_stack, abs_path])
            diags.error(
                "E1005",
                f"Circular `#include` detected: {cycle}.",
                ref_span or Span(path, 1, 1),
                vector_code="1001",
            )
            return

        if abs_path in visited:
            # Diamond include: CAPL automatically deduplicates already-included `.cin` files
            return

        loaded: Optional[LoadedFile] = load_source_file(path, diags, ref_span=ref_span)
        if loaded is None:
            return

        visited.add(abs_path)
        active_stack.append(abs_path)
        sources[path] = loaded.source

        parser = Parser(
            loaded.tokens,
            filename=path,
            diags=diags,
            encoding=loaded.encoding,
            allow_c99_for=self.options.allow_c99_for,
        )
        unit = parser.parse()

        # Recursively load included `.cin` files BEFORE appending `unit` so global order matches CAPL
        for item in unit.items:
            if isinstance(item, IncludesBlock):
                for entry in item.entries:
                    if entry.kind == "pragma_library":
                        pragma_libs.append(entry.target)
                    elif entry.kind == "include":
                        inc_path = resolve_include_path(entry.target, path, self.options.include_dirs)
                        if inc_path is None:
                            diags.error(
                                "E1006",
                                f"Cannot find included CAPL file `{entry.target}`.",
                                entry.span,
                                hint="Pass `-I <dir>` or verify the relative path.",
                                vector_code="1001",
                            )
                        else:
                            self._load_and_parse_recursive(
                                path=inc_path,
                                ref_span=entry.span,
                                diags=diags,
                                sources=sources,
                                units=units,
                                pragma_libs=pragma_libs,
                                visited=visited,
                                active_stack=active_stack,
                            )

        units.append(unit)
        active_stack.pop()
