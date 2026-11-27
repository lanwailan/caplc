"""Preprocessor & recursive `.cin` include loader for Vector CAPL."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from .diagnostics import DiagnosticBag, Span
from .lexer import Lexer, extract_encoding
from .tokens import Token, TokenKind


INCLUDE_DIRECTIVE_RE = re.compile(
    r'^#\s*include\s*(?:"([^"]+)"|<([^>]+)>)\s*$'
)
PRAGMA_LIBRARY_RE = re.compile(
    r'^#\s*pragma\s+library\s*\(\s*"([^"]+)"\s*\)\s*$'
)
PRAGMA_GENERIC_RE = re.compile(
    r'^#\s*pragma\s+([A-Za-z_][A-Za-z0-9_]*)(.*)$'
)
PREPROC_NAME_RE = re.compile(r'^#\s*([A-Za-z_][A-Za-z0-9_]*)')


@dataclass
class LoadedFile:
    path: str
    display_path: str
    source: str
    encoding: Optional[str]
    tokens: List[Token]
    includes: List[str] = field(default_factory=list)
    pragma_libraries: List[str] = field(default_factory=list)


def load_source_file(path: str, diags: DiagnosticBag, ref_span: Optional[Span] = None) -> Optional[LoadedFile]:
    """Read, decode, and tokenize a single `.can` or `.cin` file."""
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as exc:
        span = ref_span or Span(path, 1, 1)
        diags.error(
            "E1006",
            f"Cannot open CAPL source/include file `{path}`: {exc.strerror or exc}",
            span,
            vector_code="1001",
        )
        return None

    enc, text = extract_encoding(raw)
    lexer = Lexer(text, path, diags)
    tokens = lexer.tokenize()
    return LoadedFile(
        path=os.path.abspath(path),
        display_path=path,
        source=text,
        encoding=enc,
        tokens=tokens,
    )


def load_source_text(text: str, filename: str, diags: DiagnosticBag) -> LoadedFile:
    """Tokenize an in-memory CAPL source string."""
    lexer = Lexer(text, filename, diags)
    tokens = lexer.tokenize()
    return LoadedFile(
        path=filename,
        display_path=filename,
        source=text,
        encoding="65001",
        tokens=tokens,
    )


def resolve_include_path(
    target: str,
    current_file: str,
    include_dirs: List[str],
) -> Optional[str]:
    """Resolve a `#include` path relative to the current file and `-I` include directories."""
    norm_target = target.replace("\\", os.sep)
    if os.path.isabs(norm_target) and os.path.isfile(norm_target):
        return os.path.abspath(norm_target)

    base_dir = os.path.dirname(os.path.abspath(current_file))
    candidate = os.path.normpath(os.path.join(base_dir, norm_target))
    if os.path.isfile(candidate):
        return os.path.abspath(candidate)

    for inc_dir in include_dirs:
        candidate = os.path.normpath(os.path.join(inc_dir, norm_target))
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)

    # Case-insensitive fallback (CANoe runs on Windows where paths are case-insensitive!)
    for search_root in [base_dir, *include_dirs]:
        found = _case_insensitive_lookup(search_root, norm_target)
        if found is not None:
            return found

    return None


def _case_insensitive_lookup(root: str, rel_path: str) -> Optional[str]:
    parts = [p for p in rel_path.split(os.sep) if p and p != "."]
    cur = root
    for part in parts:
        if part == "..":
            cur = os.path.dirname(cur)
            continue
        if not os.path.isdir(cur):
            return None
        try:
            entries = os.listdir(cur)
        except OSError:
            return None
        match = next((e for e in entries if e.lower() == part.lower()), None)
        if match is None:
            return None
        cur = os.path.join(cur, match)
    return os.path.abspath(cur) if os.path.isfile(cur) else None


def validate_preproc_token(
    tok: Token,
    inside_includes: bool,
    diags: DiagnosticBag,
) -> Optional[tuple[str, str]]:
    """Validate a `#...` directive token according to Vector CAPL rules.

    Returns `(kind, target)` if valid inside `includes { }`, else `None`.
    """
    text = tok.value.strip()
    m_name = PREPROC_NAME_RE.match(text)
    if not m_name:
        diags.error(
            "E1002",
            f"Malformed preprocessor directive `{text}`.",
            tok.span,
            vector_code="1002",
        )
        return None

    directive = m_name.group(1)

    if directive == "define":
        diags.error(
            "E1001",
            "CAPL does not support `#define` preprocessor macros.",
            tok.span,
            hint="Declare typed constants inside `variables { const <type> NAME = value; }` or use an `enum`.",
            vector_code="1002",
        )
        return None

    if directive in ("ifdef", "ifndef", "if", "elif", "else", "endif", "undef", "error", "warning", "line"):
        diags.error(
            "E1002",
            f"Unsupported C preprocessor directive `#{directive}` in CAPL.",
            tok.span,
            hint="CAPL does not have a standard C preprocessor. Use `const` flags or system variables for conditional logic.",
            vector_code="1002",
        )
        return None

    if directive == "include":
        if not inside_includes:
            diags.error(
                "E1003",
                "`#include` directive must be placed inside an `includes { ... }` block.",
                tok.span,
                hint="Wrap include directives in `includes { #include \"file.cin\" }` at the top of the CAPL file.",
                vector_code="1002",
            )
            return None
        m_inc = INCLUDE_DIRECTIVE_RE.match(text)
        if not m_inc:
            diags.error(
                "E1003",
                f"Malformed `#include` directive: `{text}`.",
                tok.span,
                hint='Use `#include "path/to/file.cin"`.',
                vector_code="1002",
            )
            return None
        target = m_inc.group(1) or m_inc.group(2)
        return ("include", target)

    if directive == "pragma":
        m_lib = PRAGMA_LIBRARY_RE.match(text)
        if m_lib:
            if not inside_includes:
                diags.warning(
                    "W1001",
                    "`#pragma library(...)` should be placed inside the `includes { ... }` block.",
                    tok.span,
                )
            return ("pragma_library", m_lib.group(1))
        m_gen = PRAGMA_GENERIC_RE.match(text)
        if m_gen:
            pname = m_gen.group(1)
            if pname in ("netpro", "warning", "message", "encoding", "CAPL"):
                return ("pragma_other", text)
            if pname == "once":
                diags.error(
                    "E1002",
                    "`#pragma once` is a C/C++ directive not used in CAPL (CAPL deduplicates `.cin` includes automatically).",
                    tok.span,
                    hint="Remove `#pragma once`.",
                    vector_code="1002",
                )
                return None
            diags.warning(
                "W1002",
                f"Unrecognized `#pragma {pname}` directive.",
                tok.span,
            )
            return ("pragma_other", text)

    diags.error(
        "E1002",
        f"Unsupported preprocessor directive `#{directive}` in CAPL.",
        tok.span,
        vector_code="1002",
    )
    return None
