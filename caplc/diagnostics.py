"""Diagnostic engine and formatters for caplc (Text, Vector, JSON, SARIF)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    NOTE = "note"


@dataclass(frozen=True)
class Span:
    file: str
    line: int
    col: int
    end_line: int = 0
    end_col: int = 0

    def __post_init__(self) -> None:
        if self.end_line == 0:
            object.__setattr__(self, "end_line", self.line)
        if self.end_col == 0:
            object.__setattr__(self, "end_col", self.col + 1)

    def merge(self, other: "Span") -> "Span":
        if self.file != other.file:
            return self
        return Span(
            file=self.file,
            line=min(self.line, other.line),
            col=self.col if self.line <= other.line else other.col,
            end_line=max(self.end_line, other.end_line),
            end_col=other.end_col if other.end_line >= self.end_line else self.end_col,
        )


@dataclass
class Diagnostic:
    code: str
    severity: Severity
    message: str
    span: Span
    hint: Optional[str] = None
    vector_code: Optional[str] = None

    def to_dict(self) -> dict:
        d = {
            "code": self.code,
            "severity": self.severity.value,
            "message": self.message,
            "file": self.span.file,
            "line": self.span.line,
            "col": self.span.col,
            "end_line": self.span.end_line,
            "end_col": self.span.end_col,
        }
        if self.hint:
            d["hint"] = self.hint
        if self.vector_code:
            d["vector_code"] = self.vector_code
        return d


class DiagnosticBag:
    """Collects diagnostics during compilation."""

    def __init__(self, warnings_as_errors: bool = False) -> None:
        self.items: List[Diagnostic] = []
        self.warnings_as_errors = warnings_as_errors
        self._seen: set = set()

    def add(
        self,
        code: str,
        severity: Severity,
        message: str,
        span: Span,
        hint: Optional[str] = None,
        vector_code: Optional[str] = None,
    ) -> None:
        eff_sev = (
            Severity.ERROR
            if (self.warnings_as_errors and severity == Severity.WARNING)
            else severity
        )
        key = (code, eff_sev, span.file, span.line, span.col, message)
        if key in self._seen:
            return
        self._seen.add(key)
        self.items.append(
            Diagnostic(
                code=code,
                severity=eff_sev,
                message=message,
                span=span,
                hint=hint,
                vector_code=vector_code,
            )
        )

    def error(
        self,
        code: str,
        message: str,
        span: Span,
        hint: Optional[str] = None,
        vector_code: Optional[str] = None,
    ) -> None:
        self.add(code, Severity.ERROR, message, span, hint=hint, vector_code=vector_code)

    def warning(
        self,
        code: str,
        message: str,
        span: Span,
        hint: Optional[str] = None,
        vector_code: Optional[str] = None,
    ) -> None:
        self.add(code, Severity.WARNING, message, span, hint=hint, vector_code=vector_code)

    def note(self, code: str, message: str, span: Span) -> None:
        self.add(code, Severity.NOTE, message, span)

    @property
    def error_count(self) -> int:
        return sum(1 for d in self.items if d.severity == Severity.ERROR)

    @property
    def warning_count(self) -> int:
        return sum(1 for d in self.items if d.severity == Severity.WARNING)

    @property
    def has_errors(self) -> bool:
        return self.error_count > 0

    def sorted_items(self) -> List[Diagnostic]:
        return sorted(
            self.items,
            key=lambda d: (d.span.file, d.span.line, d.span.col, d.code),
        )


def format_text(
    diagnostics: List[Diagnostic],
    sources: Optional[Dict[str, str]] = None,
    color: bool = False,
) -> str:
    """Format diagnostics in a rich compiler style with source snippets and carets."""
    sources = sources or {}
    lines_out: List[str] = []

    def _c(code_ansi: str, text: str) -> str:
        return f"\033[{code_ansi}m{text}\033[0m" if color else text

    for d in diagnostics:
        sev_label = d.severity.value
        if d.severity == Severity.ERROR:
            sev_colored = _c("1;31", f"error[{d.code}]")
        elif d.severity == Severity.WARNING:
            sev_colored = _c("1;33", f"warning[{d.code}]")
        else:
            sev_colored = _c("1;36", f"note[{d.code}]")

        vec = f" (CANoe {d.vector_code})" if d.vector_code else ""
        lines_out.append(
            f"{_c('1', f'{d.span.file}:{d.span.line}:{d.span.col}')}: {sev_colored}{vec}: {d.message}"
        )

        src = sources.get(d.span.file)
        if src is not None:
            src_lines = src.splitlines()
            if 1 <= d.span.line <= len(src_lines):
                line_text = src_lines[d.span.line - 1]
                gutter = str(d.span.line)
                pad = " " * len(gutter)
                lines_out.append(f"  {gutter} | {line_text}")
                start = max(0, d.span.col - 1)
                width = (
                    max(1, d.span.end_col - d.span.col)
                    if d.span.end_line == d.span.line
                    else max(1, len(line_text) - start)
                )
                caret = "^" * min(width, max(1, len(line_text) - start + 1))
                caret_colored = _c(
                    "1;31" if d.severity == Severity.ERROR else "1;33", caret
                )
                lines_out.append(f"  {pad} | {' ' * start}{caret_colored}")

        if d.hint:
            lines_out.append(f"  {_c('1;32', 'help')}: {d.hint}")

    return "\n".join(lines_out)


def format_vector(diagnostics: List[Diagnostic]) -> str:
    """Format diagnostics mimicking Vector CANoe CAPL Browser compiler output."""
    lines_out: List[str] = []
    for d in diagnostics:
        kind = "Error" if d.severity == Severity.ERROR else "Warning"
        vcode = d.vector_code or d.code
        msg = f"{d.span.file}({d.span.line},{d.span.col}): {kind} {vcode}: {d.message}"
        if d.hint:
            msg += f" [Hint: {d.hint}]"
        lines_out.append(msg)
    return "\n".join(lines_out)


def format_json(diagnostics: List[Diagnostic], ok: bool) -> str:
    payload = {
        "ok": ok,
        "error_count": sum(1 for d in diagnostics if d.severity == Severity.ERROR),
        "warning_count": sum(1 for d in diagnostics if d.severity == Severity.WARNING),
        "diagnostics": [d.to_dict() for d in diagnostics],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def format_sarif(diagnostics: List[Diagnostic]) -> str:
    """Format diagnostics as SARIF 2.1.0 for GitHub Code Scanning / CI."""
    level_map = {
        Severity.ERROR: "error",
        Severity.WARNING: "warning",
        Severity.NOTE: "note",
    }
    results = []
    for d in diagnostics:
        msg_text = d.message + (f" Help: {d.hint}" if d.hint else "")
        results.append(
            {
                "ruleId": d.code,
                "level": level_map[d.severity],
                "message": {"text": msg_text},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": d.span.file},
                            "region": {
                                "startLine": d.span.line,
                                "startColumn": d.span.col,
                                "endLine": d.span.end_line,
                                "endColumn": d.span.end_col,
                            },
                        }
                    }
                ],
            }
        )
    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "caplc",
                        "version": "1.0.0",
                        "informationUri": "https://github.com/lanwailan/caplc",
                    }
                },
                "results": results,
            }
        ],
    }
    return json.dumps(sarif, indent=2, ensure_ascii=False)
