"""caplc - Standalone Vector CAPL compiler frontend & static analyzer."""

from .compiler import CAPLCompiler, CompilationOptions, CompilationResult
from .diagnostics import Diagnostic, Severity

__version__ = "1.0.0"
__all__ = [
    "CAPLCompiler",
    "CompilationOptions",
    "CompilationResult",
    "Diagnostic",
    "Severity",
]
