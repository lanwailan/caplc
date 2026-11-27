"""Command-line interface for `caplc` (CI gate CAPL compiler)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from .compiler import CAPLCompiler, CompilationOptions
from .diagnostics import format_json, format_sarif, format_text, format_vector


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="caplc",
        description="Standalone Vector CAPL compiler frontend & static verifier for CI gating (zero Vector software required).",
    )
    p.add_argument(
        "files",
        nargs="+",
        help="CAPL `.can` / `.cin` source files (or directories to scan recursively).",
    )
    p.add_argument(
        "-I",
        "--include-dir",
        action="append",
        default=[],
        help="Additional directory to search for `#include` `.cin` files (repeatable).",
    )
    p.add_argument(
        "--dbc",
        action="append",
        default=[],
        help="Vector `.dbc` CAN database file for validating messages and `$signals` (repeatable).",
    )
    p.add_argument(
        "--sysvar",
        action="append",
        default=[],
        help="Vector `.vsysvar` XML file for validating `@sysvar::...` references (repeatable).",
    )
    p.add_argument(
        "--cdd",
        action="append",
        default=[],
        help="Vector `.cdd` CANdelaStudio file for diagnostic qualifiers (repeatable).",
    )
    p.add_argument(
        "--symbols",
        action="append",
        default=[],
        help="Custom JSON symbol manifest (e.g. external CAPL DLL functions).",
    )
    p.add_argument(
        "-W",
        "--Werror",
        action="store_true",
        help="Treat all compiler warnings as errors (recommended for strict CI gates).",
    )
    p.add_argument(
        "--strict-db",
        action="store_true",
        help="Fail on unresolved scoped DB/sysvar symbols even if no DBC/vsysvar file is supplied.",
    )
    p.add_argument(
        "--allow-c99-for",
        action="store_true",
        help="Allow `for (int i = 0; ...)` syntax (off by default to match strict Vector CAPL).",
    )
    p.add_argument(
        "-f",
        "--format",
        choices=["text", "vector", "json", "sarif"],
        default="text",
        help="Diagnostic output format (default: text).",
    )
    p.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color in text output.",
    )
    p.add_argument(
        "--dump-symbols",
        action="store_true",
        help="Print discovered structs, enums, globals, and functions after compilation.",
    )
    return p


def _expand_targets(inputs: List[str]) -> List[str]:
    result: List[str] = []
    for path in inputs:
        if os.path.isdir(path):
            for root, _dirs, files in os.walk(path):
                for fn in sorted(files):
                    if fn.lower().endswith(".can"):
                        result.append(os.path.join(root, fn))
        else:
            result.append(path)
    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    targets = _expand_targets(args.files)
    if not targets:
        print("caplc: no .can/.cin files found.", file=sys.stderr)
        return 2

    opts = CompilationOptions(
        include_dirs=args.include_dir,
        dbc_files=args.dbc,
        sysvar_files=args.sysvar,
        cdd_files=args.cdd,
        symbol_manifests=args.symbols,
        warnings_as_errors=args.Werror,
        strict_db=args.strict_db,
        allow_c99_for=args.allow_c99_for,
    )
    compiler = CAPLCompiler(opts)

    all_diags = []
    all_sources = {}
    all_ok = True
    last_result = None

    for target in targets:
        res = compiler.compile_file(target)
        last_result = res
        if not res.ok:
            all_ok = False
        all_diags.extend(res.diagnostics)
        all_sources.update(res.sources)

    use_color = (not args.no_color) and sys.stdout.isatty() and args.format == "text"

    if args.format == "json":
        print(format_json(all_diags, ok=all_ok))
    elif args.format == "sarif":
        print(format_sarif(all_diags))
    elif args.format == "vector":
        out = format_vector(all_diags)
        if out:
            print(out)
        else:
            print(f"Compilation succeeded: {len(targets)} file(s), 0 error(s), 0 warning(s).")
    else:
        out = format_text(all_diags, sources=all_sources, color=use_color)
        if out:
            print(out)
        err_n = sum(1 for d in all_diags if d.severity.value == "error")
        warn_n = sum(1 for d in all_diags if d.severity.value == "warning")
        status = "OK" if all_ok else "FAILED"
        print(f"\ncaplc: {status} ({len(targets)} file(s), {err_n} error(s), {warn_n} warning(s))")

    if args.dump_symbols and last_result and last_result.analyzer:
        az = last_result.analyzer
        sym_dump = {
            "structs": {k: {"size": v.byte_size, "align": v.alignment, "fields": {fn: ft.display() for fn, ft in v.fields.items()}} for k, v in az.structs.items()},
            "enums": {k: v.values for k, v in az.enums.items()},
            "globals": {k: v.var_type.display() for k, v in az.global_scope.vars.items()},
            "functions": {
                k: [f"{ov.kind} {ov.return_type.display()} {k}({', '.join(f'{pt.display()} {pn}' for pn, pt, _ in ov.params)})" for ov in ovs]
                for k, ovs in az.functions.items()
            },
        }
        print(json.dumps(sym_dump, indent=2))

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
