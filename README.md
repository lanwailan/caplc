# `caplc` — Standalone Vector CAPL Compiler Frontend for CI Gating

`caplc` is a zero-dependency Python 3 standalone compiler frontend & static verifier for **Vector CAPL** (`.can` / `.cin` scripts used in CANoe, CANalyzer, and vTESTstudio). It runs on **macOS, Linux, and Windows CI runners with zero Vector software or licenses installed**.

It is designed specifically for **CI gate checking** and **AI-agent feedback loops**, catching the exact C/C++-vs-CAPL pitfalls that Vector's CAPL Browser rejects.

---

## Key Capabilities

- **Full CAPL Lexer & Recursive-Descent Parser**:
  - `/*@!Encoding:...*/` header decoding (UTF-8, CP1252, CP1250, GBK/CP936, etc.)
  - `includes { #include "..."; #pragma library("..."); }` with recursive `.cin` resolution, circular-include detection, and CAPL diamond-include deduplication
  - `variables { ... }` global block enforcement
  - `struct` with `_align(1|2|4|8)` layout & offset calculation, `enum` with optional `;` and `.name()`
  - Fixed arrays, multi-dimensional arrays, and CAPL associative arrays (`long m[long]`, `char[32] d[char[]]`, `char d[char[]][32]`) + range-based `for (type k : map)`
  - CAPL object types & specifiers (`message 0x100`, `message 0x18DAF110x`, `message CAN1.*`, `canFDMessage`, `linFrame`, `ethernetPacket`, `diagRequest`, `diagResponse`, `timer`, `msTimer`, `signal`, `sysvar*`) + designated message initializers (`{ dlc = 8, byte(0) = 0xAA }`)
  - All `on ...` event handlers (`preStart`, `start`, `preStop`, `stopMeasurement`, `message`, `canFDMessage`, `timer`, `key`, `signal`, `signal_update`, `sysvar`, `sysvar_update`, `sysvar_change`, `envVar`, `diagRequest`, `diagResponse`, `linFrame`, `ethernetPacket`, `errorFrame`, `busOff`, `pg`, `pdu`, etc.)
  - Test Feature Set (`testcase`, `testfunction`, `export`, `MainTest`) + implicit-void functions + CAPL function overloading + reference parameters (`byte& x`)
- **Strict CAPL vs. C/C++ Semantic Enforcement** (AI-Agent Pitfall Guard):
  - Rejects `#define`, `#ifdef`/`#ifndef`, `#pragma once`, and `#include` outside `includes { }`
  - Rejects global variables declared outside `variables { }`
  - Enforces **C89 block declaration order** (no declarations after statements, no `for (int i = 0; ...)`)
  - Rejects C pointers (`int *p`, `*p`, `p->x`, unary `&x` at call sites) while correctly handling CAPL wildcard object syntax (`message * m`, `diagRequest * req`)
  - Rejects unsupported C/C++ keywords/types (`static`, `typedef`, `union`, `sizeof`, `goto`, `unsigned`, `short`, `uint32_t`, `bool`/`true`/`false`/`NULL` unless user-declared)
  - Rejects non-existent C stdlib functions (`printf`, `sprintf`, `strcpy`, `strcmp`, `strcat`, `memset`, `malloc`, `free`, `sleep`) with exact CAPL replacement hints
  - Rejects C-style function prototypes / forward declarations (`void foo(int x);`) while supporting CAPL's two-pass function resolution
  - Rejects `testWaitFor*` calls inside `on ...` event handlers
  - Rejects `testcase`/`testfunction` return types or returning values
  - Warns on **16-bit `int` constant overflow** (`int` in CAPL is 16-bit signed `[-32768, 32767]`, not 32-bit!)
  - Validates `write()` / `snprintf()` printf format specifiers against argument count and types
- **External Vector Database Validation (Zero Vector Software)**:
  - `--dbc file.dbc`: validates `message MsgName`, `on message MsgName`, `this.SignalName`, `$SignalName`, `on signal ...`
  - `--sysvar file.vsysvar`: validates `@sysvar::NS::Var`, `sysvar::NS::Var`, `on sysvar ...`
  - `--cdd file.cdd`: parses ECU & diagnostic qualifiers
  - `--symbols dll_manifest.json`: validates external `#pragma library(...)` CAPL DLL functions & arities
- **CI-Ready Outputs**: `--format text | vector | json | sarif`, `-W/--Werror`, exit code `0` on pass and `1` on error.

---

## Quick Usage

```bash
# Check one or more CAPL scripts (or an entire directory of .can files)
python3 -m caplc path/to/test_module.can

# Full CI gate with includes, DBC, SysVar, and warnings-as-errors
python3 -m caplc tests/ \
  -I libs/capl_includes \
  --dbc db/powertrain.dbc \
  --sysvar db/test_vars.vsysvar \
  --Werror \
  --format vector

# Machine-readable JSON (ideal for AI-agent auto-fix loops)
python3 -m caplc test.can --format json

# GitHub Code Scanning SARIF output
python3 -m caplc tests/ --format sarif > caplc.sarif
```

### Install as `caplc` CLI

```bash
pip install -e .
caplc path/to/script.can
```

### Run Test Suite

```bash
python3 -m unittest discover -s tests -v
```
