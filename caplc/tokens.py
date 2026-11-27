"""Token definitions and CAPL keyword / type tables."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Set

from .diagnostics import Span


class TokenKind(str, Enum):
    # Literals & identifiers
    IDENT = "IDENT"
    INT_LIT = "INT_LIT"
    EXT_ID_LIT = "EXT_ID_LIT"  # Extended CAN ID e.g. 0x12345678x
    FLOAT_LIT = "FLOAT_LIT"
    CHAR_LIT = "CHAR_LIT"
    STRING_LIT = "STRING_LIT"
    CODE_MACRO = "CODE_MACRO"  # e.g. %NODE_NAME%

    # Keywords
    KEYWORD = "KEYWORD"
    PREPROC = "PREPROC"  # #include, #pragma, #define, etc.

    # Delimiters
    LPAREN = "("
    RPAREN = ")"
    LBRACE = "{"
    RBRACE = "}"
    LBRACKET = "["
    RBRACKET = "]"
    SEMI = ";"
    COMMA = ","
    COLON = ":"
    COLONCOLON = "::"
    DOT = "."
    QUESTION = "?"

    # CAPL sigils
    AT = "@"
    DOLLAR = "$"

    # Operators
    PLUS = "+"
    MINUS = "-"
    STAR = "*"
    SLASH = "/"
    PERCENT = "%"
    PLUSPLUS = "++"
    MINUSMINUS = "--"
    EQ = "="
    PLUSEQ = "+="
    MINUSEQ = "-="
    STAREQ = "*="
    SLASHEQ = "/="
    PERCENTEQ = "%="
    AMPEQ = "&="
    PIPEEQ = "|="
    CARETEQ = "^="
    LSHIFTEQ = "<<="
    RSHIFTEQ = ">>="
    EQEQ = "=="
    BANGEQ = "!="
    LT = "<"
    GT = ">"
    LE = "<="
    GE = ">="
    AMP = "&"
    PIPE = "|"
    CARET = "^"
    TILDE = "~"
    BANG = "!"
    AMPAMP = "&&"
    PIPEPIPE = "||"
    LSHIFT = "<<"
    RSHIFT = ">>"
    ARROW = "->"  # Illegal in CAPL (pointers don't exist), lexed for crisp error

    EOF = "EOF"


@dataclass(frozen=True)
class Token:
    kind: TokenKind
    value: str
    span: Span


# Primitive scalar CAPL types
SCALAR_TYPES: Set[str] = {
    "void",
    "char",
    "byte",
    "int",
    "word",
    "long",
    "dword",
    "int64",
    "qword",
    "float",
    "double",
}

# CAPL built-in bus / system / diagnostic / timer object types
OBJECT_TYPES: Set[str] = {
    "message",
    "multiplexed_message",
    "canFDMessage",
    "canErrorFrame",
    "linFrame",
    "linMessage",
    "frFrame",
    "frPDU",
    "ethernetPacket",
    "ethPacket",
    "mostMessage",
    "mostAMSMessage",
    "pg",
    "pdu",
    "a429Word",
    "timer",
    "msTimer",
    "signal",
    "serviceSignal",
    "serviceSignalData",
    "serviceSignalNumber",
    "serviceSignalString",
    "diagRequest",
    "diagResponse",
    "sysvar",
    "sysvarInt",
    "sysvarFloat",
    "sysvarString",
    "sysvarData",
    "sysvarIntArray",
    "sysvarFloatArray",
    "sysvarLongLong",
    "sysvarStruct",
    "dbMsg",
    "dbSig",
    "dbNode",
    "dbFrFrame",
    "dbFrPDU",
    "dbLinFrame",
    "dbNetwork",
    "dbEnvVar",
    "envVar",
    "testModule",
    "ethernetStatus",
}

# Object types that take a specifier between the type keyword and the variable name
# e.g. `message 0x100 m;`, `message * m;`, `diagRequest ECU.Svc req;`
SPECIFIER_OBJECT_TYPES: Set[str] = {
    "message",
    "multiplexed_message",
    "canFDMessage",
    "linFrame",
    "linMessage",
    "frFrame",
    "frPDU",
    "mostMessage",
    "mostAMSMessage",
    "pg",
    "pdu",
    "diagRequest",
    "diagResponse",
    "signal",
    "serviceSignal",
    "serviceSignalData",
    "serviceSignalNumber",
    "serviceSignalString",
    "sysvar",
    "sysvarInt",
    "sysvarFloat",
    "sysvarString",
    "sysvarData",
    "sysvarIntArray",
    "sysvarFloatArray",
    "sysvarLongLong",
    "dbMsg",
    "dbSig",
    "dbNode",
    "dbFrFrame",
    "dbFrPDU",
    "dbLinFrame",
    "dbNetwork",
}

# Control-flow & structural keywords
CAPL_KEYWORDS: Set[str] = (
    SCALAR_TYPES
    | OBJECT_TYPES
    | {
        "includes",
        "variables",
        "on",
        "export",
        "testcase",
        "testfunction",
        "struct",
        "enum",
        "const",
        "stack",
        "_align",
        "if",
        "else",
        "switch",
        "case",
        "default",
        "for",
        "while",
        "do",
        "break",
        "continue",
        "return",
        "this",
    }
)

# Forbidden C/C++ keywords that AI agents frequently emit by mistake
FORBIDDEN_C_KEYWORDS: Dict[str, tuple[str, str]] = {
    "static": (
        "E2001",
        "CAPL does not have the `static` keyword; all local variables in CAPL are implicitly static (use `stack` for per-call stack allocation in CANoe 11+).",
    ),
    "typedef": (
        "E2003",
        "CAPL does not support `typedef`. Declare `struct Name { ... };` or `enum Name { ... };` directly inside `variables { }`.",
    ),
    "union": (
        "E2004",
        "CAPL does not support `union`. Use a `struct` with `_align(1)` and `memcpy()` or bitwise shifts instead.",
    ),
    "goto": (
        "E2005",
        "CAPL does not support `goto` statements. Refactor with structured loops or `if`/`switch`.",
    ),
    "sizeof": (
        "E2007",
        "CAPL does not have the C `sizeof` operator. Use `elcount(array)` for array element count or `__size_of(struct Type)` for struct byte size.",
    ),
    "extern": (
        "E2005",
        "CAPL does not support `extern`. Share symbols across files using `includes { #include \"file.cin\" }`.",
    ),
    "register": (
        "E2005",
        "CAPL does not support the `register` storage class.",
    ),
    "volatile": (
        "E2005",
        "CAPL does not support the `volatile` qualifier.",
    ),
    "inline": (
        "E2005",
        "CAPL does not support the `inline` function specifier.",
    ),
    "restrict": (
        "E2005",
        "CAPL does not support the `restrict` qualifier.",
    ),
    "unsigned": (
        "E2008",
        "CAPL does not use `unsigned` modifiers. Use `byte` (8u), `word` (16u), `dword` (32u), or `qword` (64u).",
    ),
    "signed": (
        "E2008",
        "CAPL does not use `signed` modifiers. Use `int` (16s), `long` (32s), or `int64` (64s).",
    ),
    "short": (
        "E2008",
        "CAPL does not have `short`. Use `int` (16-bit signed) or `word` (16-bit unsigned).",
    ),
    "auto": (
        "E2005",
        "CAPL does not support C++ `auto` type inference. Specify an explicit CAPL type.",
    ),
    "class": (
        "E2005",
        "CAPL does not support C++ `class`. Use `struct` instead.",
    ),
    "namespace": (
        "E2005",
        "CAPL does not support C++ `namespace` declarations in script code.",
    ),
    "new": (
        "E2005",
        "CAPL does not support dynamic memory allocation (`new`/`delete`). Declare fixed-size arrays or associative arrays.",
    ),
    "delete": (
        "E2005",
        "CAPL does not support dynamic memory deallocation (`delete`).",
    ),
    "try": (
        "E2005",
        "CAPL does not support C++ exception handling (`try`/`catch`/`throw`).",
    ),
    "catch": (
        "E2005",
        "CAPL does not support C++ exception handling (`try`/`catch`/`throw`).",
    ),
    "throw": (
        "E2005",
        "CAPL does not support C++ exception handling (`try`/`catch`/`throw`).",
    ),
    "nullptr": (
        "E2006",
        "CAPL has no pointers and no `nullptr`.",
    ),
}

# C stdint / C++ types that agents frequently hallucinate in CAPL
C_STDINT_SUGGESTIONS: Dict[str, str] = {
    "uint8_t": "byte",
    "int8_t": "int (or char)",
    "uint16_t": "word",
    "int16_t": "int",
    "uint32_t": "dword",
    "int32_t": "long",
    "uint64_t": "qword",
    "int64_t": "int64",
    "size_t": "dword or long",
    "ssize_t": "long",
    "bool": "byte or int (or define `enum bool { false = 0, true = 1 };`)",
    "boolean": "byte or int (or define an `enum`)",
    "string": "char str[N] (CAPL uses fixed char arrays, not a `string` type)",
    "std": "CAPL has no C++ standard library (`std::`)",
}

# C standard library functions that do NOT exist in CAPL (with exact replacements)
FORBIDDEN_C_FUNCS: Dict[str, str] = {
    "printf": "Use `write(format, ...)` or `writeLineEx(sink, severity, format, ...)` in CAPL.",
    "fprintf": "Use `filePutString(...)` with `snprintf(...)` in CAPL.",
    "sprintf": "CAPL does not have `sprintf`. Use `snprintf(dest, elcount(dest), format, ...)`. ",
    "strcpy": "CAPL does not have `strcpy`. Use `strncpy(dest, src, elcount(dest))`.",
    "strcat": "CAPL does not have `strcat`. Use `strncat(dest, src, elcount(dest))`.",
    "strcmp": "CAPL does not have `strcmp`. Use `strncmp(s1, s2, elcount(s1))` (or `strlen` + `strncmp`).",
    "memset": "CAPL does not have `memset`. Initialize array elements using a `for` loop with `elcount(arr)`.",
    "malloc": "CAPL does not support dynamic memory allocation (`malloc`/`free`). Use static arrays or associative arrays.",
    "calloc": "CAPL does not support dynamic memory allocation (`calloc`/`free`).",
    "realloc": "CAPL does not support dynamic memory allocation (`realloc`).",
    "free": "CAPL does not support dynamic memory allocation (`free`).",
    "sleep": "Use `testWaitForTimeout(ms)` (in test modules) or `msTimer` + `setTimer()` (in simulation nodes).",
    "usleep": "Use `testWaitForTimeout(ms)` or timers (`msTimer`).",
    "Sleep": "Use `testWaitForTimeout(ms)` or timers (`msTimer`).",
    "exit": "Use `stop()` to stop CANoe measurement.",
    "atoi": "Use `atol(str)` in CAPL.",
    "itoa": "Use `ltoa(val, str, base)` or `snprintf(...)` in CAPL.",
}

# Event handler names following `on`
LIFECYCLE_EVENTS: Set[str] = {
    "preStart",
    "start",
    "preStop",
    "stopMeasurement",
}

NOARG_BUS_EVENTS: Set[str] = {
    "errorFrame",
    "busOff",
    "errorActive",
    "errorPassive",
    "warningLimit",
    "linWakeupFrame",
    "linSleepModeEvent",
    "linTransmError",
    "linReceiveError",
    "linCsError",
    "linSyncError",
    "linDlcInfo",
    "linSchedulerModeChange",
    "ethernetStatus",
}

EVENT_KINDS_WITH_TARGET: Set[str] = {
    "message",
    "canFDMessage",
    "timer",
    "key",
    "signal",
    "signal_update",
    "signal_change",
    "serviceSignal",
    "serviceSignal_update",
    "serviceSignal_change",
    "sysvar",
    "sysvar_update",
    "sysvar_change",
    "envVar",
    "diagRequest",
    "diagResponse",
    "diagRequestSent",
    "linMessage",
    "linFrame",
    "frFrame",
    "frPDU",
    "frSlot",
    "frStartCycle",
    "ethernetPacket",
    "ethPacket",
    "pg",
    "pdu",
    "mostMessage",
    "mostAMSMessage",
    "a429Word",
}

# Special key names valid in `on key <KeyName>`
SPECIAL_KEY_NAMES: Set[str] = {
    "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12",
    "PageUp", "PageDown", "Home", "End", "Insert", "Delete",
    "Backspace", "Tab", "Enter", "Escape", "Space",
    "Up", "Down", "Left", "Right",
    "Ctrl", "Alt", "Shift",
}
