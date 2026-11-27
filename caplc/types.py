"""CAPL type system, bit-width rules, struct layout, and overload resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


class CAPLType:
    """Base class for semantic CAPL types."""

    def display(self) -> str:
        return self.__class__.__name__

    def is_numeric(self) -> bool:
        return False

    def is_integer(self) -> bool:
        return False

    def is_float(self) -> bool:
        return False

    def is_string(self) -> bool:
        return False

    def is_void(self) -> bool:
        return False

    def is_error_or_any(self) -> bool:
        return False


@dataclass(frozen=True)
class AnyType(CAPLType):
    """Wildcard / error-recovery / external-DB-resolved type."""
    label: str = "any"

    def display(self) -> str:
        return self.label

    def is_error_or_any(self) -> bool:
        return True


@dataclass(frozen=True)
class VoidType(CAPLType):
    def display(self) -> str:
        return "void"

    def is_void(self) -> bool:
        return True


@dataclass(frozen=True)
class ScalarType(CAPLType):
    name: str
    bits: int
    signed: bool
    floating: bool = False

    def display(self) -> str:
        return self.name

    def is_numeric(self) -> bool:
        return True

    def is_integer(self) -> bool:
        return not self.floating

    def is_float(self) -> bool:
        return self.floating

    @property
    def byte_size(self) -> int:
        return max(1, self.bits // 8)

    @property
    def min_value(self) -> Optional[int]:
        if self.floating:
            return None
        if self.signed:
            return -(1 << (self.bits - 1))
        return 0

    @property
    def max_value(self) -> Optional[int]:
        if self.floating:
            return None
        if self.signed:
            return (1 << (self.bits - 1)) - 1
        return (1 << self.bits) - 1


# Official Vector CAPL primitive types and exact bit widths!
T_VOID = VoidType()
T_ANY = AnyType("any")
T_ERROR = AnyType("<error>")

T_CHAR = ScalarType("char", 8, signed=True)
T_BYTE = ScalarType("byte", 8, signed=False)
T_INT = ScalarType("int", 16, signed=True)       # CAPL `int` is 16-bit signed!
T_WORD = ScalarType("word", 16, signed=False)
T_LONG = ScalarType("long", 32, signed=True)     # CAPL `long` is 32-bit signed!
T_DWORD = ScalarType("dword", 32, signed=False)
T_INT64 = ScalarType("int64", 64, signed=True)
T_QWORD = ScalarType("qword", 64, signed=False)
T_FLOAT = ScalarType("float", 32, signed=True, floating=True)
T_DOUBLE = ScalarType("double", 64, signed=True, floating=True)

PRIMITIVE_TYPE_MAP: Dict[str, CAPLType] = {
    "void": T_VOID,
    "char": T_CHAR,
    "byte": T_BYTE,
    "int": T_INT,
    "word": T_WORD,
    "long": T_LONG,
    "dword": T_DWORD,
    "int64": T_INT64,
    "qword": T_QWORD,
    "float": T_FLOAT,
    "double": T_DOUBLE,
}


@dataclass(frozen=True)
class ArrayType(CAPLType):
    elem: CAPLType
    length: Optional[int] = None  # None means unsized parameter `T[]`

    def display(self) -> str:
        len_s = "" if self.length is None else str(self.length)
        return f"{self.elem.display()}[{len_s}]"

    def is_string(self) -> bool:
        return self.elem == T_CHAR


T_STRING = ArrayType(T_CHAR, None)


@dataclass(frozen=True)
class AssocArrayType(CAPLType):
    key: CAPLType
    value: CAPLType

    def display(self) -> str:
        return f"{self.value.display()}[{self.key.display()}]"


@dataclass
class StructType(CAPLType):
    name: str
    fields: Dict[str, CAPLType] = field(default_factory=dict)
    field_order: List[str] = field(default_factory=list)
    alignment: int = 8  # Vector CAPL default struct alignment is 8 bytes
    byte_size: int = 0
    field_offsets: Dict[str, int] = field(default_factory=dict)

    def __hash__(self) -> int:
        return hash(("struct", self.name))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, StructType) and self.name == other.name

    def display(self) -> str:
        return f"struct {self.name}"


@dataclass
class EnumType(CAPLType):
    name: str
    values: Dict[str, int] = field(default_factory=dict)

    def __hash__(self) -> int:
        return hash(("enum", self.name))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, EnumType) and self.name == other.name

    def display(self) -> str:
        return f"enum {self.name}"

    def is_numeric(self) -> bool:
        return True

    def is_integer(self) -> bool:
        return True


@dataclass(frozen=True)
class ObjectType(CAPLType):
    kind: str  # 'message', 'canFDMessage', 'timer', 'msTimer', 'diagRequest', ...
    specifier: Optional[str] = None

    def display(self) -> str:
        if self.specifier:
            return f"{self.kind} {self.specifier}"
        return self.kind


# ---------- Struct Layout Calculation ----------

def type_size_and_align(t: CAPLType) -> Tuple[int, int]:
    """Return `(size_bytes, natural_alignment)` for CAPL types."""
    if isinstance(t, ScalarType):
        sz = t.byte_size
        return sz, sz
    if isinstance(t, EnumType):
        return 4, 4
    if isinstance(t, ArrayType):
        e_sz, e_al = type_size_and_align(t.elem)
        count = t.length if t.length is not None else 0
        return e_sz * count, e_al
    if isinstance(t, StructType):
        return t.byte_size, max(1, min(t.alignment, 8))
    return 4, 4


def compute_struct_layout(st: StructType) -> None:
    """Compute CAPL struct byte size and member offsets honoring `_align(1|2|4|8)`."""
    pack = st.alignment if st.alignment in (1, 2, 4, 8) else 8
    offset = 0
    max_align = 1
    offsets: Dict[str, int] = {}

    for fname in st.field_order:
        ftype = st.fields[fname]
        f_sz, f_al = type_size_and_align(ftype)
        eff_al = min(f_al, pack)
        if eff_al > 1:
            rem = offset % eff_al
            if rem != 0:
                offset += eff_al - rem
        offsets[fname] = offset
        offset += f_sz
        if eff_al > max_align:
            max_align = eff_al

    if max_align > 1 and offset % max_align != 0:
        offset += max_align - (offset % max_align)

    st.field_offsets = offsets
    st.byte_size = offset


# ---------- Type Compatibility & Overload Ranking ----------

# Match quality scores for CAPL overload resolution (higher is better; 0 = incompatible)
MATCH_INCOMPATIBLE = 0
MATCH_ANY = 1
MATCH_CONVERSION = 2
MATCH_PROMOTION = 3
MATCH_EXACT = 4


def is_valid_assoc_key_type(t: CAPLType) -> bool:
    """Vector CAPL associative arrays accept integer, float, double, enum, or char[] keys."""
    if isinstance(t, AnyType):
        return True
    if isinstance(t, ScalarType) and t in (T_LONG, T_INT64, T_FLOAT, T_DOUBLE, T_INT, T_DWORD, T_QWORD, T_WORD, T_BYTE):
        return True
    if isinstance(t, EnumType):
        return True
    if isinstance(t, ArrayType) and t.elem == T_CHAR and t.length is None:
        return True
    return False


def numeric_promotion(a: CAPLType, b: CAPLType) -> CAPLType:
    """Standard arithmetic usual conversions in CAPL."""
    if a.is_error_or_any() or b.is_error_or_any():
        return T_ANY
    if isinstance(a, EnumType):
        a = T_LONG
    if isinstance(b, EnumType):
        b = T_LONG
    if not (isinstance(a, ScalarType) and isinstance(b, ScalarType)):
        return T_ANY
    if a == T_DOUBLE or b == T_DOUBLE:
        return T_DOUBLE
    if a == T_FLOAT or b == T_FLOAT:
        return T_FLOAT
    if a == T_QWORD or b == T_QWORD:
        return T_QWORD
    if a == T_INT64 or b == T_INT64:
        return T_INT64
    if a == T_DWORD or b == T_DWORD:
        return T_DWORD
    if a == T_LONG or b == T_LONG:
        return T_LONG
    if a == T_WORD or b == T_WORD:
        return T_WORD
    return T_INT


def match_arg_to_param(arg: CAPLType, param: CAPLType, param_is_ref: bool = False) -> int:
    """Return compatibility score between an argument type and a parameter type."""
    if arg.is_error_or_any() or param.is_error_or_any():
        return MATCH_ANY

    # Exact match
    if arg == param:
        return MATCH_EXACT

    # Reference parameter requires exact type match (or enum<->int/long for non-strict)
    if param_is_ref:
        if isinstance(arg, ArrayType) and isinstance(param, ArrayType) and arg.elem == param.elem:
            return MATCH_EXACT
        if isinstance(arg, ObjectType) and isinstance(param, ObjectType) and _objects_compatible(arg, param):
            return MATCH_EXACT
        return MATCH_INCOMPATIBLE

    # Array parameter compatibility: `byte[8]` matches `byte[]` or `byte[8]`; `char[32]` matches `char[]`
    if isinstance(param, ArrayType) and isinstance(arg, ArrayType):
        if param.elem == arg.elem:
            if param.length is None or param.length == arg.length:
                return MATCH_EXACT
            # Fixed char buffers of different sizes can pass to char[] or char[N] in CAPL
            if param.elem == T_CHAR:
                return MATCH_PROMOTION
            return MATCH_CONVERSION
        # byte[] <-> char[] is sometimes allowed in low-level CAPL funcs? No, keep strict unless Any
        if param.elem.is_error_or_any() or arg.elem.is_error_or_any():
            return MATCH_ANY
        return MATCH_INCOMPATIBLE

    # Associative array parameter compatibility
    if isinstance(param, AssocArrayType) and isinstance(arg, AssocArrayType):
        if match_arg_to_param(arg.key, param.key) >= MATCH_CONVERSION and match_arg_to_param(arg.value, param.value) >= MATCH_CONVERSION:
            return MATCH_EXACT
        return MATCH_INCOMPATIBLE

    # Object types (`message 0x100` -> `message *`, `canFDMessage` -> `message *`, `msTimer` -> `timer`, etc.)
    if isinstance(param, ObjectType) and isinstance(arg, ObjectType):
        if _objects_compatible(arg, param):
            return MATCH_EXACT if arg.kind == param.kind else MATCH_PROMOTION
        return MATCH_INCOMPATIBLE

    # Struct types
    if isinstance(param, StructType) and isinstance(arg, StructType):
        return MATCH_EXACT if param.name == arg.name else MATCH_INCOMPATIBLE

    # Numeric & enum conversions
    if (arg.is_numeric() or isinstance(arg, EnumType)) and (param.is_numeric() or isinstance(param, EnumType)):
        if isinstance(arg, EnumType) and isinstance(param, EnumType):
            return MATCH_EXACT if arg.name == param.name else MATCH_CONVERSION
        if isinstance(arg, ScalarType) and isinstance(param, ScalarType):
            # Widening promotion
            if not arg.floating and not param.floating and param.bits >= arg.bits and arg.signed == param.signed:
                return MATCH_PROMOTION
            if arg.floating and param.floating and param.bits >= arg.bits:
                return MATCH_PROMOTION
            if not arg.floating and param.floating:
                return MATCH_PROMOTION
        return MATCH_CONVERSION

    return MATCH_INCOMPATIBLE


def _objects_compatible(arg: ObjectType, param: ObjectType) -> bool:
    if arg.kind == param.kind:
        if param.specifier in (None, "*") or arg.specifier in (None, "*") or arg.specifier == param.specifier:
            return True
        # e.g. passing `message 0x100` to `message *` or `message 0x200` (CANoe allows message->message copy)
        if param.kind in ("message", "canFDMessage", "linFrame", "linMessage", "diagRequest", "diagResponse"):
            return True
        return False
    # `msTimer` and `timer` are both accepted by `setTimer`, `cancelTimer`, `isTimerActive`, etc.
    if {arg.kind, param.kind} <= {"timer", "msTimer"}:
        return True
    # `message` / `canFDMessage` / `multiplexed_message`
    if arg.kind in ("message", "canFDMessage", "multiplexed_message") and param.kind in ("message", "canFDMessage"):
        return True
    # `linFrame` / `linMessage`
    if {arg.kind, param.kind} <= {"linFrame", "linMessage"}:
        return True
    # `ethernetPacket` / `ethPacket`
    if {arg.kind, param.kind} <= {"ethernetPacket", "ethPacket"}:
        return True
    # `sysvar*` -> `sysvar`
    if arg.kind.startswith("sysvar") and param.kind == "sysvar":
        return True
    if arg.kind.startswith("serviceSignal") and param.kind == "serviceSignal":
        return True
    return False
