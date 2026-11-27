"""Multi-pass semantic analyzer and type checker for Vector CAPL."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, Union

from .ast_nodes import (
    AssignExpr,
    BinaryExpr,
    BlockStmt,
    BreakStmt,
    CallExpr,
    CastExpr,
    CharLiteral,
    CodeMacroExpr,
    CommaExpr,
    ContinueStmt,
    DoWhileStmt,
    EnumDecl,
    EventHandlerDecl,
    Expr,
    ExprStmt,
    FloatLiteral,
    ForStmt,
    FunctionDecl,
    IdentExpr,
    IfStmt,
    IndexExpr,
    InitListExpr,
    IntLiteral,
    MemberExpr,
    ParamDecl,
    RangeForStmt,
    ReturnStmt,
    ScopedIdentExpr,
    SignalAccessExpr,
    Stmt,
    StringLiteral,
    StructDecl,
    SwitchStmt,
    SysVarAccessExpr,
    TernaryExpr,
    ThisExpr,
    TranslationUnit,
    TypeArgExpr,
    TypeRef,
    UnaryExpr,
    VarDecl,
    VarDeclStmt,
    VariablesBlock,
    WhileStmt,
)
from .builtins import (
    BUILTIN_CONSTANTS,
    DEFAULT_BUILTINS,
    OBJECT_METHODS,
    OBJECT_PROPERTIES,
    BuiltinRegistry,
)
from .db_loader import ExternalSymbols
from .diagnostics import DiagnosticBag, Span
from .tokens import FORBIDDEN_C_FUNCS, OBJECT_TYPES
from .types import (
    MATCH_CONVERSION,
    MATCH_INCOMPATIBLE,
    PRIMITIVE_TYPE_MAP,
    T_ANY,
    T_BYTE,
    T_CHAR,
    T_DOUBLE,
    T_DWORD,
    T_ERROR,
    T_FLOAT,
    T_INT,
    T_INT64,
    T_LONG,
    T_QWORD,
    T_STRING,
    T_VOID,
    T_WORD,
    ArrayType,
    AssocArrayType,
    CAPLType,
    EnumType,
    ObjectType,
    ScalarType,
    StructType,
    compute_struct_layout,
    is_valid_assoc_key_type,
    match_arg_to_param,
    numeric_promotion,
)


PRINTF_SPEC_RE = re.compile(
    r"%(%|[-+#0 ]*(?:\*|\d+)?(?:\.(?:\*|\d+))?(?:I64|ll|hh|l|h)?[diuoxXfFeEgGaAcspn])"
)


@dataclass
class VarSymbol:
    name: str
    var_type: CAPLType
    is_const: bool
    is_global: bool
    span: Span
    const_value: Optional[Union[int, float]] = None
    used: bool = False


@dataclass
class FuncSymbol:
    name: str
    kind: str  # 'function' | 'testcase' | 'testfunction'
    return_type: CAPLType
    params: List[Tuple[str, CAPLType, bool]]  # (name, type, is_ref)
    decl: FunctionDecl
    span: Span


class Scope:
    def __init__(self, parent: Optional["Scope"] = None) -> None:
        self.parent = parent
        self.vars: Dict[str, VarSymbol] = {}

    def define(self, sym: VarSymbol) -> bool:
        if sym.name in self.vars:
            return False
        self.vars[sym.name] = sym
        return True

    def lookup(self, name: str) -> Optional[VarSymbol]:
        cur: Optional[Scope] = self
        while cur is not None:
            if name in cur.vars:
                sym = cur.vars[name]
                sym.used = True
                return sym
            cur = cur.parent
        return None

    def all_names(self) -> Set[str]:
        names: Set[str] = set()
        cur: Optional[Scope] = self
        while cur is not None:
            names.update(cur.vars.keys())
            cur = cur.parent
        return names


class SemanticAnalyzer:
    """Three-pass CAPL semantic analyzer."""

    def __init__(
        self,
        units: List[TranslationUnit],
        diags: DiagnosticBag,
        ext_symbols: Optional[ExternalSymbols] = None,
        has_pragma_libs: bool = False,
        strict_db: bool = False,
        builtins: BuiltinRegistry = DEFAULT_BUILTINS,
    ) -> None:
        self.units = units
        self.diags = diags
        self.ext = ext_symbols or ExternalSymbols()
        self.has_pragma_libs = has_pragma_libs
        self.strict_db = strict_db
        self.builtins = builtins

        # Global symbol tables
        self.structs: Dict[str, StructType] = {}
        self.enums: Dict[str, EnumType] = {}
        self.enum_members: Dict[str, Tuple[EnumType, int]] = {}
        self.global_scope = Scope()
        self.functions: Dict[str, List[FuncSymbol]] = {}

        # Current function / event handler analysis context
        self._cur_func: Optional[FuncSymbol] = None
        self._cur_event: Optional[EventHandlerDecl] = None
        self._cur_this_type: Optional[CAPLType] = None
        self._loop_depth: int = 0
        self._switch_depth: int = 0

        # Call-graph tracking for transitive wait-function & context checks
        self._func_calls_user: Dict[str, Set[str]] = {}
        self._func_direct_waits: Dict[str, Tuple[str, Span]] = {}
        self._event_calls_user: List[Tuple[EventHandlerDecl, str, Span]] = []

    def analyze(self) -> None:
        self._pass1_collect_types_and_globals()
        self._pass2_collect_functions()
        self._pass3_check_bodies()
        self._pass4_check_call_graph()

    # ==================== PASS 1: Types & Global Variables ====================

    def _pass1_collect_types_and_globals(self) -> None:
        # First register all struct & enum tag stubs so forward references inside variables{} work
        all_var_decls: List[VarDecl] = []
        all_struct_decls: List[StructDecl] = []
        all_enum_decls: List[EnumDecl] = []

        for unit in self.units:
            for item in unit.items:
                if isinstance(item, VariablesBlock):
                    for d in item.decls:
                        if isinstance(d, StructDecl):
                            all_struct_decls.append(d)
                        elif isinstance(d, EnumDecl):
                            all_enum_decls.append(d)
                        elif isinstance(d, VarDecl):
                            all_var_decls.append(d)
                elif isinstance(item, StructDecl):
                    all_struct_decls.append(item)
                elif isinstance(item, EnumDecl):
                    all_enum_decls.append(item)
                elif isinstance(item, VarDecl):
                    all_var_decls.append(item)

        # Process enums first (enumerators may be used as array sizes in structs/globals!)
        for edecl in all_enum_decls:
            self._register_enum(edecl)

        # Register struct names first
        for sdecl in all_struct_decls:
            if sdecl.name:
                if sdecl.name in self.structs:
                    self.diags.error(
                        "E4001",
                        f"Duplicate `struct {sdecl.name}` definition.",
                        sdecl.span,
                        vector_code="1106",
                    )
                else:
                    self.structs[sdecl.name] = StructType(
                        name=sdecl.name,
                        alignment=sdecl.alignment if sdecl.alignment is not None else 8,
                    )

        # Populate struct fields & compute layouts
        for sdecl in all_struct_decls:
            if sdecl.name and sdecl.name in self.structs:
                self._populate_struct(self.structs[sdecl.name], sdecl)

        # Register global variables
        for vdecl in all_var_decls:
            self._register_var_decl(vdecl, self.global_scope, is_global=True)

    def _register_enum(self, edecl: EnumDecl) -> EnumType:
        ename = edecl.name or f"<anon_enum_{edecl.span.line}_{edecl.span.col}>"
        if edecl.name and edecl.name in self.enums:
            self.diags.error(
                "E4003",
                f"Duplicate `enum {edecl.name}` definition.",
                edecl.span,
                vector_code="1106",
            )
            return self.enums[edecl.name]

        etype = EnumType(name=ename)
        next_val = 0
        for item in edecl.items:
            if item.value is not None:
                cval = self._eval_const_int(item.value, self.global_scope)
                if cval is None:
                    self.diags.error(
                        "E4012",
                        f"Enum value for `{item.name}` must be a compile-time integer constant.",
                        item.value.span,
                        vector_code="1004",
                    )
                    cval = next_val
                next_val = cval
            val = next_val
            next_val += 1
            if item.name in etype.values:
                self.diags.error(
                    "E4004",
                    f"Duplicate enumerator `{item.name}` in `enum {ename}`.",
                    item.span,
                    vector_code="1106",
                )
            etype.values[item.name] = val
            if item.name in self.enum_members:
                # Duplicate global enumerator across enums
                self.diags.warning(
                    "W4004",
                    f"Enumerator `{item.name}` shadows an enumerator from `enum {self.enum_members[item.name][0].name}`.",
                    item.span,
                )
            self.enum_members[item.name] = (etype, val)

        if edecl.name:
            self.enums[edecl.name] = etype
        return etype

    def _populate_struct(self, stype: StructType, sdecl: StructDecl) -> None:
        for fld in sdecl.fields:
            if fld.name in stype.fields:
                self.diags.error(
                    "E4002",
                    f"Duplicate field `{fld.name}` in `struct {stype.name}`.",
                    fld.span,
                    vector_code="1106",
                )
                continue
            ftype = self._resolve_var_type(fld.type_ref, fld.dims, None, [], self.global_scope, allow_unsized=False)
            if isinstance(ftype, StructType) and ftype.name == stype.name:
                self.diags.error(
                    "E4002",
                    f"Struct `{stype.name}` cannot recursively contain itself as field `{fld.name}`.",
                    fld.span,
                    vector_code="1004",
                )
                ftype = T_ERROR
            stype.fields[fld.name] = ftype
            stype.field_order.append(fld.name)
        compute_struct_layout(stype)

    def _resolve_type_ref(self, tref: TypeRef, scope: Scope) -> CAPLType:
        # Inline anonymous struct / enum
        if tref.inline_struct is not None:
            if tref.tag_name and tref.tag_name in self.structs:
                base: CAPLType = self.structs[tref.tag_name]
            else:
                anon = StructType(
                    name=tref.tag_name or f"<anon_struct_{tref.span.line}_{tref.span.col}>",
                    alignment=tref.inline_struct.alignment if tref.inline_struct.alignment is not None else 8,
                )
                self._populate_struct(anon, tref.inline_struct)
                base = anon
        elif tref.inline_enum is not None:
            base = self.enums[tref.tag_name] if (tref.tag_name and tref.tag_name in self.enums) else self._register_enum(tref.inline_enum)
        elif tref.name in PRIMITIVE_TYPE_MAP:
            base = PRIMITIVE_TYPE_MAP[tref.name]
        elif tref.name in OBJECT_TYPES:
            base = ObjectType(kind=tref.name, specifier=tref.obj_specifier)
        elif tref.name == "struct":
            if tref.tag_name and tref.tag_name in self.structs:
                base = self.structs[tref.tag_name]
            else:
                self.diags.error(
                    "E4007",
                    f"Unknown struct type `struct {tref.tag_name}`.",
                    tref.span,
                    hint="Define `struct Name { ... };` inside `variables { }` before using it.",
                    vector_code="1106",
                )
                base = T_ERROR
        elif tref.name == "enum":
            if tref.tag_name and tref.tag_name in self.enums:
                base = self.enums[tref.tag_name]
            else:
                self.diags.error(
                    "E4007",
                    f"Unknown enum type `enum {tref.tag_name}`.",
                    tref.span,
                    vector_code="1106",
                )
                base = T_ERROR
        else:
            # Did the author forget `struct` or `enum` keyword before a known tag?
            if tref.name in self.structs:
                self.diags.error(
                    "E4008",
                    f"Struct type `{tref.name}` requires the `struct` keyword in CAPL.",
                    tref.span,
                    hint=f"Write `struct {tref.name}` instead of `{tref.name}`.",
                    vector_code="1002",
                )
                base = self.structs[tref.name]
            elif tref.name in self.enums:
                self.diags.error(
                    "E4008",
                    f"Enum type `{tref.name}` requires the `enum` keyword in CAPL.",
                    tref.span,
                    hint=f"Write `enum {tref.name}` instead of `{tref.name}`.",
                    vector_code="1002",
                )
                base = self.enums[tref.name]
            else:
                self.diags.error(
                    "E4007",
                    f"Unknown type `{tref.name}`.",
                    tref.span,
                    vector_code="1106",
                )
                base = T_ERROR

        # Apply prefix dims (e.g. `char[30]` in `char[30] map[char[]]`, or `long[]`)
        for d_expr in reversed(tref.prefix_dims):
            if d_expr is None:
                base = ArrayType(base, None)
            else:
                sz = self._eval_const_int(d_expr, scope)
                if sz is None or sz <= 0:
                    self.diags.error(
                        "E4015",
                        "Array dimension must be a positive compile-time constant.",
                        d_expr.span,
                        vector_code="1004",
                    )
                    base = ArrayType(base, 1)
                else:
                    base = ArrayType(base, sz)
        return base

    def _resolve_var_type(
        self,
        tref: TypeRef,
        dims: List[Optional[Expr]],
        assoc_key: Optional[TypeRef],
        post_dims: List[Optional[Expr]],
        scope: Scope,
        allow_unsized: bool,
        init: Optional[Expr] = None,
    ) -> CAPLType:
        base = self._resolve_type_ref(tref, scope)

        # Post-dimensions after associative key (e.g. `char translate[char[]][30]`) become value's array dims
        for pd in reversed(post_dims):
            if pd is None:
                base = ArrayType(base, None)
            else:
                sz = self._eval_const_int(pd, scope)
                if sz is None or sz <= 0:
                    self.diags.error(
                        "E4015",
                        "Array dimension must be a positive compile-time constant.",
                        pd.span,
                        vector_code="1004",
                    )
                    base = ArrayType(base, 1)
                else:
                    base = ArrayType(base, sz)

        if assoc_key is not None:
            ktype = self._resolve_type_ref(assoc_key, scope)
            if not is_valid_assoc_key_type(ktype):
                self.diags.error(
                    "E4016",
                    f"Invalid associative array key type `{ktype.display()}`.",
                    assoc_key.span,
                    hint="CAPL associative arrays support numeric (`long`, `int64`, `float`, `double`), `enum`, or `char[]` keys.",
                    vector_code="1004",
                )
            base = AssocArrayType(key=ktype, value=base)

        # Standard array dimensions
        for idx, d_expr in enumerate(reversed(dims)):
            is_outermost = (idx == len(dims) - 1)
            if d_expr is None:
                if allow_unsized and is_outermost:
                    base = ArrayType(base, None)
                elif allow_unsized and not is_outermost:
                    self.diags.error(
                        "E4015",
                        "Multi-dimensional array parameter must specify constant bounds for all dimensions except the first (e.g. `int a[][4]`).",
                        tref.span,
                        vector_code="1004",
                    )
                    base = ArrayType(base, 1)
                elif is_outermost and init is not None:
                    # Infer size from initializer list or string literal
                    inferred = self._infer_array_length(init)
                    base = ArrayType(base, inferred)
                else:
                    self.diags.error(
                        "E4015",
                        "Array declaration requires an explicit constant size or initializer.",
                        tref.span,
                        vector_code="1004",
                    )
                    base = ArrayType(base, 1)
            else:
                sz = self._eval_const_int(d_expr, scope)
                if sz is None:
                    self.diags.error(
                        "E4015",
                        "Array size must be a compile-time constant expression (CAPL does not support VLAs).",
                        d_expr.span,
                        hint="Use a literal integer or a `const` variable declared in `variables { }`.",
                        vector_code="1004",
                    )
                    base = ArrayType(base, 1)
                elif sz <= 0:
                    self.diags.error(
                        "E4015",
                        f"Array size must be greater than 0 (got {sz}).",
                        d_expr.span,
                        vector_code="1004",
                    )
                    base = ArrayType(base, 1)
                else:
                    base = ArrayType(base, sz)

        return base

    def _infer_array_length(self, init: Expr) -> Optional[int]:
        if isinstance(init, StringLiteral):
            return len(init.value) + 1
        if isinstance(init, InitListExpr):
            return max(1, len(init.items))
        return None

    def _register_var_decl(self, vdecl: VarDecl, scope: Scope, is_global: bool) -> None:
        vtype = self._resolve_var_type(
            vdecl.type_ref,
            vdecl.dims,
            vdecl.assoc_key,
            vdecl.post_dims,
            scope,
            allow_unsized=False,
            init=vdecl.init,
        )

        if vtype.is_void():
            self.diags.error(
                "E4006",
                f"Variable `{vdecl.name}` cannot have type `void`.",
                vdecl.span,
                vector_code="1004",
            )
            vtype = T_ERROR

        # Check DBC message reference if `--dbc` is loaded
        if isinstance(vtype, ObjectType) and vtype.kind in ("message", "canFDMessage") and vtype.specifier:
            self._validate_message_specifier(vtype.specifier, vdecl.span)

        # Evaluate initializer & check types / constness / 16-bit int overflow
        const_val: Optional[Union[int, float]] = None
        if vdecl.init is not None:
            if isinstance(vtype, AssocArrayType):
                self.diags.error(
                    "E4017",
                    f"Associative array `{vdecl.name}` cannot be initialized at declaration; populate entries inside `on start` or a function.",
                    vdecl.init.span,
                    vector_code="1004",
                )
            else:
                self._check_initializer(vtype, vdecl.init, scope)
                # Global vars in `variables {}`, `const` vars, and non-`stack` locals in `on ...` handlers
                # are statically allocated in Vector CAPL and require compile-time constant initializers.
                must_be_const = (
                    is_global
                    or vdecl.type_ref.is_const
                    or (self._cur_event is not None and not vdecl.type_ref.is_stack)
                )
                if must_be_const and not isinstance(vtype, ObjectType):
                    if not self._is_const_initializer(vdecl.init, scope):
                        where = (
                            "global `variables {}`" if is_global
                            else "`const`" if vdecl.type_ref.is_const
                            else f"event handler `on {self._cur_event.event_kind}`"
                        )
                        self.diags.error(
                            "E4014",
                            f"Initializer for {where} variable `{vdecl.name}` must be a compile-time constant expression.",
                            vdecl.init.span,
                            hint="Separate declaration from runtime assignment (e.g. `int x; x = expr;`), or mark local variable `stack`.",
                            vector_code="1004",
                        )
                elif not is_global and not vdecl.type_ref.is_const and not vdecl.type_ref.is_stack:
                    if not isinstance(vtype, ObjectType) and not self._is_const_initializer(vdecl.init, scope):
                        self.diags.warning(
                            "W4014",
                            f"Non-constant initializer on local variable `{vdecl.name}`; older Vector CANoe versions require constant initializers or separate assignment (`{vdecl.name} = ...;`).",
                            vdecl.init.span,
                        )
            if vdecl.type_ref.is_const:
                const_val = self._eval_const_number(vdecl.init, scope)
        elif vdecl.type_ref.is_const:
            self.diags.error(
                "E4013",
                f"`const` variable `{vdecl.name}` must be initialized at declaration.",
                vdecl.span,
                vector_code="1004",
            )

        sym = VarSymbol(
            name=vdecl.name,
            var_type=vtype,
            is_const=vdecl.type_ref.is_const,
            is_global=is_global,
            span=vdecl.span,
            const_value=const_val,
        )
        if not scope.define(sym):
            self.diags.error(
                "E4005",
                f"Duplicate variable declaration `{vdecl.name}` in the same scope.",
                vdecl.span,
                vector_code="1106",
            )

    def _is_const_initializer(self, expr: Expr, scope: Scope) -> bool:
        if isinstance(expr, StringLiteral):
            return True
        if isinstance(expr, InitListExpr):
            return all(self._is_const_initializer(v, scope) for _, v in expr.items)
        return self._eval_const_number(expr, scope) is not None

    def _parse_can_id_spec(self, token_str: str) -> Optional[Tuple[int, bool]]:
        """Parse a numeric CAN ID token like `0x100`, `0x18DAF110x`, `256`, `100x` -> `(value, is_ext)`."""
        s = token_str.strip()
        if not s:
            return None
        is_ext = False
        if s.lower().startswith("0x"):
            if len(s) > 2 and s[-1] in ("x", "X"):
                is_ext = True
                s = s[:-1]
            try:
                return int(s, 16), is_ext
            except ValueError:
                return None
        if s[0].isdigit():
            if s[-1] in ("x", "X"):
                is_ext = True
                s = s[:-1]
            try:
                return int(s, 10), is_ext
            except ValueError:
                return None
        return None

    def _validate_can_id_value(self, raw_id_str: str, span: Span) -> Optional[Tuple[int, bool]]:
        parsed = self._parse_can_id_spec(raw_id_str)
        if parsed is None:
            return None
        val, is_ext = parsed
        if not is_ext and val > 0x7FF:
            self.diags.error(
                "E5006",
                f"Standard 11-bit CAN ID `{raw_id_str}` exceeds maximum `0x7FF` (2047).",
                span,
                hint=f"For a 29-bit extended CAN ID, append the `x` suffix (e.g. `{raw_id_str}x`).",
                vector_code="1004",
            )
        elif is_ext and val > 0x1FFFFFFF:
            self.diags.error(
                "E5006",
                f"Extended 29-bit CAN ID `{raw_id_str}` exceeds maximum `0x1FFFFFFFx`.",
                span,
                vector_code="1004",
            )
        return parsed

    def _validate_message_specifier(self, spec: str, span: Span) -> None:
        if spec == "*":
            return
        # Strip optional channel prefix `CAN1.` or `CAN1::`
        core = spec.split(".")[-1].split("::")[-1]
        if core == "*":
            return
        if "-" in core:
            lo_s, hi_s = core.split("-", 1)
            lo = self._validate_can_id_value(lo_s, span)
            hi = self._validate_can_id_value(hi_s, span)
            if lo is not None and hi is not None:
                if lo[1] != hi[1]:
                    self.diags.error(
                        "E5006",
                        f"CAN ID range `{core}` mixes standard 11-bit and extended 29-bit IDs.",
                        span,
                        vector_code="1004",
                    )
                elif lo[0] > hi[0]:
                    self.diags.error(
                        "E5006",
                        f"Invalid CAN ID range `{core}`: start ID ({lo_s}) is greater than end ID ({hi_s}).",
                        span,
                        vector_code="1004",
                    )
            return
        if core.startswith(("0x", "0X")) or (core and core[0].isdigit()):
            self._validate_can_id_value(core, span)
            return
        if self.ext.has_dbc and core not in self.ext.messages:
            close = difflib.get_close_matches(core, list(self.ext.messages.keys()), n=3)
            hint = f"Did you mean: {', '.join(close)}?" if close else "Check the loaded `.dbc` database."
            self.diags.error(
                "E4040",
                f"Message `{core}` not found in loaded DBC database(s).",
                span,
                hint=hint,
                vector_code="1106",
            )

    # ==================== PASS 2: Functions & Overloading ====================

    def _pass2_collect_functions(self) -> None:
        for unit in self.units:
            for item in unit.items:
                if isinstance(item, FunctionDecl):
                    self._register_function(item)

    def _register_function(self, fdecl: FunctionDecl) -> None:
        if fdecl.kind in ("testcase", "testfunction"):
            ret_type: CAPLType = T_VOID
        elif fdecl.return_type is None:
            ret_type = T_VOID
        else:
            ret_type = self._resolve_type_ref(fdecl.return_type, self.global_scope)
            # Official Vector CAPL only allows void, scalar, or enum return types!
            if isinstance(ret_type, (StructType, ArrayType, AssocArrayType, ObjectType)):
                self.diags.error(
                    "E4021",
                    f"Function `{fdecl.name}` cannot return `{ret_type.display()}` in Vector CAPL.",
                    fdecl.return_type.span,
                    hint="CAPL functions can only return `void`, scalar numeric types, or `enum`. Pass structs/arrays as parameters (passed by reference automatically) or use a global variable.",
                    vector_code="1004",
                )

        params_sig: List[Tuple[str, CAPLType, bool]] = []
        seen_pnames: Set[str] = set()
        for p in fdecl.params:
            if p.name in seen_pnames:
                self.diags.error(
                    "E4009",
                    f"Duplicate parameter name `{p.name}` in `{fdecl.name}`.",
                    p.span,
                    vector_code="1106",
                )
            seen_pnames.add(p.name)
            ptype = self._resolve_var_type(
                p.type_ref, p.dims, p.assoc_key, p.post_dims, self.global_scope, allow_unsized=True
            )
            if ptype.is_void():
                self.diags.error(
                    "E4006",
                    f"Parameter `{p.name}` cannot have type `void`.",
                    p.span,
                    vector_code="1004",
                )
                ptype = T_ERROR
            params_sig.append((p.name, ptype, p.type_ref.is_ref))

        if fdecl.name == "MainTest":
            if not ret_type.is_void() or len(params_sig) != 0:
                self.diags.error(
                    "E4020",
                    "`MainTest` must have signature `void MainTest()` (no parameters, void return).",
                    fdecl.span,
                    vector_code="1004",
                )

        fsym = FuncSymbol(
            name=fdecl.name,
            kind=fdecl.kind,
            return_type=ret_type,
            params=params_sig,
            decl=fdecl,
            span=fdecl.span,
        )

        # Check duplicate / ambiguous overload signature (ignoring `is_ref`, since CAPL call sites omit `&`)
        existing = self.functions.setdefault(fdecl.name, [])
        sig_key = tuple(pt for _, pt, _ in params_sig)
        for prev in existing:
            prev_key = tuple(pt for _, pt, _ in prev.params)
            if sig_key == prev_key:
                self.diags.error(
                    "E4010",
                    f"Duplicate or ambiguous overload of `{fdecl.name}` with identical parameter types.",
                    fdecl.span,
                    hint=f"Previously defined at {prev.span.file}:{prev.span.line}. Overloads must differ in parameter count or base types (differing only by `&` reference is ambiguous in CAPL).",
                    vector_code="1106",
                )
                return
            if fdecl.kind == "testcase" or prev.kind == "testcase":
                self.diags.error(
                    "E4011",
                    f"Duplicate testcase name `{fdecl.name}` (testcases cannot be overloaded with the same name).",
                    fdecl.span,
                    vector_code="1106",
                )
                return

        existing.append(fsym)

    # ==================== PASS 3: Function & Event Bodies ====================

    def _pass3_check_bodies(self) -> None:
        seen_global_events: Dict[Tuple[str, str], Span] = {}
        lifecycle_kinds = {"preStart", "start", "preStop", "stopMeasurement"}

        for unit in self.units:
            seen_file_lifecycle: Dict[str, Span] = {}
            for item in unit.items:
                if isinstance(item, FunctionDecl):
                    if item.body is not None:
                        fsym = self._find_func_symbol(item)
                        if fsym is not None:
                            self._check_function_body(fsym)
                elif isinstance(item, EventHandlerDecl):
                    ek = item.event_kind
                    if ek in lifecycle_kinds:
                        if ek in seen_file_lifecycle:
                            prev = seen_file_lifecycle[ek]
                            self.diags.error(
                                "E5005",
                                f"Duplicate `on {ek}` event handler in the same file (first defined at line {prev.line}).",
                                item.span,
                                hint=f"Merge both `on {ek}` blocks into a single handler.",
                                vector_code="1106",
                            )
                        else:
                            seen_file_lifecycle[ek] = item.span
                    else:
                        targets = item.targets if item.targets else [""]
                        for tgt in targets:
                            norm_tgt = self._normalize_event_target(ek, tgt)
                            key = (ek, norm_tgt)
                            if key in seen_global_events:
                                prev = seen_global_events[key]
                                label = f"on {ek} {tgt}".strip()
                                self.diags.error(
                                    "E5005",
                                    f"Duplicate event handler `{label}` (first defined at {prev.file}:{prev.line}).",
                                    item.span,
                                    hint="Vector CAPL allows only one handler per message/timer/key/signal/sysvar target per node.",
                                    vector_code="1106",
                                )
                            else:
                                seen_global_events[key] = item.span
                    self._check_event_handler(item)

    def _normalize_event_target(self, ek: str, tgt: str) -> str:
        if ek in ("message", "canFDMessage"):
            parsed = self._parse_can_id_spec(tgt)
            if parsed is not None:
                return f"id:{parsed[0]}:{'ext' if parsed[1] else 'std'}"
        if ek in ("sysvar", "sysvar_update", "sysvar_change") and tgt.startswith("sysvar::"):
            return tgt[len("sysvar::"):]
        return tgt

    def _pass4_check_call_graph(self) -> None:
        """Detect transitive calls to TFS `testWaitFor*` functions from `on ...` event handlers."""
        # For each event handler call `ev -> fn`, BFS through `_func_calls_user` to see if any wait func is reachable
        reported: Set[Tuple[int, str]] = set()
        for ev, start_fn, call_span in self._event_calls_user:
            queue: List[Tuple[str, List[str]]] = [(start_fn, [start_fn])]
            visited: Set[str] = {start_fn}
            while queue:
                cur_fn, path = queue.pop(0)
                if cur_fn in self._func_direct_waits:
                    wait_name, _wspan = self._func_direct_waits[cur_fn]
                    rkey = (id(ev), wait_name)
                    if rkey not in reported:
                        reported.add(rkey)
                        chain = " -> ".join([f"on {ev.event_kind}", *path, f"{wait_name}()"])
                        self.diags.error(
                            "E5020",
                            f"Event handler `on {ev.event_kind}` indirectly invokes wait function `{wait_name}()` via `{chain}`.",
                            call_span,
                            hint="TFS wait functions (`testWaitFor*`) cannot be called directly or indirectly from `on ...` event handlers.",
                            vector_code="1004",
                        )
                    break
                for nxt in self._func_calls_user.get(cur_fn, ()):
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append((nxt, [*path, nxt]))

    def _find_func_symbol(self, fdecl: FunctionDecl) -> Optional[FuncSymbol]:
        for fsym in self.functions.get(fdecl.name, []):
            if fsym.decl is fdecl:
                return fsym
        return None

    def _check_function_body(self, fsym: FuncSymbol) -> None:
        self._cur_func = fsym
        self._cur_event = None
        self._cur_this_type = None
        self._loop_depth = 0
        self._switch_depth = 0

        fn_scope = Scope(parent=self.global_scope)
        for pname, ptype, _is_ref in fsym.params:
            fn_scope.define(VarSymbol(name=pname, var_type=ptype, is_const=False, is_global=False, span=fsym.span))

        assert fsym.decl.body is not None
        has_return = self._check_block(fsym.decl.body, fn_scope, create_scope=False)

        if not fsym.return_type.is_void() and not fsym.return_type.is_error_or_any() and not has_return:
            self.diags.warning(
                "W4073",
                f"Non-void function `{fsym.name}` (returning `{fsym.return_type.display()}`) may reach end without a `return` statement.",
                fsym.span,
            )

        self._cur_func = None

    def _check_event_handler(self, ev: EventHandlerDecl) -> None:
        self._cur_func = None
        self._cur_event = ev
        self._loop_depth = 0
        self._switch_depth = 0

        # Validate event target & bind `this` type
        ek = ev.event_kind
        if ek in ("preStart", "start", "preStop", "stopMeasurement"):
            self._cur_this_type = None
        elif ek == "timer":
            self._cur_this_type = ObjectType("msTimer", None)
            for tgt in ev.targets:
                sym = self.global_scope.lookup(tgt)
                if sym is None:
                    self.diags.error(
                        "E5001",
                        f"Timer `{tgt}` in `on timer {tgt}` is not declared in `variables {{ }}`.",
                        ev.span,
                        hint=f"Declare `msTimer {tgt};` or `timer {tgt};` inside `variables {{ }}`.",
                        vector_code="1106",
                    )
                elif not (isinstance(sym.var_type, ObjectType) and sym.var_type.kind in ("timer", "msTimer")):
                    self.diags.error(
                        "E5001",
                        f"`{tgt}` in `on timer {tgt}` has type `{sym.var_type.display()}`, expected `timer` or `msTimer`.",
                        ev.span,
                        vector_code="1004",
                    )
        elif ek in ("message", "canFDMessage"):
            spec = ev.targets[0] if len(ev.targets) == 1 else "*"
            self._cur_this_type = ObjectType(ek, spec)
            for tgt in ev.targets:
                self._validate_message_specifier(tgt, ev.span)
        elif ek in ("signal", "signal_update", "signal_change"):
            self._cur_this_type = ObjectType("signal", ev.targets[0] if ev.targets else "*")
            if self.ext.has_dbc:
                for tgt in ev.targets:
                    if "*" not in tgt and self.ext.lookup_signal(tgt) is None:
                        self.diags.error(
                            "E5003",
                            f"Signal `{tgt}` in `on {ek}` not found in loaded DBC database(s).",
                            ev.span,
                            vector_code="1106",
                        )
        elif ek in ("sysvar", "sysvar_update", "sysvar_change"):
            self._cur_this_type = ObjectType("sysvar", ev.targets[0] if ev.targets else "*")
            if self.ext.has_sysvar:
                for tgt in ev.targets:
                    if "*" not in tgt and "." not in tgt and self.ext.lookup_sysvar(tgt) is None:
                        self.diags.error(
                            "E5004",
                            f"System variable `{tgt}` in `on {ek}` not found in loaded `.vsysvar` file(s).",
                            ev.span,
                            vector_code="1106",
                        )
        elif ek == "envVar":
            self._cur_this_type = ObjectType("envVar", ev.targets[0] if ev.targets else "*")
        elif ek == "key":
            self._cur_this_type = T_INT
        elif ek in ("diagRequest", "diagRequestSent"):
            self._cur_this_type = ObjectType("diagRequest", ev.targets[0] if ev.targets else "*")
        elif ek == "diagResponse":
            self._cur_this_type = ObjectType("diagResponse", ev.targets[0] if ev.targets else "*")
        elif ek in ("linFrame", "linMessage"):
            self._cur_this_type = ObjectType("linFrame", ev.targets[0] if ev.targets else "*")
        elif ek in ("ethernetPacket", "ethPacket"):
            self._cur_this_type = ObjectType("ethernetPacket", None)
        elif ek == "errorFrame":
            self._cur_this_type = ObjectType("canErrorFrame", None)
        elif ek == "pg":
            self._cur_this_type = ObjectType("pg", ev.targets[0] if ev.targets else "*")
        else:
            self._cur_this_type = T_ANY

        ev_scope = Scope(parent=self.global_scope)
        self._check_block(ev.body, ev_scope, create_scope=False)

        self._cur_event = None
        self._cur_this_type = None

    # ---------- Statement Checking ----------

    def _check_block(self, block: BlockStmt, scope: Scope, create_scope: bool = True) -> bool:
        inner = Scope(parent=scope) if create_scope else scope
        guaranteed_return = False
        for st in block.stmts:
            if self._check_stmt(st, inner):
                guaranteed_return = True
        return guaranteed_return

    def _check_stmt(self, stmt: Stmt, scope: Scope) -> bool:
        """Type-check statement; returns True if all paths definitely return."""
        if isinstance(stmt, BlockStmt):
            return self._check_block(stmt, scope, create_scope=True)

        if isinstance(stmt, VarDeclStmt):
            for d in stmt.decls:
                if isinstance(d, StructDecl):
                    if d.name:
                        st = StructType(name=d.name, alignment=d.alignment if d.alignment is not None else 8)
                        self._populate_struct(st, d)
                        self.structs[d.name] = st
                elif isinstance(d, EnumDecl):
                    self._register_enum(d)
                elif isinstance(d, VarDecl):
                    self._register_var_decl(d, scope, is_global=False)
            return False

        if isinstance(stmt, ExprStmt):
            if stmt.expr is not None:
                self._check_expr(stmt.expr, scope)
            return False

        if isinstance(stmt, IfStmt):
            self._check_cond_expr(stmt.cond, scope)
            r_then = self._check_stmt(stmt.then_branch, scope)
            r_else = self._check_stmt(stmt.else_branch, scope) if stmt.else_branch else False
            return r_then and r_else

        if isinstance(stmt, WhileStmt):
            self._check_cond_expr(stmt.cond, scope)
            self._loop_depth += 1
            self._check_stmt(stmt.body, scope)
            self._loop_depth -= 1
            return False

        if isinstance(stmt, DoWhileStmt):
            self._loop_depth += 1
            self._check_stmt(stmt.body, scope)
            self._loop_depth -= 1
            self._check_cond_expr(stmt.cond, scope)
            return False

        if isinstance(stmt, ForStmt):
            loop_scope = Scope(parent=scope)
            if isinstance(stmt.init, VarDeclStmt):
                self._check_stmt(stmt.init, loop_scope)
            elif stmt.init is not None:
                self._check_expr(stmt.init, loop_scope)
            if stmt.cond is not None:
                self._check_cond_expr(stmt.cond, loop_scope)
            if stmt.step is not None:
                self._check_expr(stmt.step, loop_scope)
            self._loop_depth += 1
            self._check_stmt(stmt.body, loop_scope)
            self._loop_depth -= 1
            return False

        if isinstance(stmt, RangeForStmt):
            iter_type = self._check_expr(stmt.iterable, scope)
            loop_scope = Scope(parent=scope)
            if stmt.var_is_char_array:
                vtype: CAPLType = T_STRING
            else:
                vtype = self._resolve_type_ref(stmt.var_type, scope)

            if isinstance(iter_type, AssocArrayType):
                if match_arg_to_param(iter_type.key, vtype) == MATCH_INCOMPATIBLE:
                    self.diags.error(
                        "E4087",
                        f"Range-for key type `{vtype.display()}` does not match associative array key type `{iter_type.key.display()}`.",
                        stmt.span,
                        vector_code="1004",
                    )
            elif not iter_type.is_error_or_any():
                self.diags.error(
                    "E4086",
                    f"Range-based `for` requires an associative array, got `{iter_type.display()}`.",
                    stmt.iterable.span,
                    vector_code="1004",
                )

            loop_scope.define(VarSymbol(name=stmt.var_name, var_type=vtype, is_const=True, is_global=False, span=stmt.span))
            self._loop_depth += 1
            self._check_stmt(stmt.body, loop_scope)
            self._loop_depth -= 1
            return False

        if isinstance(stmt, SwitchStmt):
            sw_type = self._check_expr(stmt.expr, scope)
            if not (sw_type.is_integer() or isinstance(sw_type, EnumType) or sw_type.is_error_or_any()):
                self.diags.error(
                    "E4082",
                    f"`switch` expression must be an integer or enum type, got `{sw_type.display()}`.",
                    stmt.expr.span,
                    vector_code="1004",
                )
            seen_cases: Set[int] = set()
            seen_default = False
            self._switch_depth += 1
            for cl in stmt.cases:
                if cl.value is None:
                    if seen_default:
                        self.diags.error("E4085", "Duplicate `default:` label in `switch`.", cl.span, vector_code="1002")
                    seen_default = True
                else:
                    self._check_expr(cl.value, scope)
                    cval = self._eval_const_int(cl.value, scope)
                    if cval is None:
                        self.diags.error(
                            "E4083",
                            "`case` label must be a compile-time integer/char/enum constant.",
                            cl.value.span,
                            vector_code="1004",
                        )
                    elif cval in seen_cases:
                        self.diags.error(
                            "E4084",
                            f"Duplicate `case {cval}:` label in `switch`.",
                            cl.value.span,
                            vector_code="1004",
                        )
                    else:
                        seen_cases.add(cval)
                for cs in cl.stmts:
                    self._check_stmt(cs, scope)
            self._switch_depth -= 1
            return False

        if isinstance(stmt, BreakStmt):
            if self._loop_depth == 0 and self._switch_depth == 0:
                self.diags.error("E4080", "`break` statement is only valid inside a loop or `switch`.", stmt.span, vector_code="1002")
            return False

        if isinstance(stmt, ContinueStmt):
            if self._loop_depth == 0:
                self.diags.error("E4081", "`continue` statement is only valid inside a loop.", stmt.span, vector_code="1002")
            return False

        if isinstance(stmt, ReturnStmt):
            expected_ret = self._cur_func.return_type if self._cur_func is not None else T_VOID
            if stmt.value is None:
                if not expected_ret.is_void() and not expected_ret.is_error_or_any():
                    self.diags.error(
                        "E4071",
                        f"Non-void function `{self._cur_func.name if self._cur_func else ''}` must return a value of type `{expected_ret.display()}`.",
                        stmt.span,
                        vector_code="1004",
                    )
            else:
                val_type = self._check_expr(stmt.value, scope)
                if expected_ret.is_void():
                    ctx = (
                        f"`{self._cur_func.kind} {self._cur_func.name}`"
                        if self._cur_func is not None
                        else f"event handler `on {self._cur_event.event_kind}`" if self._cur_event else "void context"
                    )
                    self.diags.error(
                        "E4070",
                        f"Cannot return a value from {ctx} (return type is `void`).",
                        stmt.span,
                        vector_code="1004",
                    )
                elif match_arg_to_param(val_type, expected_ret) == MATCH_INCOMPATIBLE:
                    self.diags.error(
                        "E4072",
                        f"Incompatible return type `{val_type.display()}` for function returning `{expected_ret.display()}`.",
                        stmt.value.span,
                        vector_code="1004",
                    )
            return True

        return False

    def _check_cond_expr(self, expr: Expr, scope: Scope) -> None:
        t = self._check_expr(expr, scope)
        if t.is_void():
            self.diags.error("E4065", "Condition expression cannot have type `void`.", expr.span, vector_code="1004")
        # Classic C/CAPL bug warning: `if (a = b)` assignment in condition
        if isinstance(expr, AssignExpr) and expr.op == "=":
            self.diags.warning(
                "W4065",
                "Assignment `=` used directly as condition; did you mean comparison `==`?",
                expr.span,
            )

    # ---------- Expression Type Checking ----------

    def _check_expr(self, expr: Expr, scope: Scope) -> CAPLType:
        if isinstance(expr, IntLiteral):
            if expr.is_extended_id or expr.value > 0x7FFFFFFF:
                return T_DWORD if expr.value <= 0xFFFFFFFF else T_INT64
            if expr.value > 32767:
                return T_LONG
            return T_INT

        if isinstance(expr, FloatLiteral):
            return T_FLOAT if expr.raw.lower().endswith("f") else T_DOUBLE

        if isinstance(expr, CharLiteral):
            return T_CHAR

        if isinstance(expr, StringLiteral):
            return ArrayType(T_CHAR, len(expr.value) + 1)

        if isinstance(expr, CodeMacroExpr):
            return T_STRING

        if isinstance(expr, TypeArgExpr):
            return self._resolve_type_ref(expr.type_ref, scope)

        if isinstance(expr, ThisExpr):
            if self._cur_this_type is None:
                self.diags.error(
                    "E5010",
                    "`this` is not available in this context.",
                    expr.span,
                    hint="`this` is only valid inside event handlers like `on message`, `on signal`, `on sysvar`, `on diagRequest`, `on diagResponse`, `on timer`, `on key`, `on linFrame`, or `on ethernetPacket`.",
                    vector_code="1106",
                )
                return T_ERROR
            return self._cur_this_type

        if isinstance(expr, IdentExpr):
            return self._resolve_ident_expr(expr, scope)

        if isinstance(expr, ScopedIdentExpr):
            return self._resolve_scoped_ident(expr)

        if isinstance(expr, SysVarAccessExpr):
            return self._check_sysvar_access(expr, scope)

        if isinstance(expr, SignalAccessExpr):
            return self._check_signal_access(expr, scope)

        if isinstance(expr, UnaryExpr):
            op_t = self._check_expr(expr.operand, scope)
            if expr.op in ("++", "--"):
                self._check_mutable_lvalue(expr.operand, scope)
                if not (op_t.is_numeric() or op_t.is_error_or_any()):
                    self.diags.error("E4061", f"Operator `{expr.op}` requires numeric operand, got `{op_t.display()}`.", expr.span, vector_code="1004")
                return op_t
            if expr.op == "!":
                if not (op_t.is_numeric() or isinstance(op_t, EnumType) or op_t.is_error_or_any()):
                    self.diags.error("E4061", f"Logical `!` requires numeric/enum operand, got `{op_t.display()}`.", expr.span, vector_code="1004")
                return T_INT
            if expr.op == "~":
                if not (op_t.is_integer() or isinstance(op_t, EnumType) or op_t.is_error_or_any()):
                    self.diags.error("E4061", f"Bitwise `~` requires integer operand, got `{op_t.display()}`.", expr.span, vector_code="1004")
                return op_t
            if expr.op in ("+", "-"):
                if not (op_t.is_numeric() or isinstance(op_t, EnumType) or op_t.is_error_or_any()):
                    self.diags.error("E4061", f"Unary `{expr.op}` requires numeric operand, got `{op_t.display()}`.", expr.span, vector_code="1004")
                return op_t
            return T_ANY

        if isinstance(expr, BinaryExpr):
            lt = self._check_expr(expr.left, scope)
            rt = self._check_expr(expr.right, scope)
            if expr.op in ("==", "!="):
                if lt.is_string() and rt.is_string():
                    self.diags.error(
                        "E4062",
                        "Cannot compare strings directly with `==` / `!=` in CAPL.",
                        expr.span,
                        hint="Use `strncmp(s1, s2, elcount(s1)) == 0` to compare strings in CAPL.",
                        vector_code="1004",
                    )
                elif not (lt.is_error_or_any() or rt.is_error_or_any()):
                    if not ((lt.is_numeric() or isinstance(lt, EnumType)) and (rt.is_numeric() or isinstance(rt, EnumType))):
                        self.diags.error(
                            "E4062",
                            f"Cannot compare `{lt.display()}` and `{rt.display()}` with `{expr.op}` in CAPL.",
                            expr.span,
                            vector_code="1004",
                        )
                return T_INT
            if expr.op in ("&&", "||", "<", ">", "<=", ">="):
                if not (lt.is_numeric() or isinstance(lt, EnumType) or lt.is_error_or_any()):
                    self.diags.error("E4061", f"Operator `{expr.op}` requires numeric left operand, got `{lt.display()}`.", expr.left.span, vector_code="1004")
                if not (rt.is_numeric() or isinstance(rt, EnumType) or rt.is_error_or_any()):
                    self.diags.error("E4061", f"Operator `{expr.op}` requires numeric right operand, got `{rt.display()}`.", expr.right.span, vector_code="1004")
                return T_INT
            if expr.op in ("+", "-", "*", "/"):
                if not (lt.is_numeric() or isinstance(lt, EnumType) or lt.is_error_or_any()):
                    self.diags.error("E4061", f"Arithmetic `{expr.op}` requires numeric left operand, got `{lt.display()}`.", expr.left.span, vector_code="1004")
                if not (rt.is_numeric() or isinstance(rt, EnumType) or rt.is_error_or_any()):
                    self.diags.error("E4061", f"Arithmetic `{expr.op}` requires numeric right operand, got `{rt.display()}`.", expr.right.span, vector_code="1004")
            if expr.op in ("&", "|", "^", "<<", ">>", "%"):
                if not (lt.is_integer() or isinstance(lt, EnumType) or lt.is_error_or_any()):
                    self.diags.error("E4061", f"Operator `{expr.op}` requires integer left operand, got `{lt.display()}`.", expr.left.span, vector_code="1004")
                if not (rt.is_integer() or isinstance(rt, EnumType) or rt.is_error_or_any()):
                    self.diags.error("E4061", f"Operator `{expr.op}` requires integer right operand, got `{rt.display()}`.", expr.right.span, vector_code="1004")
            if expr.op in ("/", "%"):
                rconst = self._eval_const_number(expr.right, scope)
                if rconst is not None and rconst == 0:
                    self.diags.error(
                        "E4066",
                        f"Division/modulo by constant zero (`{expr.op} 0`).",
                        expr.right.span,
                        vector_code="1004",
                    )
            return numeric_promotion(lt, rt)

        if isinstance(expr, AssignExpr):
            lt = self._check_expr(expr.target, scope)
            rt = self._check_expr(expr.value, scope)
            self._check_mutable_lvalue(expr.target, scope)
            if isinstance(lt, ArrayType) and expr.op == "=":
                hint = "Use `strncpy(dest, src, elcount(dest));` for strings or a loop / `memcpy` for byte arrays." if lt.is_string() else "Copy array elements using a `for` loop or `memcpy`."
                self.diags.error(
                    "E4093",
                    f"Cannot assign directly to array of type `{lt.display()}`.",
                    expr.span,
                    hint=hint,
                    vector_code="1004",
                )
                return lt
            if not lt.is_error_or_any() and not rt.is_error_or_any():
                if match_arg_to_param(rt, lt) == MATCH_INCOMPATIBLE:
                    self.diags.error(
                        "E4092",
                        f"Cannot assign value of type `{rt.display()}` to target of type `{lt.display()}`.",
                        expr.span,
                        vector_code="1004",
                    )
                else:
                    self._check_scalar_literal_range(lt, expr.value, scope)
            return lt

        if isinstance(expr, TernaryExpr):
            self._check_cond_expr(expr.cond, scope)
            tt = self._check_expr(expr.then_expr, scope)
            et = self._check_expr(expr.else_expr, scope)
            if tt == et:
                return tt
            if tt.is_numeric() and et.is_numeric():
                return numeric_promotion(tt, et)
            return tt if not tt.is_error_or_any() else et

        if isinstance(expr, CastExpr):
            target_t = self._resolve_type_ref(expr.type_ref, scope)
            self._check_expr(expr.expr, scope)
            return target_t

        if isinstance(expr, IndexExpr):
            arr_t = self._check_expr(expr.target, scope)
            idx_t = self._check_expr(expr.index, scope)
            if isinstance(arr_t, ArrayType):
                if not (idx_t.is_integer() or isinstance(idx_t, EnumType) or idx_t.is_error_or_any()):
                    self.diags.error("E4063", f"Array index must be an integer, got `{idx_t.display()}`.", expr.index.span, vector_code="1004")
                # Constant bounds check if array length is known!
                cidx = self._eval_const_int(expr.index, scope)
                if cidx is not None and arr_t.length is not None:
                    if cidx < 0 or cidx >= arr_t.length:
                        self.diags.warning(
                            "W4063",
                            f"Array index {cidx} is out of bounds for `{arr_t.display()}` (valid: 0..{arr_t.length - 1}).",
                            expr.index.span,
                        )
                return arr_t.elem
            if isinstance(arr_t, AssocArrayType):
                if match_arg_to_param(idx_t, arr_t.key) == MATCH_INCOMPATIBLE:
                    self.diags.error(
                        "E4064",
                        f"Associative array key type mismatch: expected `{arr_t.key.display()}`, got `{idx_t.display()}`.",
                        expr.index.span,
                        vector_code="1004",
                    )
                return arr_t.value
            if arr_t.is_error_or_any():
                return T_ANY
            self.diags.error("E4063", f"Cannot index into non-array type `{arr_t.display()}`.", expr.span, vector_code="1004")
            return T_ERROR

        if isinstance(expr, MemberExpr):
            return self._check_member_expr(expr, scope)

        if isinstance(expr, CallExpr):
            return self._check_call_expr(expr, scope)

        if isinstance(expr, InitListExpr):
            for k, v in expr.items:
                if k is not None:
                    # Message designated init validated by _check_initializer
                    pass
                self._check_expr(v, scope)
            return T_ANY

        if isinstance(expr, CommaExpr):
            last_t: CAPLType = T_VOID
            for sub in expr.exprs:
                last_t = self._check_expr(sub, scope)
            return last_t

        return T_ANY

    def _resolve_ident_expr(self, expr: IdentExpr, scope: Scope) -> CAPLType:
        name = expr.name
        sym = scope.lookup(name)
        if sym is not None:
            return sym.var_type

        if name in self.enum_members:
            return self.enum_members[name][0]

        if name in BUILTIN_CONSTANTS:
            return BUILTIN_CONSTANTS[name][0]

        # Known DBC message / signal / node passed as identifier (e.g. `testWaitForMessage(EngineData, 1000)`)
        if name in self.ext.messages:
            return ObjectType("message", name)
        if name in self.ext.signals:
            return ObjectType("signal", name)
        if name in self.ext.nodes:
            return ObjectType("dbNode", name)

        # Classic C/C++ agent mistakes: `true`, `false`, `NULL`
        if name in ("true", "false"):
            self.diags.error(
                "E2006",
                f"Undeclared identifier `{name}`: CAPL does not have built-in boolean literals `true`/`false`.",
                expr.span,
                hint="Use `1` / `0`, or define `enum bool { false = 0, true = 1 };` inside `variables { }`.",
                vector_code="1106",
            )
            return T_INT

        if name == "NULL":
            self.diags.error(
                "E2006",
                "Undeclared identifier `NULL`: CAPL has no pointers and no built-in `NULL`.",
                expr.span,
                hint="Use `0` instead of `NULL`.",
                vector_code="1106",
            )
            return T_LONG

        # If `--dbc` wasn't provided, check if this identifier is used inside a DB/TFS call?
        # No — undeclared variable is a real error unless it's a known function name!
        if name in self.functions or self.builtins.lookup(name) is not None:
            return T_ANY

        candidates = list(scope.all_names() | set(self.enum_members.keys()) | set(BUILTIN_CONSTANTS.keys()))
        close = difflib.get_close_matches(name, candidates, n=3)
        hint = f"Did you mean: {', '.join(close)}?" if close else None
        self.diags.error(
            "E4030",
            f"Undeclared identifier `{name}`.",
            expr.span,
            hint=hint,
            vector_code="1106",
        )
        return T_ERROR

    def _resolve_scoped_ident(self, expr: ScopedIdentExpr) -> CAPLType:
        parts = expr.parts
        full = "::".join(parts)

        # Enum::Member
        if len(parts) == 2 and parts[0] in self.enums:
            etype = self.enums[parts[0]]
            if parts[1] in etype.values:
                return etype
            self.diags.error(
                "E4030",
                f"Enumerator `{parts[1]}` does not exist in `enum {parts[0]}`.",
                expr.span,
                vector_code="1106",
            )
            return etype

        # `sysvar::NS::Var` (used as object argument to `sysSetVariableInt`, `testWaitForSysVar`, etc.)
        if parts[0] == "sysvar":
            if self.ext.has_sysvar:
                sv = self.ext.lookup_sysvar(full)
                if sv is None:
                    self.diags.error(
                        "E4042",
                        f"System variable `{full}` not found in loaded `.vsysvar` file(s).",
                        expr.span,
                        vector_code="1106",
                    )
                else:
                    return ObjectType("sysvar", sv.full_name)
            return ObjectType("sysvar", full)

        # `NS::Var` matching a loaded sysvar
        sv = self.ext.lookup_sysvar(full)
        if sv is not None:
            return ObjectType("sysvar", sv.full_name)

        # `Msg::Signal` or `Bus::Msg::Signal`
        sig = self.ext.lookup_signal(full)
        if sig is not None:
            return ObjectType("signal", full)

        # C++ `std::...` mistake
        if parts[0] == "std":
            self.diags.error(
                "E2009",
                f"C++ namespace `{full}` does not exist in CAPL.",
                expr.span,
                vector_code="1002",
            )
            return T_ERROR

        # External DB/SysVar namespace path when no DB loaded
        if self.strict_db:
            self.diags.error(
                "E4042",
                f"Unresolved scoped symbol `{full}` (no matching enum, DBC signal, or sysvar loaded).",
                expr.span,
                vector_code="1106",
            )
        return T_ANY

    def _check_sysvar_access(self, expr: SysVarAccessExpr, scope: Scope) -> CAPLType:
        tgt = expr.target
        if isinstance(tgt, ThisExpr):
            if self._cur_event is None or self._cur_event.event_kind not in ("sysvar", "sysvar_update", "sysvar_change", "envVar"):
                self.diags.error(
                    "E5011",
                    "`@this` is only valid inside `on sysvar`, `on sysvar_update`, `on sysvar_change`, or `on envVar` handlers.",
                    expr.span,
                    vector_code="1106",
                )
            return T_ANY

        # Extract base sysvar path (handling `@sysvar::NS::Arr[i]` or `@NS::Struct.member`)
        base = tgt
        indexed = False
        while isinstance(base, (IndexExpr, MemberExpr)):
            if isinstance(base, IndexExpr):
                self._check_expr(base.index, scope)
                indexed = True
            base = base.target

        if isinstance(base, ScopedIdentExpr):
            full = "::".join(base.parts)
            if self.ext.has_sysvar:
                sv = self.ext.lookup_sysvar(full)
                if sv is None:
                    self.diags.error(
                        "E4042",
                        f"System variable `@{full}` not found in loaded `.vsysvar` file(s).",
                        expr.span,
                        vector_code="1106",
                    )
                    return T_ANY
                if indexed and isinstance(sv.var_type, ArrayType):
                    return sv.var_type.elem
                return sv.var_type
            return T_ANY

        if isinstance(base, IdentExpr):
            # `@EnvVarName` or `@SysVarName`
            sv = self.ext.lookup_sysvar(base.name)
            if sv is not None:
                return sv.var_type
            return T_ANY

        self._check_expr(tgt, scope)
        return T_ANY

    def _check_signal_access(self, expr: SignalAccessExpr, scope: Scope) -> CAPLType:
        tgt = expr.target
        suffix: Optional[str] = None
        base = tgt
        if isinstance(tgt, MemberExpr):
            suffix = tgt.member
            if suffix not in ("raw", "raw64", "phys"):
                self.diags.error(
                    "E4043",
                    f"Unknown signal access suffix `.{suffix}`; expected `.raw`, `.raw64`, or `.phys`.",
                    tgt.span,
                    vector_code="1004",
                )
            base = tgt.target

        sig_path: Optional[str] = None
        if isinstance(base, IdentExpr):
            sig_path = base.name
        elif isinstance(base, ScopedIdentExpr):
            sig_path = "::".join(base.parts)

        if sig_path and self.ext.has_dbc:
            if self.ext.lookup_signal(sig_path) is None:
                close = difflib.get_close_matches(sig_path.split("::")[-1], list(self.ext.signals.keys()), n=3)
                hint = f"Did you mean: {', '.join(close)}?" if close else "Check the loaded `.dbc` file."
                self.diags.error(
                    "E4041",
                    f"Signal `${sig_path}` not found in loaded DBC database(s).",
                    expr.span,
                    hint=hint,
                    vector_code="1106",
                )

        if suffix == "raw":
            return T_LONG
        if suffix == "raw64":
            return T_INT64
        return T_DOUBLE

    def _check_member_expr(self, expr: MemberExpr, scope: Scope) -> CAPLType:
        target_t = self._check_expr(expr.target, scope)
        mem = expr.member

        if target_t.is_error_or_any():
            return T_ANY

        if isinstance(target_t, StructType):
            if mem in target_t.fields:
                return target_t.fields[mem]
            close = difflib.get_close_matches(mem, target_t.field_order, n=3)
            hint = f"Available fields on `{target_t.display()}`: {', '.join(target_t.field_order[:8])}."
            if close:
                hint = f"Did you mean `.{close[0]}`? " + hint
            self.diags.error(
                "E4095",
                f"`{target_t.display()}` has no field named `{mem}`.",
                expr.span,
                hint=hint,
                vector_code="1106",
            )
            return T_ERROR

        if isinstance(target_t, ObjectType):
            props = OBJECT_PROPERTIES.get(target_t.kind, {})
            if mem in props:
                return props[mem]
            # For `message` / `canFDMessage` / `linFrame`, member can also be a DBC signal name!
            if target_t.kind in ("message", "canFDMessage", "linFrame", "linMessage", "pg"):
                if self.ext.has_dbc and target_t.specifier and target_t.specifier != "*":
                    core = target_t.specifier.split(".")[-1].split("::")[-1]
                    dbc_msg = self.ext.messages.get(core)
                    if dbc_msg is not None:
                        if mem in dbc_msg.signals:
                            return T_DOUBLE
                        close = difflib.get_close_matches(mem, list(dbc_msg.signals.keys()) + list(props.keys()), n=3)
                        hint = f"Did you mean `.{close[0]}`?" if close else f"Message `{core}` has signals: {', '.join(list(dbc_msg.signals.keys())[:8])}."
                        self.diags.error(
                            "E4095",
                            f"Signal/property `{mem}` does not exist on message `{core}`.",
                            expr.span,
                            hint=hint,
                            vector_code="1106",
                        )
                        return T_ERROR
                return T_ANY
            if target_t.kind in ("diagRequest", "diagResponse", "sysvar", "sysvarStruct", "ethernetPacket", "ethPacket"):
                return T_ANY
            self.diags.error(
                "E4095",
                f"Object type `{target_t.display()}` has no property `{mem}`.",
                expr.span,
                vector_code="1106",
            )
            return T_ERROR

        if isinstance(target_t, EnumType) and mem == "name":
            return T_STRING

        if isinstance(target_t, AssocArrayType) and mem.lower() in OBJECT_METHODS["assoc"]:
            return T_ANY

        self.diags.error(
            "E4095",
            f"Cannot access member `.{mem}` on non-struct/non-object type `{target_t.display()}`.",
            expr.span,
            vector_code="1004",
        )
        return T_ERROR

    def _check_call_expr(self, expr: CallExpr, scope: Scope) -> CAPLType:
        # 1. Method call: `obj.method(args...)`
        if isinstance(expr.callee, MemberExpr):
            return self._check_method_call(expr, expr.callee, scope)

        # 2. Regular / built-in function call: `func(args...)`
        if not isinstance(expr.callee, IdentExpr):
            self._check_expr(expr.callee, scope)
            for a in expr.args:
                self._check_expr(a, scope)
            return T_ANY

        fname = expr.callee.name

        # Forbidden C stdlib function check (huge AI agent pitfall!)
        if fname in FORBIDDEN_C_FUNCS and fname not in self.functions:
            for a in expr.args:
                self._check_expr(a, scope)
            self.diags.error(
                "E2010",
                f"C function `{fname}()` does not exist in Vector CAPL.",
                expr.callee.span,
                hint=FORBIDDEN_C_FUNCS[fname],
                vector_code="1106",
            )
            return T_ERROR

        # Special intrinsics: `elcount`, `__size_of`, `__alignment_of`, `__offset_of`
        if fname in ("elcount", "elCount"):
            return self._check_elcount_call(expr, scope)
        if fname in ("__size_of", "__alignment_of", "__offset_of", "__is_signed", "__max", "__min"):
            return self._check_type_intrinsic(fname, expr, scope)

        # Evaluate argument types (with DB-symbol leniency for TFS/CAN DB-name arguments when no DBC loaded)
        builtin = self.builtins.lookup(fname)
        user_overloads = self.functions.get(fname)

        arg_types: List[CAPLType] = []
        for idx, arg in enumerate(expr.args):
            # In CANoe, functions like `testWaitForMessage(EngineData, 1000)` or `CheckSignalMatch(RPM, 100)`
            # take raw DB message/signal/sysvar names without `$` or `@`!
            if (
                builtin is not None
                and not self.ext.has_dbc
                and isinstance(arg, IdentExpr)
                and scope.lookup(arg.name) is None
                and arg.name not in self.enum_members
                and arg.name not in BUILTIN_CONSTANTS
                and arg.name not in ("true", "false", "NULL")
                and builtin.category in ("tfs", "signal", "can", "envvar", "sysvar")
                and idx == 0
            ):
                arg_types.append(T_ANY)
            else:
                arg_types.append(self._check_expr(arg, scope))

        # Check user-defined functions first (including overloads)
        if user_overloads:
            return self._resolve_user_call(fname, user_overloads, expr, arg_types, scope)

        # Check built-in CAPL functions
        if builtin is not None:
            return self._resolve_builtin_call(builtin, expr, arg_types, scope)

        # Check custom manifest external DLL functions
        if fname in self.ext.external_functions:
            expected_arity = self.ext.external_functions[fname]
            if expected_arity >= 0 and len(expr.args) != expected_arity:
                self.diags.error(
                    "E4050",
                    f"External function `{fname}` expects {expected_arity} argument(s), got {len(expr.args)}.",
                    expr.span,
                    vector_code="1003",
                )
            return T_ANY

        # Check case-only mismatch with a built-in function (e.g. `Write(...)` instead of `write(...)`)
        case_match = self.builtins.lookup_case_mismatch(fname)
        if case_match is not None:
            self.diags.error(
                "E4032",
                f"Unknown function `{fname}` (CAPL function names are case-sensitive).",
                expr.callee.span,
                hint=f"Did you mean built-in `{case_match}()`?",
                vector_code="1106",
            )
            return T_ERROR

        # If `#pragma library(...)` is present, unknown functions may come from the linked CAPL DLL
        if self.has_pragma_libs:
            self.diags.warning(
                "W4031",
                f"Function `{fname}()` is not defined in CAPL sources (assumed exported by `#pragma library` DLL).",
                expr.callee.span,
                hint="Pass `--symbols manifest.json` to statically validate CAPL DLL function names and arities.",
            )
            return T_ANY

        # Unknown function! Suggest closest user or built-in function
        all_fn = list(self.functions.keys()) + list(self.builtins.all_names())
        close = difflib.get_close_matches(fname, all_fn, n=3)
        hint = f"Did you mean: {', '.join(close)}?" if close else None
        self.diags.error(
            "E4031",
            f"Undefined function `{fname}()`.",
            expr.callee.span,
            hint=hint,
            vector_code="1106",
        )
        return T_ERROR

    def _check_method_call(self, expr: CallExpr, mem_expr: MemberExpr, scope: Scope) -> CAPLType:
        recv_t = self._check_expr(mem_expr.target, scope)
        arg_types = [self._check_expr(a, scope) for a in expr.args]
        mname = mem_expr.member
        mlow = mname.lower()

        if recv_t.is_error_or_any():
            return T_ANY

        if isinstance(recv_t, ObjectType):
            methods = OBJECT_METHODS.get(recv_t.kind, {})
            if mlow in methods:
                ret_t, min_a, max_a = methods[mlow]
                if not (min_a <= len(arg_types) <= max_a):
                    self.diags.error(
                        "E4050",
                        f"Method `{recv_t.kind}.{mname}()` expects {min_a}..{max_a} argument(s), got {len(arg_types)}.",
                        expr.span,
                        vector_code="1003",
                    )
                if mlow in ("byte", "word", "dword", "qword", "long", "int", "char", "int64") and arg_types:
                    if not (arg_types[0].is_integer() or arg_types[0].is_error_or_any()):
                        self.diags.error(
                            "E4051",
                            f"Byte offset argument to `.{mname}()` must be an integer, got `{arg_types[0].display()}`.",
                            expr.args[0].span,
                            vector_code="1004",
                        )
                    else:
                        cidx = self._eval_const_int(expr.args[0], scope)
                        if cidx is not None:
                            width_map = {"byte": 1, "char": 1, "word": 2, "int": 2, "dword": 4, "long": 4, "qword": 8, "int64": 8}
                            max_payload = 64 if recv_t.kind in ("message", "canFDMessage") else (8 if recv_t.kind in ("linFrame", "linMessage") else 1785)
                            w = width_map.get(mlow, 1)
                            if cidx < 0 or cidx + w > max_payload:
                                self.diags.error(
                                    "E4063",
                                    f"Payload index `{cidx}` out of bounds for `{recv_t.kind}.{mname}()` (valid byte offset: 0..{max_payload - w}).",
                                    expr.args[0].span,
                                    vector_code="1004",
                                )
                return ret_t
            self.diags.error(
                "E4096",
                f"Unknown method `.{mname}()` on `{recv_t.display()}`.",
                mem_expr.span,
                vector_code="1106",
            )
            return T_ERROR

        if isinstance(recv_t, AssocArrayType):
            methods = OBJECT_METHODS["assoc"]
            if mlow in methods:
                ret_t, min_a, max_a = methods[mlow]
                if not (min_a <= len(arg_types) <= max_a):
                    self.diags.error(
                        "E4050",
                        f"Associative array method `.{mname}()` expects {min_a}..{max_a} argument(s), got {len(arg_types)}.",
                        expr.span,
                        vector_code="1003",
                    )
                elif mlow in ("containskey", "remove") and arg_types:
                    if match_arg_to_param(arg_types[0], recv_t.key) == MATCH_INCOMPATIBLE:
                        self.diags.error(
                            "E4051",
                            f"Key argument to `.{mname}()` has type `{arg_types[0].display()}`, expected `{recv_t.key.display()}`.",
                            expr.args[0].span,
                            vector_code="1004",
                        )
                return ret_t

        if isinstance(recv_t, EnumType) and mlow == "name":
            if len(arg_types) != 0:
                self.diags.error("E4050", "Enum `.name()` takes 0 arguments.", expr.span, vector_code="1003")
            return T_STRING

        self.diags.error(
            "E4096",
            f"Type `{recv_t.display()}` has no method `.{mname}()`.",
            mem_expr.span,
            vector_code="1106",
        )
        return T_ERROR

    def _check_elcount_call(self, expr: CallExpr, scope: Scope) -> CAPLType:
        if len(expr.args) != 1:
            self.diags.error("E4050", f"`elcount()` expects exactly 1 argument, got {len(expr.args)}.", expr.span, vector_code="1003")
            return T_LONG
        at = self._check_expr(expr.args[0], scope)
        if not (isinstance(at, (ArrayType, AssocArrayType)) or at.is_error_or_any()):
            self.diags.error(
                "E4055",
                f"`elcount()` requires an array or associative array, got `{at.display()}`.",
                expr.args[0].span,
                hint="For struct byte size, use `__size_of(struct Type)`.",
                vector_code="1004",
            )
        return T_LONG

    def _check_type_intrinsic(self, fname: str, expr: CallExpr, scope: Scope) -> CAPLType:
        if fname == "__offset_of":
            if len(expr.args) != 2:
                self.diags.error("E4050", "`__offset_of(struct Type, member)` requires 2 arguments.", expr.span, vector_code="1003")
                return T_DWORD
            t = self._check_expr(expr.args[0], scope)
            if isinstance(t, StructType) and isinstance(expr.args[1], IdentExpr):
                if expr.args[1].name not in t.fields:
                    self.diags.error(
                        "E4095",
                        f"Struct `{t.name}` has no field `{expr.args[1].name}` in `__offset_of`.",
                        expr.args[1].span,
                        vector_code="1106",
                    )
            return T_DWORD
        if len(expr.args) != 1:
            self.diags.error("E4050", f"`{fname}()` expects 1 argument, got {len(expr.args)}.", expr.span, vector_code="1003")
        else:
            self._check_expr(expr.args[0], scope)
        return T_DWORD

    def _resolve_user_call(
        self,
        fname: str,
        overloads: List[FuncSymbol],
        expr: CallExpr,
        arg_types: List[CAPLType],
        scope: Scope,
    ) -> CAPLType:
        best: Optional[Tuple[int, FuncSymbol]] = None
        arity_matches = [ov for ov in overloads if len(ov.params) == len(arg_types)]

        if not arity_matches:
            expected_counts = sorted({len(ov.params) for ov in overloads})
            exp_str = " or ".join(str(c) for c in expected_counts)
            self.diags.error(
                "E4050",
                f"Function `{fname}()` expects {exp_str} argument(s), got {len(arg_types)}.",
                expr.span,
                vector_code="1003",
            )
            return overloads[0].return_type

        for ov in arity_matches:
            scores = [
                match_arg_to_param(at, pt, param_is_ref=is_ref)
                for at, (_, pt, is_ref) in zip(arg_types, ov.params)
            ]
            if all(s > MATCH_INCOMPATIBLE for s in scores):
                total = sum(scores)
                if best is None or total > best[0]:
                    best = (total, ov)

        if best is None:
            ov = arity_matches[0]
            sig_s = ", ".join(f"{pt.display()}{'&' if r else ''}" for _, pt, r in ov.params)
            got_s = ", ".join(at.display() for at in arg_types)
            self.diags.error(
                "E4051",
                f"No matching overload for `{fname}({got_s})`; candidate expects `({sig_s})`.",
                expr.span,
                vector_code="1004",
            )
            return ov.return_type

        chosen = best[1]
        # Verify reference parameters receive mutable lvalues
        for arg_expr, (pname, _pt, is_ref) in zip(expr.args, chosen.params):
            if is_ref:
                self._check_mutable_lvalue(
                    arg_expr,
                    scope,
                    custom_msg=f"Argument for reference parameter `{pname}` of `{fname}()` must be a modifiable variable.",
                )

        # Record call-graph edge for transitive wait-function checking
        if self._cur_func is not None:
            self._func_calls_user.setdefault(self._cur_func.name, set()).add(fname)
        elif self._cur_event is not None:
            self._event_calls_user.append((self._cur_event, fname, expr.span))

        # Calling a `testcase` outside `MainTest` (cannot call testcase from event handler, another testcase, or testfunction)
        if chosen.kind == "testcase":
            if self._cur_event is not None:
                self.diags.error(
                    "E5021",
                    f"Cannot call `testcase {fname}()` from event handler `on {self._cur_event.event_kind}`.",
                    expr.span,
                    hint="Call testcases from `MainTest()`.",
                    vector_code="1004",
                )
            elif self._cur_func is not None and self._cur_func.kind in ("testcase", "testfunction"):
                self.diags.error(
                    "E5021",
                    f"Cannot call `testcase {fname}()` from `{self._cur_func.kind} {self._cur_func.name}()`.",
                    expr.span,
                    hint="Call testcases from `MainTest()`; use `testfunction` for reusable test steps.",
                    vector_code="1004",
                )

        return chosen.return_type

    def _resolve_builtin_call(
        self,
        builtin,
        expr: CallExpr,
        arg_types: List[CAPLType],
        scope: Scope,
    ) -> CAPLType:
        fname = builtin.name

        # Check TFS wait functions inside `on ...` event handlers (and record for transitive check)!
        is_wait = any(s.is_wait_func for s in builtin.overloads)
        if is_wait:
            if self._cur_event is not None:
                self.diags.error(
                    "E5020",
                    f"Test wait function `{fname}()` cannot be called inside event handler `on {self._cur_event.event_kind}`.",
                    expr.span,
                    hint="Wait functions (`testWaitFor*`) are only allowed inside `MainTest`, `testcase`, `testfunction`, or functions called from them.",
                    vector_code="1004",
                )
            elif self._cur_func is not None and self._cur_func.name not in self._func_direct_waits:
                self._func_direct_waits[self._cur_func.name] = (fname, expr.span)

        # Match best overload
        matched_sig = None
        best_score = -1
        arity_ok = False
        for sig in builtin.overloads:
            min_a = sig.min_args if sig.min_args is not None else len(sig.params)
            max_a = 9999 if sig.variadic else len(sig.params)
            if not (min_a <= len(arg_types) <= max_a):
                continue
            arity_ok = True
            fixed_count = min(len(arg_types), len(sig.params))
            scores = [match_arg_to_param(arg_types[i], sig.params[i]) for i in range(fixed_count)]
            if all(s > MATCH_INCOMPATIBLE for s in scores):
                sc = sum(scores)
                if sc > best_score:
                    best_score = sc
                    matched_sig = sig

        if not arity_ok:
            mins = min((s.min_args if s.min_args is not None else len(s.params)) for s in builtin.overloads)
            maxs = max((999 if s.variadic else len(s.params)) for s in builtin.overloads)
            rng = f"at least {mins}" if maxs >= 999 else (f"{mins}" if mins == maxs else f"{mins}..{maxs}")
            self.diags.error(
                "E4050",
                f"Built-in function `{fname}()` expects {rng} argument(s), got {len(arg_types)}.",
                expr.span,
                vector_code="1003",
            )
            return builtin.overloads[0].ret

        if matched_sig is None:
            if fname in ("setTimer", "setTimerCyclic", "cancelTimer", "isTimerActive", "timeToElapse") and arg_types:
                at0 = arg_types[0]
                if not (at0.is_error_or_any() or (isinstance(at0, ObjectType) and at0.kind in ("timer", "msTimer"))):
                    self.diags.error(
                        "E4054",
                        f"`{fname}()` first argument must be a `timer` or `msTimer`, got `{at0.display()}`.",
                        expr.args[0].span,
                        vector_code="1004",
                    )
                    return builtin.overloads[0].ret
            sig = builtin.overloads[0]
            sig_s = ", ".join(p.display() for p in sig.params)
            got_s = ", ".join(a.display() for a in arg_types)
            self.diags.error(
                "E4051",
                f"Argument type mismatch in call to `{fname}({got_s})`; expected `({sig_s})`.",
                expr.span,
                vector_code="1004",
            )
            return sig.ret

        # Special domain checks on critical CAN/Timer built-ins
        if fname == "output" and arg_types:
            at0 = arg_types[0]
            valid_out_kinds = {"message", "canFDMessage", "multiplexed_message", "linFrame", "linMessage", "frFrame", "ethernetPacket", "ethPacket", "pg", "pdu", "canErrorFrame", "mostMessage", "a429Word"}
            if not (at0.is_error_or_any() or (isinstance(at0, ObjectType) and at0.kind in valid_out_kinds)):
                self.diags.error(
                    "E4053",
                    f"`output()` requires a bus message/frame/packet object, got `{at0.display()}`.",
                    expr.args[0].span,
                    vector_code="1004",
                )

        if fname in ("setTimer", "setTimerCyclic", "cancelTimer", "isTimerActive", "timeToElapse") and arg_types:
            at0 = arg_types[0]
            if not (at0.is_error_or_any() or (isinstance(at0, ObjectType) and at0.kind in ("timer", "msTimer"))):
                self.diags.error(
                    "E4054",
                    f"`{fname}()` first argument must be a `timer` or `msTimer`, got `{at0.display()}`.",
                    expr.args[0].span,
                    vector_code="1004",
                )

        # Format-string validation (`write`, `writeEx`, `writeLineEx`, `snprintf`, etc.)
        if matched_sig.format_arg_index is not None and matched_sig.format_arg_index < len(expr.args):
            fmt_expr = expr.args[matched_sig.format_arg_index]
            if isinstance(fmt_expr, StringLiteral):
                self._check_format_string(
                    fname,
                    fmt_expr,
                    expr.args[matched_sig.format_arg_index + 1 :],
                    arg_types[matched_sig.format_arg_index + 1 :],
                )

        return matched_sig.ret

    def _check_format_string(
        self,
        fname: str,
        fmt_lit: StringLiteral,
        var_args: List[Expr],
        var_types: List[CAPLType],
    ) -> None:
        specs = [m.group(1) for m in PRINTF_SPEC_RE.finditer(fmt_lit.value) if m.group(1) != "%"]
        # Count extra `*` width/precision args
        needed = 0
        expected_kinds: List[str] = []
        for sp in specs:
            for ch in sp:
                if ch == "*":
                    needed += 1
                    expected_kinds.append("int")
            conv = sp[-1]
            needed += 1
            if conv == "s":
                expected_kinds.append("str")
            elif conv in ("f", "F", "e", "E", "g", "G", "a", "A"):
                expected_kinds.append("float")
            else:
                expected_kinds.append("int")

        if len(var_args) != needed:
            self.diags.warning(
                "W4060",
                f"Format string in `{fname}()` expects {needed} argument(s), but {len(var_args)} provided.",
                fmt_lit.span,
            )
            return

        for kind, arg_expr, arg_t in zip(expected_kinds, var_args, var_types):
            if arg_t.is_error_or_any():
                continue
            if kind == "str" and not arg_t.is_string():
                self.diags.warning(
                    "W4061",
                    f"`%s` format specifier in `{fname}()` expects a `char[]` string, got `{arg_t.display()}`.",
                    arg_expr.span,
                )
            elif kind == "int" and arg_t.is_string():
                self.diags.warning(
                    "W4061",
                    f"Integer format specifier in `{fname}()` received string `{arg_t.display()}` instead of a number.",
                    arg_expr.span,
                )

    # ---------- Initializer, Range & Lvalue Checks ----------

    def _check_initializer(self, vtype: CAPLType, init: Expr, scope: Scope) -> None:
        if isinstance(init, InitListExpr):
            # CAPL message initializer: `message 0x100 m = { dlc = 8, byte(0) = 0xAA, FDF = 1 };`
            if isinstance(vtype, ObjectType) and vtype.kind in ("message", "canFDMessage", "linFrame", "linMessage", "pg"):
                props = OBJECT_PROPERTIES.get(vtype.kind, {})
                methods = OBJECT_METHODS.get(vtype.kind, {})
                for designator, val_expr in init.items:
                    self._check_expr(val_expr, scope)
                    if isinstance(designator, IdentExpr):
                        if designator.name not in props and not self.ext.has_dbc:
                            pass
                    elif isinstance(designator, CallExpr) and isinstance(designator.callee, IdentExpr):
                        if designator.callee.name.lower() not in methods:
                            self.diags.error(
                                "E4095",
                                f"Invalid initializer field `{designator.callee.name}(...)` for `{vtype.display()}`.",
                                designator.span,
                                vector_code="1004",
                            )
                        for a in designator.args:
                            self._check_expr(a, scope)
                return

            if isinstance(vtype, ArrayType):
                if vtype.length is not None and len(init.items) > vtype.length:
                    self.diags.error(
                        "E4017",
                        f"Too many initializers ({len(init.items)}) for array `{vtype.display()}` of length {vtype.length}.",
                        init.span,
                        vector_code="1004",
                    )
                for _des, val_expr in init.items:
                    self._check_initializer(vtype.elem, val_expr, scope)
                return

            if isinstance(vtype, StructType):
                if len(init.items) > len(vtype.field_order):
                    self.diags.error(
                        "E4017",
                        f"Too many initializers ({len(init.items)}) for `{vtype.display()}` ({len(vtype.field_order)} fields).",
                        init.span,
                        vector_code="1004",
                    )
                for idx, (_des, val_expr) in enumerate(init.items):
                    if idx < len(vtype.field_order):
                        ftype = vtype.fields[vtype.field_order[idx]]
                        self._check_initializer(ftype, val_expr, scope)
                    else:
                        self._check_expr(val_expr, scope)
                return

            for _des, val_expr in init.items:
                self._check_expr(val_expr, scope)
            return

        init_t = self._check_expr(init, scope)
        # String literal initializing `char buf[N]`
        if isinstance(vtype, ArrayType) and vtype.is_string() and isinstance(init, StringLiteral):
            if vtype.length is not None and len(init.value) + 1 > vtype.length:
                self.diags.warning(
                    "W4018",
                    f"String literal (length {len(init.value)} + NUL) exceeds `char[{vtype.length}]` capacity.",
                    init.span,
                )
            return

        if not vtype.is_error_or_any() and not init_t.is_error_or_any():
            if match_arg_to_param(init_t, vtype) == MATCH_INCOMPATIBLE:
                self.diags.error(
                    "E4092",
                    f"Cannot initialize `{vtype.display()}` with value of type `{init_t.display()}`.",
                    init.span,
                    vector_code="1004",
                )
            else:
                self._check_scalar_literal_range(vtype, init, scope)

    def _check_scalar_literal_range(self, target_t: CAPLType, value_expr: Expr, scope: Scope) -> None:
        """Catch classic CAPL 16-bit `int` / 8-bit `byte` / 16-bit `word` constant overflow!"""
        if not isinstance(target_t, ScalarType) or not target_t.is_integer():
            return
        cval = self._eval_const_int(value_expr, scope)
        if cval is None:
            return
        lo, hi = target_t.min_value, target_t.max_value
        if lo is not None and hi is not None and (cval < lo or cval > hi):
            extra = ""
            if target_t == T_INT:
                extra = " Note: CAPL `int` is 16-bit signed (-32768..32767), NOT 32-bit! Use `long` (32-bit signed) or `dword` (32-bit unsigned)."
            elif target_t == T_BYTE:
                extra = " `byte` is 8-bit unsigned (0..255)."
            elif target_t == T_WORD:
                extra = " `word` is 16-bit unsigned (0..65535)."
            self.diags.warning(
                "W4001",
                f"Constant value {cval} overflows `{target_t.name}` range [{lo}, {hi}].{extra}",
                value_expr.span,
            )

    def _check_mutable_lvalue(self, expr: Expr, scope: Scope, custom_msg: Optional[str] = None) -> None:
        if isinstance(expr, IdentExpr):
            sym = scope.lookup(expr.name)
            if sym is not None and sym.is_const:
                self.diags.error(
                    "E4091",
                    f"Cannot modify `const` variable `{expr.name}`.",
                    expr.span,
                    vector_code="1004",
                )
                return
            if expr.name in self.enum_members or expr.name in BUILTIN_CONSTANTS:
                self.diags.error(
                    "E4091",
                    f"Cannot modify constant `{expr.name}`.",
                    expr.span,
                    vector_code="1004",
                )
            return

        if isinstance(expr, (IndexExpr, MemberExpr, SysVarAccessExpr, SignalAccessExpr)):
            # Check if root variable is const
            root = expr
            while isinstance(root, (IndexExpr, MemberExpr)):
                root = root.target
            if isinstance(root, IdentExpr):
                sym = scope.lookup(root.name)
                if sym is not None and sym.is_const:
                    self.diags.error(
                        "E4091",
                        f"Cannot modify element/member of `const` variable `{root.name}`.",
                        expr.span,
                        vector_code="1004",
                    )
            return

        # CAPL message byte/word/dword/qword accessor is a valid lvalue: `msg.byte(0) = 0xAA;`
        if isinstance(expr, CallExpr) and isinstance(expr.callee, MemberExpr):
            if expr.callee.member.lower() in ("byte", "word", "dword", "qword", "long", "int", "char", "int64"):
                return

        self.diags.error(
            "E4090",
            custom_msg or "Expression is not an assignable lvalue.",
            expr.span,
            vector_code="1004",
        )

    # ---------- Compile-Time Constant Expression Evaluator ----------

    def _eval_const_int(self, expr: Expr, scope: Scope) -> Optional[int]:
        v = self._eval_const_number(expr, scope)
        return int(v) if isinstance(v, int) else None

    def _eval_const_number(self, expr: Expr, scope: Scope) -> Optional[Union[int, float]]:
        if isinstance(expr, IntLiteral):
            return expr.value
        if isinstance(expr, FloatLiteral):
            return expr.value
        if isinstance(expr, CharLiteral):
            return expr.value
        if isinstance(expr, IdentExpr):
            sym = scope.lookup(expr.name)
            if sym is not None and sym.is_const and sym.const_value is not None:
                return sym.const_value
            if expr.name in self.enum_members:
                return self.enum_members[expr.name][1]
            if expr.name in BUILTIN_CONSTANTS:
                return BUILTIN_CONSTANTS[expr.name][1]
            return None
        if isinstance(expr, ScopedIdentExpr) and len(expr.parts) == 2:
            et = self.enums.get(expr.parts[0])
            if et and expr.parts[1] in et.values:
                return et.values[expr.parts[1]]
            return None
        if isinstance(expr, UnaryExpr) and not expr.is_postfix:
            val = self._eval_const_number(expr.operand, scope)
            if val is None:
                return None
            if expr.op == "+":
                return +val
            if expr.op == "-":
                return -val
            if expr.op == "~" and isinstance(val, int):
                return ~val
            if expr.op == "!":
                return 0 if val else 1
            return None
        if isinstance(expr, BinaryExpr):
            lv = self._eval_const_number(expr.left, scope)
            rv = self._eval_const_number(expr.right, scope)
            if lv is None or rv is None:
                return None
            try:
                if expr.op == "+":
                    return lv + rv
                if expr.op == "-":
                    return lv - rv
                if expr.op == "*":
                    return lv * rv
                if expr.op == "/":
                    if rv == 0:
                        return None
                    return int(lv // rv) if (isinstance(lv, int) and isinstance(rv, int)) else lv / rv
                if expr.op == "%" and isinstance(lv, int) and isinstance(rv, int):
                    return lv % rv if rv != 0 else None
                if expr.op == "<<" and isinstance(lv, int) and isinstance(rv, int):
                    return lv << rv
                if expr.op == ">>" and isinstance(lv, int) and isinstance(rv, int):
                    return lv >> rv
                if expr.op == "&" and isinstance(lv, int) and isinstance(rv, int):
                    return lv & rv
                if expr.op == "|" and isinstance(lv, int) and isinstance(rv, int):
                    return lv | rv
                if expr.op == "^" and isinstance(lv, int) and isinstance(rv, int):
                    return lv ^ rv
            except Exception:
                return None
        if isinstance(expr, CastExpr):
            return self._eval_const_number(expr.expr, scope)
        if isinstance(expr, CallExpr) and isinstance(expr.callee, IdentExpr):
            if expr.callee.name == "__size_of" and len(expr.args) == 1 and isinstance(expr.args[0], TypeArgExpr):
                t = self._resolve_type_ref(expr.args[0].type_ref, scope)
                if isinstance(t, StructType):
                    return t.byte_size
                if isinstance(t, ScalarType):
                    return t.byte_size
            if expr.callee.name in ("elcount", "elCount") and len(expr.args) == 1 and isinstance(expr.args[0], IdentExpr):
                sym = scope.lookup(expr.args[0].name)
                if sym is not None and isinstance(sym.var_type, ArrayType) and sym.var_type.length is not None:
                    return sym.var_type.length
        return None
