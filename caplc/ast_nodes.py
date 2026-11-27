"""Typed AST node definitions for Vector CAPL."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union

from .diagnostics import Span


# ---------- Type Specifiers (Syntactic) ----------

@dataclass
class TypeRef:
    """Syntactic type reference as parsed from source."""
    name: str  # e.g. 'int', 'dword', 'struct', 'enum', 'message', 'canFDMessage', ...
    span: Span
    tag_name: Optional[str] = None          # struct/enum tag name (e.g. `struct Foo`)
    obj_specifier: Optional[str] = None     # e.g. `0x100`, `0x100x`, `*`, `EngineData`, `CAN1.0x100`, `ECU.Svc`
    is_const: bool = False
    is_stack: bool = False
    is_ref: bool = False                    # `&` parameter reference
    is_pointer: bool = False                # Illegal C pointer captured for clean diagnostics
    # Array dimensions on the type itself (e.g. `char[30]` in `char[30] map[char[]]`, or `long[]` return)
    prefix_dims: List[Optional["Expr"]] = field(default_factory=list)
    inline_struct: Optional["StructDecl"] = None
    inline_enum: Optional["EnumDecl"] = None


# ---------- Top-Level Program & Declarations ----------

@dataclass
class IncludeEntry:
    kind: str  # 'include' | 'pragma_library' | 'pragma_other'
    target: str
    span: Span


@dataclass
class IncludesBlock:
    entries: List[IncludeEntry]
    span: Span


@dataclass
class EnumItem:
    name: str
    value: Optional["Expr"]
    span: Span


@dataclass
class EnumDecl:
    name: Optional[str]
    items: List[EnumItem]
    span: Span


@dataclass
class StructField:
    type_ref: TypeRef
    name: str
    dims: List[Optional["Expr"]]  # fixed dims; associative not allowed in struct
    span: Span


@dataclass
class StructDecl:
    name: Optional[str]
    fields: List[StructField]
    alignment: Optional[int]  # from _align(1|2|4|8)
    span: Span


@dataclass
class VarDecl:
    type_ref: TypeRef
    name: str
    dims: List[Optional["Expr"]] = field(default_factory=list)          # fixed array dims (None = [])
    assoc_key: Optional[TypeRef] = None                                  # associative array key type
    post_dims: List[Optional["Expr"]] = field(default_factory=list)      # dims after assoc key e.g. char map[char[]][30]
    init: Optional["Expr"] = None
    span: Span = field(default_factory=lambda: Span("<unknown>", 1, 1))


@dataclass
class VariablesBlock:
    decls: List[Union[VarDecl, StructDecl, EnumDecl]]
    span: Span


@dataclass
class ParamDecl:
    type_ref: TypeRef
    name: str
    dims: List[Optional["Expr"]] = field(default_factory=list)
    assoc_key: Optional[TypeRef] = None
    post_dims: List[Optional["Expr"]] = field(default_factory=list)
    span: Span = field(default_factory=lambda: Span("<unknown>", 1, 1))


@dataclass
class FunctionDecl:
    kind: str  # 'function' | 'testcase' | 'testfunction'
    name: str
    return_type: Optional[TypeRef]  # None for implicit void or testcase/testfunction
    params: List[ParamDecl]
    body: Optional["BlockStmt"]     # None if illegal C prototype detected
    is_export: bool
    span: Span


@dataclass
class EventHandlerDecl:
    event_kind: str        # 'start', 'preStart', 'message', 'timer', 'sysvar', 'signal', 'key', 'diagResponse', ...
    targets: List[str]     # raw parsed targets e.g. ['0x100'], ['0x100-0x1FF'], ['*'], ['Engine::RPM'], ['CAN1.0x100']
    body: "BlockStmt"
    span: Span


TopLevelItem = Union[IncludesBlock, VariablesBlock, FunctionDecl, EventHandlerDecl, StructDecl, EnumDecl, VarDecl]


@dataclass
class TranslationUnit:
    filename: str
    encoding: Optional[str]
    items: List[TopLevelItem]
    span: Span


# ---------- Statements ----------

class Stmt:
    span: Span


@dataclass
class BlockStmt(Stmt):
    stmts: List[Stmt]
    span: Span


@dataclass
class VarDeclStmt(Stmt):
    decls: List[Union[VarDecl, StructDecl, EnumDecl]]
    span: Span


@dataclass
class ExprStmt(Stmt):
    expr: Optional["Expr"]  # None for empty `;`
    span: Span


@dataclass
class IfStmt(Stmt):
    cond: "Expr"
    then_branch: Stmt
    else_branch: Optional[Stmt]
    span: Span


@dataclass
class WhileStmt(Stmt):
    cond: "Expr"
    body: Stmt
    span: Span


@dataclass
class DoWhileStmt(Stmt):
    body: Stmt
    cond: "Expr"
    span: Span


@dataclass
class ForStmt(Stmt):
    init: Optional[Union["Expr", VarDeclStmt]]
    cond: Optional["Expr"]
    step: Optional["Expr"]
    body: Stmt
    span: Span


@dataclass
class RangeForStmt(Stmt):
    var_type: TypeRef
    var_name: str
    var_is_char_array: bool  # `for (char[] k : map)`
    iterable: "Expr"
    body: Stmt
    span: Span


@dataclass
class CaseClause:
    value: Optional["Expr"]  # None for `default:`
    stmts: List[Stmt]
    span: Span


@dataclass
class SwitchStmt(Stmt):
    expr: "Expr"
    cases: List[CaseClause]
    span: Span


@dataclass
class ReturnStmt(Stmt):
    value: Optional["Expr"]
    span: Span


@dataclass
class BreakStmt(Stmt):
    span: Span


@dataclass
class ContinueStmt(Stmt):
    span: Span


# ---------- Expressions ----------

class Expr:
    span: Span


@dataclass
class IntLiteral(Expr):
    raw: str
    value: int
    is_extended_id: bool
    span: Span


@dataclass
class FloatLiteral(Expr):
    raw: str
    value: float
    span: Span


@dataclass
class CharLiteral(Expr):
    raw: str
    value: int
    span: Span


@dataclass
class StringLiteral(Expr):
    raw: str
    value: str
    span: Span


@dataclass
class CodeMacroExpr(Expr):
    name: str
    span: Span


@dataclass
class ThisExpr(Expr):
    span: Span


@dataclass
class IdentExpr(Expr):
    name: str
    span: Span


@dataclass
class ScopedIdentExpr(Expr):
    parts: List[str]  # e.g. ['sysvar', 'Engine', 'RPM'] or ['MyEnum', 'Val']
    span: Span


@dataclass
class SysVarAccessExpr(Expr):
    """@sysvar::NS::Var, @NS::Var, @this, @envVar, etc."""
    target: Expr
    span: Span


@dataclass
class SignalAccessExpr(Expr):
    """$SignalName, $Msg::Sig, $Sig.raw, $Sig.phys"""
    target: Expr
    span: Span


@dataclass
class UnaryExpr(Expr):
    op: str  # '+', '-', '!', '~', '++', '--', '&', '*'
    operand: Expr
    is_postfix: bool
    span: Span


@dataclass
class BinaryExpr(Expr):
    op: str
    left: Expr
    right: Expr
    span: Span


@dataclass
class AssignExpr(Expr):
    op: str  # '=', '+=', '-=', etc.
    target: Expr
    value: Expr
    span: Span


@dataclass
class TernaryExpr(Expr):
    cond: Expr
    then_expr: Expr
    else_expr: Expr
    span: Span


@dataclass
class CallExpr(Expr):
    callee: Expr
    args: List[Expr]
    span: Span


@dataclass
class IndexExpr(Expr):
    target: Expr
    index: Expr
    span: Span


@dataclass
class MemberExpr(Expr):
    target: Expr
    member: str
    is_arrow: bool  # True if illegal `->` was used
    span: Span


@dataclass
class CastExpr(Expr):
    type_ref: TypeRef
    expr: Expr
    span: Span


@dataclass
class InitListExpr(Expr):
    """Array/struct initializer `{1, 2, 3}` or CAPL message initializer `{ dlc = 8, byte(0) = 1 }`."""
    items: List[Tuple[Optional[Expr], Expr]]  # (designator_or_None, value)
    span: Span


@dataclass
class TypeArgExpr(Expr):
    """Type argument passed to `__size_of(struct Foo)` / `__alignment_of(struct Foo)` / `__offset_of(struct Foo, bar)`."""
    type_ref: TypeRef
    span: Span


@dataclass
class CommaExpr(Expr):
    exprs: List[Expr]
    span: Span
