"""Recursive-descent parser for Vector CAPL (.can / .cin)."""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

from .ast_nodes import (
    AssignExpr,
    BinaryExpr,
    BlockStmt,
    BreakStmt,
    CallExpr,
    CaseClause,
    CastExpr,
    CharLiteral,
    CodeMacroExpr,
    CommaExpr,
    ContinueStmt,
    DoWhileStmt,
    EnumDecl,
    EnumItem,
    EventHandlerDecl,
    Expr,
    ExprStmt,
    FloatLiteral,
    ForStmt,
    FunctionDecl,
    IdentExpr,
    IfStmt,
    IncludeEntry,
    IncludesBlock,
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
    StructField,
    SwitchStmt,
    SysVarAccessExpr,
    TernaryExpr,
    ThisExpr,
    TopLevelItem,
    TranslationUnit,
    TypeArgExpr,
    TypeRef,
    UnaryExpr,
    VarDecl,
    VarDeclStmt,
    VariablesBlock,
    WhileStmt,
)
from .diagnostics import DiagnosticBag, Span
from .preprocessor import validate_preproc_token
from .tokens import (
    C_STDINT_SUGGESTIONS,
    EVENT_KINDS_WITH_TARGET,
    FORBIDDEN_C_KEYWORDS,
    LIFECYCLE_EVENTS,
    NOARG_BUS_EVENTS,
    OBJECT_TYPES,
    SCALAR_TYPES,
    SPECIAL_KEY_NAMES,
    SPECIFIER_OBJECT_TYPES,
    Token,
    TokenKind,
)


ASSIGN_OPS = {
    TokenKind.EQ,
    TokenKind.PLUSEQ,
    TokenKind.MINUSEQ,
    TokenKind.STAREQ,
    TokenKind.SLASHEQ,
    TokenKind.PERCENTEQ,
    TokenKind.AMPEQ,
    TokenKind.PIPEEQ,
    TokenKind.CARETEQ,
    TokenKind.LSHIFTEQ,
    TokenKind.RSHIFTEQ,
}

TYPE_INTRINSIC_CALLS = {"__size_of", "__alignment_of", "__offset_of", "__is_signed", "__max", "__min"}


def _parse_int_value(raw: str) -> Tuple[int, bool]:
    s = raw.replace("_", "")
    is_ext = False
    if s.endswith(("x", "X")) and not s.lower().startswith("0x") or (
        s.lower().startswith("0x") and len(s) > 2 and s[-1] in ("x", "X")
    ):
        is_ext = True
        s = s[:-1]
    # Strip standard integer suffixes
    low = s.lower()
    for suf in ("ui64", "i64", "ull", "llu", "ul", "lu", "ll", "u", "l"):
        if low.endswith(suf) and len(s) > len(suf):
            # Guard against hex digits like '0x1l' isn't hex 'l', 'u' isn't hex
            s = s[: -len(suf)]
            break
    try:
        if s.lower().startswith("0x"):
            return int(s, 16), is_ext
        if s.lower().startswith("0b"):
            return int(s, 2), is_ext
        if len(s) > 1 and s.startswith("0") and all(c in "01234567" for c in s):
            return int(s, 8), is_ext
        return int(s, 10), is_ext
    except ValueError:
        return 0, is_ext


def _parse_float_value(raw: str) -> float:
    s = raw.rstrip("fFlL")
    try:
        return float(s)
    except ValueError:
        return 0.0


def _parse_char_value(raw: str) -> int:
    inner = raw[1:-1] if len(raw) >= 2 and raw[0] == "'" and raw[-1] == "'" else raw
    if not inner:
        return 0
    if inner.startswith("\\"):
        escapes = {
            "\\n": 10, "\\r": 13, "\\t": 9, "\\0": 0, "\\\\": 92,
            "\\'": 39, '\\"': 34, "\\a": 7, "\\b": 8, "\\f": 12, "\\v": 11,
        }
        if inner in escapes:
            return escapes[inner]
        if inner.startswith(("\\x", "\\X")) and len(inner) > 2:
            try:
                return int(inner[2:], 16)
            except ValueError:
                return 0
        try:
            return int(inner[1:], 8)
        except ValueError:
            return ord(inner[-1])
    return ord(inner[0])


def _unescape_string(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        inner = raw[1:-1]
    else:
        inner = raw
    return inner


class Parser:
    """Full recursive-descent parser for CAPL."""

    def __init__(
        self,
        tokens: List[Token],
        filename: str,
        diags: DiagnosticBag,
        encoding: Optional[str] = None,
        allow_c99_for: bool = False,
    ) -> None:
        self.tokens = tokens
        self.filename = filename
        self.diags = diags
        self.encoding = encoding
        self.allow_c99_for = allow_c99_for
        self.pos = 0
        self.n = len(tokens)
        self._seen_includes = False
        self._seen_variables = False
        self._seen_code = False

    # ---------- Token Cursor Helpers ----------

    def _peek(self, offset: int = 0) -> Token:
        idx = self.pos + offset
        if 0 <= idx < self.n:
            return self.tokens[idx]
        return self.tokens[-1]

    def _at(self, kind: TokenKind, value: Optional[str] = None) -> bool:
        tok = self._peek()
        if tok.kind != kind:
            return False
        if value is not None and tok.value != value:
            return False
        return True

    def _at_kw(self, kw: str, offset: int = 0) -> bool:
        tok = self._peek(offset)
        return tok.kind == TokenKind.KEYWORD and tok.value == kw

    def _advance(self) -> Token:
        tok = self._peek()
        if self.pos < self.n - 1:
            self.pos += 1
        return tok

    def _expect(self, kind: TokenKind, value: Optional[str] = None, msg: Optional[str] = None) -> Token:
        tok = self._peek()
        if tok.kind == kind and (value is None or tok.value == value):
            return self._advance()
        expected = value if value is not None else kind.value
        self.diags.error(
            "E3002",
            msg or f"Expected `{expected}`, found `{tok.value or tok.kind.value}`.",
            tok.span,
            vector_code="1002",
        )
        return tok

    def _check_forbidden_keyword(self, tok: Token) -> bool:
        if tok.kind == TokenKind.KEYWORD and tok.value in FORBIDDEN_C_KEYWORDS:
            code, msg = FORBIDDEN_C_KEYWORDS[tok.value]
            self.diags.error(code, msg, tok.span, vector_code="1002")
            return True
        return False

    def _sync_statement(self) -> None:
        """Recover to the next statement boundary."""
        while not self._at(TokenKind.EOF):
            if self._at(TokenKind.SEMI):
                self._advance()
                return
            if self._at(TokenKind.RBRACE):
                return
            self._advance()

    def _sync_toplevel(self) -> None:
        """Recover to the next top-level construct."""
        depth = 0
        while not self._at(TokenKind.EOF):
            t = self._peek()
            if t.kind == TokenKind.LBRACE:
                depth += 1
                self._advance()
            elif t.kind == TokenKind.RBRACE:
                if depth > 0:
                    depth -= 1
                    self._advance()
                    if depth == 0:
                        return
                else:
                    self._advance()
                    return
            elif depth == 0 and t.kind == TokenKind.SEMI:
                self._advance()
                return
            elif depth == 0 and t.kind == TokenKind.KEYWORD and t.value in (
                "includes", "variables", "on", "export", "testcase", "testfunction"
            ):
                return
            else:
                self._advance()

    # ---------- Top-Level Parsing ----------

    def parse(self) -> TranslationUnit:
        items: List[TopLevelItem] = []
        start_span = self._peek().span

        while not self._at(TokenKind.EOF):
            tok = self._peek()

            # Stray preprocessor directive outside `includes {}`
            if tok.kind == TokenKind.PREPROC:
                self._advance()
                res = validate_preproc_token(tok, inside_includes=False, diags=self.diags)
                if res is not None:
                    items.append(IncludesBlock([IncludeEntry(res[0], res[1], tok.span)], tok.span))
                continue

            # Stray semicolon at top level
            if tok.kind == TokenKind.SEMI:
                self._advance()
                continue

            # `includes { ... }`
            if self._at_kw("includes"):
                inc = self._parse_includes_block()
                if inc is not None:
                    items.append(inc)
                continue

            # `variables { ... }`
            if self._at_kw("variables"):
                vb = self._parse_variables_block()
                if vb is not None:
                    items.append(vb)
                continue

            # `on <event> { ... }`
            if self._at_kw("on"):
                self._seen_code = True
                ev = self._parse_event_handler()
                if ev is not None:
                    items.append(ev)
                continue

            # Forbidden C keywords at top level (e.g. `static`, `typedef`, `union`, `extern`)
            if self._check_forbidden_keyword(tok):
                self._sync_toplevel()
                continue

            # `export`, `testcase`, `testfunction`, or function / illegal top-level var
            tl = self._parse_top_level_decl_or_func()
            if tl is not None:
                if any(isinstance(x, FunctionDecl) for x in tl):
                    self._seen_code = True
                items.extend(tl)

        end_span = self._peek().span
        return TranslationUnit(
            filename=self.filename,
            encoding=self.encoding,
            items=items,
            span=start_span.merge(end_span),
        )

    def _parse_includes_block(self) -> Optional[IncludesBlock]:
        kw = self._advance()  # 'includes'
        if self._seen_includes:
            self.diags.error(
                "E1004",
                "Multiple `includes { ... }` blocks in a single CAPL file are not allowed.",
                kw.span,
                hint="Merge all `#include` and `#pragma` directives into one `includes { ... }` block at the top of the file.",
                vector_code="1002",
            )
        if self._seen_variables or self._seen_code:
            self.diags.error(
                "E1004",
                "`includes { ... }` block must appear before `variables { ... }` and function/event definitions.",
                kw.span,
                vector_code="1002",
            )
        self._seen_includes = True

        self._expect(TokenKind.LBRACE, msg="Expected `{` after `includes`.")
        entries: List[IncludeEntry] = []

        while not self._at(TokenKind.EOF) and not self._at(TokenKind.RBRACE):
            t = self._peek()
            if t.kind == TokenKind.PREPROC:
                self._advance()
                res = validate_preproc_token(t, inside_includes=True, diags=self.diags)
                if res is not None:
                    entries.append(IncludeEntry(kind=res[0], target=res[1], span=t.span))
            elif t.kind == TokenKind.STRING_LIT:
                # Legacy CAPL syntax: bare `"file.cin"` inside includes {}
                self._advance()
                entries.append(IncludeEntry(kind="include", target=_unescape_string(t.value), span=t.span))
                if self._at(TokenKind.SEMI):
                    self._advance()
            elif t.kind == TokenKind.SEMI:
                self._advance()
            else:
                self.diags.error(
                    "E1003",
                    f"Unexpected token `{t.value}` inside `includes {{ ... }}` block.",
                    t.span,
                    hint='Only `#include "file.cin"` and `#pragma library("file.dll")` are allowed inside `includes { }`.',
                    vector_code="1002",
                )
                self._advance()

        end_tok = self._expect(TokenKind.RBRACE, msg="Expected `}` to close `includes` block.")
        return IncludesBlock(entries=entries, span=kw.span.merge(end_tok.span))

    def _parse_variables_block(self) -> Optional[VariablesBlock]:
        kw = self._advance()  # 'variables'
        if self._seen_variables:
            self.diags.error(
                "E3003",
                "Multiple `variables { ... }` blocks in a single CAPL file are not allowed.",
                kw.span,
                hint="Consolidate all global declarations into a single `variables { ... }` block.",
                vector_code="1002",
            )
        if self._seen_code:
            self.diags.warning(
                "W3001",
                "`variables { ... }` block should appear before event handlers and functions.",
                kw.span,
            )
        self._seen_variables = True

        self._expect(TokenKind.LBRACE, msg="Expected `{` after `variables`.")
        decls: List[Union[VarDecl, StructDecl, EnumDecl]] = []

        while not self._at(TokenKind.EOF) and not self._at(TokenKind.RBRACE):
            if self._at(TokenKind.SEMI):
                self._advance()
                continue
            if self._at(TokenKind.PREPROC):
                t = self._advance()
                validate_preproc_token(t, inside_includes=False, diags=self.diags)
                continue
            parsed = self._parse_declaration(is_global=True)
            if parsed:
                decls.extend(parsed)
            else:
                self._sync_statement()

        end_tok = self._expect(TokenKind.RBRACE, msg="Expected `}` to close `variables` block.")
        return VariablesBlock(decls=decls, span=kw.span.merge(end_tok.span))

    # ---------- Event Handlers (`on ...`) ----------

    def _parse_event_handler(self) -> Optional[EventHandlerDecl]:
        on_tok = self._advance()  # 'on'
        ev_tok = self._peek()

        if ev_tok.kind not in (TokenKind.KEYWORD, TokenKind.IDENT):
            self.diags.error(
                "E3050",
                f"Expected event name after `on`, found `{ev_tok.value or ev_tok.kind.value}`.",
                ev_tok.span,
                vector_code="1002",
            )
            self._sync_toplevel()
            return None

        ev_name = self._advance().value
        targets: List[str] = []

        if ev_name in LIFECYCLE_EVENTS:
            # No target allowed; expect `{`
            pass
        elif ev_name in NOARG_BUS_EVENTS:
            # Some bus events optionally take a channel or `*`, e.g. `on busOff`, `on errorFrame`, `on ethernetStatus *`
            if not self._at(TokenKind.LBRACE):
                targets = self._parse_event_targets(ev_name)
        elif ev_name in EVENT_KINDS_WITH_TARGET:
            # `on ethernetPacket` can omit target or provide `*` / channel
            if ev_name in ("ethernetPacket", "ethPacket") and self._at(TokenKind.LBRACE):
                targets = ["*"]
            else:
                targets = self._parse_event_targets(ev_name)
                if not targets:
                    self.diags.error(
                        "E3051",
                        f"Event handler `on {ev_name}` requires a target specifier (e.g., name, ID, or `*`).",
                        ev_tok.span,
                        vector_code="1002",
                    )
        else:
            self.diags.error(
                "E3052",
                f"Unknown CAPL event handler `on {ev_name}`.",
                ev_tok.span,
                hint="Common CAPL events: `on start`, `on preStart`, `on stopMeasurement`, `on message`, `on timer`, `on key`, `on signal`, `on sysvar`, `on diagResponse`, `on errorFrame`, `on busOff`.",
                vector_code="1002",
            )
            # Skip up to `{`
            while not self._at(TokenKind.EOF) and not self._at(TokenKind.LBRACE):
                self._advance()

        if not self._at(TokenKind.LBRACE):
            self._expect(TokenKind.LBRACE, msg=f"Expected `{{` to start `on {ev_name}` event handler body.")
            self._sync_toplevel()
            return None

        body = self._parse_block()
        return EventHandlerDecl(
            event_kind=ev_name,
            targets=targets,
            body=body,
            span=on_tok.span.merge(body.span),
        )

    def _parse_event_targets(self, ev_name: str) -> List[str]:
        """Parse comma-separated event handler target specs up to `{`."""
        targets: List[str] = []
        while not self._at(TokenKind.EOF) and not self._at(TokenKind.LBRACE):
            parts: List[str] = []
            while not self._at(TokenKind.EOF) and not self._at(TokenKind.LBRACE) and not self._at(TokenKind.COMMA):
                t = self._peek()
                if ev_name == "key":
                    parts.append(self._advance().value)
                elif t.kind in (
                    TokenKind.IDENT,
                    TokenKind.KEYWORD,
                    TokenKind.INT_LIT,
                    TokenKind.EXT_ID_LIT,
                    TokenKind.CHAR_LIT,
                    TokenKind.STRING_LIT,
                    TokenKind.STAR,
                    TokenKind.MINUS,
                    TokenKind.DOT,
                    TokenKind.COLONCOLON,
                    TokenKind.PLUS,
                    TokenKind.LBRACKET,
                    TokenKind.RBRACKET,
                    TokenKind.DOLLAR,
                    TokenKind.AT,
                ):
                    parts.append(self._advance().value)
                else:
                    self.diags.error(
                        "E3051",
                        f"Unexpected token `{t.value}` in `on {ev_name}` event specification.",
                        t.span,
                        vector_code="1002",
                    )
                    self._advance()
            if parts:
                target_str = "".join(parts)
                if ev_name == "key":
                    self._validate_key_target(target_str, self._peek(-1).span)
                targets.append(target_str)
            if self._at(TokenKind.COMMA):
                self._advance()
            else:
                break
        return targets

    def _validate_key_target(self, target: str, span: Span) -> None:
        if target == "*":
            return
        if target.startswith("'") and target.endswith("'"):
            return
        if target.startswith('"') and target.endswith('"'):
            self.diags.error(
                "E3053",
                f"Invalid `on key {target}`: key target must be a single-quoted character literal (e.g. `on key 'a'`), not a double-quoted string.",
                span,
                vector_code="1002",
            )
            return
        if target.startswith("0x") or target.startswith("0X") or target.isdigit():
            return
        if target in SPECIAL_KEY_NAMES:
            return
        # Handle Ctrl+'a' etc.
        if "+" in target:
            mod, rest = target.split("+", 1)
            if mod in ("Ctrl", "Alt", "Shift") and (
                (rest.startswith("'") and rest.endswith("'")) or rest in SPECIAL_KEY_NAMES
            ):
                return
        self.diags.error(
            "E3053",
            f"Invalid `on key` target `{target}`; expected a char literal like `'a'`, `*`, hex keycode, or key name (`F1`..`F12`, `PageUp`, etc.).",
            span,
            vector_code="1002",
        )

    # ---------- Top-Level Functions / Testcases / Illegal Globals ----------

    def _parse_top_level_decl_or_func(self) -> Optional[List[TopLevelItem]]:
        start_tok = self._peek()
        is_export = False

        if self._at_kw("export"):
            is_export = True
            self._advance()

        # `testcase Name(...) { ... }` or `testfunction Name(...) { ... }`
        if self._at_kw("testcase") or self._at_kw("testfunction"):
            kind = self._advance().value
            # Check if agent mistakenly put a return type AFTER `testcase`/`testfunction`
            # e.g. `testfunction int MyFunc(...)` or `testfunction void MyFunc(...)`
            if self._is_type_start() and self._peek(1).kind == TokenKind.IDENT:
                bad_type = self._advance()
                self.diags.error(
                    "E3060",
                    f"`{kind}` cannot declare a return type `{bad_type.value}` in CAPL.",
                    bad_type.span,
                    hint=f"Write `{kind} Name(...)` without a return type. If you need a return value, use a normal function (with optional `export`).",
                    vector_code="1002",
                )
            name_tok = self._expect(TokenKind.IDENT, msg=f"Expected identifier name after `{kind}`.")
            params = self._parse_param_list()
            if self._at(TokenKind.SEMI):
                semi = self._advance()
                self.diags.error(
                    "E3040",
                    f"CAPL does not support forward declarations / prototypes (`{kind} {name_tok.value}(...);`).",
                    start_tok.span.merge(semi.span),
                    hint="Provide the function body `{ ... }` directly; CAPL resolves functions across the file automatically.",
                    vector_code="1002",
                )
                return [
                    FunctionDecl(
                        kind=kind, name=name_tok.value, return_type=None, params=params,
                        body=None, is_export=is_export, span=start_tok.span.merge(semi.span),
                    )
                ]
            body = self._parse_block()
            return [
                FunctionDecl(
                    kind=kind, name=name_tok.value, return_type=None, params=params,
                    body=body, is_export=is_export, span=start_tok.span.merge(body.span),
                )
            ]

        # Implicit-void CAPL function: `myFunc(int x) { ... }`
        if self._peek().kind == TokenKind.IDENT and self._peek(1).kind == TokenKind.LPAREN:
            name_tok = self._advance()
            params = self._parse_param_list()
            if self._at(TokenKind.SEMI):
                semi = self._advance()
                self.diags.error(
                    "E3040",
                    f"CAPL does not support C-style function prototypes (`{name_tok.value}(...);`).",
                    start_tok.span.merge(semi.span),
                    hint="Remove the prototype and define the function body directly.",
                    vector_code="1002",
                )
                return [
                    FunctionDecl(
                        kind="function", name=name_tok.value, return_type=None, params=params,
                        body=None, is_export=is_export, span=start_tok.span.merge(semi.span),
                    )
                ]
            body = self._parse_block()
            return [
                FunctionDecl(
                    kind="function", name=name_tok.value, return_type=None, params=params,
                    body=body, is_export=is_export, span=start_tok.span.merge(body.span),
                )
            ]

        # Check for `void testcase Foo()` / `int testcase Foo()` (return type BEFORE testcase/testfunction)
        if self._is_type_start() and (self._at_kw("testcase", 1) or self._at_kw("testfunction", 1)):
            bad_type = self._advance()
            kind = self._advance().value
            self.diags.error(
                "E3060",
                f"`{kind}` cannot have return type `{bad_type.value}` in CAPL.",
                bad_type.span,
                hint=f"Write `{kind} Name(...)` without a return type.",
                vector_code="1002",
            )
            name_tok = self._expect(TokenKind.IDENT)
            params = self._parse_param_list()
            body = self._parse_block()
            return [
                FunctionDecl(
                    kind=kind, name=name_tok.value, return_type=None, params=params,
                    body=body, is_export=is_export, span=start_tok.span.merge(body.span),
                )
            ]

        # Could be a regular function with explicit return type, OR a top-level struct/enum,
        # OR an illegal top-level global variable outside `variables {}`!
        saved_pos = self.pos

        # Check top-level `struct` / `enum` / `_align`
        if self._at_kw("_align") or self._at_kw("struct") or self._at_kw("enum"):
            # Could be `struct Foo func(...) { ... }` OR `struct Foo { ... };`
            if self._looks_like_type_definition_only():
                decls = self._parse_declaration(is_global=True)
                if decls:
                    for d in decls:
                        if isinstance(d, VarDecl):
                            self.diags.error(
                                "E3001",
                                f"Global variable `{d.name}` must be declared inside a `variables {{ ... }}` block.",
                                d.span,
                                hint=f"Move `{d.name}` into the `variables {{ ... }}` section.",
                                vector_code="1002",
                            )
                    return decls  # type: ignore[return-value]

        # Parse return type
        if self._is_type_start() or self._peek().value in C_STDINT_SUGGESTIONS:
            ret_type = self._parse_type_ref(allow_obj_spec=False)
            # Check for array return syntax e.g. `long[] identity(...)`
            while self._at(TokenKind.LBRACKET):
                self._advance()
                dim_expr = None if self._at(TokenKind.RBRACKET) else self._parse_expr()
                self._expect(TokenKind.RBRACKET)
                ret_type.prefix_dims.append(dim_expr)

            # Check if pointer `*` was used on return type: `int *foo(...)`
            if self._at(TokenKind.STAR):
                star_tok = self._advance()
                ret_type.is_pointer = True
                self.diags.error(
                    "E3020",
                    "CAPL does not support pointer return types (`*`).",
                    star_tok.span,
                    hint="Pass output buffers as array parameters (`byte out[]`) or reference parameters (`int& out`).",
                    vector_code="1002",
                )

            if self._peek().kind == TokenKind.IDENT and self._peek(1).kind == TokenKind.LPAREN:
                name_tok = self._advance()
                params = self._parse_param_list()
                if self._at(TokenKind.SEMI):
                    semi = self._advance()
                    self.diags.error(
                        "E3040",
                        f"CAPL does not support C-style function prototypes / forward declarations (`{name_tok.value}(...);`).",
                        start_tok.span.merge(semi.span),
                        hint="Remove the prototype; define the full function body `{ ... }` directly.",
                        vector_code="1002",
                    )
                    return [
                        FunctionDecl(
                            kind="function", name=name_tok.value, return_type=ret_type, params=params,
                            body=None, is_export=is_export, span=start_tok.span.merge(semi.span),
                        )
                    ]
                body = self._parse_block()
                return [
                    FunctionDecl(
                        kind="function", name=name_tok.value, return_type=ret_type, params=params,
                        body=body, is_export=is_export, span=start_tok.span.merge(body.span),
                    )
                ]
            else:
                # Rewind and parse as illegal top-level variable declaration!
                self.pos = saved_pos
                if is_export:
                    self._advance()
                decls = self._parse_declaration(is_global=True)
                if decls:
                    for d in decls:
                        if isinstance(d, VarDecl):
                            self.diags.error(
                                "E3001",
                                f"Global variable `{d.name}` must be declared inside a `variables {{ ... }}` block.",
                                d.span,
                                hint=f"Move `{d.name}` into `variables {{ ... }}` at the top of the file.",
                                vector_code="1002",
                            )
                    return decls  # type: ignore[return-value]

        # Unknown top-level token
        bad = self._peek()
        self.diags.error(
            "E3002",
            f"Unexpected token `{bad.value or bad.kind.value}` at top level.",
            bad.span,
            vector_code="1002",
        )
        self._sync_toplevel()
        return None

    def _looks_like_type_definition_only(self) -> bool:
        """True if current tokens start `[_align(N)] struct|enum [Name] { ... }`."""
        idx = 0
        if self._at_kw("_align", idx):
            idx += 1
            if self._peek(idx).kind == TokenKind.LPAREN:
                idx += 1
                while self._peek(idx).kind not in (TokenKind.RPAREN, TokenKind.EOF):
                    idx += 1
                idx += 1
        if self._at_kw("struct", idx) or self._at_kw("enum", idx):
            idx += 1
            if self._peek(idx).kind == TokenKind.IDENT:
                idx += 1
            return self._peek(idx).kind == TokenKind.LBRACE
        return False

    def _parse_param_list(self) -> List[ParamDecl]:
        self._expect(TokenKind.LPAREN)
        params: List[ParamDecl] = []

        if self._at(TokenKind.RPAREN):
            self._advance()
            return params

        # Single `(void)` parameter list
        if self._at_kw("void") and self._peek(1).kind == TokenKind.RPAREN:
            self._advance()
            self._advance()
            return params

        while not self._at(TokenKind.EOF) and not self._at(TokenKind.RPAREN):
            p_start = self._peek().span
            if self._check_forbidden_keyword(self._peek()):
                self._advance()
                continue

            # Parse parameter type
            is_spec_obj = self._peek().kind == TokenKind.KEYWORD and self._peek().value in SPECIFIER_OBJECT_TYPES
            type_ref = self._parse_type_ref(allow_obj_spec=is_spec_obj)

            # Check for prefix array dims e.g. `char[30]`
            while self._at(TokenKind.LBRACKET):
                self._advance()
                d_expr = None if self._at(TokenKind.RBRACKET) else self._parse_expr()
                self._expect(TokenKind.RBRACKET)
                type_ref.prefix_dims.append(d_expr)

            # Reference `&` or illegal pointer `*`
            if self._at(TokenKind.AMP):
                self._advance()
                type_ref.is_ref = True
            elif self._at(TokenKind.STAR):
                star_tok = self._advance()
                if type_ref.name in SPECIFIER_OBJECT_TYPES and type_ref.obj_specifier is None:
                    type_ref.obj_specifier = "*"
                else:
                    type_ref.is_pointer = True
                    self.diags.error(
                        "E3020",
                        f"CAPL does not support pointer parameters (`{type_ref.name} *`).",
                        star_tok.span,
                        hint=f"Use a reference parameter (`{type_ref.name}& name`) or array parameter (`{type_ref.name} name[]`).",
                        vector_code="1002",
                    )

            name_tok = self._expect(TokenKind.IDENT, msg="Expected parameter name.")
            dims, assoc_key, post_dims = self._parse_declarator_brackets()
            p_end = self._peek(-1).span
            params.append(
                ParamDecl(
                    type_ref=type_ref,
                    name=name_tok.value,
                    dims=dims,
                    assoc_key=assoc_key,
                    post_dims=post_dims,
                    span=p_start.merge(p_end),
                )
            )
            if self._at(TokenKind.COMMA):
                self._advance()
            else:
                break

        self._expect(TokenKind.RPAREN, msg="Expected `)` after parameter list.")
        return params

    # ---------- Declarations (Variables, Structs, Enums) ----------

    def _is_type_start(self, offset: int = 0) -> bool:
        tok = self._peek(offset)
        if tok.kind == TokenKind.KEYWORD:
            if tok.value in SCALAR_TYPES or tok.value in OBJECT_TYPES:
                return True
            if tok.value in ("const", "stack", "struct", "enum", "_align"):
                return True
            if tok.value in ("static", "unsigned", "signed", "short", "typedef", "union", "auto", "extern", "volatile", "register"):
                return True
        if tok.kind == TokenKind.IDENT and tok.value in C_STDINT_SUGGESTIONS:
            # Make sure it's actually used as a type (followed by ident, *, &, or [)
            nxt = self._peek(offset + 1)
            if nxt.kind in (TokenKind.IDENT, TokenKind.STAR, TokenKind.AMP):
                return True
        return False

    def _parse_declaration(self, is_global: bool) -> List[Union[VarDecl, StructDecl, EnumDecl]]:
        start_tok = self._peek()

        # Catch forbidden storage/type keywords cleanly
        if self._check_forbidden_keyword(start_tok):
            kw = self._advance().value
            if kw in ("typedef", "union"):
                self._sync_statement()
                return []
            # For `static`, `unsigned`, `signed`, `short`, continue parsing so we don't cascade
            if kw in ("unsigned", "signed") and not self._is_type_start():
                # e.g. `unsigned x = 1;`
                pass

        # Alignment attribute `_align(N)` before struct
        alignment: Optional[int] = None
        if self._at_kw("_align"):
            al_tok = self._advance()
            self._expect(TokenKind.LPAREN)
            num_tok = self._expect(TokenKind.INT_LIT, msg="Expected alignment value (1, 2, 4, or 8) in `_align(...)`.")
            val, _ = _parse_int_value(num_tok.value)
            if val not in (1, 2, 4, 8):
                self.diags.error(
                    "E3030",
                    f"Invalid `_align({val})` value; CAPL only allows alignment values 1, 2, 4, or 8.",
                    num_tok.span,
                    vector_code="1002",
                )
            else:
                alignment = val
            self._expect(TokenKind.RPAREN)
            if not self._at_kw("struct"):
                self.diags.error(
                    "E3030",
                    "`_align(...)` can only be applied to a `struct` definition.",
                    al_tok.span,
                    vector_code="1002",
                )

        # Struct definition or variable declaration
        if self._at_kw("struct") and self._looks_like_type_definition_only():
            return self._parse_struct_decl_and_vars(alignment)

        # Enum definition or variable declaration
        if self._at_kw("enum") and self._looks_like_type_definition_only():
            return self._parse_enum_decl_and_vars()

        # Standard variable declaration (possibly multiple comma-separated declarators)
        base_type = self._parse_type_ref(allow_obj_spec=True)

        # Optional prefix array dims (e.g. `char[30] translation_table[char[]];`)
        while self._at(TokenKind.LBRACKET):
            self._advance()
            d_expr = None if self._at(TokenKind.RBRACKET) else self._parse_expr()
            self._expect(TokenKind.RBRACKET)
            base_type.prefix_dims.append(d_expr)

        results: List[Union[VarDecl, StructDecl, EnumDecl]] = []

        while True:
            var_type = TypeRef(
                name=base_type.name,
                span=base_type.span,
                tag_name=base_type.tag_name,
                obj_specifier=base_type.obj_specifier,
                is_const=base_type.is_const,
                is_stack=base_type.is_stack,
                is_ref=base_type.is_ref,
                is_pointer=base_type.is_pointer,
                prefix_dims=list(base_type.prefix_dims),
                inline_struct=base_type.inline_struct,
                inline_enum=base_type.inline_enum,
            )

            # Check for illegal pointer `*` on variable declarator
            if self._at(TokenKind.STAR):
                star_tok = self._advance()
                var_type.is_pointer = True
                self.diags.error(
                    "E3020",
                    f"CAPL does not support pointer variables (`{var_type.name} *`).",
                    star_tok.span,
                    hint="Remove `*` and use a direct variable, fixed-size array, or associative array.",
                    vector_code="1002",
                )

            name_tok = self._expect(TokenKind.IDENT, msg="Expected variable name in declaration.")
            if name_tok.kind != TokenKind.IDENT:
                self._sync_statement()
                return results

            dims, assoc_key, post_dims = self._parse_declarator_brackets()

            init_expr: Optional[Expr] = None
            if self._at(TokenKind.EQ):
                self._advance()
                if self._at(TokenKind.LBRACE):
                    init_expr = self._parse_init_list()
                else:
                    init_expr = self._parse_assignment_expr()

            end_span = init_expr.span if init_expr else self._peek(-1).span
            results.append(
                VarDecl(
                    type_ref=var_type,
                    name=name_tok.value,
                    dims=dims,
                    assoc_key=assoc_key,
                    post_dims=post_dims,
                    init=init_expr,
                    span=start_tok.span.merge(end_span),
                )
            )

            if self._at(TokenKind.COMMA):
                self._advance()
                continue
            break

        self._expect(TokenKind.SEMI, msg="Expected `;` after variable declaration.")
        return results

    def _parse_struct_decl_and_vars(self, alignment: Optional[int]) -> List[Union[VarDecl, StructDecl, EnumDecl]]:
        kw = self._advance()  # 'struct'
        tag_name: Optional[str] = None
        if self._peek().kind == TokenKind.IDENT:
            tag_name = self._advance().value

        self._expect(TokenKind.LBRACE, msg="Expected `{` to open struct definition.")
        fields: List[StructField] = []
        while not self._at(TokenKind.EOF) and not self._at(TokenKind.RBRACE):
            if self._at(TokenKind.SEMI):
                self._advance()
                continue
            f_decls = self._parse_declaration(is_global=False)
            for fd in f_decls:
                if isinstance(fd, VarDecl):
                    if fd.assoc_key is not None:
                        self.diags.error(
                            "E3031",
                            f"Associative array field `{fd.name}` is not allowed inside a `struct`.",
                            fd.span,
                            vector_code="1002",
                        )
                    if fd.init is not None:
                        self.diags.error(
                            "E3032",
                            f"Struct member `{fd.name}` cannot have a default initializer inside the `struct` definition.",
                            fd.span,
                            vector_code="1002",
                        )
                    fields.append(StructField(type_ref=fd.type_ref, name=fd.name, dims=fd.dims, span=fd.span))
        rbrace = self._expect(TokenKind.RBRACE, msg="Expected `}` to close struct definition.")
        if not fields:
            self.diags.error(
                "E3033",
                f"Empty `struct {tag_name or ''}` definition is not allowed in CAPL (must have at least one field).",
                kw.span.merge(rbrace.span),
                vector_code="1002",
            )
        sdecl = StructDecl(name=tag_name, fields=fields, alignment=alignment, span=kw.span.merge(rbrace.span))

        results: List[Union[VarDecl, StructDecl, EnumDecl]] = []
        if tag_name is not None:
            results.append(sdecl)

        # Optional inline variable declarators: `struct { int a; } myVar;` or `struct S { int a; } s1, s2;`
        if self._peek().kind == TokenKind.IDENT:
            tref = TypeRef(name="struct", tag_name=tag_name, inline_struct=sdecl, span=sdecl.span)
            while True:
                name_tok = self._expect(TokenKind.IDENT)
                dims, assoc_key, post_dims = self._parse_declarator_brackets()
                init_expr: Optional[Expr] = None
                if self._at(TokenKind.EQ):
                    self._advance()
                    init_expr = self._parse_init_list() if self._at(TokenKind.LBRACE) else self._parse_assignment_expr()
                results.append(
                    VarDecl(
                        type_ref=tref, name=name_tok.value, dims=dims,
                        assoc_key=assoc_key, post_dims=post_dims, init=init_expr,
                        span=kw.span.merge(self._peek(-1).span),
                    )
                )
                if self._at(TokenKind.COMMA):
                    self._advance()
                else:
                    break
            self._expect(TokenKind.SEMI, msg="Expected `;` after struct variable declaration.")
        elif self._at(TokenKind.SEMI):
            self._advance()
        # Note: CAPL allows omitting trailing `;` after `struct Name { ... }` (just like `enum`)!

        return results

    def _parse_enum_decl_and_vars(self) -> List[Union[VarDecl, StructDecl, EnumDecl]]:
        kw = self._advance()  # 'enum'
        tag_name: Optional[str] = None
        if self._peek().kind == TokenKind.IDENT:
            tag_name = self._advance().value

        self._expect(TokenKind.LBRACE, msg="Expected `{` to open enum definition.")
        items: List[EnumItem] = []
        while not self._at(TokenKind.EOF) and not self._at(TokenKind.RBRACE):
            item_tok = self._expect(TokenKind.IDENT, msg="Expected enum enumerator identifier.")
            if item_tok.kind != TokenKind.IDENT:
                while not self._at(TokenKind.EOF) and not self._at(TokenKind.COMMA) and not self._at(TokenKind.RBRACE):
                    self._advance()
                if self._at(TokenKind.COMMA):
                    self._advance()
                continue
            val_expr: Optional[Expr] = None
            if self._at(TokenKind.EQ):
                self._advance()
                val_expr = self._parse_conditional_expr()
            end_sp = val_expr.span if val_expr else item_tok.span
            items.append(EnumItem(name=item_tok.value, value=val_expr, span=item_tok.span.merge(end_sp)))
            if self._at(TokenKind.COMMA):
                self._advance()
            else:
                break
        rbrace = self._expect(TokenKind.RBRACE, msg="Expected `}` to close enum definition.")
        if not items:
            self.diags.error(
                "E3033",
                f"Empty `enum {tag_name or ''}` definition is not allowed in CAPL (must have at least one enumerator).",
                kw.span.merge(rbrace.span),
                vector_code="1002",
            )
        edecl = EnumDecl(name=tag_name, items=items, span=kw.span.merge(rbrace.span))

        results: List[Union[VarDecl, StructDecl, EnumDecl]] = [edecl]

        if self._peek().kind == TokenKind.IDENT:
            tref = TypeRef(name="enum", tag_name=tag_name, inline_enum=edecl, span=edecl.span)
            while True:
                name_tok = self._expect(TokenKind.IDENT)
                dims, assoc_key, post_dims = self._parse_declarator_brackets()
                init_expr: Optional[Expr] = None
                if self._at(TokenKind.EQ):
                    self._advance()
                    init_expr = self._parse_init_list() if self._at(TokenKind.LBRACE) else self._parse_assignment_expr()
                results.append(
                    VarDecl(
                        type_ref=tref, name=name_tok.value, dims=dims,
                        assoc_key=assoc_key, post_dims=post_dims, init=init_expr,
                        span=kw.span.merge(self._peek(-1).span),
                    )
                )
                if self._at(TokenKind.COMMA):
                    self._advance()
                else:
                    break
            self._expect(TokenKind.SEMI, msg="Expected `;` after enum variable declaration.")
        elif self._at(TokenKind.SEMI):
            self._advance()
        # Trailing `;` after `enum Name { ... }` is optional in CAPL (verified in real CANoe .cin files)!

        return results

    def _parse_type_ref(self, allow_obj_spec: bool = True) -> TypeRef:
        start_tok = self._peek()
        is_const = False
        is_stack = False

        while True:
            if self._at_kw("const"):
                is_const = True
                self._advance()
            elif self._at_kw("stack"):
                is_stack = True
                self._advance()
            elif self._peek().kind == TokenKind.KEYWORD and self._peek().value in ("static", "unsigned", "signed", "volatile", "register"):
                self._check_forbidden_keyword(self._peek())
                self._advance()
            else:
                break

        tok = self._peek()

        # Check C stdint / bool / string hallucinated types
        if tok.kind == TokenKind.IDENT and tok.value in C_STDINT_SUGGESTIONS:
            bad = self._advance()
            sugg = C_STDINT_SUGGESTIONS[bad.value]
            self.diags.error(
                "E2009",
                f"`{bad.value}` is not a built-in CAPL type.",
                bad.span,
                hint=f"Use CAPL type `{sugg}` instead.",
                vector_code="1002",
            )
            # Map to closest CAPL type for continued type checking
            fallback_map = {
                "uint8_t": "byte", "int8_t": "int", "uint16_t": "word", "int16_t": "int",
                "uint32_t": "dword", "int32_t": "long", "uint64_t": "qword", "int64_t": "int64",
                "size_t": "dword", "ssize_t": "long", "bool": "int", "boolean": "int",
                "string": "char",
            }
            return TypeRef(
                name=fallback_map.get(bad.value, "long"),
                is_const=is_const,
                is_stack=is_stack,
                span=start_tok.span.merge(bad.span),
            )

        if self._at_kw("struct") or self._at_kw("enum"):
            kind_kw = self._advance().value
            tag_tok = self._expect(TokenKind.IDENT, msg=f"Expected `{kind_kw}` tag name.")
            return TypeRef(
                name=kind_kw,
                tag_name=tag_tok.value,
                is_const=is_const,
                is_stack=is_stack,
                span=start_tok.span.merge(tag_tok.span),
            )

        if tok.kind == TokenKind.KEYWORD and (tok.value in SCALAR_TYPES or tok.value in OBJECT_TYPES):
            type_tok = self._advance()
            obj_spec: Optional[str] = None
            if allow_obj_spec and type_tok.value in SPECIFIER_OBJECT_TYPES:
                obj_spec = self._try_parse_object_specifier(type_tok.value)
            return TypeRef(
                name=type_tok.value,
                obj_specifier=obj_spec,
                is_const=is_const,
                is_stack=is_stack,
                span=start_tok.span.merge(self._peek(-1).span),
            )

        # Fallback: maybe user wrote a struct/enum tag name without `struct`/`enum`, e.g. `MyStruct x;`
        bad_tok = self._advance()
        return TypeRef(
            name=bad_tok.value,
            is_const=is_const,
            is_stack=is_stack,
            span=start_tok.span.merge(bad_tok.span),
        )

    def _try_parse_object_specifier(self, obj_type: str) -> Optional[str]:
        """Parse CAPL object specifier between object keyword and variable name.

        Examples:
          `message 0x100 msg;` -> specifier '0x100'
          `message 0x12345678x msg;` -> specifier '0x12345678x'
          `message * msg;` -> specifier '*'
          `message CAN1.0x100 msg;` -> specifier 'CAN1.0x100'
          `message CAN1::EngineData msg;` -> specifier 'CAN1::EngineData'
          `message EngineData msg;` -> specifier 'EngineData'
          `diagRequest ECU.SessionControl req;` -> specifier 'ECU.SessionControl'
          `diagRequest ECU::SessionControl req;` -> specifier 'ECU::SessionControl'
          `diagRequest * req;` -> specifier '*'
          `sysvarInt * sv;` -> specifier '*'
          `message msg;` (no specifier!) -> returns None
        """
        t = self._peek()

        # Wildcard `*`: `message * m;` / `diagRequest * req;`
        if t.kind == TokenKind.STAR:
            self._advance()
            return "*"

        # Numeric ID: `message 0x100 m;` or `message 0x100x m;`
        if t.kind in (TokenKind.INT_LIT, TokenKind.EXT_ID_LIT):
            return self._advance().value

        # Qualified or named specifier: must be followed by the variable name (IDENT)
        # Look ahead across `ident (. | ::) (ident | int | ext_id | *)` chains
        if t.kind == TokenKind.IDENT or (t.kind == TokenKind.KEYWORD and t.value in ("sysvar",)):
            saved = self.pos
            parts: List[str] = [self._advance().value]
            while self._peek().kind in (TokenKind.DOT, TokenKind.COLONCOLON):
                sep = self._advance().value
                nxt = self._peek()
                if nxt.kind in (TokenKind.IDENT, TokenKind.INT_LIT, TokenKind.EXT_ID_LIT, TokenKind.STAR, TokenKind.KEYWORD):
                    parts.append(sep)
                    parts.append(self._advance().value)
                else:
                    break
            # After the specifier, the variable name MUST follow (IDENT or & IDENT)
            after = self._peek()
            if after.kind == TokenKind.IDENT or (after.kind == TokenKind.AMP and self._peek(1).kind == TokenKind.IDENT):
                return "".join(parts)
            # Otherwise the identifier we consumed was actually the variable name itself!
            self.pos = saved
            return None

        return None

    def _parse_declarator_brackets(self) -> Tuple[List[Optional[Expr]], Optional[TypeRef], List[Optional[Expr]]]:
        """Parse `[size]`, `[]`, or associative `[keyType]` (with optional trailing `[size]`)."""
        dims: List[Optional[Expr]] = []
        assoc_key: Optional[TypeRef] = None
        post_dims: List[Optional[Expr]] = []

        while self._at(TokenKind.LBRACKET):
            self._advance()
            if self._at(TokenKind.RBRACKET):
                self._advance()
                if assoc_key is None:
                    dims.append(None)
                else:
                    post_dims.append(None)
                continue

            # Check for associative array key type: `[long]`, `[int64]`, `[float]`, `[double]`, `[char[]]`, `[enum E]`
            if assoc_key is None and self._is_assoc_key_start():
                key_type = self._parse_type_ref(allow_obj_spec=False)
                if key_type.name == "char" and self._at(TokenKind.LBRACKET) and self._peek(1).kind == TokenKind.RBRACKET:
                    self._advance()
                    self._advance()
                    key_type.prefix_dims.append(None)
                self._expect(TokenKind.RBRACKET, msg="Expected `]` after associative array key type.")
                assoc_key = key_type
                continue

            size_expr = self._parse_expr()
            self._expect(TokenKind.RBRACKET, msg="Expected `]` after array size expression.")
            if assoc_key is None:
                dims.append(size_expr)
            else:
                post_dims.append(size_expr)

        return dims, assoc_key, post_dims

    def _is_assoc_key_start(self) -> bool:
        tok = self._peek()
        if tok.kind == TokenKind.KEYWORD and (tok.value in SCALAR_TYPES or tok.value == "enum"):
            return True
        return False

    # ---------- Statements ----------

    def _parse_block(self) -> BlockStmt:
        lbrace = self._expect(TokenKind.LBRACE)
        stmts: List[Stmt] = []
        seen_exec_stmt = False

        while not self._at(TokenKind.EOF) and not self._at(TokenKind.RBRACE):
            if self._at(TokenKind.PREPROC):
                t = self._advance()
                validate_preproc_token(t, inside_includes=False, diags=self.diags)
                continue

            # Check if this starts a local variable/struct/enum declaration
            if self._looks_like_local_decl():
                decl_start = self._peek().span
                decls = self._parse_declaration(is_global=False)
                if decls:
                    if seen_exec_stmt:
                        first = decls[0]
                        name = getattr(first, "name", "")
                        self.diags.error(
                            "E3010",
                            f"Local declaration `{name}` appears after an executable statement; CAPL enforces C89 declaration order.",
                            decl_start,
                            hint="Move all local variable declarations to the top of the enclosing `{ ... }` block.",
                            vector_code="1002",
                        )
                    stmts.append(VarDeclStmt(decls=decls, span=decl_start.merge(self._peek(-1).span)))
                continue

            stmt = self._parse_stmt()
            if stmt is not None:
                if not isinstance(stmt, ExprStmt) or stmt.expr is not None:
                    seen_exec_stmt = True
                stmts.append(stmt)

        rbrace = self._expect(TokenKind.RBRACE, msg="Expected `}` to close block.")
        return BlockStmt(stmts=stmts, span=lbrace.span.merge(rbrace.span))

    def _looks_like_local_decl(self) -> bool:
        tok = self._peek()
        if tok.kind == TokenKind.KEYWORD:
            if tok.value in SCALAR_TYPES or tok.value in OBJECT_TYPES:
                # Guard against `this` or cast? No, statement starting with scalar/object keyword is always decl
                # EXCEPT `signal` / `message` shouldn't be called as functions, and `char`/`int` can't start an expr
                return True
            if tok.value in ("const", "stack", "struct", "enum", "_align", "static", "unsigned", "signed", "short", "typedef", "union", "auto"):
                return True
        if tok.kind == TokenKind.IDENT and tok.value in C_STDINT_SUGGESTIONS:
            nxt = self._peek(1)
            if nxt.kind in (TokenKind.IDENT, TokenKind.STAR):
                return True
        return False

    def _parse_stmt(self) -> Optional[Stmt]:
        tok = self._peek()

        if tok.kind == TokenKind.SEMI:
            self._advance()
            return ExprStmt(expr=None, span=tok.span)

        if tok.kind == TokenKind.LBRACE:
            return self._parse_block()

        if self._at_kw("if"):
            return self._parse_if_stmt()

        if self._at_kw("while"):
            return self._parse_while_stmt()

        if self._at_kw("do"):
            return self._parse_do_while_stmt()

        if self._at_kw("for"):
            return self._parse_for_stmt()

        if self._at_kw("switch"):
            return self._parse_switch_stmt()

        if self._at_kw("return"):
            kw = self._advance()
            val: Optional[Expr] = None
            if not self._at(TokenKind.SEMI):
                val = self._parse_expr()
            semi = self._expect(TokenKind.SEMI, msg="Expected `;` after `return` statement.")
            return ReturnStmt(value=val, span=kw.span.merge(semi.span))

        if self._at_kw("break"):
            kw = self._advance()
            semi = self._expect(TokenKind.SEMI, msg="Expected `;` after `break`.")
            return BreakStmt(span=kw.span.merge(semi.span))

        if self._at_kw("continue"):
            kw = self._advance()
            semi = self._expect(TokenKind.SEMI, msg="Expected `;` after `continue`.")
            return ContinueStmt(span=kw.span.merge(semi.span))

        if self._check_forbidden_keyword(tok):
            self._sync_statement()
            return None

        # Catch C-style `label:` for `goto`
        if tok.kind == TokenKind.IDENT and self._peek(1).kind == TokenKind.COLON:
            self.diags.error(
                "E2005",
                f"Label `{tok.value}:` is not supported in CAPL (CAPL has no `goto`).",
                tok.span,
                vector_code="1002",
            )
            self._advance()
            self._advance()
            return self._parse_stmt()

        # Expression statement
        expr = self._parse_expr()
        semi = self._expect(TokenKind.SEMI, msg="Expected `;` after expression statement.")
        return ExprStmt(expr=expr, span=expr.span.merge(semi.span))

    def _parse_if_stmt(self) -> IfStmt:
        kw = self._advance()  # 'if'
        self._expect(TokenKind.LPAREN, msg="Expected `(` after `if`.")
        cond = self._parse_expr()
        self._expect(TokenKind.RPAREN, msg="Expected `)` after `if` condition.")
        then_branch = self._parse_stmt() or ExprStmt(None, kw.span)
        else_branch: Optional[Stmt] = None
        if self._at_kw("else"):
            self._advance()
            else_branch = self._parse_stmt()
        end_sp = else_branch.span if else_branch else then_branch.span
        return IfStmt(cond=cond, then_branch=then_branch, else_branch=else_branch, span=kw.span.merge(end_sp))

    def _parse_while_stmt(self) -> WhileStmt:
        kw = self._advance()  # 'while'
        self._expect(TokenKind.LPAREN, msg="Expected `(` after `while`.")
        cond = self._parse_expr()
        self._expect(TokenKind.RPAREN, msg="Expected `)` after `while` condition.")
        body = self._parse_stmt() or ExprStmt(None, kw.span)
        return WhileStmt(cond=cond, body=body, span=kw.span.merge(body.span))

    def _parse_do_while_stmt(self) -> DoWhileStmt:
        kw = self._advance()  # 'do'
        body = self._parse_stmt() or ExprStmt(None, kw.span)
        self._expect(TokenKind.KEYWORD, "while", msg="Expected `while` after `do` body.")
        self._expect(TokenKind.LPAREN, msg="Expected `(` after `while`.")
        cond = self._parse_expr()
        self._expect(TokenKind.RPAREN, msg="Expected `)` after `do-while` condition.")
        semi = self._expect(TokenKind.SEMI, msg="Expected `;` after `do-while` statement.")
        return DoWhileStmt(body=body, cond=cond, span=kw.span.merge(semi.span))

    def _parse_for_stmt(self) -> Union[ForStmt, RangeForStmt]:
        kw = self._advance()  # 'for'
        self._expect(TokenKind.LPAREN, msg="Expected `(` after `for`.")

        # Check for CAPL associative range-for:
        #   `for (long k : map)` or `for (char[] k : map)` or `for (enum E k : map)`
        if self._looks_like_range_for():
            var_type = self._parse_type_ref(allow_obj_spec=False)
            is_char_arr = False
            if var_type.name == "char" and self._at(TokenKind.LBRACKET) and self._peek(1).kind == TokenKind.RBRACKET:
                self._advance()
                self._advance()
                is_char_arr = True
            name_tok = self._expect(TokenKind.IDENT, msg="Expected loop variable name in range-based `for`.")
            self._expect(TokenKind.COLON)
            iterable = self._parse_expr()
            self._expect(TokenKind.RPAREN)
            body = self._parse_stmt() or ExprStmt(None, kw.span)
            return RangeForStmt(
                var_type=var_type,
                var_name=name_tok.value,
                var_is_char_array=is_char_arr,
                iterable=iterable,
                body=body,
                span=kw.span.merge(body.span),
            )

        # Standard C-style `for (init; cond; step)`
        init: Optional[Union[Expr, VarDeclStmt]] = None
        if not self._at(TokenKind.SEMI):
            if self._looks_like_local_decl():
                decl_span = self._peek().span
                if not self.allow_c99_for:
                    self.diags.error(
                        "E3011",
                        "Inline variable declaration inside `for (...)` is not allowed in CAPL.",
                        decl_span,
                        hint="Declare the loop variable at the top of the enclosing block (e.g., `int i;` before `for (i = 0; ...)`).",
                        vector_code="1002",
                    )
                decls = self._parse_declaration(is_global=False)  # consumes trailing `;`
                init = VarDeclStmt(decls=decls, span=decl_span.merge(self._peek(-1).span))
            else:
                init = self._parse_expr()
                self._expect(TokenKind.SEMI, msg="Expected `;` after `for` initializer.")
        else:
            self._advance()  # consume `;`

        cond: Optional[Expr] = None
        if not self._at(TokenKind.SEMI):
            cond = self._parse_expr()
        self._expect(TokenKind.SEMI, msg="Expected `;` after `for` condition.")

        step: Optional[Expr] = None
        if not self._at(TokenKind.RPAREN):
            step = self._parse_expr()
        self._expect(TokenKind.RPAREN, msg="Expected `)` after `for` clauses.")

        body = self._parse_stmt() or ExprStmt(None, kw.span)
        return ForStmt(init=init, cond=cond, step=step, body=body, span=kw.span.merge(body.span))

    def _looks_like_range_for(self) -> bool:
        """Lookahead for `for (<type> [[]] <ident> : <expr>)`."""
        if not self._is_type_start():
            return False
        idx = 0
        if self._at_kw("const", idx) or self._at_kw("stack", idx):
            idx += 1
        if self._at_kw("enum", idx) or self._at_kw("struct", idx):
            idx += 2
        else:
            idx += 1
        # Optional `[]` for `char[]`
        if self._peek(idx).kind == TokenKind.LBRACKET and self._peek(idx + 1).kind == TokenKind.RBRACKET:
            idx += 2
        if self._peek(idx).kind == TokenKind.IDENT and self._peek(idx + 1).kind == TokenKind.COLON:
            return True
        return False

    def _parse_switch_stmt(self) -> SwitchStmt:
        kw = self._advance()  # 'switch'
        self._expect(TokenKind.LPAREN, msg="Expected `(` after `switch`.")
        expr = self._parse_expr()
        self._expect(TokenKind.RPAREN, msg="Expected `)` after `switch` expression.")
        self._expect(TokenKind.LBRACE, msg="Expected `{` to start `switch` body.")

        cases: List[CaseClause] = []
        while not self._at(TokenKind.EOF) and not self._at(TokenKind.RBRACE):
            if self._at_kw("case"):
                c_tok = self._advance()
                val = self._parse_conditional_expr()
                self._expect(TokenKind.COLON, msg="Expected `:` after `case` value.")
                c_stmts: List[Stmt] = []
                while (
                    not self._at(TokenKind.EOF)
                    and not self._at(TokenKind.RBRACE)
                    and not self._at_kw("case")
                    and not self._at_kw("default")
                ):
                    st = self._parse_stmt()
                    if st is not None:
                        c_stmts.append(st)
                cases.append(CaseClause(value=val, stmts=c_stmts, span=c_tok.span.merge(self._peek(-1).span)))
            elif self._at_kw("default"):
                d_tok = self._advance()
                self._expect(TokenKind.COLON, msg="Expected `:` after `default`.")
                d_stmts: List[Stmt] = []
                while (
                    not self._at(TokenKind.EOF)
                    and not self._at(TokenKind.RBRACE)
                    and not self._at_kw("case")
                    and not self._at_kw("default")
                ):
                    st = self._parse_stmt()
                    if st is not None:
                        d_stmts.append(st)
                cases.append(CaseClause(value=None, stmts=d_stmts, span=d_tok.span.merge(self._peek(-1).span)))
            else:
                bad = self._peek()
                self.diags.error(
                    "E3002",
                    f"Expected `case` or `default` inside `switch`, found `{bad.value}`.",
                    bad.span,
                    vector_code="1002",
                )
                self._sync_statement()

        rbrace = self._expect(TokenKind.RBRACE, msg="Expected `}` to close `switch`.")
        return SwitchStmt(expr=expr, cases=cases, span=kw.span.merge(rbrace.span))

    # ---------- Expressions (Operator Precedence Climbing) ----------

    def _parse_expr(self) -> Expr:
        first = self._parse_assignment_expr()
        if not self._at(TokenKind.COMMA):
            return first
        exprs = [first]
        while self._at(TokenKind.COMMA):
            self._advance()
            exprs.append(self._parse_assignment_expr())
        return CommaExpr(exprs=exprs, span=first.span.merge(exprs[-1].span))

    def _parse_assignment_expr(self) -> Expr:
        left = self._parse_conditional_expr()
        if self._peek().kind in ASSIGN_OPS:
            op = self._advance().value
            right = self._parse_assignment_expr()
            return AssignExpr(op=op, target=left, value=right, span=left.span.merge(right.span))
        return left

    def _parse_conditional_expr(self) -> Expr:
        cond = self._parse_logical_or()
        if self._at(TokenKind.QUESTION):
            self._advance()
            then_e = self._parse_expr()
            self._expect(TokenKind.COLON, msg="Expected `:` in ternary `? :` expression.")
            else_e = self._parse_conditional_expr()
            return TernaryExpr(cond=cond, then_expr=then_e, else_expr=else_e, span=cond.span.merge(else_e.span))
        return cond

    def _parse_logical_or(self) -> Expr:
        left = self._parse_logical_and()
        while self._at(TokenKind.PIPEPIPE):
            op = self._advance().value
            right = self._parse_logical_and()
            left = BinaryExpr(op=op, left=left, right=right, span=left.span.merge(right.span))
        return left

    def _parse_logical_and(self) -> Expr:
        left = self._parse_bit_or()
        while self._at(TokenKind.AMPAMP):
            op = self._advance().value
            right = self._parse_bit_or()
            left = BinaryExpr(op=op, left=left, right=right, span=left.span.merge(right.span))
        return left

    def _parse_bit_or(self) -> Expr:
        left = self._parse_bit_xor()
        while self._at(TokenKind.PIPE):
            op = self._advance().value
            right = self._parse_bit_xor()
            left = BinaryExpr(op=op, left=left, right=right, span=left.span.merge(right.span))
        return left

    def _parse_bit_xor(self) -> Expr:
        left = self._parse_bit_and()
        while self._at(TokenKind.CARET):
            op = self._advance().value
            right = self._parse_bit_and()
            left = BinaryExpr(op=op, left=left, right=right, span=left.span.merge(right.span))
        return left

    def _parse_bit_and(self) -> Expr:
        left = self._parse_equality()
        while self._at(TokenKind.AMP):
            op = self._advance().value
            right = self._parse_equality()
            left = BinaryExpr(op=op, left=left, right=right, span=left.span.merge(right.span))
        return left

    def _parse_equality(self) -> Expr:
        left = self._parse_relational()
        while self._peek().kind in (TokenKind.EQEQ, TokenKind.BANGEQ):
            op = self._advance().value
            right = self._parse_relational()
            left = BinaryExpr(op=op, left=left, right=right, span=left.span.merge(right.span))
        return left

    def _parse_relational(self) -> Expr:
        left = self._parse_shift()
        while self._peek().kind in (TokenKind.LT, TokenKind.GT, TokenKind.LE, TokenKind.GE):
            op = self._advance().value
            right = self._parse_shift()
            left = BinaryExpr(op=op, left=left, right=right, span=left.span.merge(right.span))
        return left

    def _parse_shift(self) -> Expr:
        left = self._parse_additive()
        while self._peek().kind in (TokenKind.LSHIFT, TokenKind.RSHIFT):
            op = self._advance().value
            right = self._parse_additive()
            left = BinaryExpr(op=op, left=left, right=right, span=left.span.merge(right.span))
        return left

    def _parse_additive(self) -> Expr:
        left = self._parse_multiplicative()
        while self._peek().kind in (TokenKind.PLUS, TokenKind.MINUS):
            op = self._advance().value
            right = self._parse_multiplicative()
            left = BinaryExpr(op=op, left=left, right=right, span=left.span.merge(right.span))
        return left

    def _parse_multiplicative(self) -> Expr:
        left = self._parse_cast_or_unary()
        while self._peek().kind in (TokenKind.STAR, TokenKind.SLASH, TokenKind.PERCENT):
            op = self._advance().value
            right = self._parse_cast_or_unary()
            left = BinaryExpr(op=op, left=left, right=right, span=left.span.merge(right.span))
        return left

    def _looks_like_cast(self) -> bool:
        """True if `(` begins a C/CAPL type cast like `(int)x`, `(dword)x`, `(enum Verdict)x`."""
        if not self._at(TokenKind.LPAREN):
            return False
        t1 = self._peek(1)
        if t1.kind == TokenKind.KEYWORD and t1.value in SCALAR_TYPES:
            return self._peek(2).kind == TokenKind.RPAREN
        if t1.kind == TokenKind.KEYWORD and t1.value in ("enum", "struct"):
            return self._peek(2).kind == TokenKind.IDENT and self._peek(3).kind == TokenKind.RPAREN
        if t1.kind == TokenKind.IDENT and t1.value in C_STDINT_SUGGESTIONS:
            return self._peek(2).kind == TokenKind.RPAREN
        return False

    def _parse_cast_or_unary(self) -> Expr:
        # Type cast `(type) expr`
        if self._looks_like_cast():
            lp = self._advance()
            tref = self._parse_type_ref(allow_obj_spec=False)
            self._expect(TokenKind.RPAREN)
            inner = self._parse_cast_or_unary()
            return CastExpr(type_ref=tref, expr=inner, span=lp.span.merge(inner.span))

        tok = self._peek()

        # Forbidden `sizeof(...)`
        if self._at_kw("sizeof"):
            kw = self._advance()
            self.diags.error(
                "E2007",
                "CAPL does not support C's `sizeof` operator.",
                kw.span,
                hint="Use `elcount(array)` for array element count or `__size_of(struct Type)` for struct size in bytes.",
                vector_code="1002",
            )
            if self._at(TokenKind.LPAREN):
                self._advance()
                if self._is_type_start():
                    self._parse_type_ref(allow_obj_spec=False)
                else:
                    self._parse_expr()
                self._expect(TokenKind.RPAREN)
            else:
                self._parse_cast_or_unary()
            return IntLiteral(raw="0", value=0, is_extended_id=False, span=kw.span)

        # CAPL `@` system variable / envVar access: `@sysvar::NS::Var`, `@NS::Var`, `@this`
        if tok.kind == TokenKind.AT:
            at_tok = self._advance()
            target = self._parse_postfix()
            return SysVarAccessExpr(target=target, span=at_tok.span.merge(target.span))

        # CAPL `$` signal access: `$Signal`, `$Msg::Sig`, `$Sig.raw`
        if tok.kind == TokenKind.DOLLAR:
            dol_tok = self._advance()
            target = self._parse_postfix()
            return SignalAccessExpr(target=target, span=dol_tok.span.merge(target.span))

        # Unary operators
        if tok.kind in (TokenKind.PLUS, TokenKind.MINUS, TokenKind.BANG, TokenKind.TILDE, TokenKind.PLUSPLUS, TokenKind.MINUSMINUS):
            op_tok = self._advance()
            operand = self._parse_cast_or_unary()
            return UnaryExpr(op=op_tok.value, operand=operand, is_postfix=False, span=op_tok.span.merge(operand.span))

        # Illegal pointer dereference `*expr`
        if tok.kind == TokenKind.STAR:
            op_tok = self._advance()
            operand = self._parse_cast_or_unary()
            self.diags.error(
                "E3020",
                "CAPL does not support pointer dereferencing (`*ptr`).",
                op_tok.span.merge(operand.span),
                hint="CAPL has no pointers; access variables or array elements directly.",
                vector_code="1002",
            )
            return UnaryExpr(op="*", operand=operand, is_postfix=False, span=op_tok.span.merge(operand.span))

        # Illegal C address-of `&expr` (in CAPL, ref params are passed WITHOUT `&` at call site!)
        if tok.kind == TokenKind.AMP:
            op_tok = self._advance()
            operand = self._parse_cast_or_unary()
            self.diags.error(
                "E3021",
                "CAPL does not support the unary address-of operator `&` in expressions.",
                op_tok.span.merge(operand.span),
                hint="When calling a function with a reference parameter (`void f(int& x)`), pass the variable directly as `f(myVar)` without `&`.",
                vector_code="1002",
            )
            return UnaryExpr(op="&", operand=operand, is_postfix=False, span=op_tok.span.merge(operand.span))

        return self._parse_postfix()

    def _parse_postfix(self) -> Expr:
        expr = self._parse_primary()

        while True:
            tok = self._peek()

            # Function / method call `expr(args...)`
            if tok.kind == TokenKind.LPAREN:
                self._advance()
                args: List[Expr] = []
                callee_name = expr.name if isinstance(expr, IdentExpr) else ""
                is_type_intrinsic = callee_name in TYPE_INTRINSIC_CALLS

                if not self._at(TokenKind.RPAREN):
                    while True:
                        if is_type_intrinsic and len(args) == 0 and self._is_type_start():
                            tref = self._parse_type_ref(allow_obj_spec=False)
                            args.append(TypeArgExpr(type_ref=tref, span=tref.span))
                        else:
                            args.append(self._parse_assignment_expr())
                        if self._at(TokenKind.COMMA):
                            self._advance()
                        else:
                            break
                rp = self._expect(TokenKind.RPAREN, msg="Expected `)` after argument list.")
                expr = CallExpr(callee=expr, args=args, span=expr.span.merge(rp.span))
                continue

            # Indexing `expr[idx]`
            if tok.kind == TokenKind.LBRACKET:
                self._advance()
                idx = self._parse_expr()
                rb = self._expect(TokenKind.RBRACKET, msg="Expected `]` after index expression.")
                expr = IndexExpr(target=expr, index=idx, span=expr.span.merge(rb.span))
                continue

            # Member access `expr.member` (note: member can be a keyword like `byte`, `word`, `dword`, `qword`, `long`, `int`, `char`!)
            if tok.kind == TokenKind.DOT:
                self._advance()
                mem = self._peek()
                if mem.kind in (TokenKind.IDENT, TokenKind.KEYWORD):
                    self._advance()
                    expr = MemberExpr(target=expr, member=mem.value, is_arrow=False, span=expr.span.merge(mem.span))
                else:
                    self.diags.error(
                        "E3002",
                        f"Expected member name after `.`, found `{mem.value or mem.kind.value}`.",
                        mem.span,
                        vector_code="1002",
                    )
                    break
                continue

            # Illegal pointer arrow `expr->member`
            if tok.kind == TokenKind.ARROW:
                arrow = self._advance()
                mem = self._peek()
                mem_name = mem.value if mem.kind in (TokenKind.IDENT, TokenKind.KEYWORD) else "<missing>"
                if mem.kind in (TokenKind.IDENT, TokenKind.KEYWORD):
                    self._advance()
                self.diags.error(
                    "E2002",
                    f"CAPL does not support pointer arrow operator `->{mem_name}`.",
                    arrow.span.merge(mem.span),
                    hint=f"CAPL has no pointers; use dot notation `.{mem_name}` instead.",
                    vector_code="1002",
                )
                expr = MemberExpr(target=expr, member=mem_name, is_arrow=True, span=expr.span.merge(mem.span))
                continue

            # Postfix `++` / `--`
            if tok.kind in (TokenKind.PLUSPLUS, TokenKind.MINUSMINUS):
                op_tok = self._advance()
                expr = UnaryExpr(op=op_tok.value, operand=expr, is_postfix=True, span=expr.span.merge(op_tok.span))
                continue

            break

        return expr

    def _parse_primary(self) -> Expr:
        tok = self._peek()

        if tok.kind in (TokenKind.INT_LIT, TokenKind.EXT_ID_LIT):
            self._advance()
            val, is_ext = _parse_int_value(tok.value)
            return IntLiteral(raw=tok.value, value=val, is_extended_id=is_ext or tok.kind == TokenKind.EXT_ID_LIT, span=tok.span)

        if tok.kind == TokenKind.FLOAT_LIT:
            self._advance()
            return FloatLiteral(raw=tok.value, value=_parse_float_value(tok.value), span=tok.span)

        if tok.kind == TokenKind.CHAR_LIT:
            self._advance()
            return CharLiteral(raw=tok.value, value=_parse_char_value(tok.value), span=tok.span)

        if tok.kind == TokenKind.STRING_LIT:
            first = self._advance()
            parts = [_unescape_string(first.value)]
            end_sp = first.span
            # Adjacent C/CAPL string literal concatenation `"a" "b"`
            while self._at(TokenKind.STRING_LIT):
                nxt = self._advance()
                parts.append(_unescape_string(nxt.value))
                end_sp = nxt.span
            return StringLiteral(raw=first.value, value="".join(parts), span=first.span.merge(end_sp))

        if tok.kind == TokenKind.CODE_MACRO:
            self._advance()
            return CodeMacroExpr(name=tok.value, span=tok.span)

        if self._at_kw("this"):
            self._advance()
            return ThisExpr(span=tok.span)

        if tok.kind == TokenKind.LPAREN:
            self._advance()
            inner = self._parse_expr()
            self._expect(TokenKind.RPAREN, msg="Expected `)` to close parenthesized expression.")
            return inner

        # Identifier or `sysvar::...` or `Enum::Member` scoped identifier
        if tok.kind == TokenKind.IDENT or (tok.kind == TokenKind.KEYWORD and tok.value in ("sysvar", "envVar", "signal", "message")):
            first = self._advance()
            if self._at(TokenKind.COLONCOLON):
                parts = [first.value]
                end_sp = first.span
                while self._at(TokenKind.COLONCOLON):
                    self._advance()
                    nxt = self._peek()
                    if nxt.kind in (TokenKind.IDENT, TokenKind.KEYWORD, TokenKind.STAR):
                        self._advance()
                        parts.append(nxt.value)
                        end_sp = nxt.span
                    else:
                        self.diags.error(
                            "E3002",
                            f"Expected identifier after `::`, found `{nxt.value or nxt.kind.value}`.",
                            nxt.span,
                            vector_code="1002",
                        )
                        break
                return ScopedIdentExpr(parts=parts, span=first.span.merge(end_sp))
            return IdentExpr(name=first.value, span=first.span)

        # Error recovery for unexpected token in expression
        if self._check_forbidden_keyword(tok):
            self._advance()
            return IntLiteral(raw="0", value=0, is_extended_id=False, span=tok.span)

        self.diags.error(
            "E3003",
            f"Expected expression, found `{tok.value or tok.kind.value}`.",
            tok.span,
            vector_code="1003",
        )
        if tok.kind != TokenKind.EOF and tok.kind not in (TokenKind.SEMI, TokenKind.RPAREN, TokenKind.RBRACE, TokenKind.RBRACKET):
            self._advance()
        return IntLiteral(raw="0", value=0, is_extended_id=False, span=tok.span)

    def _parse_init_list(self) -> InitListExpr:
        """Parse `{ 1, 2, 3 }` or CAPL message initializer `{ dlc = 8, byte(0) = 0xAA, FDF = 1 }`."""
        lb = self._expect(TokenKind.LBRACE)
        items: List[Tuple[Optional[Expr], Expr]] = []

        while not self._at(TokenKind.EOF) and not self._at(TokenKind.RBRACE):
            if self._at(TokenKind.LBRACE):
                val = self._parse_init_list()
                items.append((None, val))
            elif (
                self._peek().kind == TokenKind.KEYWORD
                and self._peek().value in ("byte", "word", "dword", "qword", "long", "int", "char", "int64")
                and self._peek(1).kind == TokenKind.LPAREN
            ):
                # CAPL message initializer designator: `byte(0) = 0xAA`, `dword(0) = 0x12345678`
                kw = self._advance()
                self._expect(TokenKind.LPAREN)
                idx_expr = self._parse_expr()
                rp = self._expect(TokenKind.RPAREN)
                self._expect(TokenKind.EQ, msg=f"Expected `=` after `{kw.value}(...)` in message initializer.")
                val_expr = self._parse_assignment_expr()
                des = CallExpr(callee=IdentExpr(kw.value, kw.span), args=[idx_expr], span=kw.span.merge(rp.span))
                items.append((des, val_expr))
            else:
                # Check for CAPL message designated initializer: `dlc = 8`, `FDF = 1`
                item_expr = self._parse_assignment_expr()
                if isinstance(item_expr, AssignExpr) and item_expr.op == "=":
                    items.append((item_expr.target, item_expr.value))
                else:
                    items.append((None, item_expr))
            if self._at(TokenKind.COMMA):
                self._advance()
            else:
                break

        rb = self._expect(TokenKind.RBRACE, msg="Expected `}` to close initializer list.")
        return InitListExpr(items=items, span=lb.span.merge(rb.span))
