"""Lexer for Vector CAPL (.can / .cin)."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from .diagnostics import DiagnosticBag, Span
from .tokens import CAPL_KEYWORDS, FORBIDDEN_C_KEYWORDS, Token, TokenKind


ENCODING_RE = re.compile(r"/\*@!Encoding\s*:\s*([A-Za-z0-9_\-]+)\s*\*/")

TWO_CHAR_OPS = {
    "::": TokenKind.COLONCOLON,
    "++": TokenKind.PLUSPLUS,
    "--": TokenKind.MINUSMINUS,
    "+=": TokenKind.PLUSEQ,
    "-=": TokenKind.MINUSEQ,
    "*=": TokenKind.STAREQ,
    "/=": TokenKind.SLASHEQ,
    "%=": TokenKind.PERCENTEQ,
    "&=": TokenKind.AMPEQ,
    "|=": TokenKind.PIPEEQ,
    "^=": TokenKind.CARETEQ,
    "==": TokenKind.EQEQ,
    "!=": TokenKind.BANGEQ,
    "<=": TokenKind.LE,
    ">=": TokenKind.GE,
    "&&": TokenKind.AMPAMP,
    "||": TokenKind.PIPEPIPE,
    "<<": TokenKind.LSHIFT,
    ">>": TokenKind.RSHIFT,
    "->": TokenKind.ARROW,
}

SINGLE_CHAR_OPS = {
    "(": TokenKind.LPAREN,
    ")": TokenKind.RPAREN,
    "{": TokenKind.LBRACE,
    "}": TokenKind.RBRACE,
    "[": TokenKind.LBRACKET,
    "]": TokenKind.RBRACKET,
    ";": TokenKind.SEMI,
    ",": TokenKind.COMMA,
    ":": TokenKind.COLON,
    ".": TokenKind.DOT,
    "?": TokenKind.QUESTION,
    "@": TokenKind.AT,
    "$": TokenKind.DOLLAR,
    "+": TokenKind.PLUS,
    "-": TokenKind.MINUS,
    "*": TokenKind.STAR,
    "/": TokenKind.SLASH,
    "%": TokenKind.PERCENT,
    "=": TokenKind.EQ,
    "<": TokenKind.LT,
    ">": TokenKind.GT,
    "&": TokenKind.AMP,
    "|": TokenKind.PIPE,
    "^": TokenKind.CARET,
    "~": TokenKind.TILDE,
    "!": TokenKind.BANG,
}

VALID_INT_SUFFIXES = {"", "u", "l", "ul", "lu", "ll", "ull", "llu", "i64", "ui64"}
VALID_FLOAT_SUFFIXES = {"", "f", "l"}


def extract_encoding(raw_bytes: bytes) -> Tuple[Optional[str], str]:
    """Inspect leading bytes for `/*@!Encoding:...*/` and decode accordingly."""
    head = raw_bytes[:200].decode("ascii", errors="ignore")
    m = ENCODING_RE.search(head)
    enc_label = m.group(1) if m else None
    codepage_map = {
        "65001": "utf-8",
        "utf-8": "utf-8",
        "utf8": "utf-8",
        "1252": "cp1252",
        "1250": "cp1250",
        "1251": "cp1251",
        "936": "gbk",
        "932": "cp932",
        "949": "cp949",
        "950": "cp950",
    }
    if enc_label:
        py_enc = codepage_map.get(enc_label.lower(), "utf-8")
        try:
            return enc_label, raw_bytes.decode(py_enc)
        except (LookupError, UnicodeDecodeError):
            pass
    for enc in ("utf-8-sig", "utf-8", "cp1252", "gbk", "latin-1"):
        try:
            return enc_label, raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return enc_label, raw_bytes.decode("latin-1", errors="replace")


class Lexer:
    """Tokenizer for CAPL source text."""

    def __init__(self, source: str, filename: str, diags: DiagnosticBag) -> None:
        self.src = source
        self.filename = filename
        self.diags = diags
        self.n = len(source)
        self.pos = 0
        self.line = 1
        self.col = 1

    def _peek(self, offset: int = 0) -> str:
        idx = self.pos + offset
        return self.src[idx] if 0 <= idx < self.n else ""

    def _advance(self) -> str:
        ch = self.src[self.pos]
        self.pos += 1
        if ch == "\n":
            self.line += 1
            self.col = 1
        else:
            self.col += 1
        return ch

    def _make_span(self, sl: int, sc: int, el: Optional[int] = None, ec: Optional[int] = None) -> Span:
        return Span(
            file=self.filename,
            line=sl,
            col=sc,
            end_line=el if el is not None else self.line,
            end_col=ec if ec is not None else self.col,
        )

    def tokenize(self) -> List[Token]:
        tokens: List[Token] = []
        while self.pos < self.n:
            ch = self._peek()

            # Whitespace
            if ch in " \t\r\n\f\v":
                self._advance()
                continue

            sl, sc = self.line, self.col

            # Comments
            if ch == "/" and self._peek(1) == "/":
                while self.pos < self.n and self._peek() != "\n":
                    self._advance()
                continue

            if ch == "/" and self._peek(1) == "*":
                self._advance()
                self._advance()
                closed = False
                while self.pos < self.n:
                    if self._peek() == "*" and self._peek(1) == "/":
                        self._advance()
                        self._advance()
                        closed = True
                        break
                    self._advance()
                if not closed:
                    self.diags.error(
                        "E1010",
                        "Unterminated block comment `/* ...`.",
                        self._make_span(sl, sc),
                        vector_code="1002",
                    )
                continue

            if ch == "*" and self._peek(1) == "/":
                self._advance()
                self._advance()
                self.diags.error(
                    "E1011",
                    "Unexpected stray comment terminator `*/`.",
                    self._make_span(sl, sc),
                    vector_code="1002",
                )
                continue

            # Preprocessor directives (#include, #pragma, #define, ...)
            if ch == "#":
                tokens.append(self._lex_preproc(sl, sc))
                continue

            # CAPL code macros like %NODE_NAME%, %FILE_NAME%, %BUS_NAME%
            if ch == "%" and self._peek(1).isalpha():
                m = re.match(r"%([A-Z_][A-Z0-9_]*)%", self.src[self.pos :])
                if m:
                    raw = m.group(0)
                    for _ in raw:
                        self._advance()
                    tokens.append(Token(TokenKind.CODE_MACRO, raw, self._make_span(sl, sc)))
                    continue

            # String literal
            if ch == '"':
                tokens.append(self._lex_string(sl, sc))
                continue

            # Char literal
            if ch == "'":
                tokens.append(self._lex_char(sl, sc))
                continue

            # Numbers
            if ch.isdigit() or (ch == "." and self._peek(1).isdigit()):
                tokens.append(self._lex_number(sl, sc))
                continue

            # Identifiers and keywords
            if ch.isalpha() or ch == "_":
                tokens.append(self._lex_ident(sl, sc))
                continue

            # 3-char operators
            three = self.src[self.pos : self.pos + 3]
            if three == "<<=":
                for _ in range(3):
                    self._advance()
                tokens.append(Token(TokenKind.LSHIFTEQ, three, self._make_span(sl, sc)))
                continue
            if three == ">>=":
                for _ in range(3):
                    self._advance()
                tokens.append(Token(TokenKind.RSHIFTEQ, three, self._make_span(sl, sc)))
                continue

            # 2-char operators
            two = self.src[self.pos : self.pos + 2]
            if two in TWO_CHAR_OPS:
                self._advance()
                self._advance()
                tokens.append(Token(TWO_CHAR_OPS[two], two, self._make_span(sl, sc)))
                continue

            # 1-char operators / delimiters
            if ch in SINGLE_CHAR_OPS:
                self._advance()
                tokens.append(Token(SINGLE_CHAR_OPS[ch], ch, self._make_span(sl, sc)))
                continue

            # Unknown character
            bad = self._advance()
            self.diags.error(
                "E1015",
                f"Unexpected character {bad!r} in CAPL source.",
                self._make_span(sl, sc),
                vector_code="1002",
            )

        tokens.append(Token(TokenKind.EOF, "", self._make_span(self.line, self.col, self.line, self.col)))
        return tokens

    def _lex_preproc(self, sl: int, sc: int) -> Token:
        """Lex a `#directive ...` line (handling line continuations and single-line `includes { #include "..." }`)."""
        buf = [self._advance()]  # '#'
        in_str = False
        while self.pos < self.n:
            c = self._peek()
            if c == "\n":
                break
            if c == '"' and (not buf or buf[-1] != "\\"):
                in_str = not in_str
            if not in_str:
                if c == "}":
                    break
                if c == "/" and self._peek(1) == "/":
                    break
                if c == "/" and self._peek(1) == "*":
                    break
            if c == "\\" and self._peek(1) in ("\n", "\r"):
                buf.append(self._advance())
                if self._peek() == "\r":
                    buf.append(self._advance())
                if self._peek() == "\n":
                    buf.append(self._advance())
                continue
            buf.append(self._advance())
        return Token(TokenKind.PREPROC, "".join(buf).strip(), self._make_span(sl, sc))

    def _lex_string(self, sl: int, sc: int) -> Token:
        buf = [self._advance()]  # opening "
        closed = False
        while self.pos < self.n:
            c = self._peek()
            if c == "\n":
                break
            if c == "\\":
                buf.append(self._advance())
                if self.pos < self.n and self._peek() != "\n":
                    buf.append(self._advance())
                continue
            if c == '"':
                buf.append(self._advance())
                closed = True
                break
            buf.append(self._advance())
        if not closed:
            self.diags.error(
                "E1014",
                "Unterminated string literal.",
                self._make_span(sl, sc),
                vector_code="1002",
            )
        return Token(TokenKind.STRING_LIT, "".join(buf), self._make_span(sl, sc))

    def _lex_char(self, sl: int, sc: int) -> Token:
        buf = [self._advance()]  # opening '
        closed = False
        inner_len = 0
        while self.pos < self.n:
            c = self._peek()
            if c == "\n":
                break
            if c == "\\":
                buf.append(self._advance())
                if self.pos < self.n and self._peek() != "\n":
                    esc = self._advance()
                    buf.append(esc)
                    # Consume hex/octal escape digits if any
                    if esc in ("x", "X"):
                        while self._peek() and self._peek() in "0123456789abcdefABCDEF":
                            buf.append(self._advance())
                    elif esc in "01234567":
                        for _ in range(2):
                            if self._peek() and self._peek() in "01234567":
                                buf.append(self._advance())
                inner_len += 1
                continue
            if c == "'":
                buf.append(self._advance())
                closed = True
                break
            buf.append(self._advance())
            inner_len += 1
        span = self._make_span(sl, sc)
        if not closed:
            self.diags.error("E1013", "Unterminated character literal.", span, vector_code="1002")
        elif inner_len == 0:
            self.diags.error("E1013", "Empty character literal `''`.", span, vector_code="1002")
        elif inner_len > 1:
            self.diags.error(
                "E1013",
                f"Multi-character literal {''.join(buf)} is invalid; use double quotes for strings.",
                span,
                vector_code="1002",
            )
        return Token(TokenKind.CHAR_LIT, "".join(buf), span)

    def _lex_number(self, sl: int, sc: int) -> Token:
        buf: List[str] = []
        is_float = False
        is_hex = False
        is_bin = False

        if self._peek() == "0" and self._peek(1) in ("x", "X"):
            is_hex = True
            buf.append(self._advance())
            buf.append(self._advance())
            digits = 0
            while self._peek() and (self._peek() in "0123456789abcdefABCDEF_"):
                if self._peek() != "_":
                    digits += 1
                buf.append(self._advance())
            if digits == 0:
                self.diags.error(
                    "E1012",
                    f"Invalid hexadecimal literal `{''.join(buf)}`.",
                    self._make_span(sl, sc),
                    vector_code="1002",
                )
            # Check for CAPL extended CAN ID suffix `x` or `X`, e.g. 0x12345678x
            if self._peek() in ("x", "X") and not (self._peek(1).isalnum() or self._peek(1) == "_"):
                buf.append(self._advance())
                return Token(TokenKind.EXT_ID_LIT, "".join(buf), self._make_span(sl, sc))
        elif self._peek() == "0" and self._peek(1) in ("b", "B"):
            is_bin = True
            buf.append(self._advance())
            buf.append(self._advance())
            digits = 0
            while self._peek() in ("0", "1", "_"):
                if self._peek() != "_":
                    digits += 1
                buf.append(self._advance())
            if digits == 0:
                self.diags.error(
                    "E1012",
                    f"Invalid binary literal `{''.join(buf)}`.",
                    self._make_span(sl, sc),
                    vector_code="1002",
                )
        else:
            while self._peek().isdigit():
                buf.append(self._advance())
            if self._peek() == "." and self._peek(1) != ".":
                is_float = True
                buf.append(self._advance())
                while self._peek().isdigit():
                    buf.append(self._advance())
            if self._peek() in ("e", "E"):
                is_float = True
                buf.append(self._advance())
                if self._peek() in ("+", "-"):
                    buf.append(self._advance())
                exp_digits = 0
                while self._peek().isdigit():
                    exp_digits += 1
                    buf.append(self._advance())
                if exp_digits == 0:
                    self.diags.error(
                        "E1012",
                        f"Malformed floating-point exponent in `{''.join(buf)}`.",
                        self._make_span(sl, sc),
                        vector_code="1002",
                    )

        # Optional suffix (or CAPL extended decimal CAN ID like `100x`)
        suffix_buf: List[str] = []
        while self._peek() and (self._peek().isalnum() or self._peek() == "_"):
            suffix_buf.append(self._advance())
        suffix = "".join(suffix_buf)
        full = "".join(buf) + suffix
        span = self._make_span(sl, sc)

        if not is_float and not is_hex and not is_bin and suffix in ("x", "X"):
            return Token(TokenKind.EXT_ID_LIT, full, span)

        if is_float:
            if suffix.lower() not in VALID_FLOAT_SUFFIXES:
                self.diags.error(
                    "E1012",
                    f"Invalid floating-point suffix `{suffix}` in `{full}`.",
                    span,
                    vector_code="1002",
                )
            return Token(TokenKind.FLOAT_LIT, full, span)
        else:
            if not is_hex and not is_bin:
                raw_digits = "".join(buf)
                if len(raw_digits) > 1 and raw_digits.startswith("0") and any(c in "89" for c in raw_digits):
                    self.diags.error(
                        "E1012",
                        f"Invalid octal integer literal `{full}` (digits `8` and `9` are not allowed in base-8 literals).",
                        span,
                        hint=f"Remove leading zero if decimal `{raw_digits.lstrip('0') or '0'}` was intended.",
                        vector_code="1002",
                    )
            if suffix.lower() not in VALID_INT_SUFFIXES:
                self.diags.error(
                    "E1012",
                    f"Invalid integer literal suffix `{suffix}` in `{full}`.",
                    span,
                    vector_code="1002",
                )
            return Token(TokenKind.INT_LIT, full, span)

    def _lex_ident(self, sl: int, sc: int) -> Token:
        buf: List[str] = []
        while self._peek() and (self._peek().isalnum() or self._peek() == "_"):
            buf.append(self._advance())
        word = "".join(buf)
        span = self._make_span(sl, sc)
        if word in CAPL_KEYWORDS or word in FORBIDDEN_C_KEYWORDS:
            return Token(TokenKind.KEYWORD, word, span)
        return Token(TokenKind.IDENT, word, span)
