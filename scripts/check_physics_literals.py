"""Fail when SU(2) production code types a physics constant by hand.

Coefficients of the SU(2) route come from generated tables (``*.inc``) whose
generators derive them, see ``docs/developer/theory.md``.
In the scoped sources this check rejects

- square roots (``sqrt``, ``sqrtf``, ``sqrtl``, ``std::sqrt``) whose argument is
  a numeric literal or a constant expression of numeric literals (any spelling:
  ``2``, ``2U``, ``2.0f``, ``3.0 / 4``), the ``<cmath>`` and ``<numbers>``
  irrational constants, and decimal floating literals with six or more
  significant digits, unless the line carries
  ``// physics-literal: <test or derivation>``;
- every other floating-point literal (decimal or hexadecimal, any spelling,
  digit separator or suffix, such as ``.5``, ``5e-1``, ``2.``, ``0x1p-1``,
  ``0.5f``, ``0.5'0``) whose value is not 0 or 1, and a unary minus applied to a
  floating literal of value 1 (also when whitespace, newlines or comments
  separate them), unless the line carries ``// numeric-literal: <reason>``
  (tolerance, heuristic, sizing, unit, identity) or
  ``// physics-literal: <test or derivation>``.

The scan runs on C++ tokens, not on text: comments, string literals (with
escapes and encoding prefixes), raw strings and character literals are lexed as
such, so neither a ``//`` inside a string nor annotation text inside a string
changes what is checked. An annotation counts only inside a comment token, on a
line of the flagged construct, or alone in the comment block directly above it
(no blank line between), so a statement that the formatter wraps keeps its
justification.

Integer literals used as coefficient factors or signs (``2 * x``, ``x / 2``,
``? 1 : -1``) cannot be told apart from indices, sizes and quantum-number
arithmetic by a lexical check, so they are not linted. They are covered by the
inventory in docs/developer/theory.md §5 ("Rational constants and signs"): every
such physics factor is read from a generated table or is a cited closed form
with a generated-reference test.
"""

from __future__ import annotations

import re
import subprocess
import sys
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SCOPE = (
    re.compile(r"^src/dmrg/hamiltonian/"),
    re.compile(r"^src/dmrg/contraction/"),
    re.compile(r"^src/dmrg/measurement/su2"),
    re.compile(r"^src/dmrg/measurement/orb_q_info"),
    re.compile(r"^src/dmrg/backend/cuda/"),
    re.compile(r"^src/dmrg/symmetry/"),
    re.compile(r"^src/dmrg/tensor/reduced_tensor\.cpp$"),
    re.compile(r"^src/dmrg/tensor/su2_two_site_tiles\.cpp$"),
)
SOURCE_SUFFIXES = (".cpp", ".hpp", ".h")

PHYSICS = re.compile(r"physics-literal:\s*\S")
NUMERIC = re.compile(r"numeric-literal:\s*\S")

# --------------------------------------------------------------------------- lexer
# Phase-2 line splices (backslash-newline) are honoured inside comments and
# string literals, where they change token extent. Alternatives are tried in
# order; the first that matches at the current position wins.
_ENCODING = r"(?:u8|[uUL])?"
TOKEN = re.compile(
    r"(?P<space>\s+)"
    r"|(?P<line_comment>//(?:\\\r?\n|[^\n])*)"
    r"|(?P<block_comment>/\*[\s\S]*?(?:\*/|\Z))"
    rf'|(?P<raw_string>{_ENCODING}R"(?P<delim>[^()\\\s"]{{0,16}})\([\s\S]*?\)(?P=delim)")'
    rf'|(?P<string>{_ENCODING}"(?:\\(?:\r?\n|.)|[^"\\\n])*"?)'
    rf"|(?P<char>{_ENCODING}'(?:\\(?:\r?\n|.)|[^'\\\n])*'?)"
    # pp-number: [.]digit followed by digits, identifier characters, '.', a
    # sign after an exponent letter, or a digit separator before a digit/letter.
    r"|(?P<number>\.?[0-9](?:[eEpP][-+]|'[0-9A-Za-z_]|[0-9A-Za-z_.])*)"
    r"|(?P<ident>[A-Za-z_$][A-Za-z0-9_$]*)"
    r"|(?P<punct>->\*?|\+\+|--|<=>|<<=?|>>=?|[-+*/%&|^!=<>]=|&&|\|\||::|\.\.\.|\.\*|.)"
)

FLOAT_SUFFIX = r"(?:[fFlL]|f16|f32|f64|f128|F16|F32|F64|F128|bf16|BF16)?"
INT_SUFFIX = r"(?:[uU](?:ll|LL|[lLzZ])?|(?:ll|LL|[lLzZ])[uU]?)?"
UDL_SUFFIX = r"(?:_[A-Za-z0-9_]*)?"
DECIMAL_FLOAT = re.compile(
    rf"(?P<body>(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?|[0-9]+[eE][-+]?[0-9]+)"
    rf"(?:{FLOAT_SUFFIX}|{UDL_SUFFIX})"
)
HEX_FLOAT = re.compile(
    rf"(?P<body>0[xX](?:[0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)[pP][-+]?[0-9]+)"
    rf"(?:{FLOAT_SUFFIX}|{UDL_SUFFIX})"
)
INTEGER = re.compile(rf"(?P<body>0[xX][0-9a-fA-F]+|0[bB][01]+|[0-9]+)(?:{INT_SUFFIX}|{UDL_SUFFIX})")


@dataclass(frozen=True)
class Token:
    kind: str  # space-free kinds: comment, string, char, number, ident, punct
    text: str
    first_line: int
    last_line: int


@dataclass(frozen=True)
class Number:
    is_float: bool
    decimal: bool
    value: float
    mantissa: str  # decimal digits of a decimal float, '.'-free, for precision


def tokenize(text: str) -> list[Token]:
    """Lex C++ source into comment, literal, identifier and punctuator tokens."""
    newlines = [m.start() for m in re.finditer("\n", text)]
    tokens = []
    pos, end = 0, len(text)
    while pos < end:
        match = TOKEN.match(text, pos)
        assert match is not None  # the final '.' alternative matches any non-newline
        kind = match.lastgroup
        stop = match.end()
        if kind != "space":
            first = bisect_right(newlines, pos - 1) + 1
            last = bisect_right(newlines, stop - 2) + 1 if stop > pos + 1 else first
            kind = {
                "line_comment": "comment",
                "block_comment": "comment",
                "raw_string": "string",
            }.get(kind, kind)
            tokens.append(Token(kind, match.group(0), first, last))
        pos = stop
    return tokens


def parse_number(text: str) -> Number | None:
    """Classify a pp-number per the C++ literal grammar; None if it is no literal."""
    plain = text.replace("'", "")
    if match := HEX_FLOAT.fullmatch(plain):
        return Number(True, False, float.fromhex(match["body"]), "")
    if match := DECIMAL_FLOAT.fullmatch(plain):
        body = match["body"]
        mantissa = re.split(r"[eE]", body)[0].replace(".", "")
        return Number(True, True, float(body), mantissa)
    if match := INTEGER.fullmatch(plain):
        body = match["body"]
        if body[:2] in ("0x", "0X"):
            value = int(body[2:], 16)
        elif body[:2] in ("0b", "0B"):
            value = int(body[2:], 2)
        elif len(body) > 1 and body[0] == "0":
            if not all(c in "01234567" for c in body):
                return None
            value = int(body, 8)
        else:
            value = int(body)
        return Number(False, True, float(value), "")
    return None


def significant_digits(mantissa: str) -> int:
    digits = mantissa.lstrip("0").rstrip("0")
    return len(digits)


# --------------------------------------------------------------------------- rules
SQRT_FUNCTIONS = frozenset(("sqrt", "sqrtf", "sqrtl"))
CMATH_IRRATIONAL = re.compile(r"M_(?:SQRT\w*|1_SQRT\w*|2_SQRT\w*)")
NUMBERS_IRRATIONAL = re.compile(r"(?:inv_)?sqrt[0-9]\w*")
CONSTANT_EXPRESSION_PUNCT = frozenset(("(", ")", "+", "-", "*", "/"))
# A minus is unary unless it follows an operand: an identifier that is not one
# of these keywords, a literal, a closing bracket, or a postfix increment or
# decrement (a prefix one cannot precede a minus).
UNARY_KEYWORDS = frozenset(
    ("return", "case", "co_return", "co_yield", "throw", "else", "do", "sizeof")
)
CLOSING = frozenset((")", "]", "}", "++", "--"))
BUILTIN_TYPE_WORDS = frozenset(
    ("double", "float", "long", "int", "short", "signed", "unsigned", "const", "volatile")
)


def line_annotations(tokens: list[Token]) -> dict[int, tuple[bool, bool]]:
    """Map each code line to (physics, numeric) annotation flags from comment tokens."""
    comments: dict[int, list[str]] = {}
    code_lines: set[int] = set()
    for token in tokens:
        if token.kind == "comment":
            for line in range(token.first_line, token.last_line + 1):
                comments.setdefault(line, []).append(token.text)
        else:
            code_lines.update(range(token.first_line, token.last_line + 1))
    last = max(code_lines | set(comments), default=0)
    result: dict[int, tuple[bool, bool]] = {}
    carried = (False, False)  # annotation in a comment block applies to the next code line
    for line in range(1, last + 1):
        text = " ".join(comments.get(line, ()))
        flags = (PHYSICS.search(text) is not None, NUMERIC.search(text) is not None)
        if line not in code_lines:
            if any(flags):
                carried = flags
            elif line not in comments:
                carried = (False, False)
            continue
        result[line] = (flags[0] or carried[0], flags[1] or carried[1])
        carried = (False, False)
    return result


def check_text(path: str, text: str) -> list[str]:
    tokens = tokenize(text)
    annotations = line_annotations(tokens)

    def annotated(first: int, last: int) -> tuple[bool, bool]:
        flags = [annotations.get(line, (False, False)) for line in range(first, last + 1)]
        return any(f[0] for f in flags), any(f[0] or f[1] for f in flags)

    code = [token for token in tokens if token.kind != "comment"]
    failures = []
    for index, token in enumerate(code):
        if token.kind == "ident":
            failures += _check_identifier(path, code, index, annotated)
        elif token.kind == "number":
            failures += _check_number(path, code, index, annotated)
    return failures


def _check_identifier(path, code, index, annotated) -> list[str]:
    token = code[index]
    name = token.text
    reason = None
    first, last, shown = token.first_line, token.last_line, name
    if CMATH_IRRATIONAL.fullmatch(name):
        reason = "<cmath> irrational constant"
    elif (
        NUMBERS_IRRATIONAL.fullmatch(name)
        and index >= 2
        and code[index - 1].text == "::"
        and code[index - 2].text == "numbers"
    ):
        reason, shown = "<numbers> irrational constant", f"numbers::{name}"
    elif name in SQRT_FUNCTIONS and index + 1 < len(code) and code[index + 1].text == "(":
        depth, close = 0, None
        for j in range(index + 1, len(code)):
            if code[j].text == "(":
                depth += 1
            elif code[j].text == ")":
                depth -= 1
                if depth == 0:
                    close = j
                    break
        if close is None:
            return []
        argument = code[index + 2 : close]
        has_literal = any(t.kind == "number" for t in argument)
        constant = all(
            (t.kind == "number" and parse_number(t.text) is not None)
            or (t.kind == "punct" and t.text in CONSTANT_EXPRESSION_PUNCT)
            for t in argument
        )
        if has_literal and constant:
            reason = "square root of a numeric literal"
            last = code[close].last_line
            shown = name + "(" + " ".join(t.text for t in argument) + ")"
    if reason is None or annotated(first, last)[0]:
        return []
    return [f"{path}:{first}: {reason}: {shown}"]


def _c_style_cast_end(code, close: int) -> bool:
    """Whether the ``)`` at ``close`` ends a C-style cast to a builtin type, ``(double)``."""
    j = close - 1
    while j >= 0 and code[j].text in BUILTIN_TYPE_WORDS:
        j -= 1
    return j < close - 1 and j >= 0 and code[j].text == "("


def _unary_minus(code, index) -> Token | None:
    """The unary minus token applied to ``code[index]``, if any."""
    # Look through redundant parentheses around the literal: -(1.0), -((1.0)).
    start, end = index, index
    while (
        start > 0
        and end + 1 < len(code)
        and code[start - 1].text == "("
        and code[end + 1].text == ")"
    ):
        start, end = start - 1, end + 1
    if start == 0 or code[start - 1].text != "-":
        return None
    minus = code[start - 1]
    if start == 1:
        return minus
    previous = code[start - 2]
    if previous.kind in ("number", "string", "char"):
        return None
    if previous.kind == "ident":
        return minus if previous.text in UNARY_KEYWORDS else None
    if previous.text == ")" and _c_style_cast_end(code, start - 2):
        return minus
    return None if previous.text in CLOSING else minus


def _check_number(path, code, index, annotated) -> list[str]:
    token = code[index]
    number = parse_number(token.text)
    if number is None or not number.is_float:
        return []
    physics, any_annotation = annotated(token.first_line, token.last_line)
    line = token.first_line
    if number.decimal and significant_digits(number.mantissa) >= 6:
        if physics:
            return []
        return [f"{path}:{line}: hand-typed high-precision literal: {token.text}"]
    if number.value not in (0.0, 1.0):
        if any_annotation:
            return []
        return [f"{path}:{line}: unannotated floating literal: {token.text}"]
    if number.value == 1.0 and (minus := _unary_minus(code, index)) is not None:
        if annotated(minus.first_line, token.last_line)[1]:
            return []
        return [f"{path}:{line}: unannotated sign literal: -{token.text}"]
    return []


# --------------------------------------------------------------------------- driver
def scoped_files(root: Path = ROOT) -> list[str]:
    """Scoped sources that are tracked, or untracked and not ignored, and exist."""
    listed = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\0")
    return sorted(
        {
            path
            for path in listed
            if path.endswith(SOURCE_SUFFIXES)
            and any(pattern.search(path) for pattern in SCOPE)
            and (root / path).is_file()
        }
    )


def main() -> int:
    failures = []
    for path in scoped_files():
        failures += check_text(path, (ROOT / path).read_text(encoding="utf-8"))
    for failure in failures:
        print(failure)
    if failures:
        print(
            f"{len(failures)} hand-typed constant(s); take physics constants from a generated "
            "table, or justify the line with '// physics-literal: <test or derivation>' or, "
            "for a tolerance, heuristic, size, unit or identity, '// numeric-literal: <reason>'",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
