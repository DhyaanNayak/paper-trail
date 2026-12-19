"""``calc``: arithmetic on ``Decimal`` through an AST whitelist. Never ``eval``.

Allowed: numeric literals, ``+ - * / **`` (fractional exponents too), unary ``+ -``, parentheses,
``round abs min max sqrt``, names the caller passes in (fact results) and ``#n`` references (``refs``: the caller's
earlier tool outputs, 1-based, at full precision). Everything else (other names, attributes, other calls, subscripts,
strings, comments) is refused.

Bounds: exponent magnitude <= ``MAX_EXPONENT`` (so ``10**10**10`` is refused before it is computed); results beyond
the context exponent range (``Emax`` 999) overflow and are refused, so nothing hangs or exhausts memory.
"""

from __future__ import annotations

import ast
import decimal
import re
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal

MAX_EXPRESSION_CHARS = 500
MAX_EXPONENT = 64
MAX_ROUND_DIGITS = 12
PRECISION = 50
_CONTEXT = decimal.Context(
    prec=PRECISION, Emax=999, Emin=-999, rounding=decimal.ROUND_HALF_UP,
    traps=[decimal.InvalidOperation, decimal.DivisionByZero, decimal.Overflow],
)

_BINARY: dict[type, Callable[[Decimal, Decimal], Decimal]] = {
    ast.Add: _CONTEXT.add, ast.Sub: _CONTEXT.subtract, ast.Mult: _CONTEXT.multiply, ast.Div: _CONTEXT.divide,
}


class CalcError(ValueError):
    """The expression is outside the whitelist or cannot be evaluated."""


_REF = re.compile(r"#(\d+)")


def reference_numbers(expression: str) -> list[int]:
    """The ``n`` of every ``#n`` in the expression, in order of appearance."""
    return [int(n) for n in _REF.findall(expression)]


def references_to_names(expression: str) -> str:
    """``#n`` -> a plain name (``_ref{n}``), so the expression parses as Python; spaces keep ``5#1`` a syntax error."""
    return _REF.sub(lambda m: f" _ref{m.group(1)} ", expression)


def calc(expression: str, names: Mapping[str, Decimal] | None = None, refs: Sequence[Decimal] = ()) -> Decimal:
    """``refs[n - 1]`` is the value of ``#n``."""
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise CalcError(f"expression longer than {MAX_EXPRESSION_CHARS} characters")
    all_names = dict(names or {})
    for n in reference_numbers(expression):
        if not 1 <= n <= len(refs):
            raise CalcError(f"unknown reference #{n}: {len(refs)} successful tool results so far")
        all_names[f"_ref{n}"] = refs[n - 1]
    source = references_to_names(expression).strip()
    if "#" in source:
        raise CalcError("'#' must be followed by a result number, e.g. #1")
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as e:
        raise CalcError(f"syntax error: {e.msg}") from e
    try:
        return _Evaluator(source, all_names).visit(tree.body)
    except decimal.DecimalException as e:
        raise CalcError(f"arithmetic error: {type(e).__name__}") from e


class _Evaluator:
    def __init__(self, source: str, names: Mapping[str, Decimal]):
        self.source, self.names = source, names

    def visit(self, node: ast.expr) -> Decimal:
        match node:
            case ast.Constant(value=bool()):
                raise CalcError("booleans are not allowed")
            case ast.Constant(value=int() | float()):
                text = ast.get_source_segment(self.source, node) or ""
                try:
                    return Decimal(text)  # source text, so no binary-float rounding
                except decimal.InvalidOperation as e:
                    raise CalcError(f"unsupported number literal {text!r}") from e
            case ast.Name(id=name):
                if name not in self.names:
                    raise CalcError(f"unknown name {name!r}")
                return Decimal(self.names[name])
            case ast.UnaryOp(op=ast.USub(), operand=operand):
                return _CONTEXT.minus(self.visit(operand))
            case ast.UnaryOp(op=ast.UAdd(), operand=operand):
                return _CONTEXT.plus(self.visit(operand))
            case ast.BinOp(op=ast.Pow(), left=left, right=right):
                return self._pow(self.visit(left), self.visit(right))
            case ast.BinOp(op=op, left=left, right=right) if type(op) in _BINARY:
                return _BINARY[type(op)](self.visit(left), self.visit(right))
            case ast.Call(func=ast.Name(id=fn), args=args, keywords=[]) if fn in _FUNCTIONS:
                values = [self.visit(a) for a in args]
                try:
                    return _FUNCTIONS[fn](*values)
                except TypeError as e:
                    raise CalcError(f"{fn}: wrong number of arguments") from e
        raise CalcError(f"{type(node).__name__} is not allowed")

    @staticmethod
    def _pow(base: Decimal, exp: Decimal) -> Decimal:
        if abs(exp) > MAX_EXPONENT:
            raise CalcError(f"exponent magnitude must be <= {MAX_EXPONENT}")
        if base < 0 and exp != exp.to_integral_value():
            raise CalcError("negative base with a non-integer exponent has no real result")
        result = _CONTEXT.power(base, exp)
        if not result.is_finite():
            raise CalcError("result is not finite (zero to a negative power)")
        return result


def _round(x: Decimal, digits: Decimal = Decimal(0)) -> Decimal:
    if digits != digits.to_integral_value() or abs(digits) > MAX_ROUND_DIGITS:
        raise CalcError(f"round digits must be an integer with magnitude <= {MAX_ROUND_DIGITS}")
    return _CONTEXT.quantize(x, Decimal(1).scaleb(-int(digits)))


def _sqrt(x: Decimal) -> Decimal:
    if x < 0:
        raise CalcError("sqrt of a negative number has no real result")
    return _CONTEXT.sqrt(x)


def _abs(x: Decimal) -> Decimal:
    return _CONTEXT.abs(x)


def _min(first: Decimal, *rest: Decimal) -> Decimal:
    return min(first, *rest)


def _max(first: Decimal, *rest: Decimal) -> Decimal:
    return max(first, *rest)


_FUNCTIONS: dict[str, Callable[..., Decimal]] = {"round": _round, "abs": _abs, "min": _min, "max": _max, "sqrt": _sqrt}
