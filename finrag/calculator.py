"""Safe evaluation of arithmetic over referenced evidence cells. The model never supplies data values."""
import ast
import math
import operator

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"abs": abs, "min": min, "max": max}


class ExpressionError(ValueError):
    pass


def evaluate(expression, values):
    """Evaluate `expression` where names such as n12 refer to cells. Returns (value, referenced names)."""
    if not isinstance(expression, str) or not 0 < len(expression) <= 600:
        raise ExpressionError("empty or oversized expression")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"not an expression: {exc.msg}") from exc
    used = []

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in values:
                raise ExpressionError(f"unknown reference {node.id}")
            if node.id not in used:
                used.append(node.id)
            return float(values[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 10:
                raise ExpressionError("exponent too large")
            return _BIN[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](walk(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS \
                and node.args and not node.keywords:
            return _FUNCS[node.func.id](*[walk(a) for a in node.args])
        raise ExpressionError(f"disallowed syntax: {type(node).__name__}")

    try:
        value = walk(tree)
    except (ZeroDivisionError, OverflowError, TypeError) as exc:
        raise ExpressionError(str(exc)) from exc
    if not used:
        raise ExpressionError("expression references no evidence")
    if isinstance(value, complex) or not math.isfinite(value):
        raise ExpressionError("result is not a finite number")
    return value, used
