
import ast
import math
import operator
from collections.abc import Callable

_MAX_EXPRESSION_LENGTH = 256
_MAX_AST_NODES = 64
_MAX_INTEGER_BITS = 256
_MAX_ABS_EXPONENT = 100
_BINARY_OPERATORS: dict[type[ast.operator], Callable[[int | float, int | float], int | float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[int | float], int | float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _validate_number(value: object) -> int | float:
    if type(value) not in (int, float):
        raise ValueError("Only real numeric arithmetic is supported.")
    if isinstance(value, int) and value.bit_length() > _MAX_INTEGER_BITS:
        raise ValueError("The calculation result is too large.")
    if isinstance(value, float) and (
        not math.isfinite(value) or abs(value) > 1e100
    ):
        raise ValueError("The calculation result is outside the supported range.")
    return value


def _evaluate(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant):
        return _validate_number(node.value)
    if isinstance(node, ast.UnaryOp):
        operation = _UNARY_OPERATORS.get(type(node.op))
        if operation is None:
            raise ValueError("Unsupported arithmetic operator.")
        return _validate_number(operation(_evaluate(node.operand)))
    if isinstance(node, ast.BinOp):
        operation = _BINARY_OPERATORS.get(type(node.op))
        if operation is None:
            raise ValueError("Unsupported arithmetic operator.")
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_ABS_EXPONENT:
            raise ValueError("The exponent is outside the supported range.")
        return _validate_number(operation(left, right))
    raise ValueError("Only arithmetic expressions are supported.")


def calculate(expression: str) -> dict[str, int | float | str]:
    if not isinstance(expression, str):
        raise ValueError("Expression must be text.")

    expression = expression.strip()
    if not expression or len(expression) > _MAX_EXPRESSION_LENGTH:
        raise ValueError("Expression must contain between 1 and 256 characters.")

    try:
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > _MAX_AST_NODES:
            raise ValueError("Expression contains too many operations.")
        result = _evaluate(tree)
    except ZeroDivisionError as exc:
        raise ValueError("Cannot divide by zero.") from exc
    except (SyntaxError, OverflowError, RecursionError) as exc:
        raise ValueError("Invalid mathematical expression.") from exc

    return {"expression": expression, "result": result}
