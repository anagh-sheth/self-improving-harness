"""Interpret submitted expressions over bounded integers without executing Python code."""

import ast
import operator

MAX_VALUE = 10**15
BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
}
COMPARE = {
    ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
    ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne,
}
FUNCTIONS = {"abs": (abs, 1), "min": (min, 2), "max": (max, 2)}
GRAMMAR = (
    "Integer Python expressions: input names, integer literals, + - * // %, "
    "comparisons (< <= > >= == !=), x if condition else y, abs(x), min(x,y), max(x,y). "
    "// rounds toward negative infinity. No statements, attributes, or other calls."
)


class ExpressionError(ValueError):
    pass


def compile_expression(source, names):
    if not isinstance(source, str) or not 1 <= len(source) <= 512:
        raise ExpressionError("expression must contain 1 to 512 characters")
    try:
        tree = ast.parse(source.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ExpressionError("invalid expression syntax") from exc
    if sum(1 for _ in ast.walk(tree)) > 96:
        raise ExpressionError("expression is too complex")

    def compile_node(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            value = bounded(node.value)
            return lambda _: value
        if isinstance(node, ast.Name) and node.id in names:
            return lambda values: values[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            operand = compile_node(node.operand)
            return lambda values: -operand(values)
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            operation = BINARY[type(node.op)]
            left, right = compile_node(node.left), compile_node(node.right)
            return lambda values: bounded(operation(left(values), right(values)))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARE:
            operation = COMPARE[type(node.ops[0])]
            left, right = compile_node(node.left), compile_node(node.comparators[0])
            return lambda values: int(operation(left(values), right(values)))
        if isinstance(node, ast.IfExp):
            test, yes, no = map(compile_node, (node.test, node.body, node.orelse))
            return lambda values: yes(values) if test(values) else no(values)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            entry = FUNCTIONS.get(node.func.id)
            if entry and len(node.args) == entry[1]:
                function, _ = entry
                args = [compile_node(arg) for arg in node.args]
                return lambda values: function(*(arg(values) for arg in args))
        raise ExpressionError(f"unsupported expression element: {type(node).__name__}")

    program = compile_node(tree)

    def execute(values):
        try:
            return bounded(program(values))
        except ZeroDivisionError as exc:
            raise ExpressionError("division or modulo by zero") from exc

    return execute


def bounded(value):
    if abs(value) > MAX_VALUE:
        raise ExpressionError("intermediate value exceeds integer bound")
    return value
