"""A safe calculator: only numbers, + - * / ** %, brackets and a few functions. No names, no attributes, no eval()."""
import ast
import math
import operator
import re

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "round": round, "abs": abs, "min": min, "max": max}
MAX_BITS = 4000                      # about 1,200 digits: far beyond any shop sum, and still instant to compute
_TOO_BIG = "The number is too large."


def calculate(expression: str) -> float:
    if len(expression) > 200:
        raise ValueError("Expression too long.")
    expression = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s*", lambda m: "(" + m.group(1) + "/100)*", expression)  # "15% of 80" -> (15/100)*80
    expression = expression.replace("£", "")
    if not re.search(r"\b(min|max|round)\s*\(", expression):              # there a comma separates two arguments
        expression = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", expression)     # 1,200 -> 1200
    tree = ast.parse(expression.strip(), mode="eval")

    def bounded(value):
        if isinstance(value, int) and value.bit_length() > MAX_BITS:
            raise ValueError(_TOO_BIG)
        return value

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(right) > 100:
                    raise ValueError("Exponent too large.")
                if isinstance(left, int) and left.bit_length() * abs(right) > MAX_BITS:   # (9**100)**100 and deeper
                    raise ValueError(_TOO_BIG)
            return bounded(_BIN[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
            return _UN[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
            args = [ev(a) for a in node.args]
            if node.func.id == "round" and len(args) > 1 and not (isinstance(args[1], int) and abs(args[1]) <= 12):
                raise ValueError("Round to at most 12 places.")      # round(5, -3000000) computes 10**3000000
            return _FUNCS[node.func.id](*args)
        raise ValueError("Only simple arithmetic is allowed.")
    return ev(tree)
