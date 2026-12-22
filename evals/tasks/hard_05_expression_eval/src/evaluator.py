"""Recursive-descent arithmetic expression evaluator."""

from __future__ import annotations

from src.tokenizer import Token, tokenize


class _Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _consume(self) -> Token:
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def parse(self) -> float:
        if not self._tokens:
            raise ValueError("Empty expression")
        value = self._parse_add()
        if self._peek() is not None:
            raise ValueError(f"Unexpected trailing token: {self._peek()!r}")
        return value

    def _parse_add(self) -> float:
        value = self._parse_mul()
        while (tok := self._peek()) is not None and tok.kind in {"+", "-"}:
            self._consume()
            rhs = self._parse_mul()
            value = value + rhs if tok.kind == "+" else value - rhs
        return value

    def _parse_mul(self) -> float:
        value = self._parse_power()
        while (tok := self._peek()) is not None and tok.kind in {"*", "/"}:
            self._consume()
            rhs = self._parse_power()
            value = value * rhs if tok.kind == "*" else value / rhs
        return value

    def _parse_power(self) -> float:
        base = self._parse_unary()
        while (tok := self._peek()) is not None and tok.kind == "POW":
            self._consume()
            exponent = self._parse_unary()
            base = base**exponent
        return base

    def _parse_unary(self) -> float:
        tok = self._peek()
        if tok is not None and tok.kind in {"+", "-"}:
            self._consume()
            operand = self._parse_unary()
            return operand if tok.kind == "+" else -operand
        return self._parse_primary()

    def _parse_primary(self) -> float:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of expression")
        if tok.kind == "NUMBER":
            self._consume()
            return float(tok.value)
        if tok.kind == "(":
            self._consume()
            value = self._parse_add()
            closing = self._peek()
            if closing is None or closing.kind != ")":
                raise ValueError("Missing closing parenthesis")
            self._consume()
            return value
        raise ValueError(f"Unexpected token: {tok!r}")


def evaluate(expr: str) -> float:
    """Evaluate an arithmetic expression matching Python operator precedence."""
    return _Parser(tokenize(expr)).parse()
