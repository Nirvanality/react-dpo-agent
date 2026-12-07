"""工具定义与安全执行：search（检索） / calculator（计算器）。"""
from __future__ import annotations

import ast
import operator as _op
from dataclasses import dataclass


@dataclass
class ToolResult:
    ok: bool
    text: str
    error: str | None = None


class Tool:
    name: str = ""
    description: str = ""

    def run(self, args: str) -> ToolResult:  # pragma: no cover - abstract
        raise NotImplementedError


class CalculatorTool(Tool):
    """白名单 ast 计算器，只允许数字与 + - * / ( )，防止任意代码执行。"""

    name = "calculator"
    description = "Evaluate an arithmetic expression."

    _BINOPS = {
        ast.Add: _op.add,
        ast.Sub: _op.sub,
        ast.Mult: _op.mul,
        ast.Div: _op.truediv,
        ast.Pow: _op.pow,
        ast.Mod: _op.mod,
    }
    _UNOPS = {ast.UAdd: _op.pos, ast.USub: _op.neg}

    def run(self, args: str) -> ToolResult:
        expr = args.strip()
        if not expr:
            return ToolResult(ok=False, text="", error="empty expression")
        try:
            node = ast.parse(expr, mode="eval")
        except SyntaxError as e:
            return ToolResult(ok=False, text="", error=f"syntax error: {e.msg}")
        try:
            value = self._eval(node.body)
        except Exception as e:  # noqa: BLE001 - 捕获除零/非法节点等
            return ToolResult(ok=False, text="", error=f"eval error: {e}")
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        return ToolResult(ok=True, text=str(value))

    def _eval(self, node: ast.AST):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in self._BINOPS:
            left = self._eval(node.left)
            right = self._eval(node.right)
            return self._BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in self._UNOPS:
            return self._UNOPS[type(node.op)](self._eval(node.operand))
        raise ValueError(f"unsupported expression node: {type(node).__name__}")


class SearchTool(Tool):
    """在单题的 HotpotQA 段落内检索，返回拼接的段落文本。"""

    name = "search"
    description = "Search the provided Wikipedia passages."

    def __init__(self, retriever):
        self.retriever = retriever

    def run(self, args: str) -> ToolResult:
        query = args.strip()
        if not query:
            return ToolResult(ok=False, text="", error="empty query")
        text = self.retriever.search(query)
        if not text.strip():
            return ToolResult(ok=False, text="", error="no passages found")
        return ToolResult(ok=True, text=text)


def build_tools(retriever) -> dict[str, Tool]:
    """返回 {tool_name: tool}，Agent 按名字查找工具。"""
    search = SearchTool(retriever)
    calc = CalculatorTool()
    return {search.name: search, calc.name: calc}
