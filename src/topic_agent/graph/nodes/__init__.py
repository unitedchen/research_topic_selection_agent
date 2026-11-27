"""LangGraph 节点函数：输入 state dict，返回部分更新 dict（节点不要返回 None，空更新用 ``{}``）。"""

from __future__ import annotations

from collections.abc import Callable

NodeFn = Callable[[dict], dict]

__all__ = ["NodeFn"]
