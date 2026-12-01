"""数据源错误基类：主源失败时按会话切换备份源，依据的就是这个类型。"""

from __future__ import annotations


class SourceError(Exception):
    """文献数据源请求失败（重试耗尽或不可恢复的响应）。"""
