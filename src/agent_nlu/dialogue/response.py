"""Response rendering for dialogue actions and tool results."""

from __future__ import annotations

from agent_nlu.dialogue.policy import AskClarification, GuideReply
from agent_nlu.tools.registry import ToolResult


def render_ask_clarification(action: AskClarification) -> str:
    return action.question


def render_guide_reply(action: GuideReply) -> str:
    return action.text


def render_tool_result(result: ToolResult) -> str:
    if result.ok:
        return result.message
    return f"抱歉，执行失败：{result.message}。请补充或修正后再试。"
