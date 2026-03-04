"""Tool registry tests."""

from agent_nlu.tools.registry import ToolRegistry


def test_required_slot_missing_should_fail() -> None:
    registry = ToolRegistry()
    result = registry.execute("set_alarm", {"date": "明天"})
    assert result.ok is False
    assert "缺少必要槽位" in result.message


def test_time_format_invalid_should_fail() -> None:
    registry = ToolRegistry()
    result = registry.execute("set_alarm", {"time": "7点半", "date": "明天"})
    assert result.ok is False
    assert "时间格式非法" in result.message
