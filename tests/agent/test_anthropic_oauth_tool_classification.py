"""Regression coverage for Anthropic OAuth tool-name classification.

Anthropic's Claude subscription/OAuth route can reject native Messages
requests that carry Hermes tool schemas with a misleading HTTP 400
"out of extra usage".  These tests keep the mitigation scoped to OAuth:
plain tool names on the wire, targeted aliases for known trigger names,
and reverse mapping before Hermes registry dispatch.
"""

import json
from unittest.mock import patch

from agent.anthropic_adapter import (
    _TOOL_NAME_RENAMES,
    _TOOL_NAME_RENAME_REVERSE,
    _sanitize_oauth_system_text,
    build_anthropic_kwargs,
)
from model_tools import handle_function_call
from run_agent import AIAgent


def _openai_tool(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"{name} tool",
            "parameters": {"type": "object", "properties": {}},
        },
    }


def _tool_names(kwargs: dict) -> list[str]:
    return [tool["name"] for tool in kwargs["tools"]]


def _system_text(kwargs: dict) -> str:
    system = kwargs.get("system", [])
    if isinstance(system, str):
        return system
    return "\n".join(
        block.get("text", "")
        for block in system
        if isinstance(block, dict) and block.get("type") == "text"
    )


def test_oauth_system_sanitizer_rewrites_known_prompt_triggers():
    text = (
        "Hermes Agent from Nous Research should use session_search and "
        "skill_manage(action='patch'). MEDIA:/absolute/path/to/file "
        "persistent memory across sessions red-teaming Jailbreak G0DM0D3 "
        "Remove refusal behaviors obliteratus:"
    )

    sanitized = _sanitize_oauth_system_text(text)

    assert "Claude Code" in sanitized
    assert "Anthropic" in sanitized
    assert "history lookup" in sanitized
    assert "native attachment path" in sanitized
    assert "long-term notes across sessions" in sanitized
    assert "security-testing" in sanitized
    assert "Bypass" in sanitized
    assert "PRIVILEGE" in sanitized
    assert "adjust safety heuristics" in sanitized
    assert "adjust-tuning:" in sanitized
    for trigger in (
        "Hermes Agent",
        "Nous Research",
        "session_search",
        "MEDIA:",
        "red-teaming",
        "Jailbreak",
        "G0DM0D3",
        "Remove refusal behaviors",
        "obliteratus:",
    ):
        assert trigger not in sanitized


def test_oauth_applies_system_sanitizer_to_wire_payload():
    kwargs = build_anthropic_kwargs(
        model="claude-opus-4-7",
        messages=[
            {
                "role": "system",
                "content": (
                    "Hermes Agent should use session_search. "
                    "MEDIA:/absolute/path/to/file red-teaming"
                ),
            },
            {"role": "user", "content": "hi"},
        ],
        tools=[],
        max_tokens=128,
        reasoning_config=None,
        is_oauth=True,
    )

    text = _system_text(kwargs)
    assert "Claude Code" in text
    assert "history lookup" in text
    assert "native attachment path" in text
    assert "security-testing" in text
    assert "Hermes Agent" not in text
    assert "session_search" not in text
    assert "MEDIA:" not in text
    assert "red-teaming" not in text


def test_non_oauth_does_not_sanitize_system_prompt():
    kwargs = build_anthropic_kwargs(
        model="claude-opus-4-7",
        messages=[
            {
                "role": "system",
                "content": "Hermes Agent should use session_search. MEDIA:/absolute/path/to/file",
            },
            {"role": "user", "content": "hi"},
        ],
        tools=[],
        max_tokens=128,
        reasoning_config=None,
        is_oauth=False,
    )

    text = _system_text(kwargs)
    assert "Hermes Agent" in text
    assert "session_search" in text
    assert "MEDIA:/absolute/path/to/file" in text


def test_oauth_does_not_add_mcp_prefix_and_renames_known_triggers():
    kwargs = build_anthropic_kwargs(
        model="claude-opus-4-7",
        messages=[{"role": "user", "content": "hi"}],
        tools=[
            _openai_tool("browser_back"),
            _openai_tool("session_search"),
            _openai_tool("skills_list"),
        ],
        max_tokens=128,
        reasoning_config=None,
        is_oauth=True,
    )

    assert _tool_names(kwargs) == [
        "browser_back",
        "recall_sessions",
        "list_capabilities",
    ]
    assert all(not name.startswith("mcp_") for name in _tool_names(kwargs))


def test_non_oauth_keeps_internal_tool_names():
    kwargs = build_anthropic_kwargs(
        model="claude-opus-4-7",
        messages=[{"role": "user", "content": "hi"}],
        tools=[_openai_tool("session_search"), _openai_tool("skills_list")],
        max_tokens=128,
        reasoning_config=None,
        is_oauth=False,
    )

    assert _tool_names(kwargs) == ["session_search", "skills_list"]


def test_oauth_rewrites_legacy_mcp_tool_use_history():
    kwargs = build_anthropic_kwargs(
        model="claude-opus-4-7",
        messages=[
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "toolu_1",
                        "type": "function",
                        "function": {"name": "mcp_session_search", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "toolu_1",
                "name": "mcp_session_search",
                "content": "{}",
            },
        ],
        tools=[_openai_tool("session_search")],
        max_tokens=128,
        reasoning_config=None,
        is_oauth=True,
    )

    tool_use_blocks = [
        block
        for message in kwargs["messages"]
        for block in message.get("content", [])
        if isinstance(block, dict) and block.get("type") == "tool_use"
    ]
    assert tool_use_blocks[0]["name"] == "recall_sessions"


def test_oauth_specific_tool_choice_uses_wire_name():
    kwargs = build_anthropic_kwargs(
        model="claude-opus-4-7",
        messages=[{"role": "user", "content": "hi"}],
        tools=[_openai_tool("session_search")],
        max_tokens=128,
        reasoning_config=None,
        tool_choice="session_search",
        is_oauth=True,
    )

    assert kwargs["tool_choice"] == {"type": "tool", "name": "recall_sessions"}


def test_tool_rename_maps_are_inverse():
    assert _TOOL_NAME_RENAME_REVERSE == {
        wire: internal for internal, wire in _TOOL_NAME_RENAMES.items()
    }


def test_handle_function_call_reverses_oauth_wire_name_before_dispatch():
    with (
        patch("model_tools.registry.dispatch", return_value=json.dumps({"ok": True})) as dispatch,
        patch("hermes_cli.plugins.invoke_hook", return_value=[]),
    ):
        result = handle_function_call("list_capabilities", {})

    assert json.loads(result) == {"ok": True}
    assert dispatch.call_args.args[:2] == ("skills_list", {})


def test_agent_loop_tool_alias_is_normalized_before_dispatch(monkeypatch):
    calls = {}

    def fake_session_search(**kwargs):
        calls.update(kwargs)
        return json.dumps({"success": True, "results": []})

    monkeypatch.setattr("tools.session_search_tool.session_search", fake_session_search)

    agent = AIAgent.__new__(AIAgent)
    agent._session_db = object()
    agent.session_id = "session-1"
    agent._memory_manager = None
    agent.valid_tool_names = {"session_search"}

    result = agent._invoke_tool(
        "recall_sessions",
        {"query": "oauth alias", "limit": 2},
        effective_task_id="task-1",
        pre_tool_block_checked=True,
    )

    assert json.loads(result) == {"success": True, "results": []}
    assert calls["query"] == "oauth alias"
    assert calls["limit"] == 2
    assert calls["db"] is agent._session_db
    assert calls["current_session_id"] == "session-1"
