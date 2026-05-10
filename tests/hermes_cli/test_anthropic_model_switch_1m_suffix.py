"""Regression tests for local Anthropic :1m model suffix handling."""

from __future__ import annotations

from unittest.mock import patch

from hermes_cli.model_switch import resolve_display_context_length, switch_model
from hermes_cli.models import validate_requested_model


def test_anthropic_validation_preserves_local_1m_suffix():
    """Do not fuzzy-correct claude-opus-4-7:1m back to claude-opus-4-7."""
    with patch(
        "hermes_cli.models._fetch_anthropic_models",
        return_value=["claude-opus-4-7", "claude-sonnet-4-6"],
    ):
        result = validate_requested_model(
            "claude-opus-4-7:1m",
            "anthropic",
            api_mode="anthropic_messages",
        )

    assert result["accepted"] is True
    assert result["recognized"] is True
    assert "corrected_model" not in result


def test_model_switch_preserves_anthropic_1m_suffix_and_context_override():
    """Switching to Opus :1m should display/use configured 1M context."""
    custom_providers = [
        {
            "name": "Anthropic Claude OAuth",
            "base_url": "https://api.anthropic.com",
            "api_mode": "anthropic_messages",
            "models": {
                "claude-opus-4-7:1m": {"context_length": 1_000_000},
            },
        }
    ]
    with patch("hermes_cli.model_switch.resolve_alias", return_value=None), \
         patch("hermes_cli.model_switch.list_provider_models", return_value=[]), \
         patch(
             "hermes_cli.runtime_provider.resolve_runtime_provider",
             return_value={
                 "provider": "anthropic",
                 "api_key": "test",
                 "base_url": "https://api.anthropic.com",
                 "api_mode": "anthropic_messages",
             },
         ), \
         patch(
             "hermes_cli.models._fetch_anthropic_models",
             return_value=["claude-opus-4-7", "claude-sonnet-4-6"],
         ), \
         patch("hermes_cli.model_switch.get_model_info", return_value=None), \
         patch("hermes_cli.model_switch.get_model_capabilities", return_value=None), \
         patch("hermes_cli.models.detect_provider_for_model", return_value=None):
        result = switch_model(
            raw_input="claude-opus-4.7:1m",
            current_provider="openai-codex",
            current_model="gpt-5.5",
            explicit_provider="anthropic",
            custom_providers=custom_providers,
        )

    assert result.success, result.error_message
    assert result.new_model == "claude-opus-4-7:1m"
    assert "Auto-corrected" not in (result.warning_message or "")

    ctx = resolve_display_context_length(
        result.new_model,
        result.target_provider,
        base_url=result.base_url,
        api_key=result.api_key,
        custom_providers=custom_providers,
    )
    assert ctx == 1_000_000
