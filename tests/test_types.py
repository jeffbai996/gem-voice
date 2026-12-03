"""Shared protocol values."""
import pytest

from gem_voice.types import ModelConfig, Persona, SessionEvent, SessionEventType


def test_persona_with_optional_memory_query():
    assert Persona("P", "Prompt", "memory query").memory_query == "memory query"


def test_model_config_defaults():
    assert ModelConfig().voice is None
    assert ModelConfig().interrupt is True


@pytest.mark.parametrize("kwargs", [{"voice": " "}, {"interrupt": 1}, {"voice": 42}])
def test_model_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        ModelConfig(**kwargs)


def test_audio_out_event_transmits_session_but_omits_internal_generation():
    event = SessionEvent(SessionEventType.AUDIO_OUT, {"b64": "abcd"}, session_id="s", generation=1)
    assert event.to_dict() == {"event": "audio_out", "b64": "abcd", "session_id": "s"}


def test_audio_flush_event_has_no_data():
    assert SessionEvent(SessionEventType.AUDIO_FLUSH).to_dict() == {"event": "audio_flush"}
