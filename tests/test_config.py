"""Environment configuration tests."""
import pytest

from gem_voice.config import ConfigError, load_config
from gem_voice.types import Config


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("AGY_VOICE_HOME", str(tmp_path.parent))
    monkeypatch.setattr("gem_voice.config.load_dotenv", lambda: None)
    for key in (
        "AGY_VOICE_WORKSPACE", "LOG_LEVEL", "IPC_SOCKET_PATH", "MEMORY_STORE_URL",
        "MEMORY_STORE_TIMEOUT_S", "GEM_VOICE_IDLE_TIMEOUT_S", "GEM_VOICE_MAX_DURATION_S",
        "GEMINI_API_KEY", "DISCORD_OWNER_USER_ID",
    ):
        monkeypatch.delenv(key, raising=False)


def test_workspace_and_profile_are_sufficient(monkeypatch, tmp_path):
    monkeypatch.setenv("AGY_VOICE_WORKSPACE", str(tmp_path))
    assert load_config() == Config(tmp_path.resolve())


def test_workspace_must_exist_and_be_a_directory(monkeypatch, tmp_path):
    with pytest.raises(ConfigError, match="AGY_VOICE_WORKSPACE"):
        load_config()
    path = tmp_path / "workspace"
    monkeypatch.setenv("AGY_VOICE_WORKSPACE", str(path))
    with pytest.raises(ConfigError, match="existing directory"):
        load_config()
    path.touch()
    with pytest.raises(ConfigError, match="existing directory"):
        load_config()


def test_optional_settings(monkeypatch, tmp_path):
    for key, value in {
        "AGY_VOICE_WORKSPACE": str(tmp_path),
        "IPC_SOCKET_PATH": "/tmp/gem-test.sock",
        "LOG_LEVEL": "DEBUG",
        "MEMORY_STORE_URL": "http://localhost/memory",
        "MEMORY_STORE_TIMEOUT_S": "3.5",
        "GEM_VOICE_IDLE_TIMEOUT_S": "15",
        "GEM_VOICE_MAX_DURATION_S": "120",
    }.items():
        monkeypatch.setenv(key, value)

    assert load_config() == Config(
        tmp_path.resolve(), log_level="DEBUG", ipc_socket_path="/tmp/gem-test.sock",
        memory_store_url="http://localhost/memory", memory_store_timeout_s=3.5,
        idle_timeout_s=15, hard_max_s=120,
    )


@pytest.mark.parametrize("value", ["no", "inf", "nan", "0", "-1"])
def test_timeout_requires_positive_finite_seconds(monkeypatch, tmp_path, value):
    monkeypatch.setenv("AGY_VOICE_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("MEMORY_STORE_TIMEOUT_S", value)
    with pytest.raises(ConfigError, match="MEMORY_STORE_TIMEOUT_S"):
        load_config()
