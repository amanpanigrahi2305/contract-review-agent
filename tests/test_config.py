from pydantic import SecretStr

from app.config import Settings


def test_auto_mode_uses_fake_without_key() -> None:
    s = Settings(openai_api_key=None, model_mode="auto")
    assert s.resolved_model_mode() == "fake"


def test_empty_key_counts_as_no_key() -> None:
    assert Settings(openai_api_key=SecretStr(""), model_mode="auto").resolved_model_mode() == "fake"


def test_auto_mode_uses_openai_with_key() -> None:
    s = Settings(openai_api_key=SecretStr("sk-test"), model_mode="auto")
    assert s.resolved_model_mode() == "openai"
    assert "sk-test" not in repr(s)
