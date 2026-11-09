import pytest

from app.config.settings import DEFAULT_MODEL, Settings, load_settings


def test_load_settings_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("GOOGLE_MODEL", "gemini-2.0-pro")

    settings = load_settings()

    assert settings.google_api_key == "test-key"
    assert settings.google_model == "gemini-2.0-pro"


def test_load_settings_defaults_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.delenv("GOOGLE_MODEL", raising=False)

    settings = load_settings()

    assert settings.google_model == DEFAULT_MODEL


def test_load_settings_raises_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    # Prevent load_settings()'s own load_dotenv() call from reading the real
    # (gitignored) .env file in this repo, which has a real key and would
    # otherwise repopulate GOOGLE_API_KEY right after delenv below.
    monkeypatch.setattr("app.config.settings.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(RuntimeError):
        load_settings()


def test_settings_repr_never_exposes_the_api_key() -> None:
    """Regression test: dataclasses print every field's value by default, which
    would leak the real key into any accidental print(settings)/logger call/
    st.write(settings). google_api_key must stay excluded from repr/str.
    """
    settings = Settings(google_api_key="AIza-should-never-appear-in-repr", google_model="gemini-2.0-flash")

    assert "AIza-should-never-appear-in-repr" not in repr(settings)
    assert "AIza-should-never-appear-in-repr" not in str(settings)
    assert settings.google_api_key == "AIza-should-never-appear-in-repr"  # still fully usable as an attribute
