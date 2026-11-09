"""Shared error-message sanitization, used by both the Streamlit UI (main.py)
and the FastAPI backend (app/api/) so any user-facing error is scrubbed the
same way in both places.
"""

from __future__ import annotations

import re

_API_KEY_PATTERN = re.compile(r"AIza[A-Za-z0-9_-]{10,}|sk-[A-Za-z0-9_-]{4,}")


def sanitize_error_message(message: str) -> str:
    """Strip anything that looks like an API key before showing an error to the
    user — e.g. a provider's own error responses can echo back a partially
    masked key. Matches both Google API keys ('AIza...') and the 'sk-...'
    shape some providers use, as defense in depth.
    """
    return _API_KEY_PATTERN.sub("[api key redacted]", message)
