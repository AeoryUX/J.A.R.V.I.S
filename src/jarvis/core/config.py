"""Core configuration for J.A.R.V.I.S.

This module is deliberately independent of UI code. It reads environment
variables, validates required settings, and keeps API keys out of repr output.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Mapping

DEFAULT_ENV = "development"
_REQUIRED_VARIABLES = (
    "JARVIS_API_KEY",
    "JARVIS_API_BASE_URL",
    "JARVIS_MODEL",
)


class ConfigError(ValueError):
    """Raised when required configuration is missing or blank."""


def _clean_value(environ: Mapping[str, str], name: str) -> str:
    """Return a stripped value, treating missing or non-string values as blank."""
    value = environ.get(name)
    return value.strip() if isinstance(value, str) else ""


@dataclass(frozen=True)
class Settings:
    """Validated settings; the API key is omitted from ``repr``."""

    api_key: str = field(repr=False)
    api_base_url: str
    model: str
    env: str = DEFAULT_ENV

    @classmethod
    def from_env(
        cls, environ: Mapping[str, str] | None = None
    ) -> "Settings":
        """Build settings from a mapping or the process environment.

        Raises ConfigError with variable names only, never secret values.
        """
        values = os.environ if environ is None else environ
        missing = [
            name for name in _REQUIRED_VARIABLES if not _clean_value(values, name)
        ]
        if missing:
            raise ConfigError(
                "Missing or blank required environment variable(s): "
                + ", ".join(missing)
            )

        return cls(
            api_key=_clean_value(values, "JARVIS_API_KEY"),
            api_base_url=_clean_value(values, "JARVIS_API_BASE_URL"),
            model=_clean_value(values, "JARVIS_MODEL"),
            env=_clean_value(values, "JARVIS_ENV") or DEFAULT_ENV,
        )
