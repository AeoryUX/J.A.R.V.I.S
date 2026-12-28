"""Unit tests for UI-independent core configuration."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from jarvis.core.config import ConfigError, Settings


class SettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.secret = "test-secret-do-not-print"
        self.valid_env = {
            "JARVIS_API_KEY": self.secret,
            "JARVIS_API_BASE_URL": "https://example.invalid/v1",
            "JARVIS_MODEL": "test-model",
        }

    def test_process_environment_and_default_env(self) -> None:
        with patch.dict(os.environ, self.valid_env, clear=True):
            settings = Settings.from_env()

        self.assertEqual(settings.env, "development")
        self.assertTrue(settings.api_key == self.secret)
        self.assertEqual(settings.api_base_url, "https://example.invalid/v1")
        self.assertEqual(settings.model, "test-model")

    def test_mapping_is_trimmed(self) -> None:
        settings = Settings.from_env(
            {
                "JARVIS_ENV": " staging ",
                "JARVIS_API_KEY": "  key  ",
                "JARVIS_API_BASE_URL": " https://example.invalid/v1 ",
                "JARVIS_MODEL": " model ",
            }
        )

        self.assertEqual(settings.env, "staging")
        self.assertEqual(settings.api_key, "key")
        self.assertEqual(settings.api_base_url, "https://example.invalid/v1")
        self.assertEqual(settings.model, "model")

    def test_blank_env_uses_default(self) -> None:
        environ = dict(self.valid_env, JARVIS_ENV="   ")
        self.assertEqual(Settings.from_env(environ).env, "development")

    def test_missing_values_report_names_not_secret(self) -> None:
        with self.assertRaises(ConfigError) as raised:
            Settings.from_env({"JARVIS_API_KEY": self.secret})

        message = str(raised.exception)
        self.assertIn("JARVIS_API_BASE_URL", message)
        self.assertIn("JARVIS_MODEL", message)
        self.assertNotIn(self.secret, message)

    def test_blank_value_is_rejected_without_secret(self) -> None:
        environ = dict(self.valid_env)
        environ["JARVIS_MODEL"] = "   "

        with self.assertRaises(ConfigError) as raised:
            Settings.from_env(environ)

        message = str(raised.exception)
        self.assertIn("JARVIS_MODEL", message)
        self.assertNotIn(self.secret, message)

    def test_repr_does_not_include_secret(self) -> None:
        settings = Settings.from_env(self.valid_env)
        self.assertNotIn(self.secret, repr(settings))
        self.assertNotIn(self.secret, str(settings))


if __name__ == "__main__":
    unittest.main()
