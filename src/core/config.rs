//! Core configuration for J.A.R.V.I.S.
//!
//! This module is independent of UI code. It reads environment variables,
//! validates required settings, and keeps API keys out of formatted output.

use std::collections::HashMap;
use std::error::Error;
use std::fmt;

pub const DEFAULT_ENV: &str = "development";
pub const DEFAULT_MAX_HISTORY_MESSAGES: usize = 12;
pub const DEFAULT_MAX_CODING_HISTORY_MESSAGES: usize = 6;
pub const MAX_CONFIGURED_HISTORY_MESSAGES: usize = 100;
pub const ENV_MAX_HISTORY_MESSAGES: &str = "JARVIS_MAX_HISTORY_MESSAGES";
pub const ENV_MAX_CODING_HISTORY_MESSAGES: &str = "JARVIS_MAX_CODING_HISTORY_MESSAGES";
const REQUIRED_VARIABLES: [&str; 3] = [
    "JARVIS_API_KEY",
    "JARVIS_API_BASE_URL",
    "JARVIS_MODEL",
];

/// Configuration error containing variable names, never secret values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigError {
    missing: Vec<String>,
}

impl ConfigError {
    fn new(missing: Vec<String>) -> Self {
        Self { missing }
    }

    pub fn missing_variables(&self) -> &[String] {
        &self.missing
    }
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Missing or blank required environment variable(s): {}",
            self.missing.join(", ")
        )
    }
}

impl Error for ConfigError {}

/// Validated settings. The API key is intentionally omitted from Debug output.
#[derive(Clone, PartialEq, Eq)]
pub struct Settings {
    pub api_key: String,
    pub api_base_url: String,
    pub model: String,
    pub env: String,
}

impl Settings {
    /// Load settings from the process environment.
    pub fn from_env() -> Result<Self, ConfigError> {
        let environ: HashMap<String, String> = std::env::vars().collect();
        Self::from_mapping(&environ)
    }

    /// Load settings from an environment snapshot, trimming every value.
    pub fn from_mapping(mapping: &HashMap<String, String>) -> Result<Self, ConfigError> {
        let mut missing = Vec::new();
        for name in REQUIRED_VARIABLES {
            if clean_value(mapping, name).is_empty() {
                missing.push(name.to_owned());
            }
        }
        if !missing.is_empty() {
            return Err(ConfigError::new(missing));
        }

        let env = clean_value(mapping, "JARVIS_ENV");
        Ok(Self {
            api_key: clean_value(mapping, "JARVIS_API_KEY"),
            api_base_url: clean_value(mapping, "JARVIS_API_BASE_URL"),
            model: clean_value(mapping, "JARVIS_MODEL"),
            env: if env.is_empty() {
                DEFAULT_ENV.to_owned()
            } else {
                env
            },
        })
    }
}

fn clean_value(mapping: &HashMap<String, String>, name: &str) -> String {
    mapping
        .get(name)
        .map(|value| value.trim().to_owned())
        .unwrap_or_default()
}

/// Assistant history window shared by the desktop and web interfaces.
pub fn max_history_messages() -> usize {
    max_history_messages_from(&std::env::vars().collect())
}

/// Assistant history window resolved from an environment snapshot.
pub fn max_history_messages_from(mapping: &HashMap<String, String>) -> usize {
    configured_history_limit(
        mapping,
        ENV_MAX_HISTORY_MESSAGES,
        DEFAULT_MAX_HISTORY_MESSAGES,
    )
}

/// Coding history window used by the desktop interface.
pub fn max_coding_history_messages() -> usize {
    max_coding_history_messages_from(&std::env::vars().collect())
}

/// Coding history window resolved from an environment snapshot.
pub fn max_coding_history_messages_from(mapping: &HashMap<String, String>) -> usize {
    configured_history_limit(
        mapping,
        ENV_MAX_CODING_HISTORY_MESSAGES,
        DEFAULT_MAX_CODING_HISTORY_MESSAGES,
    )
}

fn configured_history_limit(
    mapping: &HashMap<String, String>,
    name: &str,
    default: usize,
) -> usize {
    let raw = clean_value(mapping, name);
    match raw.parse::<usize>() {
        Ok(value) if value > 0 => value.min(MAX_CONFIGURED_HISTORY_MESSAGES),
        _ => default,
    }
}

impl fmt::Debug for Settings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Settings")
            .field("api_base_url", &self.api_base_url)
            .field("model", &self.model)
            .field("env", &self.env)
            .finish()
    }
}

impl fmt::Display for Settings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::sync::Mutex;

    const SECRET: &str = "test-secret-do-not-print";
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn valid_env() -> HashMap<String, String> {
        HashMap::from([
            ("JARVIS_API_KEY".to_owned(), SECRET.to_owned()),
            (
                "JARVIS_API_BASE_URL".to_owned(),
                "https://example.invalid/v1".to_owned(),
            ),
            ("JARVIS_MODEL".to_owned(), "test-model".to_owned()),
        ])
    }

    /// Restore process environment variables even if a test assertion fails.
    struct EnvGuard {
        saved: Vec<(&'static str, Option<String>)>,
    }

    impl EnvGuard {
        fn new(names: &[&'static str]) -> Self {
            let saved = names
                .iter()
                .map(|name| (*name, env::var(*name).ok()))
                .collect();
            Self { saved }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (name, value) in self.saved.drain(..) {
                match value {
                    Some(value) => env::set_var(name, value),
                    None => env::remove_var(name),
                }
            }
        }
    }

    #[test]
    fn process_environment_and_default_env() {
        let _lock = ENV_LOCK.lock().unwrap();
        let names = [
            "JARVIS_API_KEY",
            "JARVIS_API_BASE_URL",
            "JARVIS_MODEL",
            "JARVIS_ENV",
        ];
        let _guard = EnvGuard::new(&names);
        for name in names {
            env::remove_var(name);
        }
        env::set_var("JARVIS_API_KEY", SECRET);
        env::set_var("JARVIS_API_BASE_URL", "https://example.invalid/v1");
        env::set_var("JARVIS_MODEL", "test-model");

        let settings = Settings::from_env().unwrap();

        assert_eq!(settings.env, "development");
        assert_eq!(settings.api_key.as_str(), SECRET);
        assert_eq!(settings.api_base_url, "https://example.invalid/v1");
        assert_eq!(settings.model, "test-model");
    }

    #[test]
    fn mapping_is_trimmed() {
        let mapping = HashMap::from([
            ("JARVIS_ENV".to_owned(), " staging ".to_owned()),
            ("JARVIS_API_KEY".to_owned(), "  key  ".to_owned()),
            (
                "JARVIS_API_BASE_URL".to_owned(),
                " https://example.invalid/v1 ".to_owned(),
            ),
            ("JARVIS_MODEL".to_owned(), " model ".to_owned()),
        ]);

        let settings = Settings::from_mapping(&mapping).unwrap();

        assert_eq!(settings.env, "staging");
        assert_eq!(settings.api_key, "key");
        assert_eq!(settings.api_base_url, "https://example.invalid/v1");
        assert_eq!(settings.model, "model");
    }

    #[test]
    fn blank_env_uses_default() {
        let mut mapping = valid_env();
        mapping.insert("JARVIS_ENV".to_owned(), "   ".to_owned());

        let settings = Settings::from_mapping(&mapping).unwrap();

        assert_eq!(settings.env, "development");
    }

    #[test]
    fn missing_values_report_names_not_secret() {
        let mut mapping = HashMap::new();
        mapping.insert("JARVIS_API_KEY".to_owned(), SECRET.to_owned());

        let error = Settings::from_mapping(&mapping).unwrap_err();
        let message = error.to_string();

        assert!(message.contains("JARVIS_API_BASE_URL"));
        assert!(message.contains("JARVIS_MODEL"));
        assert!(!message.contains(SECRET));
    }

    #[test]
    fn blank_value_is_rejected_without_secret() {
        let mut mapping = valid_env();
        mapping.insert("JARVIS_MODEL".to_owned(), "   ".to_owned());

        let error = Settings::from_mapping(&mapping).unwrap_err();
        let message = error.to_string();

        assert!(message.contains("JARVIS_MODEL"));
        assert!(!message.contains(SECRET));
    }

    #[test]
    fn debug_and_display_do_not_include_secret() {
        let settings = Settings::from_mapping(&valid_env()).unwrap();
        let debug = format!("{:?}", settings);
        let display = settings.to_string();

        assert!(!debug.contains(SECRET));
        assert!(!display.contains(SECRET));
    }

    #[test]
    fn history_limits_default_when_missing_or_blank() {
        let mapping = HashMap::new();
        assert_eq!(
            max_history_messages_from(&mapping),
            DEFAULT_MAX_HISTORY_MESSAGES
        );
        assert_eq!(
            max_coding_history_messages_from(&mapping),
            DEFAULT_MAX_CODING_HISTORY_MESSAGES
        );

        let mapping = HashMap::from([
            (ENV_MAX_HISTORY_MESSAGES.to_owned(), "   ".to_owned()),
            (ENV_MAX_CODING_HISTORY_MESSAGES.to_owned(), "".to_owned()),
        ]);
        assert_eq!(
            max_history_messages_from(&mapping),
            DEFAULT_MAX_HISTORY_MESSAGES
        );
        assert_eq!(
            max_coding_history_messages_from(&mapping),
            DEFAULT_MAX_CODING_HISTORY_MESSAGES
        );
    }

    #[test]
    fn history_limits_accept_valid_overrides() {
        let mapping = HashMap::from([
            (ENV_MAX_HISTORY_MESSAGES.to_owned(), " 20 ".to_owned()),
            (ENV_MAX_CODING_HISTORY_MESSAGES.to_owned(), "4".to_owned()),
        ]);
        assert_eq!(max_history_messages_from(&mapping), 20);
        assert_eq!(max_coding_history_messages_from(&mapping), 4);
    }

    #[test]
    fn history_limits_fallback_for_invalid_and_zero_values() {
        for value in ["0", "-1", "abc", "12.5", "1_0", ""] {
            let mapping = HashMap::from([
                (ENV_MAX_HISTORY_MESSAGES.to_owned(), value.to_owned()),
                (ENV_MAX_CODING_HISTORY_MESSAGES.to_owned(), value.to_owned()),
            ]);
            assert_eq!(
                max_history_messages_from(&mapping),
                DEFAULT_MAX_HISTORY_MESSAGES,
                "assistant value: {value:?}"
            );
            assert_eq!(
                max_coding_history_messages_from(&mapping),
                DEFAULT_MAX_CODING_HISTORY_MESSAGES,
                "coding value: {value:?}"
            );
        }
    }

    #[test]
    fn history_limits_clamp_values_above_the_maximum() {
        let mapping = HashMap::from([
            (ENV_MAX_HISTORY_MESSAGES.to_owned(), "101".to_owned()),
            (ENV_MAX_CODING_HISTORY_MESSAGES.to_owned(), "9999".to_owned()),
        ]);
        assert_eq!(
            max_history_messages_from(&mapping),
            MAX_CONFIGURED_HISTORY_MESSAGES
        );
        assert_eq!(
            max_coding_history_messages_from(&mapping),
            MAX_CONFIGURED_HISTORY_MESSAGES
        );
    }

    #[test]
    fn history_limits_are_independent() {
        let mapping = HashMap::from([
            (ENV_MAX_HISTORY_MESSAGES.to_owned(), "invalid".to_owned()),
            (ENV_MAX_CODING_HISTORY_MESSAGES.to_owned(), "3".to_owned()),
        ]);
        assert_eq!(
            max_history_messages_from(&mapping),
            DEFAULT_MAX_HISTORY_MESSAGES
        );
        assert_eq!(max_coding_history_messages_from(&mapping), 3);
    }

    #[test]
    fn history_limit_process_env_override_is_restored() {
        let _lock = ENV_LOCK.lock().unwrap();
        let names = [ENV_MAX_HISTORY_MESSAGES, ENV_MAX_CODING_HISTORY_MESSAGES];
        let _guard = EnvGuard::new(&names);
        env::set_var(ENV_MAX_HISTORY_MESSAGES, " 5 ");
        env::set_var(ENV_MAX_CODING_HISTORY_MESSAGES, "0");

        assert_eq!(max_history_messages(), 5);
        assert_eq!(
            max_coding_history_messages(),
            DEFAULT_MAX_CODING_HISTORY_MESSAGES
        );
    }
}
