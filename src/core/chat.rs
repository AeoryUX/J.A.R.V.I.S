//! UI-independent chat orchestration with a replaceable LLM provider.
//!
//! The service accepts one user message and returns one provider response.
//! It contains no UI or networking code; backends implement `ChatProvider`.

use std::error::Error;
use std::fmt;

/// One role/content message in the provider contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_owned(),
            content: content.into(),
        }
    }
}

/// Errors produced by validation or a chat provider.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChatError {
    BlankMessage,
    EmptyProviderResponse,
    Provider(String),
}

impl fmt::Display for ChatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BlankMessage => write!(f, "Message must be a non-empty string."),
            Self::EmptyProviderResponse => {
                write!(f, "Provider returned an empty response.")
            }
            Self::Provider(message) => write!(f, "Provider error: {message}"),
        }
    }
}

impl Error for ChatError {}

/// Contract implemented by every chat backend.
pub trait ChatProvider {
    fn chat(&mut self, messages: Vec<Message>) -> Result<String, ChatError>;
}

/// Sends user messages through any `ChatProvider` implementation.
pub struct ChatService<P> {
    provider: P,
}

impl<P: ChatProvider> ChatService<P> {
    pub fn new(provider: P) -> Self {
        Self { provider }
    }

    /// Expose the provider for diagnostics and in-memory test inspection.
    pub fn provider(&self) -> &P {
        &self.provider
    }

    /// Validate one message and return the provider response unchanged.
    pub fn chat(&mut self, message: &str) -> Result<String, ChatError> {
        if message.trim().is_empty() {
            return Err(ChatError::BlankMessage);
        }

        let response = self.provider.chat(vec![Message::user(message)])?;
        if response.trim().is_empty() {
            return Err(ChatError::EmptyProviderResponse);
        }
        Ok(response)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeProvider {
        response: String,
        calls: Vec<Vec<Message>>,
    }

    impl FakeProvider {
        fn new(response: &str) -> Self {
            Self {
                response: response.to_owned(),
                calls: Vec::new(),
            }
        }
    }

    impl ChatProvider for FakeProvider {
        fn chat(&mut self, messages: Vec<Message>) -> Result<String, ChatError> {
            self.calls.push(messages);
            Ok(self.response.clone())
        }
    }

    #[test]
    fn chat_uses_provider_contract() {
        let mut service = ChatService::new(FakeProvider::new("fake response"));

        let result = service.chat("Hello, J.A.R.V.I.S.").unwrap();

        assert_eq!(result, "fake response");
        assert_eq!(
            service.provider().calls,
            vec![vec![Message::user("Hello, J.A.R.V.I.S.")]]
        );
    }

    #[test]
    fn provider_implementation_can_be_swapped() {
        let mut first = ChatService::new(FakeProvider::new("first response"));
        let mut second = ChatService::new(FakeProvider::new("second response"));

        assert_eq!(first.chat("Hello").unwrap(), "first response");
        assert_eq!(second.chat("Hello").unwrap(), "second response");
        assert_eq!(first.provider().calls.len(), 1);
        assert_eq!(second.provider().calls.len(), 1);
    }

    #[test]
    fn blank_message_does_not_call_provider() {
        let mut service = ChatService::new(FakeProvider::new("fake response"));

        let error = service.chat("  \t  ").unwrap_err();

        assert!(error.to_string().contains("non-empty"));
        assert!(service.provider().calls.is_empty());
    }

    #[test]
    fn blank_provider_response_is_rejected() {
        let mut service = ChatService::new(FakeProvider::new("  "));

        let error = service.chat("Hello").unwrap_err();

        assert!(error.to_string().contains("empty response"));
        assert_eq!(service.provider().calls.len(), 1);
    }
}
