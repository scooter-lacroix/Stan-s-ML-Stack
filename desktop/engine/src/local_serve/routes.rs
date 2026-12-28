//! Immutable route set approved for exactly one owned loopback session.
//! Old Messages/Chat approvals never authorize the stateless Responses adapter.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum LocalServeProtocols {
    #[default]
    Messages,
    ChatCompletions,
    MessagesAndChatCompletions,
    Responses,
    MessagesChatCompletionsAndResponses,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Endpoint {
    Messages,
    ChatCompletions,
    Responses,
}

impl Endpoint {
    pub(super) fn from_path(path: Option<&str>) -> Option<Self> {
        match path {
            Some("/v1/messages") => Some(Self::Messages),
            Some("/v1/chat/completions") => Some(Self::ChatCompletions),
            Some("/v1/responses") => Some(Self::Responses),
            _ => None,
        }
    }

    pub(super) fn allowed(self, reviewed: LocalServeProtocols) -> bool {
        use LocalServeProtocols as S;
        match self {
            Self::Messages => matches!(
                reviewed,
                S::Messages
                    | S::MessagesAndChatCompletions
                    | S::MessagesChatCompletionsAndResponses
            ),
            Self::ChatCompletions => matches!(
                reviewed,
                S::ChatCompletions
                    | S::MessagesAndChatCompletions
                    | S::MessagesChatCompletionsAndResponses
            ),
            Self::Responses => matches!(
                reviewed,
                S::Responses | S::MessagesChatCompletionsAndResponses
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_review_authorizes_only_its_exact_protocols() {
        assert_eq!(
            LocalServeProtocols::default(),
            LocalServeProtocols::Messages
        );
        let apis = [
            Endpoint::Messages,
            Endpoint::ChatCompletions,
            Endpoint::Responses,
        ];
        for (wire, expected) in [
            ("messages", [true, false, false]),
            ("chatCompletions", [false, true, false]),
            ("messagesAndChatCompletions", [true, true, false]),
            ("responses", [false, false, true]),
            ("messagesChatCompletionsAndResponses", [true, true, true]),
        ] {
            let quoted = serde_json::to_string(&wire).unwrap();
            let scope = serde_json::from_str::<LocalServeProtocols>(&quoted).unwrap();
            assert_eq!(serde_json::to_string(&scope).unwrap(), quoted);
            assert_eq!(apis.map(|api| api.allowed(scope)), expected);
        }
        assert!(serde_json::from_str::<LocalServeProtocols>(r#""all""#).is_err());
        assert_eq!(
            Endpoint::from_path(Some("/v1/responses")),
            Some(Endpoint::Responses)
        );
        for absent in [
            "/v1/responses/",
            "/v1/responses/resp_example",
            "/v1/responses/input_tokens",
            "/v1/conversations",
            "/v1/responses?store=false",
        ] {
            assert!(Endpoint::from_path(Some(absent)).is_none());
        }
    }
}
