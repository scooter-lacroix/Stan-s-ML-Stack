use super::*;
use crate::inference_chat::local_openai_chat::tests::{simulated_text_terminal, Case};
use serde_json::{json, Value};

const RAW: &[u8] =
    br#"{"model":"rusty-stack","input":"What is 2+2?","max_output_tokens":16,"store":false}"#;
const CREATED: u64 = 1_700_000_123;

async fn fixture(raw: &[u8], case: Case) -> Result<ResponsesReply, ResponsesError> {
    let (body, facts) = Request::parse(raw)?.bind(CREATED);
    let terminal = simulated_text_terminal(case, body).await?;
    ResponsesReply::project(terminal, facts).map_err(ResponsesError::Runtime)
}

pub(crate) async fn responses_owner_roundtrip_fixture(
    raw: &[u8],
    capped: bool,
) -> Result<ResponsesReply, ResponsesError> {
    fixture(
        raw,
        Case::Responses {
            capped,
            blank: false,
        },
    )
    .await
}

#[test]
fn only_the_stateless_text_contract_is_admitted_and_the_cap_is_not_clipped() {
    let base: Value = serde_json::from_slice(RAW).unwrap();
    assert!(Request::parse(RAW).is_ok());
    for (key, value) in [
        ("stream", json!(true)),
        ("store", json!(true)),
        ("tools", json!([])),
        ("instructions", json!("system")),
        ("temperature", json!(1.0)),
        ("top_p", json!(1.0)),
        ("previous_response_id", json!("resp_other")),
        ("conversation", json!("conv_other")),
        ("text", json!({"format":{"type":"json_object"}})),
        ("reasoning", json!({"effort":"high"})),
        ("input", json!([{"type":"input_image","image_url":"inert"}])),
        ("input", json!([{"role":"user","content":"hi"}])),
        ("background", json!(false)),
        ("truncation", json!("auto")),
    ] {
        let mut candidate = base.clone();
        candidate[key] = value;
        assert!(
            matches!(
                Request::parse(&serde_json::to_vec(&candidate).unwrap()),
                Err(ResponsesError::UnsupportedRequest)
            ),
            "silently accepted {key}"
        );
    }
    let mut missing_store = base.clone();
    missing_store.as_object_mut().unwrap().remove("store");
    assert!(matches!(
        Request::parse(&serde_json::to_vec(&missing_store).unwrap()),
        Err(ResponsesError::UnsupportedRequest)
    ));
    let mut omitted = base.clone();
    omitted.as_object_mut().unwrap().remove("max_output_tokens");
    omitted["stream"] = json!(false);
    let (_, facts) = Request::parse(&serde_json::to_vec(&omitted).unwrap())
        .unwrap()
        .bind(CREATED);
    assert_eq!(facts.max_output_tokens, 512);
    for (cap, accepted) in [(15, false), (16, true), (32_768, true), (32_769, false)] {
        let mut candidate = base.clone();
        candidate["max_output_tokens"] = json!(cap);
        assert_eq!(
            Request::parse(&serde_json::to_vec(&candidate).unwrap()).is_ok(),
            accepted
        );
    }
    for invalid in ["  \t\r", "a\0b"] {
        let mut candidate = base.clone();
        candidate["input"] = json!(invalid);
        assert!(matches!(
            Request::parse(&serde_json::to_vec(&candidate).unwrap()),
            Err(ResponsesError::InvalidRequest)
        ));
    }
    let mut other = base;
    other["model"] = json!("different");
    assert!(matches!(
        Request::parse(&serde_json::to_vec(&other).unwrap()),
        Err(ResponsesError::WrongModel)
    ));
}

#[tokio::test]
async fn equal_native_usage_does_not_collapse_stop_and_exact_output_cap() {
    for (capped, status) in [(false, "completed"), (true, "incomplete")] {
        let reply = crate::inference_chat::responses_owner_roundtrip_fixture(RAW, capped)
            .await
            .unwrap();
        let value = serde_json::to_value(reply).unwrap();
        assert_eq!(value["object"], "response");
        assert_eq!(value.get("access_programs"), Some(&Value::Null));
        assert_eq!(value["model"], RESPONSES_MODEL);
        assert_eq!(value["created_at"], CREATED); // request time, not the native final serializer
        assert_eq!(value["status"], status);
        assert_eq!(value["store"], false);
        assert_eq!(value["max_output_tokens"], 16);
        assert_eq!(value["temperature"], 1.0);
        assert_eq!(value["top_p"], 1.0);
        assert_eq!(value["parallel_tool_calls"], false);
        assert_eq!(value["tool_choice"], "none");
        assert_eq!(value["tools"], json!([]));
        assert_eq!(value.get("usage"), Some(&Value::Null));
        if capped {
            assert_eq!(
                value["incomplete_details"],
                json!({"reason":"max_output_tokens"})
            );
        } else {
            assert_eq!(value["incomplete_details"], Value::Null);
        }
        let response_id = value["id"].as_str().unwrap();
        let item = &value["output"][0];
        assert!(response_id.starts_with("resp_") && !response_id.contains("private"));
        assert_eq!(value["output"].as_array().unwrap().len(), 1);
        assert!(item["id"].as_str().unwrap().starts_with("msg_"));
        assert_eq!(item["status"], status);
        assert_eq!(item["role"], "assistant");
        assert_eq!(item["type"], "message");
        assert_eq!(
            item["content"][0],
            json!({
                "type":"output_text","text":"4","annotations":[],"logprobs":[]
            })
        );
        assert!(!value.to_string().contains("chatcmpl-"));
    }
}

#[tokio::test]
async fn blank_native_stop_or_length_never_invents_a_message() {
    for capped in [false, true] {
        let reply = fixture(
            RAW,
            Case::Responses {
                capped,
                blank: true,
            },
        )
        .await
        .unwrap();
        let value = serde_json::to_value(reply).unwrap();
        assert_eq!(value["output"], json!([]));
        assert_eq!(
            value["status"],
            if capped { "incomplete" } else { "completed" }
        );
        assert_eq!(value.get("usage"), Some(&Value::Null));
        if capped {
            assert_eq!(value["incomplete_details"]["reason"], "max_output_tokens");
        }
    }
}

#[tokio::test]
async fn unproved_native_results_stay_errors_and_cannot_be_projected_as_incomplete() {
    for (case, error) in [
        (Case::ShortLength, HttpError::Protocol),
        (Case::ToolOutput, HttpError::Protocol),
        (Case::BadUsage, HttpError::Protocol),
        (Case::LateInvalidation, HttpError::Stopped),
        (Case::Canceled, HttpError::Canceled),
    ] {
        assert_eq!(
            fixture(RAW, case).await.err(),
            Some(ResponsesError::CompletionUnconfirmed(error))
        );
    }
}
