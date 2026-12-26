//! End-to-end engine contract through an in-memory owner wire and a private
//! temporary directory. The simulated owner is never attributed a model score.
use super::*;
use crate::inference_http::OwnedTransport;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};

const VALID: &str = r#"{"start":"inspect","on":{"current":"reuse","stale":"rebuild","unknown":"stop","built":"validate","build-failed":"stop","valid":"publish","invalid":"stop","foreign-pass":"stop"}}"#;

async fn exchange(task: &'static tasks::Task, seq: usize) -> protocol::Attempt {
    let (client, server) = tokio::io::duplex(8192);
    let framed = format!(
        "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
        task.input()
    );
    let expected = framed.clone();
    let server = tokio::spawn(async move {
        let mut pipe = BufReader::new(server);
        let output = match (task.id, seq) {
            ("preview-recovery", 10) => VALID.into(),
            ("watertight-obj", 7) => tasks::VALID_OBJ.into(),
            ("watertight-obj", 17) => format!("{}mtllib ../../untrusted.mtl\n", tasks::VALID_OBJ),
            ("preview-recovery", 20) => {
                VALID.replace(r#""foreign-pass":"stop""#, r#""foreign-pass":"publish""#)
            }
            _ => "{}".into(),
        };
        for route in [
            "GET /v1/models",
            "GET /props",
            "POST /tokenize",
            "POST /completion",
        ] {
            let mut line = String::new();
            pipe.read_line(&mut line).await.unwrap();
            assert_eq!(line.trim_end(), format!("{route} HTTP/1.1"));
            let mut length = 0;
            let mut auth = false;
            loop {
                line.clear();
                assert_ne!(pipe.read_line(&mut line).await.unwrap(), 0);
                if line == "\r\n" {
                    break;
                }
                auth |= line.trim_end() == "authorization: Bearer fixture-local";
                if let Some(x) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = x.trim().parse::<usize>().unwrap();
                }
            }
            assert!(auth && length < 8192);
            let mut body = vec![0; length];
            pipe.read_exact(&mut body).await.unwrap();
            let (typ,body)=match route{
                "GET /v1/models"=>("application/json",json!({"data":[{"id":"fixture-owner"}]}).to_string()),
                "GET /props"=>("application/json",json!({"model_alias":"fixture-owner","default_generation_settings":{"n_ctx":1024}}).to_string()),
                "POST /tokenize"=>{
                    assert_eq!(serde_json::from_slice::<Value>(&body).unwrap(),json!({"content":expected,"add_special":false,"parse_special":true,"with_pieces":false}));
                    ("application/json",json!({"tokens":vec![19;32]}).to_string())
                },
                _=>{
                    assert_eq!(serde_json::from_slice::<Value>(&body).unwrap(),json!({"prompt":vec![19;32],"stream":true,"return_tokens":true,"cache_prompt":false,"ignore_eos":false,"n_predict":512,"temperature":0,"seed":1}));
                    let a=json!({"stop":false,"content":output});
                    let b=json!({"stop":true,"tokens_evaluated":32,"tokens_predicted":24,"truncated":false,"stop_type":"eos"});
                    ("text/event-stream",format!("data: {a}\n\ndata: {b}\n\n"))
                }
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: {typ}\r\ncontent-length: {}\r\n\r\n{body}",
                body.len()
            );
            pipe.get_mut().write_all(response.as_bytes()).await.unwrap();
        }
    });
    let (_live, ended) = watch::channel(false);
    let (_stay, mut cancel) = watch::channel(false);
    let end = Instant::now() + Duration::from_secs(5);
    let mut owned =
        OwnedTransport::verified_in_memory(client, "fixture-owner", ended, &mut cancel, end)
            .await
            .unwrap();
    let out = protocol::measure_on_connection(
        &mut owned,
        "fixture-owner",
        task,
        framed,
        protocol::ExpectedSlot {
            requested: 1024,
            trained: Some(8192),
        },
        &mut cancel,
        end,
    )
    .await;
    drop(owned);
    server.await.unwrap();
    out
}

#[tokio::test]
async fn exact_rounds_score_through_authenticated_duplex_save_reopen_with_only_verified_obj_and_no_fixture_rank(
) {
    let suite = suite();
    assert_eq!(suite.version, "rusty-local-eval/3");
    assert_eq!(suite.tasks.len(), 10);
    assert_eq!(
        suite.tasks.iter().map(|t| u16::from(t.checks)).sum::<u16>(),
        48
    );
    for (t, info) in tasks::TASKS.iter().zip(&suite.tasks) {
        assert_eq!(info.id, t.id);
        assert_eq!(info.input_sha256, hex(&Sha256::digest(t.input())));
    }
    let mut report = super::tests::create_report();
    for (i, t) in tasks::TASKS.iter().enumerate() {
        assert_eq!(report.identity.position(i), (t.id, t.maximum(), 1));
    }
    report.id = format!("{:020}-{:032x}", 1, 1);
    report.started_ms = 1;
    let (_stop, stop) = watch::channel(false);
    let mut requests = 0;
    run_cases(2, &stop, &|_, _| {}, &mut report, |t| {
        let n = requests;
        requests += 1;
        exchange(t, n)
    })
    .await;
    assert_eq!(
        (requests, report.cases.len(), report.state),
        (21, 20, State::Completed)
    );
    let scores: Vec<_> = report
        .cases
        .iter()
        .filter(|c| c.task_id == "preview-recovery")
        .map(|c| (c.repeat, c.reading.as_ref().unwrap().score))
        .collect();
    assert_eq!(
        scores,
        [
            (
                1,
                Score {
                    passed: 6,
                    checks: 6
                }
            ),
            (
                2,
                Score {
                    passed: 5,
                    checks: 6
                }
            )
        ]
    );
    let temp = tempfile::tempdir().unwrap();
    let app = temp.path().join("app");
    assert_eq!(
        History::new(app.clone()).save(&report).await,
        SaveState::Saved
    );
    let bytes = std::fs::read(
        app.join("local-evaluations-v1")
            .join(format!("{}.json", report.id)),
    )
    .unwrap();
    let text = std::str::from_utf8(&bytes).unwrap();
    for secret in [
        "foreign-pass",
        "untrusted.mtl",
        "fixture-local",
        "<|im_start|>",
        "Control a simulated preview queue",
    ] {
        assert!(!text.contains(secret));
    }
    let saved: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let body = saved["cases"][6]["reading"]["artifact"]["content"]
        .as_str()
        .unwrap();
    assert_eq!(body, tasks::VALID_OBJ);
    assert!(saved["cases"][16]["reading"].get("artifact").is_none());
    let export = temp.path().join("fixture-extracted.obj");
    std::fs::write(&export, body.as_bytes()).unwrap();
    let actual = std::fs::read(export).unwrap();
    assert_eq!(actual, tasks::VALID_OBJ.as_bytes());
    assert_eq!(
        saved["cases"][6]["reading"]["artifact"]["sha256"],
        hex(&Sha256::digest(&actual))
    );
    assert_eq!(
        saved["cases"][6]["reading"]["artifact"]["bytes"],
        actual.len()
    );
    // Optional cross-language QA: emit actually reopened fixture listing.
    // This branch runs solely in this isolated, explicitly fixture-origin test.
    let reopened = History::new(app);
    let listing = reopened
        .page_while(HistoryRequest::default(), || true)
        .await
        .unwrap();
    assert_eq!(listing.reports.as_slice(), std::slice::from_ref(&report));
    if std::env::var_os("RUSTY_EVAL_EMIT_REOPENED_FIXTURE").as_deref()
        == Some(std::ffi::OsStr::new("1"))
    {
        println!(
            "NATIVE_EVAL_LISTING:{}",
            json!({"suite":suite,"page":listing})
        );
    }
    let reread = reopened
        .page_while(
            HistoryRequest {
                before: None,
                compare_to: Some(report.id.clone()),
            },
            || true,
        )
        .await
        .unwrap();
    assert_eq!(reread.reports, [report]);
    assert!(reread.ranking.is_none());
    assert_eq!(
        reread.comparison_issue,
        Some(history::ComparisonIssue::AnchorNotComparable)
    );
}

/// Pipe-only qualification seam for an explicitly supplied single bounded
/// offline answer. Not a server, history writer or evidence of a managed run.
#[test]
#[ignore = "private offline completion-library QA; pass a bounded UTF-8 answer on stdin"]
fn fixed_preview_task_offline_bridge() {
    use std::io::Read;
    let task = tasks::TASKS
        .iter()
        .find(|t| t.id == "preview-recovery")
        .unwrap();
    let input = task.input();
    let mut bytes = Vec::new();
    std::io::stdin()
        .take(32_769)
        .read_to_end(&mut bytes)
        .unwrap();
    assert!(bytes.len() <= 32_768);
    let score = (!bytes.is_empty()).then(|| task.score(std::str::from_utf8(&bytes).unwrap()));
    println!(
        "FIXED_PREVIEW:{}",
        json!({"input":input,"inputSha256":hex(&Sha256::digest(input.as_bytes())),"answerBytes":bytes.len(),"answerSha256":hex(&Sha256::digest(&bytes)),"score":score})
    );
}
