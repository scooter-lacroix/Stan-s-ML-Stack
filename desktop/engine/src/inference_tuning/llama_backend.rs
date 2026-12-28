//! Bench-only transport adapter. Not a discovery path. Model/runtime/device
//! attestation and one-process ownership are supplied by the trusted launcher.
use super::{
    llama_protocol, AdapterFuture, Backend, Inventory, Pattern, Profile, RequestCapacity, Sample,
    Target, TuningBackend, TuningSweep, TuningWorker, Unavailable,
};
use crate::{
    inference_http::{HttpError, JsonEndpoint, OwnedHttpGrant, OwnedTransport, SseEndpoint},
    inference_service::MemoryApproval,
};
use std::sync::Arc;
use tokio::{sync::watch, time::Instant};

pub trait OwnedLlamaLease: Send {
    fn grant(&self) -> &OwnedHttpGrant;
    // The underlying guard must still reap if this future is dropped.
    fn stop(self: Box<Self>) -> AdapterFuture<'static, ()>;
    fn drain_after_interrupt(self: Box<Self>) -> AdapterFuture<'static, ()> {
        self.stop()
    }
}

pub trait OwnedLlamaAuthority: Send + Sync {
    fn inventory(&self) -> AdapterFuture<'_, Inventory>;
    fn prepare<'a>(
        &'a self,
        target: &'a Target,
        memory: MemoryApproval,
        cancel: watch::Receiver<bool>,
        deadline: Instant,
    ) -> AdapterFuture<'a, Box<dyn OwnedLlamaSweep + 'a>>;
}

pub trait OwnedLlamaSweep: Send + Sync {
    fn reserve<'a>(
        &'a self,
        profile: &'a Profile,
        cancel: watch::Receiver<bool>,
        deadline: Instant,
    ) -> AdapterFuture<'a, Box<dyn OwnedLlamaLease>>;
}

pub struct LlamaBenchmark(pub Arc<dyn OwnedLlamaAuthority>);

impl TuningBackend for LlamaBenchmark {
    fn inventory(&self) -> AdapterFuture<'_, Inventory> {
        self.0.inventory()
    }

    fn prepare<'a>(
        &'a self,
        target: &'a Target,
        memory: MemoryApproval,
        cancel: watch::Receiver<bool>,
        deadline: Instant,
    ) -> AdapterFuture<'a, Box<dyn TuningSweep + 'a>> {
        Box::pin(async move {
            if target.backend != Backend::LlamaCpp {
                return Err(Unavailable::UnsupportedBackend);
            }
            let sweep = self.0.prepare(target, memory, cancel, deadline).await?;
            Ok(Box::new(LlamaSweep(sweep)) as Box<dyn TuningSweep>)
        })
    }
}

struct LlamaSweep<'a>(Box<dyn OwnedLlamaSweep + 'a>);

impl TuningSweep for LlamaSweep<'_> {
    fn start<'a>(
        &'a self,
        profile: &'a Profile,
        cancel: watch::Receiver<bool>,
        deadline: Instant,
    ) -> AdapterFuture<'a, Box<dyn TuningWorker>> {
        Box::pin(async move {
            let lease = self.0.reserve(profile, cancel, deadline).await?;
            Ok(Box::new(Worker {
                lease,
                cached: None,
            }) as Box<dyn TuningWorker>)
        })
    }
}

type CachedPrompt = Option<(Pattern, u32, Vec<u32>)>;

struct Worker {
    lease: Box<dyn OwnedLlamaLease>,
    // Immutable per workload in this case; cache only tokenizer output, not
    // inference KV state. Never retain model completion content.
    cached: CachedPrompt,
}

fn classify(error: HttpError) -> Unavailable {
    match error {
        HttpError::Protocol | HttpError::Incomplete | HttpError::Limit => {
            Unavailable::InvalidEvidence
        }
        HttpError::Canceled => Unavailable::Cancelled,
        HttpError::Stopped | HttpError::WrongService => Unavailable::IdentityChanged,
        HttpError::Timeout => Unavailable::Deadline,
        _ => Unavailable::WorkerUnavailable,
    }
}

async fn measure_on_connection(
    transport: &mut OwnedTransport,
    alias: &str,
    cached: &mut CachedPrompt,
    capacity: &mut RequestCapacity,
    cancel: &mut watch::Receiver<bool>,
    deadline: Instant,
) -> Result<Sample, Unavailable> {
    // Check on this same owned connection before using even a cached prompt
    // or starting the measurement clock. Nothing is polled per token.
    let reported = transport
        .chat_context_tokens(alias, cancel, deadline)
        .await
        .map_err(|error| match error {
            HttpError::WrongService
            | HttpError::Stopped
            | HttpError::Canceled
            | HttpError::Timeout => classify(error),
            _ => Unavailable::EffectiveContextUnverified,
        })?;
    capacity.attest_effective(reported)?;
    let workload = capacity.workload();
    if !cached.as_ref().is_some_and(|(pattern, length, _)| {
        *pattern == workload.pattern && *length == workload.prompt_tokens
    }) {
        let value = transport
            .post_json(
                JsonEndpoint::Tokenize,
                llama_protocol::tokenize_request(workload),
                128 * 1024,
                cancel,
                deadline,
            )
            .await
            .map_err(classify)?;
        let prompt = llama_protocol::prompt(&value, workload.prompt_tokens)?;
        *cached = Some((workload.pattern, workload.prompt_tokens, prompt));
    }
    let prompt = &cached.as_ref().ok_or(Unavailable::InvalidEvidence)?.2;
    let body = llama_protocol::completion_request(prompt, workload);
    let mut completion = llama_protocol::Completion::start(Instant::now());
    let end = transport
        .post_sse(
            SseEndpoint::Completion,
            body,
            cancel,
            deadline,
            |data, at| {
                completion
                    .observe(data, at)
                    .map_err(|_| HttpError::Protocol)
            },
        )
        .await
        .map_err(classify)?;
    completion.finish(end)
}

impl TuningWorker for Worker {
    fn measure<'a>(
        &'a mut self,
        capacity: &'a mut RequestCapacity,
        mut cancel: watch::Receiver<bool>,
        deadline: Instant,
    ) -> AdapterFuture<'a, Sample> {
        Box::pin(async move {
            let grant = self.lease.grant();
            let mut transport = OwnedTransport::connect(grant, &mut cancel, deadline)
                .await
                .map_err(classify)?;
            measure_on_connection(
                &mut transport,
                grant.model_alias(),
                &mut self.cached,
                capacity,
                &mut cancel,
                deadline,
            )
            .await
        })
    }

    fn process_peak_rss(&mut self) -> AdapterFuture<'_, Option<u64>> {
        let grant = self.lease.grant().clone();
        Box::pin(async move { Ok(grant.process_peak_rss().await) })
    }

    fn stop(self: Box<Self>) -> AdapterFuture<'static, ()> {
        self.lease.stop()
    }

    fn drain_after_interrupt(self: Box<Self>) -> AdapterFuture<'static, ()> {
        self.lease.drain_after_interrupt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference_tuning::Workload;
    use std::{net::Ipv4Addr, time::Duration};
    use tokio::{
        io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
        net::TcpListener,
    };

    struct Lease(OwnedHttpGrant);
    impl OwnedLlamaLease for Lease {
        fn grant(&self) -> &OwnedHttpGrant {
            &self.0
        }
        fn stop(self: Box<Self>) -> AdapterFuture<'static, ()> {
            Box::pin(async { Ok(()) })
        }
    }

    #[tokio::test]
    async fn actual_owned_loopback_delivery_reaches_tuning_measurement_without_hardware_claim() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let service = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            stream.set_nodelay(true).unwrap();
            let mut stream = BufReader::new(stream);
            let mut line = String::new();
            for expected in [
                "GET /v1/models",
                "GET /props",
                "POST /tokenize",
                "POST /completion",
            ] {
                line.clear();
                stream.read_line(&mut line).await.unwrap();
                assert!(line.starts_with(expected), "{line:?}");
                let mut content_length = 0;
                let mut authorized = false;
                loop {
                    line.clear();
                    assert!(stream.read_line(&mut line).await.unwrap() > 0);
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(length) = line.to_ascii_lowercase().strip_prefix("content-length:")
                    {
                        content_length = length.trim().parse::<usize>().unwrap();
                    }
                    authorized |= line.trim_end() == "authorization: Bearer fixture-local";
                }
                assert!(authorized && content_length < 128 * 1024);
                let mut request_body = vec![0; content_length];
                stream.read_exact(&mut request_body).await.unwrap();
                let (body, content_type) = if expected == "GET /v1/models" {
                    (r#"{"data":[{"id":"local-fixture"}]}"#, "application/json")
                } else if expected == "GET /props" {
                    (
                        r#"{"model_alias":"local-fixture","default_generation_settings":{"n_ctx":2048}}"#,
                        "application/json",
                    )
                } else if expected == "POST /tokenize" {
                    let input: serde_json::Value = serde_json::from_slice(&request_body).unwrap();
                    assert_eq!(input["parse_special"], false);
                    (r#"{"tokens":[104,123,536,2]}"#, "application/json")
                } else {
                    let input: serde_json::Value = serde_json::from_slice(&request_body).unwrap();
                    assert_eq!(input["prompt"].as_array().unwrap().len(), 128);
                    assert_eq!(input["n_predict"], 64);
                    assert_eq!(input["cache_prompt"], false);
                    (concat!(
                        "data: {\"stop\":false,\"content\":\"one\",\"tokens\":[42]}\n\n",
                        "data: {\"stop\":true,\"tokens_evaluated\":128,\"tokens_predicted\":64,",
                        "\"truncated\":false,\"stop_type\":\"limit\",",
                        "\"timings\":{\"prompt_n\":128,\"prompt_ms\":0.5,\"predicted_n\":63,\"predicted_ms\":1.2}}\n\n"
                    ),"text/event-stream")
                };
                let header = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\n\r\n",
                    body.len()
                );
                stream.get_mut().write_all(header.as_bytes()).await.unwrap();
                if expected == "POST /completion" {
                    let split = body.find("\n\n").unwrap() + 2;
                    tokio::time::sleep(Duration::from_millis(4)).await;
                    stream
                        .get_mut()
                        .write_all(&body.as_bytes()[..split])
                        .await
                        .unwrap();
                    tokio::time::sleep(Duration::from_millis(4)).await;
                    stream
                        .get_mut()
                        .write_all(&body.as_bytes()[split..])
                        .await
                        .unwrap();
                } else {
                    stream.get_mut().write_all(body.as_bytes()).await.unwrap();
                }
            }
        });
        let (_stop_worker, liveness) = watch::channel(false);
        let (_stop_measurement, cancel) = watch::channel(false);
        let grant = OwnedHttpGrant::new(
            port,
            "local-fixture".into(),
            "fixture-local".into(),
            liveness,
        )
        .unwrap();
        let mut worker = Worker {
            lease: Box::new(Lease(grant)),
            cached: None,
        };
        let workload = Workload::default();
        let mut capacity = RequestCapacity::new(workload, 4096, None);
        let check = worker
            .measure(
                &mut capacity,
                cancel,
                Instant::now() + Duration::from_secs(4),
            )
            .await
            .unwrap()
            .checked(workload)
            .unwrap();
        service.await.unwrap();
        assert_eq!(capacity.verified_effective(), Ok(2048));
        assert!(
            check.first_token_ms.unwrap() > 0.0 && check.first_token_ms == check.first_output_ms
        );
        // Delivery may legitimately coalesce two flushed frames; never
        // invent a token-by-token timing that the client did not see.
        assert!(check.elapsed_ms >= check.first_token_ms.unwrap());
        assert_eq!(check.generated_tokens, 64);
        assert!(check.prefill_tokens_per_second.is_some());
        assert_eq!(worker.process_peak_rss().await.unwrap(), None);
    }
}

#[cfg(test)]
#[path = "measure_order_tests.rs"]
mod measure_order_tests;
