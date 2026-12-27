//! Closed observation of an already-terminal, typed CLI benchmark request.
//! This is not a worker identity, complete cleanup proof, or archive authority.
//! Unlike the raw HostCheckReport, the projection carries no diagnostic strings,
//! path, distribution label, CLI/provider label, or arbitrary result JSON.
use crate::{
    process::Report,
    workstation_plan::{Benchmark, HostActionTarget},
};
use serde::{
    de::{self, MapAccess, SeqAccess, Visitor},
    Deserialize, Deserializer, Serialize,
};
use serde_json::{Map, Number, Value};
use std::{collections::HashSet, fmt};

mod notebook;
pub use notebook::{
    BenchmarkNotebook, NotebookPage, NotebookRecord, NotebookRequest, NotebookStorage,
};

const MAX_SAFE: u64 = (1 << 53) - 1;
// Existing process::capture retains at most this many bytes per stream. The
// lossy UTF-8 conversion can expand them; do not grant a larger transcript.
const MAX_OUTPUT: usize = 128 * 1024;

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
enum Scope {
    Linux,
    FlatpakHost,
    Wsl2,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
enum Transport {
    BridgeCompleted,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
enum Cleanup {
    Unconfirmed,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
enum Identity {
    Unverified,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HostBenchmarkObservation {
    schema: u8,
    benchmark: Benchmark,
    source_scope: Scope,
    transport: Transport,
    worker_cleanup: Cleanup,
    cli_identity: Identity,
    exit_code: Option<i32>,
    output_truncated: bool,
    diagnostics_truncated: bool,
    outcome: Outcome,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
enum Rejection {
    OutputTruncated,
    ExitContract,
    MalformedJson,
    OuterContract,
}

#[derive(Debug, Serialize)]
#[serde(
    tag = "state",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
enum Outcome {
    Unusable {
        reason: Rejection,
    },
    Receipt {
        reported_success: bool,
        duration_ms: u64,
        metrics: Metrics,
    },
}

#[derive(Debug, Serialize)]
#[serde(
    tag = "state",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
enum Metrics {
    Unavailable,
    Failed,
    RuntimeUnavailable,
    Inventory {
        probe_reported: bool,
        devices: Vec<Device>,
    },
    Measured {
        #[serde(flatten)]
        reading: Reading,
    },
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct Device {
    index: u64,
    memory_gb: Option<f64>,
    compute_units: Option<u64>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
enum Reading {
    Memory {
        peak: f64,
        samples: [f64; 4],
    },
    Matmul {
        peak: f64,
        samples: [f64; 3],
        bf16: Option<f64>,
        fp32: f64,
    },
    Gemm {
        peak: f64,
        samples: [f64; 3],
    },
}

impl HostBenchmarkObservation {
    /// Only the existing typed host-check terminal path may construct this.
    /// Its Ok(Report) confirms direct bridge exit and stdout/stderr drain;
    /// neither stream capture nor the host supervisor proves all helpers exited.
    pub(super) fn project(name: Benchmark, target: &HostActionTarget, report: &Report) -> Self {
        Self {
            schema: 1,
            benchmark: name,
            source_scope: match target {
                HostActionTarget::Linux {} => Scope::Linux,
                HostActionTarget::FlatpakHost {} => Scope::FlatpakHost,
                HostActionTarget::Wsl2 { .. } => Scope::Wsl2,
            },
            transport: Transport::BridgeCompleted,
            worker_cleanup: Cleanup::Unconfirmed,
            cli_identity: Identity::Unverified,
            exit_code: report.exit_code,
            output_truncated: report.output_truncated,
            diagnostics_truncated: report.diagnostics_truncated,
            outcome: outcome(name, report).unwrap_or_else(|reason| Outcome::Unusable { reason }),
        }
    }
}

// serde_json's normal Value decoder retains the last duplicate JSON key.
// The canonical CLI serializer never emits duplicates; refuse them for a
// prospective native evidence boundary, including nested metric objects.
struct UniqueJson(Value);

impl<'de> Deserialize<'de> for UniqueJson {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_any(UniqueVisitor).map(Self)
    }
}
struct UniqueVisitor;
impl<'de> Visitor<'de> for UniqueVisitor {
    type Value = Value;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("JSON with unique object keys")
    }
    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Value, E> {
        Ok(Value::Bool(v))
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Value, E> {
        Ok(Value::Number(v.into()))
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Value, E> {
        Ok(Value::Number(v.into()))
    }
    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Value, E> {
        Number::from_f64(v)
            .map(Value::Number)
            .ok_or_else(|| E::custom("non-finite number"))
    }
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Value, E> {
        Ok(Value::String(v.to_owned()))
    }
    fn visit_string<E: de::Error>(self, v: String) -> Result<Value, E> {
        Ok(Value::String(v))
    }
    fn visit_unit<E: de::Error>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_none<E: de::Error>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Value, A::Error> {
        let mut values = Vec::new();
        while let Some(UniqueJson(value)) = a.next_element()? {
            values.push(value);
        }
        Ok(Value::Array(values))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Value, A::Error> {
        let mut values = Map::new();
        while let Some(key) = a.next_key::<String>()? {
            if values.contains_key(&key) {
                return Err(de::Error::custom("duplicate object key"));
            }
            let UniqueJson(value) = a.next_value()?;
            values.insert(key, value);
        }
        Ok(Value::Object(values))
    }
}

fn fields(value: &Value) -> Option<&Map<String, Value>> {
    value.as_object()
}
fn counter(value: &Value) -> Option<u64> {
    value.as_u64().filter(|n| *n <= MAX_SAFE)
}
fn rate(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .filter(|n| n.is_finite() && *n > 0.0 && *n <= MAX_SAFE as f64)
}
fn zero(value: &Value) -> bool {
    value.as_f64() == Some(0.0)
}
fn text_shape(value: &Value) -> bool {
    value.as_str().is_some_and(|s| {
        !s.is_empty()
            && s.encode_utf16().count() <= 160
            && s.trim_matches(|c: char| c.is_whitespace() || c == '\u{feff}') == s
            && !s
                .chars()
                .any(|c| c <= '\u{1f}' || ('\u{7f}'..='\u{9f}').contains(&c))
    })
}
fn rates<const N: usize>(values: &Value, peak: &Value) -> Option<(f64, [f64; N])> {
    let values = values.as_array()?;
    if values.len() != N {
        return None;
    }
    let mut samples = [0.0; N];
    for (slot, value) in samples.iter_mut().zip(values) {
        *slot = rate(value)?;
    }
    let peak = rate(peak)?;
    (samples.iter().copied().fold(0.0_f64, f64::max) == peak).then_some((peak, samples))
}
fn has_any(values: &Map<String, Value>, markers: &[&str]) -> bool {
    markers.iter().any(|key| values.contains_key(*key))
}

fn outcome(name: Benchmark, report: &Report) -> Result<Outcome, Rejection> {
    if report.output_truncated || report.output.len() > MAX_OUTPUT {
        return Err(Rejection::OutputTruncated);
    }
    let success = match report.exit_code {
        Some(0) if report.ok => true,
        Some(1) if !report.ok => false,
        _ => return Err(Rejection::ExitContract),
    };
    let UniqueJson(outer): UniqueJson =
        serde_json::from_str(&report.output).map_err(|_| Rejection::MalformedJson)?;
    let duration = counter(&outer["execution_time_ms"]).ok_or(Rejection::OuterContract)?;
    let errors = outer["errors"]
        .as_array()
        .filter(|values| values.iter().all(Value::is_string))
        .ok_or(Rejection::OuterContract)?;
    if outer["name"].as_str() != Some(name.name()) || outer["success"].as_bool() != Some(success) {
        return Err(Rejection::OuterContract);
    }
    let missing = if success {
        Metrics::Unavailable
    } else {
        Metrics::Failed
    };
    let inner = &outer["results"];
    let inner_name = match name {
        Benchmark::GpuCapability => "gpu-info",
        _ => name.name(),
    };
    let metrics = if inner["name"].as_str() == Some(inner_name)
        && inner["success"].as_bool() == Some(success)
        && counter(&inner["execution_time_ms"]) == Some(duration)
        && inner["errors"].as_array() == Some(errors)
    {
        fields(&inner["metrics"])
            .and_then(|m| normalize(name, inner_name, success, errors, m))
            .unwrap_or(missing)
    } else {
        missing
    };
    Ok(Outcome::Receipt {
        reported_success: success,
        duration_ms: duration,
        metrics,
    })
}

const DEGRADED: &[&str] = &["mode", "component", "reason", "available", "gcn_arch"];
const PROBE: &[&str] = &["gpu_runtime_stable", "probe_available", "probe_gcn_arch"];

fn normalize(
    name: Benchmark,
    inner_name: &str,
    success: bool,
    errors: &[Value],
    m: &Map<String, Value>,
) -> Option<Metrics> {
    if !success {
        return (m.get("mode")?.as_str() == Some("degraded")
            && m.get("component")?.as_str() == Some(inner_name)
            && m.get("gpu_runtime_stable")?.as_bool() == Some(false)
            && m.get("reason")?.as_str().is_some_and(|s| !s.is_empty())
            && !errors.is_empty())
        .then_some(Metrics::RuntimeUnavailable);
    }
    if has_any(m, DEGRADED) {
        return None;
    }
    if matches!(name, Benchmark::GpuCapability) {
        let stable = m.get("gpu_runtime_stable")?.as_bool()?;
        let available = m.get("probe_available")?.as_bool()?;
        let arch = m.get("probe_gcn_arch");
        if (if available {
            !arch.is_some_and(text_shape)
        } else {
            arch.is_some()
        }) || (stable && (!available || !errors.is_empty()))
            || (!stable && errors.is_empty())
        {
            return None;
        }
        let raw = m.get("gpus")?.as_array()?;
        if raw.len() > 64 {
            return None;
        }
        let mut seen = HashSet::new();
        let mut local = HashSet::new();
        let mut devices = Vec::with_capacity(raw.len());
        for row in raw {
            let index = counter(&row["index"])?;
            let local_index = counter(&row["local_index"])?;
            if !seen.insert(index)
                || !local.insert(local_index)
                || !text_shape(&row["gpu_model"])
                || !text_shape(&row["gcn_arch"])
            {
                return None;
            }
            let memory_gb = if zero(&row["vram_gb"]) {
                None
            } else {
                Some(rate(&row["vram_gb"])?)
            };
            let compute_units = counter(&row["compute_units"])?;
            // Validate the same CLI label shape but do not retain free-form
            // provider text as a device identity or prospective archive fact.
            devices.push(Device {
                index,
                memory_gb,
                compute_units: (compute_units != 0).then_some(compute_units),
            });
        }
        return Some(Metrics::Inventory {
            probe_reported: stable,
            devices,
        });
    }
    if !errors.is_empty() || has_any(m, PROBE) {
        return None;
    }
    let reading = match name {
        Benchmark::GpuCapability => return None,
        Benchmark::MemoryBandwidth => {
            let (peak, samples) = rates(m.get("hbm_samples_gbps")?, m.get("hbm_peak_gb_s")?)?;
            Reading::Memory { peak, samples }
        }
        Benchmark::TensorCore => {
            let (peak, samples) = rates(m.get("fp16_samples_tflops")?, m.get("fp16_tflops")?)?;
            let bf16 = m.get("bf16_tflops")?;
            let bf16 = if zero(bf16) { None } else { Some(rate(bf16)?) };
            let fp32 = rate(m.get("fp32_tflops")?)?;
            if !zero(m.get("tf32_tflops")?) {
                return None;
            }
            Reading::Matmul {
                peak,
                samples,
                bf16,
                fp32,
            }
        }
        Benchmark::Gemm => {
            let (peak, samples) = rates(m.get("fp16_samples_gflops")?, m.get("fp16_peak_gflops")?)?;
            Reading::Gemm { peak, samples }
        }
    };
    Some(Metrics::Measured { reading })
}

#[cfg(test)]
mod tests;
