//! Immutable identities for the app's fixed, ordered task inputs. These hashes
//! name unframed UTF-8 inputs, not responses or a tokenizer's output.
use super::{hex, tasks, Identity};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::sync::OnceLock;

const LEGACY: [(&str, u8); 9] = [
    ("sum-positive", 8),
    ("negative-magnitude", 8),
    ("garden-plan", 4),
    ("dashboard-markup", 3),
    ("landing-markup", 3),
    ("gallery-markup", 3),
    ("watertight-box", 4),
    ("arrival-motion", 5),
    ("market-data", 4),
];
const TASK_COUNT: usize = 10;
const _: () = assert!(tasks::TASKS.len() == TASK_COUNT);

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
enum Schema {
    AgenticTenV2,
    ObjTenV3,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct FixedWorkload {
    schema: Schema,
    pub(super) input_sha256: [String; TASK_COUNT],
}

impl FixedWorkload {
    pub(super) fn current() -> &'static Self {
        static VALUE: OnceLock<FixedWorkload> = OnceLock::new();
        VALUE.get_or_init(|| Self {
            schema: Schema::ObjTenV3,
            input_sha256: std::array::from_fn(|i| {
                hex(&Sha256::digest(tasks::TASKS[i].input().as_bytes()))
            }),
        })
    }

    fn valid(&self) -> bool {
        self.input_sha256.iter().enumerate().all(|(i, d)| {
            d.len() == 64
                && d.bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                && !self.input_sha256[..i].contains(d)
        })
    }
}

impl Identity {
    pub(super) fn roster_len(&self) -> usize {
        if self.fixed_workload.is_some() {
            TASK_COUNT
        } else {
            LEGACY.len()
        }
    }

    pub(super) fn position(&self, index: usize) -> (&'static str, u8, usize) {
        let count = self.roster_len();
        let i = index % count;
        // Stored schema positions are frozen independently of the current
        // runner. A future suite must use a new schema, not relabel old rows.
        let (id, checks) = if i == 6 && self.obj_workload() {
            ("watertight-obj", 4)
        } else {
            LEGACY.get(i).copied().unwrap_or(("preview-recovery", 6))
        };
        (id, checks, 1 + index / count)
    }

    fn obj_workload(&self) -> bool {
        self.fixed_workload
            .as_ref()
            .is_some_and(|workload| workload.schema == Schema::ObjTenV3)
    }

    pub(super) fn valid_artifact(&self, task_id: &str, reading: &super::Reading) -> bool {
        let requires_artifact = self.obj_workload()
            && task_id == "watertight-obj"
            && reading.score
                == (super::Score {
                    passed: 4,
                    checks: 4,
                });
        match &reading.artifact {
            Some(artifact) => requires_artifact && artifact.verified(),
            None => !requires_artifact,
        }
    }

    pub(super) fn valid_workload(&self) -> bool {
        let current = self.suite_sha256 == env!("RUSTY_EVAL_COHORT_SHA256");
        match &self.fixed_workload {
            None => !current,
            Some(f) => f.valid() && (!current || f == FixedWorkload::current()),
        }
    }
}
