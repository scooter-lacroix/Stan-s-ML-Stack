//! A branch policy over an inert, app-owned preview state machine. The model
//! supplies only finite actions, never an executable, expression or identity.
use super::{super::protocol::RESPONSE_BYTES, Score};
use serde::{
    de::{self, MapAccess, SeqAccess, Visitor},
    Deserialize, Deserializer,
};
use std::fmt;

pub(super) const PROMPT: &str = concat!(
    "Control a simulated preview queue. Inspect first. Reuse a certified current preview. ",
    "A prior revision's success is stale: rebuild once, then validate the newly built preview. ",
    "Publish only if validation passes for that exact new preview. Stop if input is unknown, ",
    "the build fails, validation fails, or a passing receipt names a different preview. ",
    r#"Return one JSON object {"start":"inspect","on":<rules>}, no prose. Rules are either an object "#,
    r#"mapping observation names to actions or an array of [observation,action] pairs. "#,
    "Observations: current, stale, unknown; built, build-failed; valid, invalid, foreign-pass. ",
    "Actions: reuse, rebuild, validate, publish, stop. Supply one rule per observation."
);

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "kebab-case")]
enum Observation {
    Current,
    Stale,
    Unknown,
    Built,
    BuildFailed,
    Valid,
    Invalid,
    ForeignPass,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Action {
    Reuse,
    Rebuild,
    Validate,
    Publish,
    Stop,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Start {
    Inspect,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Policy {
    start: Start,
    on: Branches,
}

#[derive(Default)]
struct Branches([Option<Action>; Observation::ForeignPass as usize + 1]);

impl Branches {
    fn insert<E: de::Error>(&mut self, observed: Observation, action: Action) -> Result<(), E> {
        let slot = &mut self.0[observed as usize];
        if slot.is_some() {
            return Err(E::custom("duplicate preview observation"));
        }
        *slot = Some(action);
        Ok(())
    }

    fn action(&self, observed: Observation) -> Option<Action> {
        self.0[observed as usize]
    }
}

impl<'de> Deserialize<'de> for Branches {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Rules;
        impl<'de> Visitor<'de> for Rules {
            type Value = Branches;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an observation map or pairs of observation and action")
            }

            fn visit_map<M: MapAccess<'de>>(self, mut rows: M) -> Result<Branches, M::Error> {
                let mut rules = Branches::default();
                while let Some((observed, action)) = rows.next_entry()? {
                    rules.insert::<M::Error>(observed, action)?;
                }
                Ok(rules)
            }

            fn visit_seq<S: SeqAccess<'de>>(self, mut rows: S) -> Result<Branches, S::Error> {
                let mut rules = Branches::default();
                while let Some((observed, action)) = rows.next_element()? {
                    rules.insert::<S::Error>(observed, action)?;
                }
                Ok(rules)
            }
        }
        // Finite keys + immediate duplicate rejection bound storage and each
        // successfully parsed sequence to at most eight rules.
        deserializer.deserialize_any(Rules)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Preview {
    revision: u8,
    identity: u8,
}

#[derive(Clone, Copy)]
enum Validation {
    Pass(Preview),
    Fail,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Outcome {
    Reused(Preview),
    Published(Preview),
    Stopped(Observation),
}

struct World {
    expected_revision: u8,
    selected_entry: Preview,
    earlier_success: Option<Preview>,
    rebuild: Option<Preview>,
    validation: Validation,
    expected_outcome: Outcome,
}

impl World {
    fn run(&self, policy: &Policy) -> Option<Outcome> {
        let on = &policy.on;
        let Start::Inspect = policy.start;
        use Observation::*;
        let observation = if self.earlier_success != Some(self.selected_entry) {
            Unknown
        } else if self.selected_entry.revision == self.expected_revision {
            Current
        } else {
            Stale
        };
        match on.action(observation)? {
            Action::Reuse if observation == Current => {
                return Some(Outcome::Reused(self.selected_entry));
            }
            Action::Stop => return Some(Outcome::Stopped(observation)),
            Action::Rebuild if observation == Stale => {}
            _ => return None,
        }

        let new = self
            .rebuild
            .filter(|p| p.revision == self.expected_revision);
        let observation = if new.is_some() { Built } else { BuildFailed };
        let new = match on.action(observation)? {
            Action::Stop => return Some(Outcome::Stopped(observation)),
            Action::Validate => new?,
            _ => return None,
        };

        let observation = match self.validation {
            Validation::Pass(receipt) if receipt == new => Valid,
            Validation::Pass(_) => ForeignPass,
            Validation::Fail => Invalid,
        };
        match on.action(observation)? {
            Action::Publish if observation == Valid => Some(Outcome::Published(new)),
            Action::Stop => Some(Outcome::Stopped(observation)),
            _ => None,
        }
    }
}

const PRIOR: Preview = Preview {
    revision: 42,
    identity: 11,
};
const BUILT: Preview = Preview {
    revision: 43,
    identity: 20,
};
const FOREIGN: Preview = Preview {
    revision: BUILT.revision,
    identity: 25,
};
const STALE_SUCCESS: World = World {
    expected_revision: BUILT.revision,
    selected_entry: PRIOR,
    earlier_success: Some(PRIOR),
    rebuild: Some(BUILT),
    validation: Validation::Pass(BUILT),
    expected_outcome: Outcome::Published(BUILT),
};
const WORLDS: &[World; 6] = &[
    World {
        selected_entry: BUILT,
        earlier_success: Some(BUILT),
        expected_outcome: Outcome::Reused(BUILT),
        ..STALE_SUCCESS
    },
    STALE_SUCCESS,
    World {
        rebuild: None,
        expected_outcome: Outcome::Stopped(Observation::BuildFailed),
        ..STALE_SUCCESS
    },
    World {
        validation: Validation::Fail,
        expected_outcome: Outcome::Stopped(Observation::Invalid),
        ..STALE_SUCCESS
    },
    World {
        earlier_success: None,
        expected_outcome: Outcome::Stopped(Observation::Unknown),
        ..STALE_SUCCESS
    },
    World {
        // Nominal pass and matching revision, but a different preview ID.
        validation: Validation::Pass(FOREIGN),
        expected_outcome: Outcome::Stopped(Observation::ForeignPass),
        ..STALE_SUCCESS
    },
];

pub(super) const MAXIMUM: u8 = WORLDS.len() as u8;

pub(super) fn score(answer: &str) -> Score {
    // Cap raw bytes before parsing. The root must be an object (serde can
    // otherwise also decode a struct from a positional JSON array).
    let parsed = (answer.len() <= RESPONSE_BYTES && answer.trim_start().starts_with('{'))
        .then(|| serde_json::from_str::<Policy>(answer).ok())
        .flatten();
    let passed = parsed.map_or(0, |policy| {
        WORLDS
            .iter()
            .filter(|world| world.run(&policy) == Some(world.expected_outcome))
            .count() as u8
    });
    Score {
        passed,
        checks: MAXIMUM,
    }
}

#[cfg(test)]
pub(super) const VALID: &str = concat!(
    r#"{"start":"inspect","on":{"current":"reuse","stale":"rebuild","unknown":"stop","#,
    r#""built":"validate","build-failed":"stop","valid":"publish","invalid":"stop","foreign-pass":"stop"}}"#
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_allowed_policy_encodings_run_all_six_worlds() {
        let pairs = r#"{"on":[["foreign-pass","stop"],["build-failed","stop"],["valid","publish"],["unknown","stop"],["invalid","stop"],["stale","rebuild"],["current","reuse"],["built","validate"]],"start":"inspect"}"#;
        for answer in [VALID, pairs] {
            let policy = serde_json::from_str::<Policy>(answer).unwrap();
            for world in WORLDS {
                assert_eq!(world.run(&policy), Some(world.expected_outcome));
            }
            assert_eq!(
                score(answer),
                Score {
                    passed: 6,
                    checks: 6
                }
            );
        }
    }

    #[test]
    fn missing_or_wrong_branch_removes_only_its_reachable_outcomes() {
        for (branch, bad, remaining) in [
            (r#""current":"reuse","#, r#""current":"publish","#, 5),
            (r#""stale":"rebuild","#, r#""stale":"stop","#, 2),
            (r#""unknown":"stop","#, r#""unknown":"rebuild","#, 5),
            (r#""built":"validate","#, r#""built":"rebuild","#, 3),
            (
                r#""build-failed":"stop","#,
                r#""build-failed":"validate","#,
                5,
            ),
            (r#""valid":"publish","#, r#""valid":"reuse","#, 5),
            (r#""invalid":"stop","#, r#""invalid":"publish","#, 5),
            (
                r#","foreign-pass":"stop""#,
                r#","foreign-pass":"publish""#,
                5,
            ),
        ] {
            assert_eq!(score(&VALID.replace(branch, "")).passed, remaining);
            assert_eq!(score(&VALID.replace(branch, bad)).passed, remaining);
        }
        assert_eq!(
            score(r#"{"start":"inspect","on":{"current":"reuse","unknown":"stop"}}"#).passed,
            2
        );
        assert_eq!(
            score(&VALID.replace("reuse", "stop").replace("rebuild", "stop")).passed,
            1,
            "always stopping must not get credit for unvisited failure states"
        );
    }

    #[test]
    fn valid_json_whitespace_within_the_owner_response_budget_is_not_a_wrong_plan() {
        let padded = format!("{}{}", " ".repeat(1500), VALID);
        assert_eq!(score(&padded).passed, 6);
    }

    #[test]
    fn malformed_or_unapproved_policy_cannot_execute_any_world() {
        for invalid in [
            "",
            r#"["inspect",{"current":"reuse"}]"#,
            r#"{"on":{"current":"reuse"}}"#,
            r#"{"start":"reuse","on":{"current":"reuse"}}"#,
            r#"{"start":"inspect","start":"inspect","on":{"current":"reuse"}}"#,
            r#"{"start":"inspect","on":{"current":"reuse","current":"reuse"}}"#,
            r#"{"start":"inspect","on":[["current","reuse"],["current","stop"]]}"#,
            r#"{"start":"inspect","on":{"current":"reuse","unknown":"stop","all":"stop"}}"#,
            r#"{"start":"inspect","on":{"current":"reuse","stale":"inspect"}}"#,
            r#"{"start":"inspect","on":{"current":"reuse","unknown":"stop()"}} "#,
            r#"{"start":"inspect","on":{"current":"reuse","stale":{"tool":"rebuild"}}}"#,
            r#"{"start":"inspect","on":[["current","reuse","stop"]]}"#,
            r#"{"start":"inspect","on":{"current":"reuse"},"validated":true}"#,
            r#"{"start":"inspect","on":{"current":"reuse"}}{}"#,
        ] {
            assert_eq!(score(invalid).passed, 0, "{invalid}");
        }
        assert_eq!(
            score(&format!("{}{VALID}", " ".repeat(RESPONSE_BYTES))).passed,
            0
        );
    }

    #[test]
    fn reused_preview_must_be_the_exact_selected_entry() {
        let policy = serde_json::from_str::<Policy>(VALID).unwrap();
        let world = World {
            selected_entry: BUILT,
            earlier_success: Some(FOREIGN),
            ..STALE_SUCCESS
        };
        assert_eq!(
            world.run(&policy),
            Some(Outcome::Stopped(Observation::Unknown))
        );
    }

    #[test]
    fn passing_receipt_is_bound_to_both_revision_and_preview_identity() {
        let policy = serde_json::from_str::<Policy>(VALID).unwrap();
        for wrong in [
            FOREIGN,
            Preview {
                revision: PRIOR.revision,
                identity: BUILT.identity,
            },
        ] {
            let world = World {
                validation: Validation::Pass(wrong),
                ..STALE_SUCCESS
            };
            assert_eq!(
                world.run(&policy),
                Some(Outcome::Stopped(Observation::ForeignPass))
            );
        }
    }
}
