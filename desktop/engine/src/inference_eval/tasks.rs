//! Original, fixed Rusty Stack fixtures. No model output is run or rendered.
use super::hex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

#[path = "preview_recovery.rs"]
mod preview_recovery;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Category {
    Code,
    Planning,
    Html,
    Geometry,
    Motion,
    Data,
    Agentic,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Oracle {
    PositiveSum,
    NegativeMagnitude,
    Plan,
    Dashboard,
    Landing,
    Gallery,
    BoxMesh,
    Motion,
    Extract,
    PreviewRecovery,
}

pub(super) struct Task {
    pub id: &'static str,
    pub label: &'static str,
    pub category: Category,
    pub prompt: &'static str,
    oracle: Oracle,
}

const DSL: &str = "Do not emit executable code. Return exactly one JSON object with keys reducer, filter, map. Allowed reducer values: sum, count. Allowed filter values: positive, negative, even, odd, all. Allowed map values: identity, absolute. Filter first; map next; reduce last. Empty result reduces to 0.\n";

pub(super) const TASKS: &[Task] = &[
    Task {
        id: "sum-positive",
        label: "Sum strictly positive values",
        category: Category::Code,
        prompt: "Implement a function that sums only strictly positive integers from the input vector. Consider zeros, negatives, duplicates and empty input.",
        oracle: Oracle::PositiveSum,
    },
    Task {
        id: "negative-magnitude",
        label: "Sum negative magnitudes",
        category: Category::Code,
        prompt: "Implement a function that adds the absolute magnitudes of only the negative integers from the input vector. Consider zeros, positives, duplicates and empty input.",
        oracle: Oracle::NegativeMagnitude,
    },
    Task {
        id: "garden-plan",
        label: "Plan a community garden",
        category: Category::Planning,
        prompt: r#"Return exactly one JSON array of distinct step names for a garden, no explanation. Required: survey, get-soil, plant, water. Precedence: survey before get-soil; get-soil before plant; plant before water. Optional: mulch after plant, before water; decorate after water. Costs in minutes: survey 3, get-soil 2, plant 3, water 2, mulch 2, decorate 3. Budget 12 minutes. Include one optional useful step (mulch or decorate) if it fits."#,
        oracle: Oracle::Plan,
    },
    Task {
        id: "dashboard-markup",
        label: "Mark up a small dashboard",
        category: Category::Html,
        prompt: "Return exactly the static HTML main fragment, without Markdown or attributes. Use main > h1('Garden status'), then section > h2('Today') + dl containing dt('Beds ready'), dd('4'), dt('Water tanks'), dd('2'), in this order. Use lowercase tags and matching closing tags. No scripts, styles, assets or links.",
        oracle: Oracle::Dashboard,
    },
    Task {
        id: "landing-markup",
        label: "Mark up an event landing page",
        category: Category::Html,
        prompt: "Return exactly the static HTML main fragment, without Markdown or attributes. Use main > header with h1('Open garden day') and p('Saturday at noon'), then section > h2('What to bring') and ul with li('Gloves') followed by li('Water'). Use lowercase tags and matching closing tags. No scripts, styles, assets or links.",
        oracle: Oracle::Landing,
    },
    Task {
        id: "gallery-markup",
        label: "Mark up a captioned gallery",
        category: Category::Html,
        prompt: "Return exactly the static HTML main fragment, without Markdown or attributes. Use main > h1('Garden gallery') and two figures. First figure contains p('Seedlings') followed by figcaption('Tray 1'); second contains p('Herbs') followed by figcaption('Bed 2'). Use lowercase tags and matching closing tags. No scripts, styles, assets, images or links.",
        oracle: Oracle::Gallery,
    },
    Task {
        id: "watertight-obj",
        label: "Produce a watertight Wavefront OBJ box",
        category: Category::Geometry,
        prompt: r#"Return only a Wavefront OBJ file for a closed axis-aligned box from (0,0,0) to (2,3,1). Write eight distinct integer vertices as v x y z, followed by six quad faces as f a b c d with positive 1-based vertex indices, one quad for each side. Order each face counter-clockwise seen from outside, with no crossing. Vertex and face order may vary. No comments, other directives, materials, links, Markdown or explanation."#,
        oracle: Oracle::BoxMesh,
    },
    Task {
        id: "arrival-motion",
        label: "Plan a revealing motion sequence",
        category: Category::Motion,
        prompt: r#"Return only a JSON array of keyframes with exactly the keys ms, x, opacity for each frame. All are integers, opacity is a percentage. At 0 ms use x=-40 and opacity=0; at 400 ms land at x=0 and opacity=100; at 600 ms overshoot to x=8 and remain opaque; at 800 ms settle at x=0 with opacity=100. Include exactly these four frames in time order. No CSS, scripts, external paths or extra frames."#,
        oracle: Oracle::Motion,
    },
    Task {
        id: "market-data",
        label: "Extract and total stock records",
        category: Category::Data,
        prompt: r#"An inventory shows apples 6 then 4, pears 2 then 8, and figs 7 then 2. Return exactly one JSON array of objects with keys item and count. Sum each item and sort by descending total, breaking ties by alphabetical item. Use lowercase item names and integer counts. No explanation."#,
        oracle: Oracle::Extract,
    },
    Task {
        id: "preview-recovery",
        label: "Preview recovery",
        category: Category::Agentic,
        prompt: preview_recovery::PROMPT,
        oracle: Oracle::PreviewRecovery,
    },
];

impl Task {
    pub fn input(&self) -> String {
        match self.oracle {
            Oracle::PositiveSum | Oracle::NegativeMagnitude => {
                format!("{DSL}{}\nAnswer:\n", self.prompt)
            }
            _ => format!("{}\nAnswer:\n", self.prompt),
        }
    }

    pub fn score(&self, response: &str) -> Score {
        let answer = || response.trim();
        match self.oracle {
            Oracle::PositiveSum | Oracle::NegativeMagnitude => code(self.oracle, answer()),
            Oracle::Plan => plan(answer()),
            Oracle::Dashboard | Oracle::Landing | Oracle::Gallery => html(self.oracle, answer()),
            Oracle::BoxMesh => geometry(response),
            Oracle::Motion => motion(answer()),
            Oracle::Extract => extraction(answer()),
            // The policy parser bounds the raw answer, including whitespace.
            Oracle::PreviewRecovery => preview_recovery::score(response),
        }
    }

    pub(super) fn artifact(&self, response: &str) -> Option<ArtifactEvidence> {
        (self.oracle == Oracle::BoxMesh)
            .then(|| ArtifactEvidence::from_response(response))
            .flatten()
    }

    pub fn maximum(&self) -> u8 {
        match self.oracle {
            Oracle::PositiveSum | Oracle::NegativeMagnitude => CODE_INPUTS.len() as u8,
            Oracle::Plan | Oracle::BoxMesh | Oracle::Extract => 4,
            Oracle::Dashboard | Oracle::Landing | Oracle::Gallery => 3,
            Oracle::Motion => 5,
            Oracle::PreviewRecovery => preview_recovery::MAXIMUM,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Score {
    pub passed: u8,
    pub checks: u8,
}

const CODE_INPUTS: &[&[i16]] = &[
    &[],
    &[0],
    &[-7, -1],
    &[7, 3, 1],
    &[-2, 7, 1, -9, 0, 2],
    &[-8, -1, 0, 1, 8],
    &[9, 9, -3, -3, 0],
    &[i16::MIN, i16::MAX, i16::MAX, -1],
];

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Reducer {
    Sum,
    Count,
}
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Filter {
    Positive,
    Negative,
    Even,
    Odd,
    All,
}
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Map {
    Identity,
    Absolute,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Program {
    reducer: Reducer,
    filter: Filter,
    map: Map,
}
fn code(oracle: Oracle, answer: &str) -> Score {
    let checks = CODE_INPUTS.len() as u8;
    let Ok(program) = serde_json::from_str::<Program>(answer) else {
        return Score { passed: 0, checks };
    };
    let passed = CODE_INPUTS
        .iter()
        .filter(|input| {
            let input = input.iter().copied().map(i32::from);
            let actual: i32 = input
                .clone()
                .filter(|&n| match program.filter {
                    Filter::Positive => n > 0,
                    Filter::Negative => n < 0,
                    Filter::Even => n % 2 == 0,
                    Filter::Odd => n % 2 != 0,
                    Filter::All => true,
                })
                .map(|n| match (program.reducer, program.map) {
                    (Reducer::Count, _) => 1,
                    (Reducer::Sum, Map::Identity) => n,
                    (Reducer::Sum, Map::Absolute) => n.abs(),
                })
                .sum();
            let expected: i32 = match oracle {
                Oracle::PositiveSum => input.map(|n| n.max(0)).sum(),
                Oracle::NegativeMagnitude => input.map(|n| n.min(0).abs()).sum(),
                _ => unreachable!(),
            };
            actual == expected
        })
        .count() as u8;
    Score { passed, checks }
}

fn plan(answer: &str) -> Score {
    let checks = 4;
    let Ok(steps) = serde_json::from_str::<Vec<String>>(answer) else {
        return Score { passed: 0, checks };
    };
    let allowed = [
        ("survey", 3u8),
        ("get-soil", 2),
        ("plant", 3),
        ("water", 2),
        ("mulch", 2),
        ("decorate", 3),
    ];
    let positions: Vec<_> = allowed
        .iter()
        .map(|&(name, _)| steps.iter().position(|step| step == name))
        .collect();
    let unique = steps.len() <= allowed.len()
        && steps
            .iter()
            .all(|step| allowed.iter().any(|&(name, _)| name == step))
        && steps.iter().collect::<BTreeSet<_>>().len() == steps.len();
    if !unique {
        return Score { passed: 0, checks };
    }
    let [survey, soil, plant, water, mulch, decorate] = positions.as_slice() else {
        unreachable!()
    };
    let required = positions[..4].iter().all(Option::is_some);
    let ordered = before(*survey, *soil)
        && before(*soil, *plant)
        && before(*plant, *water)
        && mulch.is_none_or(|index| before(*plant, Some(index)) && before(Some(index), *water))
        && decorate.is_none_or(|index| before(*water, Some(index)));
    let minutes: u8 = allowed
        .iter()
        .zip(&positions)
        .filter_map(|(&(_, cost), seen)| seen.map(|_| cost))
        .sum();
    // A short/incomplete plan must not pass the budget or optional check.
    let within_budget = required && minutes <= 12;
    let useful = within_budget && ordered && (mulch.is_some() ^ decorate.is_some());
    total([required, ordered, within_budget, useful])
}

fn before(a: Option<usize>, b: Option<usize>) -> bool {
    a.zip(b).is_some_and(|(a, b)| a < b)
}

const DASHBOARD: &[&str] = &[
    "<main>",
    "<h1>",
    "Garden status",
    "</h1>",
    "<section>",
    "<h2>",
    "Today",
    "</h2>",
    "<dl>",
    "<dt>",
    "Beds ready",
    "</dt>",
    "<dd>",
    "4",
    "</dd>",
    "<dt>",
    "Water tanks",
    "</dt>",
    "<dd>",
    "2",
    "</dd>",
    "</dl>",
    "</section>",
    "</main>",
];
const LANDING: &[&str] = &[
    "<main>",
    "<header>",
    "<h1>",
    "Open garden day",
    "</h1>",
    "<p>",
    "Saturday at noon",
    "</p>",
    "</header>",
    "<section>",
    "<h2>",
    "What to bring",
    "</h2>",
    "<ul>",
    "<li>",
    "Gloves",
    "</li>",
    "<li>",
    "Water",
    "</li>",
    "</ul>",
    "</section>",
    "</main>",
];
const GALLERY: &[&str] = &[
    "<main>",
    "<h1>",
    "Garden gallery",
    "</h1>",
    "<figure>",
    "<p>",
    "Seedlings",
    "</p>",
    "<figcaption>",
    "Tray 1",
    "</figcaption>",
    "</figure>",
    "<figure>",
    "<p>",
    "Herbs",
    "</p>",
    "<figcaption>",
    "Bed 2",
    "</figcaption>",
    "</figure>",
    "</main>",
];

fn next_html(input: &str) -> Option<(&str, &str)> {
    let input = input.trim_start_matches(|c: char| c.is_ascii_whitespace());
    if input.is_empty() {
        return None;
    }
    if input.starts_with('<') {
        let i = input.find('>')? + 1;
        return Some(input.split_at(i));
    }
    let (text, rest) = input.split_at(input.find('<').unwrap_or(input.len()));
    let text = text.trim_end_matches(|c: char| c.is_ascii_whitespace());
    Some((text, rest))
}

fn html(oracle: Oracle, mut answer: &str) -> Score {
    // Grammar is a finite sequence of tag tokens with small text leaves,
    // not a browser parser or sanitizer. Never use its result as HTML.
    let expected = match oracle {
        Oracle::Dashboard => DASHBOARD,
        Oracle::Landing => LANDING,
        Oracle::Gallery => GALLERY,
        _ => unreachable!(),
    };
    let zero = Score {
        passed: 0,
        checks: 3,
    };
    let mut leaves = 0;
    let mut correct = 0;
    let mut heading = false;
    let mut heading_present = false;
    for &token in expected {
        let Some((found, remaining)) = next_html(answer) else {
            return zero;
        };
        answer = remaining;
        if token.starts_with('<') {
            if found != token {
                return zero;
            }
            heading = token == "<h1>";
        } else {
            if found.starts_with('<')
                || found.is_empty()
                || found.contains(['&', '>'])
                || found.chars().any(char::is_control)
            {
                return zero;
            }
            leaves += 1;
            correct += usize::from(found == token);
            heading_present |= heading && found == token;
            heading = false;
        }
    }
    if !answer.trim().is_empty() {
        return zero;
    }
    total([true, heading_present, correct == leaves])
}

// The only retained model-produced bytes are a fully validated, bounded
// Wavefront OBJ body. They are never interpreted by a renderer or importer.
// Invalid responses retain the scalar rubric score only.
pub(super) const OBJ_BYTES: usize = 1024;
const OBJ_LINES: usize = 32;
const BOX_LIMITS: [i16; 3] = [2, 3, 1];

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ArtifactFormat {
    WavefrontObj,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ArtifactEvidence {
    format: ArtifactFormat,
    content: String,
    bytes: u16,
    sha256: String,
}

impl ArtifactEvidence {
    fn from_response(response: &str) -> Option<Self> {
        if geometry(response)
            != (Score {
                passed: 4,
                checks: 4,
            })
        {
            return None;
        }
        Some(Self {
            format: ArtifactFormat::WavefrontObj,
            content: response.into(),
            bytes: u16::try_from(response.len()).ok()?,
            sha256: hex(&Sha256::digest(response.as_bytes())),
        })
    }

    pub(super) fn verified(&self) -> bool {
        Self::from_response(&self.content).as_ref() == Some(self)
    }
}

struct Mesh {
    vertices: Vec<[i16; 3]>,
    faces: Vec<[u8; 4]>,
}

fn parse_obj(answer: &str) -> Option<Mesh> {
    if answer.len() > OBJ_BYTES
        || !answer
            .bytes()
            .all(|b| matches!(b, b' '..=b'~' | b'\n' | b'\r' | b'\t'))
        || answer.lines().count() > OBJ_LINES
    {
        return None;
    }
    let mut mesh = Mesh {
        vertices: Vec::with_capacity(8),
        faces: Vec::with_capacity(6),
    };
    for line in answer.lines() {
        // Reject bare CR; CRLF is handled by str::lines.
        if line.contains('\r') {
            return None;
        }
        let mut tokens = line.split_ascii_whitespace();
        match tokens.next() {
            None => continue,
            Some("v") if mesh.vertices.len() < 8 && mesh.faces.is_empty() => {
                let p = [
                    tokens.next()?.parse::<i16>().ok()?,
                    tokens.next()?.parse::<i16>().ok()?,
                    tokens.next()?.parse::<i16>().ok()?,
                ];
                mesh.vertices.push(p);
            }
            Some("f") if mesh.faces.len() < 6 && mesh.vertices.len() == 8 => {
                let mut f = [0; 4];
                for index in &mut f {
                    let token = tokens.next()?;
                    if !token.bytes().all(|b| b.is_ascii_digit()) {
                        return None;
                    }
                    *index = token.parse::<u8>().ok()?.checked_sub(1)?;
                    if *index as usize >= mesh.vertices.len() {
                        return None;
                    }
                }
                mesh.faces.push(f);
            }
            _ => return None,
        }
        if tokens.next().is_some() {
            return None;
        }
    }
    Some(mesh)
}

fn geometry(answer: &str) -> Score {
    let zero = Score {
        passed: 0,
        checks: 4,
    };
    let Some(mesh) = parse_obj(answer) else {
        return zero;
    };
    let vertices = mesh.vertices.len() == 8
        && mesh.vertices.iter().collect::<BTreeSet<_>>().len() == 8
        && mesh
            .vertices
            .iter()
            .all(|p| (0..3).all(|i| p[i] == 0 || p[i] == BOX_LIMITS[i]));
    if !vertices {
        return zero;
    }
    let mut sides = BTreeSet::new();
    let mut complete = mesh.faces.len() == 6;
    let mut cyclic = complete;
    let mut outward = complete;
    for f in mesh.faces.iter().take(6) {
        let [Some(a), Some(b), Some(c), Some(d)] =
            f.map(|index| mesh.vertices.get(usize::from(index)))
        else {
            complete = false;
            cyclic = false;
            outward = false;
            continue;
        };
        let corners = [a, b, c, d];
        let side = (0..3).find(|&i| corners.iter().all(|p| p[i] == a[i]));
        let Some(axis) = side.filter(|&axis| {
            corners.iter().collect::<BTreeSet<_>>().len() == 4 && sides.insert((axis, a[axis]))
        }) else {
            complete = false;
            cyclic = false;
            outward = false;
            continue;
        };
        if !corners
            .iter()
            .zip(corners.iter().cycle().skip(1))
            .all(|(p, q)| (0..3).filter(|&i| p[i] != q[i]).count() == 1)
        {
            cyclic = false;
            outward = false;
            continue;
        }
        let i = (axis + 1) % 3;
        let j = (axis + 2) % 3;
        let normal = (b[i] - a[i]) * (c[j] - a[j]) - (b[j] - a[j]) * (c[i] - a[i]);
        outward &= if a[axis] == 0 { normal < 0 } else { normal > 0 };
    }
    let complete = complete && sides.len() == 6;
    total([
        true,
        complete,
        complete && cyclic,
        complete && cyclic && outward,
    ])
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    ms: u16,
    x: i16,
    opacity: u8,
}
fn motion(answer: &str) -> Score {
    let Ok(frames) = serde_json::from_str::<[Frame; 4]>(answer) else {
        return Score {
            passed: 0,
            checks: 5,
        };
    };
    let targets = [(0, -40, 0), (400, 0, 100), (600, 8, 100), (800, 0, 100)];
    let timing = frames.iter().zip(targets).all(|(f, t)| f.ms == t.0);
    let exact = |i: usize| (frames[i].ms, frames[i].x, frames[i].opacity) == targets[i];
    total([timing, exact(0), exact(1), exact(2), exact(3)])
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Item {
    item: String,
    count: u8,
}
fn extraction(answer: &str) -> Score {
    let Ok(items) = serde_json::from_str::<[Item; 3]>(answer) else {
        return Score {
            passed: 0,
            checks: 4,
        };
    };
    let targets = [("apples", 10), ("pears", 10), ("figs", 9)];
    let found = |(name, count)| {
        items.iter().filter(|i| i.item == name).count() == 1
            && items.iter().any(|i| i.item == name && i.count == count)
    };
    total([
        found(targets[0]),
        found(targets[1]),
        found(targets[2]),
        items
            .iter()
            .zip(targets)
            .all(|(item, (name, _))| item.item == name),
    ])
}

fn total<const N: usize>(values: [bool; N]) -> Score {
    Score {
        passed: values.into_iter().filter(|&passed| passed).count() as u8,
        checks: N as u8,
    }
}

#[cfg(test)]
pub(super) const VALID_OBJ: &str = "v 0 0 0\nv 2 0 0\nv 2 3 0\nv 0 3 0\nv 0 0 1\nv 2 0 1\nv 2 3 1\nv 0 3 1\nf 1 4 3 2\nf 5 6 7 8\nf 1 2 6 5\nf 4 8 7 3\nf 1 5 8 4\nf 2 3 7 6\n";

#[cfg(test)]
mod tests {
    use super::*;
    pub(super) const VALID: &[&str] = &[
        r#"{"reducer":"sum","filter":"positive","map":"identity"}"#,
        r#"{"reducer":"sum","filter":"negative","map":"absolute"}"#,
        r#"["survey","get-soil","plant","mulch","water"]"#,
        "<main><h1>Garden status</h1><section><h2>Today</h2><dl><dt>Beds ready</dt><dd>4</dd><dt>Water tanks</dt><dd>2</dd></dl></section></main>",
        "<main><header><h1>Open garden day</h1><p>Saturday at noon</p></header><section><h2>What to bring</h2><ul><li>Gloves</li><li>Water</li></ul></section></main>",
        "<main><h1>Garden gallery</h1><figure><p>Seedlings</p><figcaption>Tray 1</figcaption></figure><figure><p>Herbs</p><figcaption>Bed 2</figcaption></figure></main>",
        VALID_OBJ,
        r#"[{"ms":0,"x":-40,"opacity":0},{"ms":400,"x":0,"opacity":100},{"ms":600,"x":8,"opacity":100},{"ms":800,"x":0,"opacity":100}]"#,
        r#"[{"item":"apples","count":10},{"item":"pears","count":10},{"item":"figs","count":9}]"#,
        preview_recovery::VALID,
    ];

    #[test]
    fn every_original_case_has_positive_and_task_specific_perturbation() {
        let negative = [
            VALID[0].replace("positive", "all"),
            VALID[1].replace("absolute", "identity"),
            VALID[2].replace("mulch", "decorate"),
            VALID[3].replace("4", "5"),
            VALID[4].replace("Gloves", "Boots"),
            VALID[5].replace("Bed 2", "Bed 9"),
            VALID[6].replace("f 1 4 3 2", "f 1 2 3 4"),
            VALID[7].replace("600", "601"),
            VALID[8].replace("10", "11"),
            VALID[9].replace(r#""foreign-pass":"stop""#, r#""foreign-pass":"publish""#),
        ];
        assert_eq!(TASKS.len(), VALID.len());
        for ((task, good), bad) in TASKS.iter().zip(VALID).zip(negative) {
            let success = task.score(good);
            let failure = task.score(&bad);
            assert_eq!(
                success,
                Score {
                    passed: task.maximum(),
                    checks: task.maximum()
                },
                "{}",
                task.id
            );
            assert_eq!(failure.checks, task.maximum());
            assert!(failure.passed < failure.checks, "{}", task.id);
            assert_eq!(task.score("").passed, 0);
        }
    }

    #[test]
    fn obj_roundtrip_uses_real_file_bytes_and_accepts_permuted_mesh() {
        let task = &TASKS[6];
        assert_eq!(task.id, "watertight-obj");
        // Reverse the vertex and face ordering and remap indices, then use
        // CRLF and legal ASCII whitespace. Not a golden string comparison.
        let lines: Vec<_> = VALID_OBJ.lines().collect();
        let vertices = lines[..8]
            .iter()
            .rev()
            .map(|line| format!("  {line}  \r\n"));
        let faces = lines[8..].iter().rev().map(|line| {
            let f = line
                .split_whitespace()
                .skip(1)
                .map(|i| (9 - i.parse::<u8>().unwrap()).to_string())
                .collect::<Vec<_>>();
            format!("f\t{}\r\n", f.join(" "))
        });
        let obj: String = vertices.chain(faces).collect();
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("box.obj");
        std::fs::write(&path, obj.as_bytes()).unwrap();
        let bytes = std::fs::read(path).unwrap();
        let answer = std::str::from_utf8(&bytes).unwrap();
        assert_eq!(
            task.score(answer),
            Score {
                passed: 4,
                checks: 4
            }
        );
        let artifact = task.artifact(answer).unwrap();
        assert_eq!(artifact.content.as_bytes(), bytes);
        assert_eq!(artifact.sha256, hex(&Sha256::digest(&bytes)));
        assert_eq!(usize::from(artifact.bytes), bytes.len());
        assert!(artifact.verified());
        assert!(TASKS[3].artifact(answer).is_none());
    }

    #[test]
    fn obj_rejects_invalid_geometry_and_non_geometry_content_without_retaining_it() {
        let task = &TASKS[6];
        let invalid = [
            VALID_OBJ.replace("v 0 0 0", "v NaN 0 0"),
            VALID_OBJ.replace("v 0 0 0", "v 0.0 0 0"),
            VALID_OBJ.replace("f 1 4 3 2", "f 0 4 3 2"),
            VALID_OBJ.replace("f 1 4 3 2", "f -1 4 3 2"),
            VALID_OBJ.replace("f 1 4 3 2", "f 1/1 4 3 2"),
            VALID_OBJ.replace("f 1 4 3 2", "f 1 1 3 2"),
            VALID_OBJ.replace("f 1 4 3 2", "f 1 2 3 4"),
            VALID_OBJ.replace("f 1 4 3 2", "f 1 3 4 2"),
            VALID_OBJ.replace("v 2 0 0", "v 0 0 0"),
            VALID_OBJ.replace("f 1 4 3 2\n", ""),
            format!("{VALID_OBJ}mtllib ../../other.mtl\n"),
            format!("{VALID_OBJ}usemtl https://example.invalid\n"),
            format!("{VALID_OBJ}# arbitrary text\n"),
            format!("{VALID_OBJ}{}", " ".repeat(OBJ_BYTES)),
            format!("{VALID_OBJ}{}", "\n".repeat(OBJ_LINES)),
        ];
        for answer in invalid {
            assert!(task.score(&answer).passed < 4, "{answer:?}");
            assert!(task.artifact(&answer).is_none(), "{answer:?}");
        }
        let artifact = task.artifact(VALID_OBJ).unwrap();
        let mut damaged = artifact.clone();
        damaged.content = damaged.content.replace("f 1 4 3 2", "f 1 2 3 4");
        damaged.sha256 = hex(&Sha256::digest(damaged.content.as_bytes()));
        assert!(!damaged.verified());
        let mut bad_hash = artifact.clone();
        bad_hash.sha256 = "0".repeat(64);
        assert!(!bad_hash.verified());
        let mut wrong_size = artifact;
        wrong_size.bytes += 1;
        assert!(!wrong_size.verified());
    }

    #[test]
    fn unsafe_markup_and_unknown_data_are_not_valid_artifacts() {
        assert_eq!(
            TASKS[3]
                .score(&VALID[3].replace("<h1>", "<h1 onload='x'>"))
                .passed,
            0
        );
        assert_eq!(
            TASKS[4]
                .score(&format!("{}<script>x</script>", VALID[4]))
                .passed,
            0
        );
        assert_eq!(
            TASKS[5]
                .score(&VALID[5].replace("Seedlings", "&lt;iframe&gt;"))
                .passed,
            0
        );
        assert_eq!(
            TASKS[0]
                .score(r#"{"reducer":"sum","filter":"positive","map":"identity","code":"x"}"#)
                .passed,
            0
        );
        assert_eq!(
            TASKS[2]
                .score(r#"["survey","survey","get-soil","plant","mulch","water"]"#)
                .passed,
            0
        );
        assert_eq!(TASKS[2].score("[]").passed, 0);
        assert_eq!(
            TASKS[6]
                .score(&VALID[6].replace("f 1 4 3 2", "f 1 3 4 2"))
                .passed,
            2
        );
        assert_eq!(
            TASKS[6]
                .score(&VALID[6].replace("f 1 4 3 2", "f 1 10 4 2"))
                .passed,
            0
        );
    }
}
