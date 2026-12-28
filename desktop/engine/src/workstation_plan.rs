//! Typed host workbench requests. Never marshal a renderer-defined executable,
//! arbitrary path, flags, shell text, package manager, or sudo credentials.
use crate::{checked_selection, install_options::InstallSchema, InstallOptions};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VerifyMode {
    Core,
    Enhanced,
    Build,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Benchmark {
    GpuCapability,
    MemoryBandwidth,
    TensorCore,
    Gemm,
}
impl Benchmark {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::GpuCapability => "gpu-capability",
            Self::MemoryBandwidth => "memory-bandwidth",
            Self::TensorCore => "tensor-core",
            Self::Gemm => "gemm",
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", deny_unknown_fields)]
pub enum HostCheckRequest {
    Verify {
        mode: VerifyMode,
    },
    Benchmark {
        name: Benchmark,
    },
    ScanUpdates {
        #[serde(default)]
        components: Vec<String>,
        #[serde(default, rename = "includeExperimental")]
        include_experimental: bool,
    },
    UpgradeCheck {},
}
impl HostCheckRequest {
    pub(crate) fn arguments(&self) -> Result<Vec<&str>, String> {
        Ok(match self {
            Self::Verify { mode } => vec![match mode {
                VerifyMode::Core => "verify",
                VerifyMode::Enhanced => "verify-enhanced",
                VerifyMode::Build => "verify-build",
            }],
            Self::Benchmark { name } => vec!["run-benchmark", name.name()],
            Self::ScanUpdates {
                components,
                include_experimental,
            } => {
                if !components.is_empty() {
                    checked_selection(components)?;
                }
                let mut arguments = vec![if *include_experimental {
                    "scan-experimental"
                } else {
                    "scan"
                }];
                arguments.extend(components.iter().map(String::as_str));
                arguments
            }
            Self::UpgradeCheck {} => vec!["upgrade-check"],
        })
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", deny_unknown_fields)]
pub enum InstallTarget {
    ManagedGlobal {},
    Named { name: String },
}
impl InstallTarget {
    fn validate(&self) -> Result<(), String> {
        let Self::Named { name } = self else {
            return Ok(());
        };
        let bytes = name.as_bytes();
        if !(1..=64).contains(&bytes.len())
            || !bytes[0].is_ascii_alphanumeric()
            || !bytes
                .iter()
                .all(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            || name.eq_ignore_ascii_case("global")
        {
            return Err("Use 1–64 ASCII letters, digits, underscores or hyphens. Start with a letter or digit; global is reserved.".into());
        }
        Ok(())
    }
    fn command(&self) -> String {
        match self {
            Self::ManagedGlobal {} => "rusty-stack install --global".into(),
            Self::Named { name } => format!("rusty-stack install --env {name}"),
        }
    }
    fn description(&self) -> String {
        match self {
            Self::ManagedGlobal {} => "Requests Rusty Stack’s per-user managed environment at ~/.mlstack/global/, not the system Python installation.".into(),
            Self::Named { name } => format!("Selects the named Python environment ~/.mlstack/envs/{name}/ instead of the managed default."),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", deny_unknown_fields)]
pub enum HostActionRequest {
    Setup {},
    Install {
        target: InstallTarget,
        #[serde(default)]
        options: InstallOptions,
    },
    Update {
        components: Vec<String>,
    },
    Uninstall {},
    Reinstall {
        target: InstallTarget,
    },
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Disposition {
    Terminal,
    ManualOnly,
}

/// Host identity observed by the native bridge for a runnable plan.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "camelCase", deny_unknown_fields)]
pub enum HostActionTarget {
    Linux {},
    FlatpakHost {},
    Wsl2 { distribution: String },
}
impl HostActionTarget {
    const CHANGED: &str = "The execution target changed. Close this review and prepare a new plan before opening a terminal.";

    pub(crate) fn confirm(&self, reviewed: Option<&Self>) -> Result<(), String> {
        if reviewed.is_some_and(|expected| expected != self) {
            return Err(Self::CHANGED.into());
        }
        Ok(())
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HostActionPlan {
    pub disposition: Disposition,
    pub target: Option<HostActionTarget>,
    /// Informational CLI commands, not strings that the desktop interprets.
    pub commands: Vec<String>,
    pub effects: Vec<String>,
    pub cautions: Vec<String>,
}

const UNINSTALL_COMMAND: &str = "rusty-stack uninstall --keep-rocm";
const MANUAL_UNINSTALL_EFFECT: &str = "Keeps ROCm/amdgpu system packages and /opt/rocm; does not request purging ~/.mlstack/. Targets detected Python ML packages in the CLI’s canonical interpreter, Rusty environment/shell sourcing files, and the installed-component registry.";
const MANUAL_UNINSTALL_CAUTION: &str = "Manual only: this installed CLI may request sudo for cleanup even with --keep-rocm, and its normal uninstall notice does not stop for confirmation. Verify the Python target and back up the relevant files before running anything yourself.";
const REVIEWED_TARGET: &str = "--reviewed-target";
const CONFIGURATION_GUIDANCE: &str = "In the terminal, choose components and use Configuration before Confirm. Use n to continue without saving changes; s saves configuration.";
const INSTALL_CAUTION: &str = "The installer may create the environment and fetch packages. Review its component and dependency choices in the terminal; some selected components can affect the host as well as the Python environment. A terminal receipt is not an installation result.";

pub(crate) fn describe_host_action(request: &HostActionRequest) -> Result<HostActionPlan, String> {
    let plan = match request {
        HostActionRequest::Setup {} => HostActionPlan {
            disposition: Disposition::Terminal,
            target: None,
            commands: vec!["cargo install rusty-stack --locked".into()],
            effects: vec!["Builds the Rusty Stack CLI with Cargo and installs it for this host account.".into()],
            cautions: vec!["Cargo requires Rust, an internet connection and disk space for the build. This does not start a stack installation.".into()],
        },
        HostActionRequest::Install { target, options } => {
            target.validate()?;
            let argv = options.arguments()?;
            let mut command = format!("{} {REVIEWED_TARGET}", target.command());
            let mut cautions = vec![INSTALL_CAUTION.into(), CONFIGURATION_GUIDANCE.into()];
            if !argv.is_empty() {
                command.push(' ');
                command.push_str(&argv.join(" "));
                cautions.push("Reviewed ONNX and vLLM settings are for this installation only. They do not select components or change saved defaults. vLLM may use its pinned fallback when no release qualifies or metadata is unavailable.".into());
            }
            HostActionPlan {
                disposition: Disposition::Terminal,
                target: None,
                commands: vec![command],
                effects: vec![
                    target.description(),
                    "Launches the real interactive Rusty Stack installer in this host context."
                        .into(),
                ],
                cautions,
            }
        }
        HostActionRequest::Update { components } => {
            checked_selection(components)?;
            HostActionPlan {
                disposition: Disposition::Terminal,
                target: None,
                commands: vec![format!("rusty-stack update {}", components.join(" "))],
                effects: vec!["Targets the selected manifest components for an interactive compatibility plan.".into()],
                cautions: vec!["Review the actual plan and dependencies in the terminal before approving changes. The desktop does not pass automatic-apply flags.".into()],
            }
        }
        HostActionRequest::Uninstall {} => HostActionPlan {
            disposition: Disposition::ManualOnly,
            target: None,
            commands: vec![UNINSTALL_COMMAND.into()],
            effects: vec![MANUAL_UNINSTALL_EFFECT.into()],
            cautions: vec![MANUAL_UNINSTALL_CAUTION.into()],
        },
        HostActionRequest::Reinstall { target } => {
            target.validate()?;
            HostActionPlan {
                disposition: Disposition::ManualOnly,
            target: None,
                commands: vec![UNINSTALL_COMMAND.into(), target.command()],
                effects: vec![MANUAL_UNINSTALL_EFFECT.into(), target.description()],
                cautions: vec![MANUAL_UNINSTALL_CAUTION.into(), "Review the removal outcome before separately opening the installer. The desktop never runs the CLI’s combined reinstall command because it skips the uninstall confirmation.".into(), INSTALL_CAUTION.into()],
            }
        }
    };
    Ok(plan)
}

impl HostActionRequest {
    pub(crate) fn install_contracts(&self) -> impl Iterator<Item = InstallSchema> {
        [
            matches!(self, Self::Install { .. }).then_some(InstallSchema::Target),
            self.has_install_options().then_some(InstallSchema::Options),
        ]
        .into_iter()
        .flatten()
    }

    pub(crate) fn manual_install(
        &self,
        missing: InstallSchema,
        host: &HostActionTarget,
    ) -> Option<HostActionPlan> {
        let Self::Install { target, .. } = self else {
            return None;
        };
        let where_to_run = match host {
            HostActionTarget::Linux {} => "this Linux machine".into(),
            HostActionTarget::FlatpakHost {} => "the Linux host, outside the Flatpak".into(),
            HostActionTarget::Wsl2 { distribution } => {
                format!("the WSL 2 distribution {distribution}")
            }
        };
        let mut cautions = vec![
            missing.explanation().into(),
            "The shown command is manual guidance only. Check the environment in your terminal before continuing. If the CLI is missing, use Guided setup first.".into(),
            CONFIGURATION_GUIDANCE.into(),
        ];
        if matches!(target, InstallTarget::ManagedGlobal {}) {
            cautions.push("An older companion can use a Python path already saved in ~/.mlstack_env. Confirm the interpreter in the terminal before applying; cancel if it is not the intended one.".into());
        }
        if self.has_install_options() {
            cautions.push("The shown manual command does not apply the advanced choices you selected here. Choose them in Configuration if your terminal installer offers those settings.".into());
        }
        Some(HostActionPlan {
            disposition: Disposition::ManualOnly,
            target: None,
            commands: vec![target.command()],
            effects: vec![format!("Manual steps are for {where_to_run}. Desktop will not open a terminal for this plan.")],
            cautions,
        })
    }

    pub(crate) fn has_install_options(&self) -> bool {
        matches!(self, Self::Install { options, .. } if options.is_active())
    }

    pub(crate) fn terminal_arguments(&self, confirmed: bool) -> Result<Vec<&str>, String> {
        if !confirmed {
            return Err("Review and confirm the terminal plan before opening it.".into());
        }
        match self {
            Self::Setup {} => Ok(vec!["setup"]),
            Self::Install { target, options } => {
                target.validate()?;
                let mut args = match target {
                    InstallTarget::ManagedGlobal {} => vec!["install"],
                    InstallTarget::Named { name } => vec!["install-env", name],
                };
                args.push(REVIEWED_TARGET);
                args.extend(options.arguments()?);
                Ok(args)
            }
            Self::Update { components } => {
                checked_selection(components)?;
                let mut arguments = vec!["update"];
                arguments.extend(components.iter().map(String::as_str));
                Ok(arguments)
            }
            Self::Uninstall {} | Self::Reinstall { .. } => {
                Err("This action is a manual plan only. The desktop does not perform removal or request privileges.".into())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn check(value: Value) -> HostCheckRequest {
        serde_json::from_value(value).unwrap()
    }
    fn action(value: Value) -> HostActionRequest {
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn reviewed_wsl_destination_does_not_follow_a_changed_default() {
        let reviewed: HostActionTarget =
            serde_json::from_value(json!({"kind":"wsl2","distribution":"Ubuntu-Work"})).unwrap();
        assert!(HostActionTarget::Wsl2 {
            distribution: "Ubuntu-Work".into()
        }
        .confirm(Some(&reviewed))
        .is_ok());
        assert!(HostActionTarget::Wsl2 {
            distribution: "Debian".into()
        }
        .confirm(Some(&reviewed))
        .is_err());
        assert!(HostActionTarget::Linux {}.confirm(Some(&reviewed)).is_err());
        assert!(serde_json::from_value::<HostActionTarget>(
            json!({"kind":"linux","distribution":"Ubuntu-Work"})
        )
        .is_err());
    }

    #[test]
    fn finite_request_contract_and_flags() {
        for (input, expected) in [
            (json!({"kind":"verify","mode":"core"}), vec!["verify"]),
            (
                json!({"kind":"verify","mode":"enhanced"}),
                vec!["verify-enhanced"],
            ),
            (
                json!({"kind":"verify","mode":"build"}),
                vec!["verify-build"],
            ),
            (
                json!({"kind":"benchmark","name":"gpu-capability"}),
                vec!["run-benchmark", "gpu-capability"],
            ),
            (
                json!({"kind":"benchmark","name":"memory-bandwidth"}),
                vec!["run-benchmark", "memory-bandwidth"],
            ),
            (
                json!({"kind":"benchmark","name":"tensor-core"}),
                vec!["run-benchmark", "tensor-core"],
            ),
            (
                json!({"kind":"benchmark","name":"gemm"}),
                vec!["run-benchmark", "gemm"],
            ),
            (json!({"kind":"scanUpdates"}), vec!["scan"]),
            (json!({"kind":"scanUpdates","components":[]}), vec!["scan"]),
            (
                json!({"kind":"scanUpdates","components":["pytorch","onnx"]}),
                vec!["scan", "pytorch", "onnx"],
            ),
            (
                json!({"kind":"scanUpdates","includeExperimental":true}),
                vec!["scan-experimental"],
            ),
            (json!({"kind":"upgradeCheck"}), vec!["upgrade-check"]),
        ] {
            assert_eq!(check(input).arguments().unwrap(), expected);
        }
        for unexpected in [
            json!({"kind":"verify","mode":"--build"}),
            json!({"kind":"verify","mode":"core","yes":true}),
            json!({"kind":"benchmark","name":"all"}),
            json!({"kind":"benchmark","name":"llama-cpp"}),
            json!({"kind":"benchmark","name":"pytorch"}),
            json!({"kind":"upgradeCheck","binaryPath":"/elsewhere"}),
            json!({"kind":"scanUpdates","allSafe":true}),
        ] {
            assert!(serde_json::from_value::<HostCheckRequest>(unexpected).is_err());
        }
        for bad in [
            vec!["--yes"],
            vec!["pytorch", "pytorch"],
            vec!["pytorch;echo"],
            vec!["flash-attn-ck", "flash-attn-triton"],
        ] {
            assert!(check(json!({"kind":"scanUpdates","components":bad}))
                .arguments()
                .is_err());
        }
    }

    #[test]
    fn validation_is_identical_for_preview_and_confirmed_handoff() {
        for bad in [
            "",
            ".",
            "..",
            "../alt",
            "a/b",
            "a\\b",
            "a..b",
            "/absolute",
            "--yes",
            "_hidden",
            "-a",
            "name with spaces",
            "a;id",
            "a$(command)",
            "a
",
            "héllo",
            "😺",
            "global",
            "GLOBAL",
            &"x".repeat(65),
        ] {
            let request = action(json!({"kind":"install","target":{"kind":"named","name":bad}}));
            assert!(describe_host_action(&request).is_err(), "{bad:?}");
            assert!(request.terminal_arguments(true).is_err(), "{bad:?}");
        }
        let request =
            action(json!({"kind":"install","target":{"kind":"named","name":"Lab_1-test"}}));
        let view = serde_json::to_value(describe_host_action(&request).unwrap()).unwrap();
        assert_eq!(view["disposition"], "terminal");
        assert_eq!(
            view["commands"],
            json!(["rusty-stack install --env Lab_1-test --reviewed-target"])
        );
        assert_eq!(
            request.terminal_arguments(true).unwrap(),
            ["install-env", "Lab_1-test", "--reviewed-target"]
        );
        assert!(request.terminal_arguments(false).is_err());

        let default = action(json!({"kind":"install","target":{"kind":"managedGlobal"}}));
        assert_eq!(
            describe_host_action(&default).unwrap().commands,
            ["rusty-stack install --global --reviewed-target"]
        );
        assert_eq!(
            default.terminal_arguments(true).unwrap(),
            ["install", "--reviewed-target"]
        );
        assert!(serde_json::from_value::<HostActionRequest>(json!({
            "kind":"install","target":{"kind":"managedGlobal","name":"other"}
        }))
        .is_err());

        let selected = action(json!({"kind":"update","components":["pytorch","onnx"]}));
        assert_eq!(
            selected.terminal_arguments(true).unwrap(),
            ["update", "pytorch", "onnx"]
        );
        assert!(selected.terminal_arguments(false).is_err());
        assert!(action(json!({"kind":"update","components":[]}))
            .terminal_arguments(true)
            .is_err());
        assert!(serde_json::from_value::<HostActionRequest>(json!({
            "kind":"update","components":["pytorch"],"yes":true
        }))
        .is_err());
    }

    #[test]
    fn advanced_install_review_and_launch_use_the_same_fixed_argv() {
        let request = action(json!({
            "kind":"install", "target":{"kind":"named","name":"lab"},
            "options":{"onnxMethod":"migraphx","onnxVersion":"default","vllmVersionLag":0,"vllmMinAgeDays":90}
        }));
        assert!(request.has_install_options());
        assert_eq!(describe_host_action(&request).unwrap().commands,
            ["rusty-stack install --env lab --reviewed-target --onnx-method migraphx --onnx-version default --vllm-version-lag 0 --vllm-min-age-days 90"]);
        assert_eq!(
            request.terminal_arguments(true).unwrap(),
            [
                "install-env",
                "lab",
                "--reviewed-target",
                "--onnx-method",
                "migraphx",
                "--onnx-version",
                "default",
                "--vllm-version-lag",
                "0",
                "--vllm-min-age-days",
                "90"
            ]
        );
        assert!(request.terminal_arguments(false).is_err());
        let inherited =
            action(json!({"kind":"install","target":{"kind":"managedGlobal"},"options":{}}));
        assert!(!inherited.has_install_options());
        assert_eq!(
            inherited.terminal_arguments(true).unwrap(),
            ["install", "--reviewed-target"]
        );
        for invalid in [
            json!({"onnxVersion":"1.25.0"}),
            json!({"onnxMethod":"source","onnxVersion":"1.27.1"}),
            json!({"vllmVersionLag":6}),
            json!({"vllmMinAgeDays":1}),
        ] {
            let request = action(
                json!({"kind":"install","target":{"kind":"managedGlobal"},"options":invalid}),
            );
            assert!(describe_host_action(&request).is_err());
            assert!(request.terminal_arguments(true).is_err());
        }
        assert!(serde_json::from_value::<HostActionRequest>(json!({
            "kind":"install","target":{"kind":"managedGlobal"},"options":{"batch":true}
        }))
        .is_err());
    }

    #[test]
    fn cli_setup_accepts_only_the_interactive_cargo_bootstrap() {
        let request = action(json!({"kind":"setup"}));
        let review = describe_host_action(&request).unwrap();
        assert!(matches!(review.disposition, Disposition::Terminal));
        assert_eq!(review.commands, ["cargo install rusty-stack --locked"]);
        assert!(request.terminal_arguments(false).is_err());
        assert_eq!(request.terminal_arguments(true).unwrap(), ["setup"]);
        assert!(serde_json::from_value::<HostActionRequest>(
            json!({"kind":"setup","args":["--other"]})
        )
        .is_err());
    }

    #[test]
    fn destructive_cli_forms_do_not_run_even_with_confirmation() {
        for (input, commands) in [
            (
                json!({"kind":"uninstall"}),
                vec!["rusty-stack uninstall --keep-rocm"],
            ),
            (
                json!({"kind":"reinstall","target":{"kind":"named","name":"test"}}),
                vec![
                    "rusty-stack uninstall --keep-rocm",
                    "rusty-stack install --env test",
                ],
            ),
        ] {
            let request = action(input);
            let plan = describe_host_action(&request).unwrap();
            assert!(matches!(plan.disposition, Disposition::ManualOnly));
            assert_eq!(plan.commands, commands);
            assert!(plan
                .cautions
                .iter()
                .any(|line| line.contains("does not stop for confirmation")));
            assert!(request.terminal_arguments(true).is_err());
        }
        assert!(serde_json::from_value::<HostActionRequest>(json!({
            "kind":"uninstall","purgeDir":true
        }))
        .is_err());
    }
}
