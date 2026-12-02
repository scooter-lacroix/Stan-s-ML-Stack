//! ComfyUI installer — ports `scripts/install_comfyui.sh`.
//!
//! Clones the ComfyUI repository, installs Python dependencies (excluding
//! torch packages), and creates launcher shim. ComfyUI depends on PyTorch.
//!
//! # Validation Assertions
//!
//! - **VAL-INSTALL-023**: ComfyUI correct git clone and pip install
//! - **VAL-INSTALL-025**: App installers correct target directory
//! - **VAL-INSTALL-047**: ComfyUI declares dependency on PyTorch

// ===========================================================================
// Types
// ===========================================================================

/// A constructed shell command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellCommand {
    /// The program to run.
    pub program: String,
    /// Arguments to pass.
    pub args: Vec<String>,
    /// Environment variables to set.
    pub env: Vec<(String, String)>,
}

impl ShellCommand {
    /// Format as a shell command string.
    pub fn to_command_string(&self) -> String {
        let env_prefix = self
            .env
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(" ");
        let cmd = if self.args.is_empty() {
            self.program.clone()
        } else {
            format!("{} {}", self.program, self.args.join(" "))
        };
        if env_prefix.is_empty() {
            cmd
        } else {
            format!("{env_prefix} {cmd}")
        }
    }
}

/// Configuration for the ComfyUI installer.
#[derive(Debug, Clone)]
pub struct ComfyuiConfig {
    /// Target installation directory.
    pub install_dir: String,
    /// Python binary to use.
    pub python_bin: String,
    /// Whether to run in dry-run mode.
    pub dry_run: bool,
}

impl Default for ComfyuiConfig {
    fn default() -> Self {
        Self {
            install_dir: default_install_dir(),
            python_bin: "python3".to_string(),
            dry_run: false,
        }
    }
}

/// ComfyUI Git repository URL.
pub const REPO_URL: &str = "https://github.com/comfyanonymous/ComfyUI.git";

/// Default branch for ComfyUI.
pub const DEFAULT_BRANCH: &str = "master";

/// Default web port.
pub const WEB_PORT: u16 = 8188;

/// Packages to exclude from requirements.txt filtering.
/// The original script excludes: torch, torchvision, torchaudio, torchsde, sentencepiece.
pub const EXCLUDED_PACKAGES: &[&str] = &[
    "torch",
    "torchvision",
    "torchaudio",
    "torchsde",
    "sentencepiece",
];

/// Rusty-owned pinned ComfyUI Node Manager package.
///
/// Upstream instructs `pip install -U --pre comfyui-manager`; a floating or
/// pre-channel install inside the managed environment would violate exact-pin
/// ownership, so the version is pinned here and bumped consciously.
pub const COMFYUI_MANAGER_PACKAGE: &str = "comfyui-manager==4.2.2";

/// Enables ComfyUI-Manager's matrix sharing feature when present.
pub const MATRIX_NIO_PACKAGE: &str = "matrix-nio==0.26.0";

/// PyOpenGL plus its REQUIRED-TO-MATCH Cython accelerator. Upstream ships
/// `PyOpenGL>=3.1.8` in requirements.txt but omits the accelerator, so every
/// launch logs "No OpenGL_accelerate module loaded" and runs pure-Python.
pub const PYOPENGL_PACKAGE: &str = "PyOpenGL==3.1.10";
pub const PYOPENGL_ACCELERATE_PACKAGE: &str = "PyOpenGL-accelerate==3.1.10";

/// Exact-pin extras Rusty adds to every filtered requirements install.
pub const MANAGED_COMFY_EXTRAS: &[&str] = &[
    COMFYUI_MANAGER_PACKAGE,
    MATRIX_NIO_PACKAGE,
    PYOPENGL_PACKAGE,
    PYOPENGL_ACCELERATE_PACKAGE,
];

/// Normalize requirements and reconcile Rusty-owned extras using the same
/// `packaging` implementation bundled with pip in the target Python. Keeping
/// this in the target interpreter avoids a second, subtly different PEP 508
/// parser in Rust. Pip directives (including nested requirements/constraints)
/// are rejected: only this top-level file is snapshotted and filtered, so
/// passing directives through would bypass both controls. Malformed
/// requirement lines also fail closed rather than being silently lost.
pub fn prepare_requirements(python_bin: &str, filtered_body: &str) -> std::io::Result<String> {
    const SCRIPT: &str = r##"
import re
import sys
from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.utils import canonicalize_name

owned = {
    "comfyui-manager": "4.2.2",
    "matrix-nio": "0.26.0",
    "pyopengl": "3.1.10",
    "pyopengl-accelerate": "3.1.10",
}
lines = sys.stdin.read().splitlines()
out = []
seen = set()
for line in lines:
    s = line.strip()
    if not s or s.startswith("#"):
        out.append(line)
        continue
    # Requirements-file options can alter the install source/selection or
    # recursively load unfiltered files. This covers pip's short, attached,
    # long, and --option=value forms, as well as other directives (editable,
    # index, find-links, binary-selection, etc.). We intentionally reject all
    # option directives rather than trying to maintain an incomplete allowlist.
    # A bare '-' cannot begin a valid PEP 508 project name.
    if s.startswith("-"):
        raise SystemExit(
            "unsupported pip directive in ComfyUI requirements (refusing install): %r; "
            "use direct package requirements only (nested -r/-c files and pip options are not supported)"
            % line
        )
    if s.endswith("\\"):
        raise SystemExit(
            "continued requirements lines are unsupported in ComfyUI requirements (refusing install): %r"
            % line
        )
    # pip accepts whitespace-delimited inline comments; don't confuse URL
    # fragments with comments.
    requirement_text = re.split(r"\s+#", s, maxsplit=1)[0].strip()
    try:
        req = Requirement(requirement_text)
    except Exception as e:
        raise SystemExit("invalid ComfyUI requirement (refusing install): %r: %s" % (line, e))
    name = canonicalize_name(req.name)
    if name not in owned:
        out.append(line)
        continue
    # A PEP 508 marker is evaluated by this target interpreter's packaging
    # implementation, so only an active pin can constrain the install here.
    # Inactive conditional pins are discarded along with other managed-name
    # constraints; active pair pins must agree with the canonical versions.
    active = req.marker is None or req.marker.evaluate()
    specs = list(req.specifier)
    exact = (active and not req.url and len(specs) == 1 and
             specs[0].operator == "==" and "*" not in specs[0].version)
    if exact and name in ("pyopengl", "pyopengl-accelerate"):
        version = specs[0].version
        if version != owned[name]:
            raise SystemExit(
                "incompatible ComfyUI OpenGL pair pin (refusing install): %s==%s; "
                "PyOpenGL and PyOpenGL-accelerate must both match the managed version %s. "
                "Remove the override or update both pins together."
                % (name, version, owned[name])
            )
    if exact:
        # Keep existing ownership semantics for other extras. For the coupled
        # OpenGL pair, normalize to the unconditional managed pins below.
        if name in ("pyopengl", "pyopengl-accelerate"):
            out.append("%s==%s" % (name, owned[name]))
        else:
            out.append(line)
        seen.add(name)
    # Ranges, exclusions, URLs, and marker-scoped entries for an owned package
    # are dropped so they cannot conflict with the unconditional managed pin.
for name, version in owned.items():
    if name not in seen:
        out.append("%s==%s" % (name, version))
sys.stdout.write("\n".join(out) + ("\n" if out else ""))
"##;
    let output = std::process::Command::new(python_bin)
        .args(["-c", SCRIPT])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()?;
    let mut child = output;
    use std::io::Write as _;
    child
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(filtered_body.as_bytes())?;
    let result = child.wait_with_output()?;
    if !result.status.success() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            String::from_utf8_lossy(&result.stderr).trim().to_owned(),
        ));
    }
    String::from_utf8(result.stdout)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

/// Append Rusty-managed extras to a filtered requirements body.
///
/// Idempotent: skips insertion when a requirement for the SAME package name is
/// already present (e.g. re-running against an already-extended body).
///
/// Name comparison is EXACT, never prefix-based. Upstream ships
/// `PyOpenGL>=3.1.8`, and a `starts_with("pyopengl")` check reads that
/// range as "PyOpenGL is handled", silently dropping our `PyOpenGL==3.1.10`
/// pin: pip then keeps an installed 3.1.8 (it satisfies `>=`) while
/// `PyOpenGL-accelerate` is pinned to 3.1.10 — the pair drifts apart even
/// though OpenGL_accelerate hard-rejects version mismatches at import time.
/// Prefix matching also let a `PyOpenGL-accelerate` line suppress the CORE
/// `PyOpenGL` pin.
///
/// So "already handled" means an exact `==` pin for that exact name, and
/// nothing else. A RANGE cannot honour an exact-pin ownership claim, so an
/// upstream range line for an owned name is dropped and the owned pin
/// injected: exactly one requirement for the name survives. An explicit pin
/// (operator edit, or our own line from a previous run) is respected as the
/// ownership statement it is — that is also what keeps re-injection
/// idempotent and what `test_inject_respects_existing_manager_line` pins down.
pub fn inject_managed_extras(filtered_body: &str) -> String {
    // Lowercased package name of a requirement line, up to the first version
    // marker: `PyOpenGL>=3.1.8`, `pyopengl==3.1.8` and marker/extras forms all
    // normalize to `pyopengl`, while `PyOpenGL-accelerate` normalizes to
    // `pyopengl-accelerate` (so it can never shadow the core name).
    fn owned_name(line: &str) -> String {
        // PEP 508 distribution-name token ends before extras, specifiers,
        // direct-reference marker, or the environment marker. Normalize the
        // three equivalent separators mandated by PEP 503/508.
        let requirement = line.split(';').next().unwrap_or(line).trim();
        let name_end = requirement
            .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')))
            .unwrap_or(requirement.len());
        requirement[..name_end]
            .to_ascii_lowercase()
            .chars()
            .fold((String::new(), false), |(mut out, dash), c| {
                if matches!(c, '-' | '_' | '.') {
                    if !dash {
                        out.push('-');
                    }
                    (out, true)
                } else {
                    out.push(c);
                    (out, false)
                }
            })
            .0
    }

    let mut body = String::from(filtered_body);
    for package in MANAGED_COMFY_EXTRAS {
        let name = owned_name(package);
        let mut present = false;
        // Drop retained RANGE/directive lines for an owned name so pip cannot
        // co-resolve them against the owned pin; keep an exact pin, which is
        // an explicit ownership statement (ours from a previous run, or an
        // operator edit) and makes re-injection idempotent.
        let terminated = body.ends_with('\n');
        body = body
            .lines()
            .filter(|line| {
                if owned_name(line) != name {
                    return true;
                }
                let spec = line.split(';').next().unwrap_or(line).trim();
                let is_exact_pin = spec.contains("==")
                    && !spec.contains("!=")
                    && !spec.contains(">=")
                    && !spec.contains("<=")
                    && !spec.contains("~=")
                    && !spec.contains(">")
                    && !spec.contains("<")
                    && !spec.contains('@')
                    && !line.contains(';');
                if is_exact_pin {
                    present = true;
                }
                is_exact_pin
            })
            .collect::<Vec<_>>()
            .join("\n");
        // Re-joining drops the final newline; restore it so a body that is
        // already fully injected comes back byte-identical (true idempotence,
        // not merely "no duplicate pins").
        if terminated && !body.is_empty() {
            body.push('\n');
        }
        if present {
            continue;
        }
        if !body.is_empty() && !body.ends_with('\n') {
            body.push('\n');
        }
        body.push_str("# Rusty-owned extra (pinned per managed-env ownership)\n");
        body.push_str(package);
        body.push('\n');
    }
    body
}

/// Marker file storing the requirements.txt fingerprint captured at the time
/// dependencies were last installed by Rusty.
pub const DEPS_BASELINE_FILE: &str = ".mlstack-requirements.sha256";

/// Atomically publish a hash captured before dependency installation. The
/// caller checks that the source file is unchanged after pip succeeds.
pub fn write_requirements_baseline(
    install_dir: &std::path::Path,
    digest: &str,
) -> std::io::Result<()> {
    if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "requirements fingerprint must be a 64-character SHA-256 hex digest",
        ));
    }
    let baseline = install_dir.join(DEPS_BASELINE_FILE);
    let temp = install_dir.join(format!("{DEPS_BASELINE_FILE}.{}.tmp", std::process::id()));
    std::fs::write(&temp, format!("{digest}\n"))?;
    if let Err(error) = std::fs::rename(&temp, &baseline) {
        let _ = std::fs::remove_file(&temp);
        return Err(error);
    }
    Ok(())
}

/// Exit code used by the launcher when ComfyUI sources drifted past the last
/// managed dependency install (78 = EX_CONFIG convention).
pub const DRIFT_EXIT_CODE: u32 = 78;

fn shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

/// Convert one verified physical ROCr mask to a consistent three-layer mask.
/// Ordinals are physical only at ROCr; HIP/CUDA use positions after ROCr's
/// filtering. Stable GPU UUIDs remain valid unchanged at every layer.
pub fn paired_visibility_masks(rocr_mask: &str) -> (String, String, String) {
    let tokens: Vec<&str> = rocr_mask
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if tokens.is_empty() {
        return (String::new(), String::new(), String::new());
    }
    let rocr = tokens.join(",");
    let uuid_mode = tokens.iter().all(|t| t.starts_with("GPU-") && t.len() > 4);
    if uuid_mode {
        return (rocr.clone(), rocr.clone(), rocr);
    }
    if tokens.iter().all(|t| t.bytes().all(|b| b.is_ascii_digit())) {
        let relative = (0..tokens.len())
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(",");
        return (rocr, relative.clone(), relative);
    }
    // Mixed/unverified identities must never be translated by guessing.
    (String::new(), String::new(), String::new())
}

/// Bash snippet enforcing that `requirements.txt` still matches the baseline
/// recorded at managed-install time. Out-of-band repo updates change the file;
/// without re-running Rusty's dependency step, imports inside newer code fail
/// at launch with missing modules (e.g. sqlalchemy/alembic for the asset DB).
pub fn drift_guard_snippet(install_dir: &str) -> String {
    let requirements = shell_quote(&format!("{install_dir}/requirements.txt"));
    let baseline = shell_quote(&format!("{install_dir}/{DEPS_BASELINE_FILE}"));
    format!(
        r#"# Drift guard: requirements changed since Rusty's last managed install?
if [ -f {requirements} ]; then
    CUR_REQS=$(sha256sum {requirements} 2>/dev/null | cut -d' ' -f1)
    OLD_REQS=$(cat {baseline} 2>/dev/null)
    if [ -n "$CUR_REQS" ] && [ "$CUR_REQS" != "$OLD_REQS" ]; then
        echo "ComfyUI sources drifted since the last managed install (requirements fingerprint mismatch)." >&2
        echo "Dependencies were NOT refreshed; launch refuses to avoid import-time breakage." >&2
        echo "Fix: run Rusty Stack -> Reinstall 'ComfyUI' (re-syncs deps + refreshes this guard), then relaunch." >&2
        exit {code}
    fi
fi
"#,
        requirements = requirements,
        baseline = baseline,
        code = DRIFT_EXIT_CODE
    )
}

/// Directories to preserve during git update.
pub const PRESERVE_DIRS: &[&str] = &["models", "input", "output", "user"];

/// Default ComfyUI installation directory.
pub fn default_install_dir() -> String {
    format!("{}/ComfyUI", std::env::var("HOME").unwrap_or_default())
}

/// The ComfyUI installer.
pub struct ComfyuiInstaller {
    config: ComfyuiConfig,
}

impl ComfyuiInstaller {
    /// Create a new ComfyUI installer with the given config.
    pub fn new(config: ComfyuiConfig) -> Self {
        Self { config }
    }

    /// Create with default config.
    pub fn with_defaults() -> Self {
        Self::new(ComfyuiConfig::default())
    }

    // -----------------------------------------------------------------------
    // Dependency declaration (VAL-INSTALL-047)
    // -----------------------------------------------------------------------

    /// ComfyUI depends on PyTorch with ROCm support.
    pub fn dependencies() -> Vec<&'static str> {
        vec!["pytorch"]
    }

    /// Check if PyTorch is available (via import check command).
    pub fn build_pytorch_check_command(&self) -> ShellCommand {
        ShellCommand {
            program: self.config.python_bin.clone(),
            args: vec!["-c".to_string(), "import torch".to_string()],
            env: vec![],
        }
    }

    // -----------------------------------------------------------------------
    // Command construction (VAL-INSTALL-023, VAL-INSTALL-025)
    // -----------------------------------------------------------------------

    /// Construct the git clone command for ComfyUI.
    ///
    /// The original script runs:
    /// `git clone "https://github.com/comfyanonymous/ComfyUI.git" "$COMFYUI_DIR"`
    pub fn build_git_clone_command(&self) -> ShellCommand {
        ShellCommand {
            program: "git".to_string(),
            args: vec![
                "clone".to_string(),
                REPO_URL.to_string(),
                self.config.install_dir.clone(),
            ],
            env: vec![],
        }
    }

    /// Construct the git update commands for an existing clone.
    ///
    /// The original script runs:
    /// 1. `git -C "$DIR" remote set-head origin -a`
    /// 2. Detect default branch
    /// 3. `git -C "$DIR" checkout "$DEFAULT_BRANCH"`
    /// 4. `git -C "$DIR" fetch --all`
    /// 5. `git -C "$DIR" stash push -u` (if user data exists)
    /// 6. `git -C "$DIR" reset --hard "origin/$DEFAULT_BRANCH"`
    /// 7. `git -C "$DIR" stash pop` (if user data was stashed)
    pub fn build_git_update_commands(&self, has_user_data: bool) -> Vec<ShellCommand> {
        let dir = &self.config.install_dir;
        let mut cmds = vec![
            ShellCommand {
                program: "git".to_string(),
                args: vec![
                    "-C".to_string(),
                    dir.clone(),
                    "remote".to_string(),
                    "set-head".to_string(),
                    "origin".to_string(),
                    "-a".to_string(),
                ],
                env: vec![],
            },
            ShellCommand {
                program: "git".to_string(),
                args: vec![
                    "-C".to_string(),
                    dir.clone(),
                    "checkout".to_string(),
                    DEFAULT_BRANCH.to_string(),
                ],
                env: vec![],
            },
            ShellCommand {
                program: "git".to_string(),
                args: vec![
                    "-C".to_string(),
                    dir.clone(),
                    "fetch".to_string(),
                    "--all".to_string(),
                ],
                env: vec![],
            },
        ];

        if has_user_data {
            cmds.push(ShellCommand {
                program: "git".to_string(),
                args: vec![
                    "-C".to_string(),
                    dir.clone(),
                    "stash".to_string(),
                    "push".to_string(),
                    "-u".to_string(),
                    "-m".to_string(),
                    "rusty-stack-preserve-user-data".to_string(),
                    "--".to_string(),
                ]
                .into_iter()
                .chain(PRESERVE_DIRS.iter().map(|s| s.to_string()))
                .collect(),
                env: vec![],
            });
        }

        cmds.push(ShellCommand {
            program: "git".to_string(),
            args: vec![
                "-C".to_string(),
                dir.clone(),
                "reset".to_string(),
                "--hard".to_string(),
                format!("origin/{DEFAULT_BRANCH}"),
            ],
            env: vec![],
        });

        if has_user_data {
            cmds.push(ShellCommand {
                program: "git".to_string(),
                args: vec![
                    "-C".to_string(),
                    dir.clone(),
                    "stash".to_string(),
                    "pop".to_string(),
                ],
                env: vec![],
            });
        }

        cmds
    }

    /// Construct the pip install command for filtered requirements.
    ///
    /// The original script filters out torch/torchvision/torchaudio/torchsde/sentencepiece
    /// from requirements.txt then runs:
    /// `python3 -m pip install -r "$FILTERED_REQS"`
    pub fn build_pip_install_command(&self, requirements_path: &str) -> ShellCommand {
        ShellCommand {
            program: self.config.python_bin.clone(),
            args: vec![
                "-m".to_string(),
                "pip".to_string(),
                "install".to_string(),
                "--break-system-packages".to_string(),
                "-r".to_string(),
                requirements_path.to_string(),
            ],
            env: vec![],
        }
    }

    /// Get the grep filter pattern for excluding packages.
    /// Returns the regex pattern used to filter requirements.txt.
    pub fn requirements_filter_pattern() -> String {
        EXCLUDED_PACKAGES
            .iter()
            .map(|p| format!("^{}", p))
            .collect::<Vec<_>>()
            .join("|")
    }

    /// Construct the launcher shim content.
    ///
    /// Creates a shell script at `~/.local/bin/comfy` that runs:
    /// `cd "$COMFYUI_DIR" && HIP_VISIBLE_DEVICES=$GPUS ... python3 main.py --enable-manager`
    /// preceded by the requirements-drift guard (see [`drift_guard_snippet`]).
    pub fn build_launcher_content(&self, gpu_devices: &str) -> String {
        let (rocr, hip, cuda) = paired_visibility_masks(gpu_devices);
        self.build_launcher_content_with_visibility(&rocr, &hip, &cuda)
    }

    /// Build a launcher with independently verified HIP and CUDA masks.
    /// Inherited variables (including explicit empty masks) take precedence;
    /// generated defaults are used only when each variable is unset.
    pub fn build_launcher_content_with_masks(&self, hip_mask: &str, cuda_mask: &str) -> String {
        self.build_launcher_content_with_visibility("", hip_mask, cuda_mask)
    }

    pub fn build_launcher_content_with_visibility(
        &self,
        rocr_mask: &str,
        hip_mask: &str,
        cuda_mask: &str,
    ) -> String {
        let dir = shell_quote(&self.config.install_dir);
        let python = shell_quote(&self.config.python_bin);
        let visibility_defaults = if rocr_mask.is_empty()
            || hip_mask.is_empty()
            || cuda_mask.is_empty()
        {
            String::new()
        } else {
            format!("if [ -z \"${{ROCR_VISIBLE_DEVICES+x}}\" ] && [ -z \"${{HIP_VISIBLE_DEVICES+x}}\" ] && [ -z \"${{CUDA_VISIBLE_DEVICES+x}}\" ]; then\n    export ROCR_VISIBLE_DEVICES={} HIP_VISIBLE_DEVICES={} CUDA_VISIBLE_DEVICES={}\nfi\n",
                shell_quote(rocr_mask), shell_quote(hip_mask), shell_quote(cuda_mask))
        };
        format!(
            "#!/bin/bash\n# ComfyUI launcher for Stan's ML Stack\n# Verified ROCr mask: {}\n# Verified HIP/CUDA masks: {}, {}\n{}\n{}cd {} || exit $?\nexec {} main.py --enable-manager \"$@\"\n",
            rocr_mask,
            cuda_mask,
            hip_mask,
            drift_guard_snippet(&self.config.install_dir),
            visibility_defaults,
            dir,
            python,
        )
    }

    /// Construct a command that records the requirements fingerprint baseline
    /// after a successful managed dependency install. Launcher drift-guard
    /// comparisons run against this marker.
    pub fn build_record_requirements_baseline_command(&self) -> ShellCommand {
        let requirements = shell_quote(&format!("{}/requirements.txt", self.config.install_dir));
        let temp = shell_quote(&format!(
            "{}/{}.tmp",
            self.config.install_dir, DEPS_BASELINE_FILE
        ));
        let baseline = shell_quote(&format!(
            "{}/{}",
            self.config.install_dir, DEPS_BASELINE_FILE
        ));
        ShellCommand {
            program: "bash".to_string(),
            args: vec![
                "-c".to_string(),
                format!(
                    "sha256sum {requirements} | cut -d' ' -f1 > {temp} && mv {temp} {baseline}",
                    requirements = requirements,
                    temp = temp,
                    baseline = baseline,
                ),
            ],
            env: vec![],
        }
    }

    /// Record a pre-install snapshot digest, rather than hashing a mutable
    /// requirements file after pip has run.
    pub fn build_record_requirements_baseline_command_for_hash(
        &self,
        digest: &str,
    ) -> ShellCommand {
        let digest = if digest.is_empty() { "" } else { digest };
        let temp = shell_quote(&format!(
            "{}/{}.tmp",
            self.config.install_dir, DEPS_BASELINE_FILE
        ));
        let baseline = shell_quote(&format!(
            "{}/{}",
            self.config.install_dir, DEPS_BASELINE_FILE
        ));
        ShellCommand {
            program: "bash".to_string(),
            args: vec![
                "-c".to_string(),
                format!(
                    "printf '%s\\n' {digest} > {temp} && mv {temp} {baseline}",
                    temp = temp,
                    baseline = baseline,
                    digest = shell_quote(digest),
                ),
            ],
            env: vec![],
        }
    }

    /// Construct the systemd service unit content.
    ///
    /// ExecStart routes through the launcher shim so the drift guard applies
    /// to systemd launches identically to manual ones.
    pub fn build_systemd_service(&self, gpu_devices: &str, home: &str) -> String {
        self.build_systemd_service_with_masks(gpu_devices, gpu_devices, home)
    }

    /// Render systemd syntax separately from shell quoting. Mask assignment is
    /// intentionally in the launcher, which can preserve inherited variables.
    pub fn build_systemd_service_with_masks(
        &self,
        _hip_mask: &str,
        _cuda_mask: &str,
        home: &str,
    ) -> String {
        fn systemd_quote(value: &str) -> String {
            value
                .replace('%', "%%")
                .replace('\\', "\\\\")
                .replace('"', "\\\"")
        }
        let install_dir = systemd_quote(&self.config.install_dir);
        let home_dir = systemd_quote(home);
        format!(
            "[Unit]\nDescription=ComfyUI - Node-based UI for Stable Diffusion\nAfter=network.target\n\n\
             [Service]\nType=simple\nWorkingDirectory=\"{}\"\n\
             ExecStart=\"{}/.local/bin/comfy\"\nRestart=on-failure\nRestartPreventExitStatus=78\n\n\
             [Install]\nWantedBy=default.target\n",
            install_dir,
            home_dir,
        )
    }

    /// Detect GPU devices — the canonical, iGPU-filtered discrete list.
    ///
    /// Routes through `crate::installer::detect_gpu_list` (Stage 1) so the
    /// integrated GPU is never included and no dGPU is missed. Baked into the
    /// launcher shim + systemd unit as `HIP_VISIBLE_DEVICES`/`CUDA_VISIBLE_DEVICES`.
    pub fn detect_gpu_devices(&self) -> String {
        crate::installer::detect_gpu_list()
    }

    /// Get the install directory.
    pub fn install_dir(&self) -> &str {
        &self.config.install_dir
    }

    /// Get the repository URL.
    pub fn repo_url(&self) -> &str {
        REPO_URL
    }

    /// Get the default branch.
    pub fn default_branch(&self) -> &str {
        DEFAULT_BRANCH
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_installer(dir: &str) -> ComfyuiInstaller {
        ComfyuiInstaller::new(ComfyuiConfig {
            install_dir: dir.to_string(),
            python_bin: "python3".to_string(),
            dry_run: false,
        })
    }

    // -----------------------------------------------------------------------
    // VAL-INSTALL-023: ComfyUI correct git clone and pip install
    // -----------------------------------------------------------------------

    #[test]
    fn test_git_clone_url_matches_original_script() {
        assert_eq!(
            REPO_URL, "https://github.com/comfyanonymous/ComfyUI.git",
            "URL must match install_comfyui.sh REPO_URL"
        );
    }

    #[test]
    fn test_git_clone_command() {
        let installer = make_installer("/home/user/ComfyUI");
        let cmd = installer.build_git_clone_command();
        assert_eq!(cmd.program, "git");
        assert!(cmd.args.contains(&"clone".to_string()));
        assert!(cmd.args.contains(&REPO_URL.to_string()));
        assert!(cmd.args.contains(&"/home/user/ComfyUI".to_string()));
    }

    #[test]
    fn test_git_clone_command_string() {
        let installer = make_installer("/home/user/ComfyUI");
        let cmd = installer.build_git_clone_command();
        let s = cmd.to_command_string();
        assert!(s.contains("git clone"));
        assert!(s.contains(REPO_URL));
    }

    #[test]
    fn test_pip_install_command() {
        let installer = make_installer("/home/user/ComfyUI");
        let cmd = installer.build_pip_install_command("/tmp/filtered_reqs.txt");
        assert_eq!(cmd.program, "python3");
        assert!(cmd.args.contains(&"-m".to_string()));
        assert!(cmd.args.contains(&"pip".to_string()));
        assert!(cmd.args.contains(&"install".to_string()));
        assert!(cmd.args.contains(&"-r".to_string()));
        assert!(cmd.args.contains(&"/tmp/filtered_reqs.txt".to_string()));
    }

    #[test]
    fn test_requirements_filter_excludes_torch_packages() {
        let pattern = ComfyuiInstaller::requirements_filter_pattern();
        // Pattern should match all excluded packages
        for pkg in EXCLUDED_PACKAGES {
            assert!(pattern.contains(pkg), "Pattern should contain '{pkg}'");
        }
    }

    #[test]
    fn test_excluded_packages_match_original_script() {
        // Original script excludes: torch, torchvision, torchaudio, torchsde, sentencepiece
        assert_eq!(
            EXCLUDED_PACKAGES,
            [
                "torch",
                "torchvision",
                "torchaudio",
                "torchsde",
                "sentencepiece"
            ]
        );
    }

    #[test]
    fn test_default_branch_is_master() {
        // ComfyUI uses 'master' as default branch
        assert_eq!(DEFAULT_BRANCH, "master");
    }

    // -----------------------------------------------------------------------
    // VAL-INSTALL-025: App installers correct target directory
    // -----------------------------------------------------------------------

    #[test]
    fn test_default_install_dir_is_home_comfyui() {
        let config = ComfyuiConfig::default();
        assert!(
            config.install_dir.ends_with("/ComfyUI"),
            "Default dir must end with /ComfyUI, got: {}",
            config.install_dir,
        );
    }

    #[test]
    fn test_custom_install_dir() {
        let installer = make_installer("/opt/apps/ComfyUI");
        assert_eq!(installer.install_dir(), "/opt/apps/ComfyUI");
    }

    // -----------------------------------------------------------------------
    // VAL-INSTALL-047: ComfyUI declares dependency on PyTorch
    // -----------------------------------------------------------------------

    #[test]
    fn test_declares_pytorch_dependency() {
        let deps = ComfyuiInstaller::dependencies();
        assert!(
            deps.contains(&"pytorch"),
            "ComfyUI must declare pytorch as a dependency"
        );
    }

    #[test]
    fn test_git_update_without_user_data() {
        let installer = make_installer("/home/user/ComfyUI");
        let cmds = installer.build_git_update_commands(false);
        // Should have: set-head, checkout, fetch, reset (4 commands, no stash)
        assert_eq!(cmds.len(), 4);
        // Last command should be reset
        let last = cmds.last().unwrap();
        assert!(last.args.contains(&"reset".to_string()));
    }

    #[test]
    fn test_git_update_with_user_data() {
        let installer = make_installer("/home/user/ComfyUI");
        let cmds = installer.build_git_update_commands(true);
        // Should have: set-head, checkout, fetch, stash, reset, stash pop (6 commands)
        assert_eq!(cmds.len(), 6);
        // Should contain stash commands
        let cmd_strings: Vec<String> = cmds.iter().map(|c| c.to_command_string()).collect();
        let has_stash = cmd_strings.iter().any(|s| s.contains("stash"));
        assert!(
            has_stash,
            "Should contain stash commands when user data exists"
        );
    }

    #[test]
    fn test_launcher_content() {
        let installer = make_installer("/home/user/ComfyUI");
        let content = installer.build_launcher_content("0,1");
        assert!(content.starts_with("#!/bin/bash"));
        assert!(content.contains("/home/user/ComfyUI"));
        assert!(content.contains("0,1"));
        assert!(content.contains("'python3' main.py --enable-manager"));
    }

    #[test]
    fn test_managed_reconciliation_uses_pep508_name_and_marker_semantics() {
        let py = std::env::var("PYTHON").unwrap_or_else(|_| "python3".into());
        let exclusion = prepare_requirements(&py, "PyOpenGL!=3.1.10\n")
            .expect("pip packaging parser is available");
        assert!(exclusion
            .to_ascii_lowercase()
            .contains(&PYOPENGL_PACKAGE.to_ascii_lowercase()));
        assert!(!exclusion.contains("!=3.1.10"));
        let marker = prepare_requirements(&py, "PyOpenGL>=3.1.8; python_version == '3.11'\n")
            .expect("valid PEP508 marker");
        assert!(marker
            .to_ascii_lowercase()
            .contains(&PYOPENGL_PACKAGE.to_ascii_lowercase()));
        assert!(!marker.contains("python_version"));
        let tabbed = prepare_requirements(&py, "PyOpenGL==3.1.10\t# managed\n")
            .expect("pip accepts tab-separated comments");
        assert!(tabbed.contains("pyopengl==3.1.10"));
        assert!(!tabbed.contains("# managed"));
        let direct = "demo @ https://example.org/demo.whl#sha256=abcd\t# retained\n";
        let prepared = prepare_requirements(&py, direct).expect("URL fragments are not comments");
        assert!(prepared.contains(direct.trim_end()));
        let normal = prepare_requirements(&py, "other_pkg>=1 # retained\n")
            .expect("ordinary package requirements remain supported");
        assert!(normal.contains("other_pkg>=1 # retained"));
        // Every pip directive is rejected before the caller can write an
        // effective requirements file or invoke pip. Test both separated and
        // attached/equal spellings accepted by pip, for requirements and
        // constraints, plus a non-include directive that could change source.
        for directive in [
            "-r nested.txt\n",
            "-rnested.txt\n",
            "-r=nested.txt\n",
            "--requirement nested.txt\n",
            "--requirement=nested.txt\n",
            "-c constraints.txt\n",
            "-cconstraints.txt\n",
            "-c=constraints.txt\n",
            "--constraint constraints.txt\n",
            "--constraint=constraints.txt\n",
            "--extra-index-url https://example.invalid/simple\n",
        ] {
            let err = prepare_requirements(&py, directive)
                .expect_err("unsupported pip directive must fail closed");
            assert!(
                err.to_string().contains("unsupported pip directive"),
                "unexpected error for {directive:?}: {err}"
            );
        }
        assert!(prepare_requirements(&py, "totally invalid !!!\n").is_err());
    }

    #[test]
    fn test_pyopengl_exact_pins_are_coherent_and_markers_use_target_environment() {
        let py = std::env::var("PYTHON").unwrap_or_else(|_| "python3".into());

        // Inert requirements fixtures: a valid exact pair is normalized to
        // the canonical unconditional pins, while either mismatched member is
        // rejected before pip can install a broken OpenGL_accelerate pair.
        let valid = prepare_requirements(&py, "PyOpenGL==3.1.10\nPyOpenGL-accelerate==3.1.10\n")
            .expect("matching managed pair is valid");
        assert!(valid
            .to_ascii_lowercase()
            .contains(&PYOPENGL_PACKAGE.to_ascii_lowercase()));
        assert!(valid
            .to_ascii_lowercase()
            .contains(&PYOPENGL_ACCELERATE_PACKAGE.to_ascii_lowercase()));
        for mismatch in ["PyOpenGL==3.1.8\n", "PyOpenGL-accelerate==3.1.8\n"] {
            let err = prepare_requirements(&py, mismatch)
                .expect_err("mismatched exact pair member must fail closed");
            assert!(err
                .to_string()
                .contains("incompatible ComfyUI OpenGL pair pin"));
            assert!(err.to_string().contains("Remove the override"));
        }

        // `python_version < '99'` is active in the target interpreter; the
        // complementary marker is inactive. An active mismatch is rejected,
        // but the same mismatch under an inactive marker is safely discarded.
        let active = prepare_requirements(&py, "PyOpenGL==3.1.8; python_version < '99'\n");
        assert!(active.is_err(), "active marker mismatch must be rejected");
        let inactive = prepare_requirements(&py, "PyOpenGL==3.1.8; python_version > '99'\n")
            .expect("inactive marker does not constrain target environment");
        assert!(inactive
            .to_ascii_lowercase()
            .contains(&PYOPENGL_PACKAGE.to_ascii_lowercase()));
        assert!(inactive
            .to_ascii_lowercase()
            .contains(&PYOPENGL_ACCELERATE_PACKAGE.to_ascii_lowercase()));
        assert!(!inactive.contains("python_version"));
    }

    #[test]
    fn test_launcher_quotes_paths_and_preserves_inherited_masks() {
        let mut inst = make_installer("/home/ML User/O'Brien;$(touch nope)");
        inst.config.python_bin = "/opt/Python Env/python;$(echo bad)".into();
        let launcher = inst.build_launcher_content("1,2");
        assert!(launcher.contains("'/home/ML User/O'\\''Brien;$(touch nope)'"));
        assert!(launcher.contains("'/opt/Python Env/python;$(echo bad)' main.py"));
        assert!(launcher.contains("${HIP_VISIBLE_DEVICES+x}"));
        assert!(launcher.contains("${CUDA_VISIBLE_DEVICES+x}"));
        assert!(launcher.contains("${ROCR_VISIBLE_DEVICES+x}"));
        assert!(launcher.contains(
            "&& [ -z \"${HIP_VISIBLE_DEVICES+x}\" ] && [ -z \"${CUDA_VISIBLE_DEVICES+x}\" ]"
        ));
    }

    #[test]
    fn test_verified_gpu_masks_pair_physical_and_relative_ordinals() {
        assert_eq!(
            paired_visibility_masks("1,2"),
            ("1,2".into(), "0,1".into(), "0,1".into())
        );
        assert_eq!(
            paired_visibility_masks("GPU-abc,GPU-def"),
            (
                "GPU-abc,GPU-def".into(),
                "GPU-abc,GPU-def".into(),
                "GPU-abc,GPU-def".into()
            )
        );
        assert_eq!(
            paired_visibility_masks(""),
            (String::new(), String::new(), String::new())
        );
        assert_eq!(
            paired_visibility_masks("GPU-abc,1"),
            (String::new(), String::new(), String::new())
        );
        let no_selection = make_installer("/tmp/comfy").build_launcher_content("");
        assert!(!no_selection.contains("export ROCR_VISIBLE_DEVICES"));
        assert!(!no_selection.contains("export HIP_VISIBLE_DEVICES"));
        assert!(!no_selection.contains("export CUDA_VISIBLE_DEVICES"));
    }

    #[test]
    fn test_requirements_effective_input_is_from_immutable_snapshot() {
        let py = std::env::var("PYTHON").unwrap_or_else(|_| "python3".into());
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("requirements.txt");
        std::fs::write(&source, "first-package==1\n").unwrap();
        let snapshot = std::fs::read_to_string(&source).unwrap();
        std::fs::write(&source, "later-package==2\n").unwrap();
        let effective = prepare_requirements(&py, &snapshot).unwrap();
        assert!(effective.contains("first-package==1"));
        assert!(!effective.contains("later-package==2"));
    }

    #[test]
    fn test_launcher_enforces_requirements_drift_guard() {
        let installer = make_installer("/home/user/ComfyUI");
        let content = installer.build_launcher_content("0,1");
        assert!(content.contains(DEPS_BASELINE_FILE));
        assert!(content.contains(&format!("exit {DRIFT_EXIT_CODE}")));
        assert!(content.contains("Reinstall 'ComfyUI'"));
    }

    #[test]
    fn test_managed_extras_inject_all_pins_idempotently() {
        for package in MANAGED_COMFY_EXTRAS {
            assert!(package.contains("=="), "{package} must be exact-pinned");
            assert!(!package.to_ascii_lowercase().contains("nvidia"));
            assert!(!package.to_ascii_lowercase().contains("cuda"));
        }
        let once = inject_managed_extras("comfy-kitchen==0.2.31\n");
        for package in MANAGED_COMFY_EXTRAS {
            assert!(once.contains(package));
            let twice = inject_managed_extras(&once);
            assert_eq!(
                twice.matches(package).count(),
                1,
                "re-injection of {package} must stay idempotent"
            );
        }
    }

    #[test]
    fn test_upstream_pyopengl_range_is_replaced_by_exact_pin() {
        // Upstream ships a RANGE; an exact-pin owner must win, and the range
        // must not survive to co-resolve a version other than the pin.
        let out = inject_managed_extras("PyOpenGL>=3.1.8\ncomfy-kitchen==0.2.31\n");
        assert_eq!(
            out.lines()
                .filter(|line| line.contains("PyOpenGL=="))
                .count(),
            1,
            "exactly one exact PyOpenGL pin expected: {out}"
        );
        assert!(out.contains(PYOPENGL_PACKAGE));
        assert!(
            !out.contains("PyOpenGL>="),
            "upstream range must be gone: {out}"
        );
        assert!(out.contains(PYOPENGL_ACCELERATE_PACKAGE));
        // unrelated upstream pins untouched
        assert!(out.contains("comfy-kitchen==0.2.31"));
        // And re-injection is byte-idempotent, not just duplicate-free.
        assert_eq!(inject_managed_extras(&out), out);
    }

    #[test]
    fn test_accelerator_line_does_not_suppress_core_pin() {
        // Prefix matching let this line shadow the CORE PyOpenGL pin; names
        // compare exactly, so both pins must be present afterwards.
        let out = inject_managed_extras("PyOpenGL-accelerate==3.1.10\n");
        assert!(out.contains(PYOPENGL_PACKAGE));
        assert_eq!(
            out.lines()
                .filter(|line| line.contains("PyOpenGL=="))
                .count(),
            1,
            "core pin must be injected alongside the accelerator: {out}"
        );
        assert_eq!(
            out.trim_end()
                .lines()
                .filter(|line| line.contains("PyOpenGL-accelerate"))
                .count(),
            1,
            "accelerator pin must not be duplicated: {out}"
        );
        // Reverse direction: the core pin must not suppress the accelerator.
        let reversed = inject_managed_extras(&format!("{PYOPENGL_PACKAGE}\n"));
        assert!(reversed.contains(PYOPENGL_ACCELERATE_PACKAGE));
    }

    #[test]
    fn test_pyopengl_pair_versions_must_match() {
        // OpenGL_accelerate hard-rejects version mismatches against its
        // PyOpenGL at import time; keep the owned pins locked together.
        let gl = PYOPENGL_PACKAGE.rsplit('=').next().unwrap();
        let acc = PYOPENGL_ACCELERATE_PACKAGE.rsplit('=').next().unwrap();
        assert_eq!(gl, acc);
    }

    #[test]
    fn test_inject_respects_existing_manager_line() {
        let body = "# manual\ncomfyui-manager==9.9.9\n";
        let out = inject_managed_extras(body);
        assert!(out.contains("comfyui-manager==9.9.9"));
        assert!(!out.contains("==4.2.2"));
        // other owned extras still arrive
        assert!(out.contains(MATRIX_NIO_PACKAGE));
    }

    #[test]
    fn test_baseline_command_writes_atomic_marker() {
        let installer = make_installer("/home/user/ComfyUI");
        let cmd = installer.build_record_requirements_baseline_command_for_hash("abc123");
        assert_eq!(cmd.program, "bash");
        let joined = cmd.args.join(" ");
        assert!(joined.contains("abc123"));
        assert!(joined.contains(DEPS_BASELINE_FILE));
        assert!(joined.contains(".tmp")); // atomic tmp+rename
        assert!(!joined.contains("sha256sum requirements.txt"));
    }

    #[test]
    fn test_requirements_baseline_publishes_only_sha_and_rejects_bad_digest() {
        let dir = tempfile::tempdir().unwrap();
        let digest = "a".repeat(64);
        write_requirements_baseline(dir.path(), &digest).unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.path().join(DEPS_BASELINE_FILE)).unwrap(),
            format!("{digest}\n")
        );
        assert!(write_requirements_baseline(dir.path(), "not-a-hash").is_err());
    }

    #[test]
    fn test_preserve_dirs_match_original_script() {
        // Original script preserves: models, input, output, user
        assert_eq!(PRESERVE_DIRS, ["models", "input", "output", "user"]);
    }

    #[test]
    fn test_systemd_service_content() {
        let installer = make_installer("/home/user/ComfyUI");
        let svc = installer.build_systemd_service("0,1", "/home/user");
        assert!(svc.contains("[Unit]"));
        assert!(svc.contains("ComfyUI"));
        assert!(!svc.contains("HIP_VISIBLE_DEVICES"));
        // routes through the shim so the drift guard covers systemd launches
        assert!(svc.contains("ExecStart=\"/home/user/.local/bin/comfy\""));
        // drift-guard exit must NOT trigger restart churn
        assert!(svc.contains("RestartPreventExitStatus=78"));
        assert!(!svc.contains("Environment=\"HIP_VISIBLE_DEVICES"));
        assert!(!svc.contains("Environment=\"CUDA_VISIBLE_DEVICES"));
    }

    #[test]
    fn test_systemd_execstart_quotes_spaces_and_specifiers() {
        let installer = make_installer("/home/ML User/ComfyUI%blue");
        let svc = installer.build_systemd_service("0", "/home/ML User%blue");
        assert!(svc.contains("WorkingDirectory=\"/home/ML User/ComfyUI%%blue\""));
        assert!(svc.contains("ExecStart=\"/home/ML User%%blue/.local/bin/comfy\""));
    }
}
