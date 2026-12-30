//! Rusty-owned Python tooling and import-time dependencies.
//!
//! Component installers consume exact shared pins, not their own resolver.
//! Complete the required Diffusers runtime closure centrally; its resolver may
//! install missing wheels but cannot replace an installed distribution.

/// Exact Python distributions owned by the Rusty environment.
///
/// Keep this order stable: command construction and audit logs intentionally
/// preserve it.
pub const MANAGED_PYTHON_PACKAGES: [(&str, &str); 11] = [
    // 79.0.1 is a deliberate co-existence pin: vLLM's dependency set requires
    // `setuptools>=77.0.3,<80.0.0` (vllm_multi.rs), so owning an 81.x pin makes
    // every vLLM (re)install downgrade it and trip consumers' strict preflights
    // (the FastVideo install rejection of 2026-08-26). torch's ceiling (<82) and
    // every ROCm build backend accept 79.x. `main` briefly carried 81.0.0 here;
    // that is not satisfiable alongside the vLLM pin and was restored.
    ("setuptools", "79.0.1"),
    ("cmake", "4.4.4"),
    ("scikit-build-core", "1.1.1"),
    ("pathspec", "1.1.1"),
    ("wheel", "0.48.0"),
    ("ninja", "1.13.2"),
    ("imageio", "2.38.1"),
    // FastVideo requires diffusers>=0.38 (CHANGELOG: 0.33.1 -> 0.41.0).
    ("diffusers", "0.41.0"),
    ("remote-pdb", "2.1.0"),
    ("ftfy", "6.3.1"),
    ("wcwidth", "0.2.13"),
];

/// A command targeting the Python interpreter selected by Rusty.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManagedPythonCommand {
    /// Selected Python executable.
    pub program: String,
    /// Arguments passed directly to the executable.
    pub args: Vec<String>,
}

/// Stage a component's missing wheel prerequisites without upgrading the venv.
///
/// Central pins must already exist at their owned versions. All installed
/// distributions constrain the resolver, and only absent wheels are installed.
pub fn guarded_component_prerequisites_command(
    python_bin: impl Into<String>,
    component: &str,
    requirements: &[&str],
) -> ManagedPythonCommand {
    let mut args = vec![
        "-I".to_string(),
        "-c".to_string(),
        include_str!("component_python_wheels.py").to_string(),
        component.to_string(),
        serde_json::json!(requirements).to_string(),
    ];
    args.extend(MANAGED_PYTHON_PACKAGES.map(|(name, version)| format!("{name}=={version}")));
    ManagedPythonCommand {
        program: python_bin.into(),
        args,
    }
}

/// Build a fail-closed, staged transaction for Rusty-owned Python packages and
/// the Diffusers runtime closure.
///
/// The command snapshots the selected private venv before pip is allowed to
/// mutate it. It rejects conflicting owned pins and incompatible preexisting
/// dependency versions, resolves/downloads the entire missing closure to a
/// temporary wheelhouse, then installs only distributions absent from the
/// snapshot. Existing packages are never passed to pip as install targets.
pub fn managed_python_install_command(python_bin: impl Into<String>) -> ManagedPythonCommand {
    let expected = MANAGED_PYTHON_PACKAGES
        .iter()
        .map(|(name, version)| format!("    {name:?}: {version:?},"))
        .collect::<Vec<_>>()
        .join("\n");
    let script = format!(r#"
import importlib.metadata as md
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

cfg = Path(sys.prefix) / "pyvenv.cfg"
if sys.prefix == sys.base_prefix or not cfg.is_file():
    raise SystemExit("Refusing managed Python provisioning outside a private virtualenv")
for line in cfg.read_text(encoding="utf-8").splitlines():
    key, _, value = line.partition("=")
    if key.strip().lower() == "include-system-site-packages" and value.strip().lower() == "true":
        raise SystemExit("Refusing managed Python provisioning in a venv inheriting system sites")

from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.utils import canonicalize_name, parse_wheel_filename
from pip._vendor.packaging.version import Version
expected = {{
{expected}
}}
# Validate names explicitly for pip 23/24's vendored packaging API.
def checked_name(raw_name):
    if not isinstance(raw_name, str) or re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?", raw_name) is None:
        raise SystemExit(f"Invalid Python distribution name: {{raw_name!r}}")
    return canonicalize_name(raw_name)

def read_versions():
    versions = {{}}
    for dist in md.distributions():
        name = checked_name(dist.metadata["Name"])
        version = Version(dist.version)
        if name in versions:
            raise SystemExit(f"Duplicate installed metadata for {{name}}; resolve before provisioning")
        versions[name] = version
    return versions

installed = read_versions()

# Never repair/replace a Rusty-owned package in place. Conflicts stop before
# resolver/download/install, preserving the environment for explicit repair.
for raw_name, raw_version in expected.items():
    name = checked_name(raw_name)
    actual = installed.get(name)
    if actual is not None and actual != Version(raw_version):
        raise SystemExit(f"Conflicting managed pin {{name}}=={{actual}}; expected {{raw_version}}; refusing to clobber")

# Direct runtime requirements must be satisfied by anything already present;
# an incompatible existing version is not an invitation to upgrade it.
extra_requirements = ["huggingface-hub>=1.32.0,<2.0", "safetensors>=0.8.0"]
for raw in extra_requirements:
    req = Requirement(raw)
    name = checked_name(req.name)
    actual = installed.get(name)
    if actual is not None and not req.specifier.contains(actual, prereleases=True):
        raise SystemExit(f"Existing {{name}}=={{actual}} conflicts with required {{req}}; refusing to clobber")

# Snapshot all existing packages as exact constraints. This makes the resolver
# fail closed if any new dependency would require changing a preexisting dist.
requirements = [f"{{name}}=={{version}}" for name, version in expected.items()
                if checked_name(name) not in installed]
# Always ask the resolver to validate Diffusers' complete closure, even when
# its exact managed wheel is already present.
diffusers = checked_name("diffusers")
if diffusers in installed:
    requirements.append(f"diffusers=={{installed[diffusers]}}")
requirements.extend(raw for raw in extra_requirements
                    if checked_name(Requirement(raw).name) not in installed)

with tempfile.TemporaryDirectory(prefix="rusty-managed-python-") as directory:
    root = Path(directory)
    wheelhouse = root / "wheels"
    wheelhouse.mkdir()
    constraints = root / "installed-constraints.txt"
    constraints.write_text("".join(f"{{name}}=={{version}}\n" for name, version in sorted(installed.items())),
                           encoding="utf-8")
    requested = root / "requested.txt"
    requested.write_text("".join(f"{{req}}\n" for req in requirements), encoding="utf-8")

    # This phase is read-only with respect to site-packages: it must resolve the
    # full dependency graph and stage binary wheels before the first install.
    subprocess.check_call([
        sys.executable, "-I", "-m", "pip", "--isolated", "download", "--no-input",
        "--disable-pip-version-check", "--no-cache-dir", "--only-binary=:all:",
        "--dest", str(wheelhouse), "--constraint", str(constraints), "-r", str(requested),
    ])

    # Map staged wheels to their exact distributions; don't reinstall anything
    # found in the pre-mutation snapshot, including transitive dependencies.
    staged = []
    staged_versions = {{}}
    staged_urls = {{}}
    for wheel in sorted(wheelhouse.glob("*.whl")):
        name, version, _, _ = parse_wheel_filename(wheel.name)
        name = checked_name(name)
        if name not in installed:
            if name in {{"torch", "torchvision", "torchaudio", "triton", "pytorch-triton-rocm"}} or name.startswith(("nvidia-", "cuda-")):
                raise SystemExit(f"Unsupported GPU runtime dependency in managed Python wheel plan: {{name}}")
            if name in staged_versions:
                raise SystemExit(f"Multiple staged wheels for {{name}}; refusing ambiguous install")
            staged.append(str(wheel))
            staged_versions[name] = version
            staged_urls[name] = wheel.as_uri()
    if not staged:
        print("Managed Python pins and Diffusers runtime dependency closure already present")
        raise SystemExit(0)

    if read_versions() != installed:
        raise SystemExit("Python environment changed during staging; retry without concurrent package managers")
    try:
        subprocess.check_call([
            sys.executable, "-I", "-m", "pip", "--isolated", "install", "--no-input",
            "--disable-pip-version-check", "--no-cache-dir", "--no-index",
            "--find-links", str(wheelhouse), "--no-deps", *staged,
        ])
    except BaseException:
        # Do not remove a same-named package installed concurrently by someone
        # else. Local-wheel installs record the exact staged file URL (PEP 610).
        for dist in md.distributions():
            name = checked_name(dist.metadata["Name"])
            if name not in staged_versions or Version(dist.version) != staged_versions[name]:
                continue
            try:
                origin = json.loads(dist.read_text("direct_url.json") or "{{}}")
            except (ValueError, OSError):
                continue
            if origin.get("url") != staged_urls[name]:
                continue
            subprocess.run([
                sys.executable, "-I", "-m", "pip", "--isolated", "uninstall", "--yes",
                f"{{name}}=={{staged_versions[name]}}",
            ], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        after = read_versions()
        changed = {{name: (version, after.get(name)) for name, version in installed.items()
                   if after.get(name) != version}}
        remaining = sorted(set(after) - set(installed))
        if changed or remaining:
            raise RuntimeError(f"Transaction failed; changed existing: {{changed}}; "
                               f"new distributions still present: {{remaining}}")
        raise

    after = read_versions()
    changed = {{name: (version, after.get(name)) for name, version in installed.items()
               if after.get(name) != version}}
    if changed:
        raise RuntimeError(f"Managed Python transaction changed existing distributions: {{changed}}")
"#);
    ManagedPythonCommand {
        program: python_bin.into(),
        args: vec!["-I".to_string(), "-c".to_string(), script],
    }
}

/// Compatibility name for callers that specifically request Diffusers closure
/// completion. Provisioning is deliberately the same atomic staged operation.
pub fn managed_python_complete_command(python_bin: impl Into<String>) -> ManagedPythonCommand {
    managed_python_install_command(python_bin)
}

/// Verify exact Rusty-owned versions plus direct requirements of the Diffusers
/// runtime and its Hub client, without resolving or changing anything.
pub fn managed_python_verify_command(python_bin: impl Into<String>) -> ManagedPythonCommand {
    let expected = MANAGED_PYTHON_PACKAGES
        .iter()
        .map(|(name, version)| format!("    {name:?}: {version:?},"))
        .collect::<Vec<_>>()
        .join("\n");
    let script = format!(
        r#"import importlib.metadata

expected_versions = {{
{expected}
}}
problems = []
for package, expected_version in expected_versions.items():
    try:
        actual = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        problems.append(f"{{package}}: missing (expected {{expected_version}})")
        continue
    if actual != expected_version:
        problems.append(f"{{package}}: {{actual}} (expected {{expected_version}})")

if not problems:
    try:
        from packaging.requirements import Requirement
    except ImportError:
        # pip is how this environment is provisioned; it carries packaging
        # even when the public packaging distribution is not installed.
        from pip._vendor.packaging.requirements import Requirement
    for owner in ("diffusers", "huggingface-hub"):
        try:
            requirements = importlib.metadata.requires(owner) or ()
        except importlib.metadata.PackageNotFoundError:
            problems.append(f"{{owner}}: missing in the selected Python")
            continue
        for raw in requirements:
            req = Requirement(raw)
            if req.marker is not None and not req.marker.evaluate({{"extra": ""}}):
                continue
            try:
                effective = importlib.metadata.version(req.name)
            except importlib.metadata.PackageNotFoundError:
                problems.append(f"{{owner}} requires {{req}}: not installed in the selected Python")
                continue
            if req.specifier and not req.specifier.contains(effective):
                problems.append(f"{{owner}} requires {{req}}: found {{effective}} in the selected Python")

if problems:
    raise SystemExit("Rusty managed Python dependency mismatch:\n" + "\n".join(problems))
print("Rusty managed Python package versions verified")
"#
    );

    ManagedPythonCommand {
        program: python_bin.into(),
        args: vec!["-I".to_string(), "-c".to_string(), script],
    }
}

#[cfg(test)]
mod tests {
    use super::{
        managed_python_complete_command, managed_python_install_command,
        managed_python_verify_command, MANAGED_PYTHON_PACKAGES,
    };

    const EXPECTED_PACKAGES: [(&str, &str); 11] = [
        ("setuptools", "79.0.1"),
        ("cmake", "4.4.4"),
        ("scikit-build-core", "1.1.1"),
        ("pathspec", "1.1.1"),
        ("wheel", "0.48.0"),
        ("ninja", "1.13.2"),
        ("imageio", "2.38.1"),
        ("diffusers", "0.41.0"),
        ("remote-pdb", "2.1.0"),
        ("ftfy", "6.3.1"),
        ("wcwidth", "0.2.13"),
    ];

    #[test]
    fn install_uses_selected_python_and_exact_argument_order() {
        let command = managed_python_install_command("/managed/python3");
        assert_eq!(command.program, "/managed/python3");
        assert_eq!(command.args[0], "-I");
        assert_eq!(command.args[1], "-c");
        assert_eq!(command.args.len(), 3);
        let script = &command.args[2];
        assert!(script.contains("\"download\""));
        assert!(script.contains("--only-binary=:all:"));
        assert!(script.contains("--constraint"));
        assert!(script.contains("--no-index"));
        assert!(script.contains("--no-deps"));
        assert!(script.contains("staged_versions"));
        assert!(script.contains("Transaction failed"));
    }

    #[test]
    fn managed_transaction_stages_before_install_and_never_clobbers_existing_pins() {
        let command = managed_python_install_command("selected-python");
        let script = &command.args[2];
        let download = script.find("\"download\"").expect("staging phase");
        let install = script.find("\"install\"").expect("install phase");
        assert!(download < install, "dependency resolution must stage before mutation");
        for required in [
            "include-system-site-packages",
            "Conflicting managed pin",
            "installed-constraints.txt",
            "wheelhouse.glob(\"*.whl\")",
            "name not in installed",
            "\"uninstall\"",
            "after.get(name) != version",
        ] {
            assert!(script.contains(required), "transaction missing {required}");
        }
        for forbidden in ["--break-system-packages", "\"--upgrade\"", "\"--index-url\"", "--extra-index-url"] {
            assert!(!script.contains(forbidden), "unsafe transaction option: {forbidden}");
        }
        assert!(script.contains("huggingface-hub>=1.32.0,<2.0"));
        assert!(script.contains("safetensors>=0.8.0"));
    }

    #[test]
    fn managed_package_pins_remain_exact_and_order_stable() {
        assert_eq!(MANAGED_PYTHON_PACKAGES, EXPECTED_PACKAGES);
        let command = managed_python_install_command("selected-python");
        assert_eq!(command.program, "selected-python");
        assert_eq!(command.args.len(), 3);
    }

    #[test]
    fn completion_plans_missing_wheels_without_replacing_existing_distributions() {
        let command = managed_python_complete_command("/managed/python3");
        assert_eq!(command.args[0], "-I");
        let script = &command.args[2];
        assert!(script.contains("sys.prefix == sys.base_prefix"));
        assert!(script.contains("metadata[\"Name\"]"));
        assert!(script.contains("include-system-site-packages"));
        assert!(script.contains("\"--constraint\""));
        assert!(script.contains("\"--only-binary=:all:\""));
        assert!(script.contains("\"download\""));
        assert!(!script.contains("\"--upgrade\"") && !script.contains("break-system-packages"));
    }

    #[cfg(unix)]
    #[test]
    fn fake_staging_and_partial_install_failure_preserve_existing_manifest() {
        use std::process::Command;

        if !matches!(Command::new("python3").args(["-I", "-c", "import pip"]).status(), Ok(status) if status.success()) {
            // The production installer itself requires Python/pip. Keep this
            // regression optional on Rust-only build hosts.
            return;
        }
        let generated = managed_python_install_command("python3").args[2].clone();
        let pin_wheels = EXPECTED_PACKAGES
            .iter()
            .map(|(name, version)| format!("({name:?}, {version:?})"))
            .collect::<Vec<_>>()
            .join(", ");
        for fail_install in [false, true] {
            let python_flag = if fail_install { "True" } else { "False" };
            let fake_runtime = format!(r#"
import pathlib as _pathlib
import subprocess as _real_subprocess
import json as _json
FAKE_INSTALLED = {{"setuptools": "79.0.1", "existing-sentinel": "1.0"}}
FAKE_BASELINE = dict(FAKE_INSTALLED)
FAKE_URLS = {{}}
FAKE_PINS = [{pin_wheels}]
FAKE_FAIL_INSTALL = {python_flag}
class _Dist:
    def __init__(self, name, version):
        self.metadata = {{"Name": name}}
        self.version = version
    def read_text(self, filename):
        name = self.metadata["Name"]
        return _json.dumps({{"url": FAKE_URLS[name]}}) if name in FAKE_URLS else None
class _Metadata:
    @staticmethod
    def distributions():
        return [_Dist(name, version) for name, version in FAKE_INSTALLED.items()]
md = _Metadata()
class _FakePip:
    DEVNULL = _real_subprocess.DEVNULL
    @staticmethod
    def check_call(args):
        if "download" in args:
            destination = _pathlib.Path(args[args.index("--dest") + 1])
            destination.mkdir(parents=True, exist_ok=True)
            wheels = FAKE_PINS + [("huggingface_hub", "1.32.0"), ("safetensors", "0.8.0"), ("demo_dep", "1.0")]
            for name, version in wheels:
                distribution = name.replace("-", "_")
                (destination / f"{{distribution}}-{{version}}-py3-none-any.whl").touch()
            return 0
        if "install" in args:
            assert not any(name == "existing-sentinel" for name, _ in FAKE_PINS)
            wheel_paths = [arg for arg in args if arg.endswith(".whl")]
            chosen = wheel_paths[:1] if FAKE_FAIL_INSTALL else wheel_paths
            for wheel in chosen:
                filename = _pathlib.Path(wheel).name
                name, version = filename.split("-")[:2]
                FAKE_INSTALLED[name.replace("_", "-")] = version
                FAKE_URLS[name.replace("_", "-")] = _pathlib.Path(wheel).as_uri()
            if FAKE_FAIL_INSTALL:
                raise _real_subprocess.CalledProcessError(1, args)
            return 0
        raise AssertionError(f"unexpected fake pip command: {{args}}")
    @staticmethod
    def run(args, **kwargs):
        assert "uninstall" in args
        spec = args[args.index("--yes") + 1]
        name, version = spec.split("==")
        if FAKE_INSTALLED.get(name) == version:
            del FAKE_INSTALLED[name]
        return _real_subprocess.CompletedProcess(args, 0)
subprocess = _FakePip
"#);
            let mut script = generated.clone();
            script = script.replace("import subprocess\n", &fake_runtime);
            let guard_start = script.find("cfg = Path(sys.prefix)").expect("venv guard");
            let pip_import = script.find("from pip._vendor.packaging.requirements").expect("packaging imports");
            script.replace_range(guard_start..pip_import, "# private venv guard covered by focused checks\n");
            let trailer = if fail_install {
                "try:\n    exec(compile(_transaction, '<managed-transaction>', 'exec'))\nexcept _real_subprocess.CalledProcessError:\n    assert FAKE_INSTALLED == FAKE_BASELINE, (FAKE_BASELINE, FAKE_INSTALLED)\n    print('ROLLBACK_PRESERVED_MANIFEST')\nelse:\n    raise AssertionError('fake install should fail')\n"
            } else {
                "exec(compile(_transaction, '<managed-transaction>', 'exec'))\nassert FAKE_INSTALLED['setuptools'] == FAKE_BASELINE['setuptools']\nassert FAKE_INSTALLED['existing-sentinel'] == FAKE_BASELINE['existing-sentinel']\nassert FAKE_INSTALLED['cmake'] == '4.4.4'\nassert FAKE_INSTALLED['demo-dep'] == '1.0'\nprint('STAGED_INSTALL_PRESERVED_MANIFEST')\n"
            };
            let wrapper = format!("_transaction = {script:?}\n{trailer}");
            let output = Command::new("python3")
                .args(["-I", "-c", &wrapper])
                .output()
                .expect("run fake transaction regression");
            assert!(
                output.status.success(),
                "fake transaction failed: {}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            let output = String::from_utf8_lossy(&output.stdout);
            assert!(output.contains(if fail_install { "ROLLBACK_PRESERVED_MANIFEST" } else { "STAGED_INSTALL_PRESERVED_MANIFEST" }));
        }
    }

    #[test]
    fn verification_is_read_only_and_checks_every_exact_version() {
        let command = managed_python_verify_command("/managed/python3");
        assert_eq!(command.program, "/managed/python3");
        assert_eq!(command.args[0], "-I");
        assert_eq!(command.args[1], "-c");
        assert_eq!(command.args.len(), 3);

        let script = &command.args[2];
        for (name, version) in EXPECTED_PACKAGES {
            assert!(script.contains(&format!("{name:?}: {version:?}")));
        }
        for forbidden in ["subprocess", "pip install", "--upgrade", "--index-url"] {
            assert!(
                !script.to_ascii_lowercase().contains(forbidden),
                "verification command must be read-only: found {forbidden}"
            );
        }
        assert!(script.contains("importlib.metadata"));
        assert!(script.contains("actual != expected_version"));
        assert!(script.contains("metadata.requires(owner)"));
        assert!(script.contains("req.specifier.contains(effective)"));
    }
}
