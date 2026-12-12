//! Native Windows Python recipes; no user-selected interpreter, code or pip options.
//! A new, stable generation is prepared offline and stays invisible until the
//! caller commits its receipt. Python is never installed and user PATH is untouched.
mod platform;

use crate::{
    windows_native::{
        check_install_request, download, os::system_directory, run_owned, ComponentRecipe, Context,
        InstallProgress, PreparationError,
    },
    Report,
};
use std::{
    ffi::{OsStr, OsString},
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};
use tokio::sync::watch;

const PROBE_LIMIT: Duration = Duration::from_secs(25);
const INSTALL_LIMIT: Duration = Duration::from_secs(180);
const SMOKE_LIMIT: Duration = Duration::from_secs(65);
const SMOKE: &str = include_str!("windows_python/smoke.py");
const DXGI: &str = include_str!("windows_python/dxgi.py");
const BOOTSTRAP: &str = include_str!("windows_python/bootstrap.py");

const RECIPES: &[ComponentRecipe] = &[
    ComponentRecipe {
        image_kinds: None,
        credits: None,
        id: "onnxruntime-directml",
        name: "ONNX Runtime (DirectML)",
        version: "1.24.4",
        category: "Core",
        summary: "Microsoft's native Windows GPU backend, separate from the ROCm ONNX package.",
        source: "https://pypi.org/project/onnxruntime-directml/1.24.4/",
        download_bytes: 45_144_382,
        install_label: "Install Windows DirectML",
        install_availability: crate::windows_native::InstallAvailability::Available,
        verification: "Runs a small ONNX test on the first AMD hardware adapter Windows lists, without CPU fallback.",
        scope: "Requires official x64 CPython 3.13, a working AMD display driver and at least one AMD hardware adapter.",
    },
    ComponentRecipe {
        image_kinds: None,
        credits: None,
        id: "mpi4py",
        name: "mpi4py (Microsoft MPI)",
        version: "4.1.2",
        category: "Core",
        summary: "Native Python MPI against the installed Microsoft MPI runtime.",
        source: "https://pypi.org/project/mpi4py/4.1.2/",
        download_bytes: 1_703_612,
        install_label: "Install Windows mpi4py",
        install_availability: crate::windows_native::InstallAvailability::Available,
        verification: "Runs a two-rank local Microsoft MPI collective, not a GPU-aware MPI claim.",
        scope: "Requires official x64 CPython 3.13 and the Microsoft MPI runtime, not just the developer SDK.",
    },
    ComponentRecipe {
        image_kinds: None,
        credits: None,
        id: "wandb",
        name: "Weights & Biases",
        version: "0.30.0",
        category: "Extension",
        summary: "Native Python experiment tracking with offline verification.",
        source: "https://pypi.org/project/wandb/0.30.0/",
        download_bytes: 29_409_891,
        install_label: "Install Windows W&B",
        install_availability: crate::windows_native::InstallAvailability::Available,
        verification: "Writes and checks a local offline run. Does not sign in or upload data.",
        scope: "Requires official x64 CPython 3.13; no GPU, administrator rights or account required.",
    },
];

fn lock(id: &str) -> Result<&'static str, String> {
    match id {
        "onnxruntime-directml" => Ok(include_str!("windows_python/onnxruntime-directml.lock")),
        "mpi4py" => Ok(include_str!("windows_python/mpi4py.lock")),
        "wandb" => Ok(include_str!("windows_python/wandb.lock")),
        _ => Err("Unknown Windows Python component.".into()),
    }
}

pub(super) fn recipes() -> &'static [ComponentRecipe] {
    RECIPES
}
pub(super) fn handles(id: &str) -> bool {
    RECIPES.iter().any(|recipe| recipe.id == id)
}

struct Wheel {
    name: &'static str,
    version: &'static str,
    filename: &'static str,
    bytes: u64,
    digest: &'static str,
    url: &'static str,
}

fn safe_atom(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 200
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}
fn locked_wheels(locked: &'static str) -> Result<Vec<Wheel>, String> {
    let mut wheels: Vec<Wheel> = Vec::new();
    for row in locked.lines() {
        let parts: Vec<_> = row.split('\t').collect();
        let [name, version, filename, bytes, digest, url] = parts[..] else {
            return Err("Internal Windows wheel lock has an invalid row.".into());
        };
        let bytes = bytes
            .parse::<u64>()
            .map_err(|_| "Invalid Windows wheel size.")?;
        let path = url
            .strip_prefix("https://files.pythonhosted.org/packages/")
            .filter(|v| v.rsplit('/').next() == Some(filename))
            .filter(|v| v.split('/').all(safe_atom));
        if !safe_atom(name)
            || !safe_atom(version)
            || !safe_atom(filename)
            || !(filename.ends_with("-win_amd64.whl") || filename.ends_with("-none-any.whl"))
            || path.is_none()
            || digest.len() != 64
            || !digest
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            || bytes == 0
            || wheels
                .iter()
                .any(|w| w.name == name || w.filename == filename)
        {
            return Err("Internal Windows wheel lock is not exact or has an unsafe source.".into());
        }
        wheels.push(Wheel {
            name,
            version,
            filename,
            bytes,
            digest,
            url,
        });
    }
    if wheels.is_empty() {
        return Err("Internal Windows wheel lock is empty.".into());
    }
    Ok(wheels)
}

fn checked_cancel(cancel: &watch::Receiver<bool>) -> Result<(), String> {
    if *cancel.borrow() {
        Err("Windows component operation canceled.".into())
    } else if cancel.has_changed().is_err() {
        Err("The Windows component request closed before completion.".into())
    } else {
        Ok(())
    }
}

fn file_create(path: &Path, data: &[u8]) -> Result<(), String> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .and_then(|mut file| file.write_all(data))
        .map_err(|_| "Could not create a new managed Python operation file.".into())
}

fn read_small(path: &Path, max: usize) -> Result<String, String> {
    platform::plain_path(path, false)?;
    let mut output = String::new();
    fs::File::open(path)
        .and_then(|file| file.take((max + 1) as u64).read_to_string(&mut output))
        .map_err(|_| "Could not read the managed Python metadata.".to_string())?;
    if output.len() > max {
        return Err("Managed Python metadata exceeded its expected size.".into());
    }
    Ok(output)
}

fn command(exe: &Path, system: &Path, work: &Path) -> Command {
    let mut c = Command::new(exe);
    c.env_clear()
        .current_dir(work)
        .env("PATH", system)
        .env("TEMP", work)
        .env("TMP", work)
        .env("USERPROFILE", work)
        .env("HOME", work)
        .env("LOCALAPPDATA", work)
        .env("APPDATA", work)
        .env("WANDB_MODE", "offline");
    c
}

fn interpreter_args(embedded: &str) -> Vec<OsString> {
    ["-I", "-S", "-B", "-X", "utf8", "-c", embedded]
        .into_iter()
        .map(OsString::from)
        .collect()
}

fn result(report: Report, phase: &str) -> Result<String, String> {
    if report.ok && !report.output_truncated && !report.diagnostics_truncated {
        Ok(report.output)
    } else {
        let diagnostic = report
            .diagnostics
            .lines()
            .rev()
            .chain(report.output.lines().rev())
            .find(|s| !s.is_empty() && s.len() < 220 && !s.chars().any(char::is_control));
        Err(match diagnostic {
            Some(diagnostic) => format!("{phase}: {diagnostic}"),
            None => format!("{phase} did not finish with a bounded successful result."),
        })
    }
}

fn expect_marker(output: &str, value: &str) -> Result<(), String> {
    if output
        .lines()
        .filter(|s| s.strip_prefix("RS_OK\t") == Some(value))
        .count()
        == 1
    {
        Ok(())
    } else {
        Err("Windows Python verification did not return the required evidence.".into())
    }
}

async fn discover_python(
    system: &Path,
    work: &Path,
    expected: Option<&Path>,
    cancel: &watch::Receiver<bool>,
) -> Result<platform::Python, String> {
    let mut last = None;
    for root in platform::python_candidates()? {
        checked_cancel(cancel)?;
        if expected.is_some_and(|home| !platform::same_path(home, &root)) {
            continue;
        }
        let trusted = tokio::task::spawn_blocking(move || platform::trusted_python(&root))
            .await
            .map_err(|_| "Could not complete Windows offline publisher verification.")?;
        checked_cancel(cancel)?;
        let python = match trusted {
            Ok(v) => v,
            Err(e) => {
                last = Some(e);
                continue;
            }
        };
        let mut c = command(&python.exe, system, work);
        c.args(interpreter_args(SMOKE)).arg("identity");
        let proof = run_owned(c, PROBE_LIMIT, cancel.clone())
            .await
            .and_then(|r| result(r, "Windows CPython check"));
        checked_cancel(cancel)?;
        match proof {
            Ok(output) => {
                let mut lines = output.lines().filter_map(|l| l.strip_prefix("RS_PYTHON\t"));
                if let (Some(line), None) = (lines.next(), lines.next()) {
                    if let Ok([exe, base]) = serde_json::from_str::<[PathBuf; 2]>(line) {
                        if platform::same_path(&exe, &python.exe)
                            && platform::same_path(&base, &python.root)
                        {
                            return Ok(python);
                        }
                    }
                }
                last = Some(
                    "The registered Windows interpreter did not identify this installation.".into(),
                );
            }
            Err(e) => last = Some(e),
        }
    }
    let help = if expected.is_some() {
        "The verified Python installation for this generation is no longer registered. Restore it or use Install to prepare a new environment."
    } else {
        "Install official x64 CPython 3.13 from python.org with its standard library and pip support, register it for the current user or machine, then retry. Rusty does not install Python for you."
    };
    Err(match last {
        Some(reason) => format!("{help} {reason}"),
        None => help.into(),
    })
}

fn venv_home(venv: &Path) -> Result<PathBuf, String> {
    let cfg = read_small(&venv.join("pyvenv.cfg"), 8_192)?;
    let mut home = None;
    let mut shared = None;
    for (k, v) in cfg.lines().filter_map(|line| line.split_once(" = ")) {
        match k {
            "home" if home.replace(v).is_some() => {
                return Err("Duplicate Python home metadata.".into())
            }
            "include-system-site-packages" if shared.replace(v).is_some() => {
                return Err("Duplicate Python site metadata.".into())
            }
            _ => {}
        }
    }
    if let Some(home) = home.filter(|_| shared == Some("false")) {
        let home = PathBuf::from(home);
        platform::plain_path(&home, true)?;
        Ok(home)
    } else {
        Err("The managed environment doesn't specify an isolated Windows Python home.".into())
    }
}

fn venv_site(venv: &Path, python: &platform::Python) -> Result<PathBuf, String> {
    if !platform::same_path(&venv_home(venv)?, &python.root) {
        return Err(
            "The Windows environment is not owned by the verified CPython installation.".into(),
        );
    }
    let lib = venv.join("Lib").join("site-packages");
    platform::plain_path(&lib, true)?;
    // Guard this for future launches as well as our explicit -S smoke. No
    // Python startup hooks or redirected top-level imports are part of a lock.
    for (i, entry) in fs::read_dir(&lib)
        .map_err(|_| "Could not inspect the managed site.")?
        .enumerate()
    {
        if i >= 512 {
            return Err("Unexpected entries in the managed Python environment.".into());
        }
        let entry = entry.map_err(|_| "Managed Python environment is unreadable.")?;
        let ext = entry.path().extension().map(OsStr::to_owned);
        if ext
            .as_deref()
            .and_then(OsStr::to_str)
            .is_some_and(|s| s.eq_ignore_ascii_case("pth"))
        {
            return Err("Unexpected Python startup hook in the managed environment.".into());
        }
        let kind = entry
            .file_type()
            .map_err(|_| "Could not read managed Python entry type.")?;
        platform::plain_path(&entry.path(), kind.is_dir())?;
    }
    Ok(lib)
}

struct Prepared {
    driver: PathBuf,
    locked: PathBuf,
}

impl Prepared {
    fn create(work: &Path, id: &str, locked: &str) -> Result<Self, String> {
        let out = Self {
            driver: work.join("smoke.py"),
            locked: work.join("wheel-lock.tsv"),
        };
        file_create(&out.driver, SMOKE.as_bytes())?;
        if id == "onnxruntime-directml" {
            file_create(&work.join("dxgi.py"), DXGI.as_bytes())?;
        }
        file_create(&out.locked, locked.as_bytes())?;
        Ok(out)
    }
}

fn scoped_args(venv: &Path, site: &Path, mode: &str) -> Vec<OsString> {
    let mut args = interpreter_args(BOOTSTRAP);
    args.extend([venv.as_os_str(), site.as_os_str(), OsStr::new(mode)].map(OsStr::to_owned));
    args
}

async fn pip(
    python: &platform::Python,
    system: &Path,
    work: &Path,
    args: &[OsString],
    cancel: &watch::Receiver<bool>,
) -> Result<(), String> {
    let mut c = command(&python.exe, system, work);
    c.args(args);
    result(
        run_owned(c, INSTALL_LIMIT, cancel.clone()).await?,
        "Offline Windows wheel installation",
    )?;
    Ok(())
}

struct RunScope<'a> {
    python: &'a platform::Python,
    system: &'a Path,
    work: &'a Path,
    cancel: &'a watch::Receiver<bool>,
}

async fn smoke(
    id: &str,
    scope: RunScope<'_>,
    venv: &Path,
    files: &Prepared,
    mpi: Option<&platform::MicrosoftMpi>,
) -> Result<String, String> {
    let RunScope {
        python,
        system,
        work,
        cancel,
    } = scope;
    let site = venv_site(venv, python)?;
    let mut checker = command(&python.exe, system, work);
    checker
        .args(scoped_args(venv, &site, "smoke"))
        .arg(&files.driver)
        .args(["lock"])
        .arg(&files.locked);
    expect_marker(
        &result(
            run_owned(checker, PROBE_LIMIT, cancel.clone()).await?,
            "Windows wheel lock check",
        )?,
        "lock",
    )?;

    let mut cmd = if let Some(mpi) = mpi {
        let mut c = command(&mpi.exe, system, work);
        // Official launcher uses its local manager, not a remote launch
        // service, even when such a service is available.
        c.args(["-localonly", "-n", "2"]).arg(&python.exe);
        c
    } else {
        command(&python.exe, system, work)
    };
    cmd.args(scoped_args(venv, &site, "smoke"))
        .arg(&files.driver)
        .arg(id);
    let output = result(
        run_owned(cmd, SMOKE_LIMIT, cancel.clone()).await?,
        "Windows component smoke check",
    )?;
    expect_marker(&output, id)?;
    let details = match id {
        "mpi4py" => "Microsoft MPI executed two local ranks and returned the expected collective result.",
        "wandb" => "W&B saved a local offline run without an account or upload.",
        "onnxruntime-directml" => "ONNX Runtime executed and profiled the expected DirectML kernel on an AMD hardware adapter without CPU fallback.",
        _ => return Err("Unknown Windows Python verification.".into()),
    };
    Ok(details.into())
}

fn verification_scratch() -> Result<tempfile::TempDir, String> {
    let root = std::env::temp_dir();
    platform::plain_path(&root, true)?;
    tempfile::Builder::new()
        .prefix("rusty-python-")
        .tempdir_in(root)
        .map_err(|_| "Could not create a per-user Windows Python verification directory.".into())
}

fn check_wheel_policy(
    path: &Path,
    source: &str,
    digest: &str,
    cancel: &watch::Receiver<bool>,
) -> Result<(), String> {
    checked_cancel(cancel)?;
    crate::windows_native::os::check_attachment(path, source)?;
    // The native policy's malware scanner can change a file. Validate the
    // exact wheel again before even giving it to our offline package tool.
    use sha2::{Digest, Sha256};
    platform::plain_path(path, false)?;
    let mut file =
        fs::File::open(path).map_err(|_| "The verified wheel was not retained by Windows.")?;
    let mut buf = vec![0u8; 128 * 1024];
    let mut sha = Sha256::new();
    loop {
        checked_cancel(cancel)?;
        let n = file
            .read(&mut buf)
            .map_err(|_| "Could not recheck the verified wheel.")?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
    }
    let bytes = sha.finalize();
    let hex = b"0123456789abcdef";
    let expected = bytes
        .iter()
        .flat_map(|b| [hex[(b >> 4) as usize], hex[(b & 15) as usize]]);
    if !expected.eq(digest.bytes()) {
        return Err("Windows policy changed a staged wheel. Nothing was installed.".into());
    }
    Ok(())
}

async fn required_mpi(
    id: &str,
    system: &Path,
    cancel: &watch::Receiver<bool>,
) -> Result<Option<platform::MicrosoftMpi>, String> {
    if id != "mpi4py" {
        return Ok(None);
    }
    checked_cancel(cancel)?;
    let system = system.to_owned();
    let result = tokio::task::spawn_blocking(move || platform::microsoft_mpi(&system))
        .await
        .map_err(|_| "Could not complete Microsoft MPI offline publisher verification.")?;
    checked_cancel(cancel)?;
    result.map(Some)
}

pub(super) async fn install(id: &str, ctx: &Context<'_>) -> Result<(), PreparationError> {
    let locked = lock(id)?;
    let wheels = locked_wheels(locked)?;
    platform::plain_path(ctx.work, true)?;
    platform::plain_path(ctx.payload, true)?;
    let system = system_directory()?;
    let python = discover_python(&system, ctx.work, None, &ctx.cancel).await?;
    let mpi = required_mpi(id, &system, &ctx.cancel).await?;
    let files = Prepared::create(ctx.work, id, locked)?;
    if id == "onnxruntime-directml" {
        let mut prerequisite = command(&python.exe, &system, ctx.work);
        prerequisite.args(interpreter_args(DXGI)).arg("preflight");
        let proof = result(
            run_owned(prerequisite, PROBE_LIMIT, ctx.cancel.clone()).await?,
            "Windows DirectML prerequisite",
        )?;
        expect_marker(&proof, "amd-adapter")?;
    }
    let wheelhouse = ctx.work.join("wheels");
    fs::create_dir(&wheelhouse)
        .map_err(|_| "Could not create the Windows wheel staging directory.")?;
    let requirements_path = ctx.work.join("requirements.txt");
    let mut requirements = String::new();
    let total = wheels.iter().map(|wheel| wheel.bytes).sum::<u64>();
    let mut completed = 0;
    for wheel in wheels {
        checked_cancel(&ctx.cancel)?;
        let observer = ctx.progress;
        let progress = move |update: InstallProgress| {
            observer(InstallProgress {
                stage: update.stage,
                done: completed + update.done.min(wheel.bytes),
                total: Some(total),
            });
        };
        let destination = wheelhouse.join(wheel.filename);
        download(
            wheel.url,
            wheel.bytes,
            wheel.digest,
            &destination,
            &ctx.cancel,
            &progress,
        )
        .await?;
        check_install_request(&ctx.cancel)?;
        let token = ctx.cancel.clone();
        let (source, digest) = (wheel.url, wheel.digest);
        tokio::task::spawn_blocking(move || {
            check_wheel_policy(&destination, source, digest, &token)
        })
        .await
        .map_err(|_| "Windows wheel attachment policy did not finish.")??;
        completed += wheel.bytes;
        requirements.push_str(&format!(
            "{}=={} --hash=sha256:{}\n",
            wheel.name, wheel.version, wheel.digest
        ));
    }
    file_create(&requirements_path, requirements.as_bytes())?;
    let venv = ctx.payload.join("venv");
    if venv.symlink_metadata().is_ok() {
        return Err("Windows Python generation was not empty.".into());
    }
    let mut create = command(&python.exe, &system, ctx.work);
    create
        .args([
            "-I",
            "-S",
            "-B",
            "-X",
            "utf8",
            "-m",
            "venv",
            "--copies",
            "--without-pip",
            "--without-scm-ignore-files",
        ])
        .arg(&venv);
    result(
        run_owned(create, PROBE_LIMIT, ctx.cancel.clone()).await?,
        "Windows Python environment creation",
    )?;
    let site = venv_site(&venv, &python)?;
    let mut args = scoped_args(&venv, &site, "pip");
    args.extend(
        [
            "install",
            "--no-index",
            "--no-deps",
            "--no-compile",
            "--only-binary=:all:",
            "--require-hashes",
            "--find-links",
        ]
        .map(OsString::from),
    );
    args.push(wheelhouse.into_os_string());
    args.push("-r".into());
    args.push(requirements_path.into_os_string());
    pip(&python, &system, ctx.work, &args, &ctx.cancel).await?;
    let marked = venv.clone();
    let cancel = ctx.cancel.clone();
    (ctx.progress)(InstallProgress {
        stage: "Checking installed Windows Python files",
        done: 0,
        total: None,
    });
    tokio::task::spawn_blocking(move || {
        platform::mark_downloaded_code(&marked, || checked_cancel(&cancel))
    })
    .await
    .map_err(|_| "Could not retain Windows origin information for Python files.")??;
    let mut args = scoped_args(&venv, &site, "pip");
    args.push("check".into());
    pip(&python, &system, ctx.work, &args, &ctx.cancel).await?;
    smoke(
        id,
        RunScope {
            python: &python,
            system: &system,
            work: ctx.work,
            cancel: &ctx.cancel,
        },
        &venv,
        &files,
        mpi.as_ref(),
    )
    .await?;
    checked_cancel(&ctx.cancel)?;
    Ok(())
}

pub(super) async fn verify(
    id: &str,
    payload: &Path,
    cancel: watch::Receiver<bool>,
) -> Result<String, String> {
    let locked = lock(id)?;
    checked_cancel(&cancel)?;
    platform::plain_path(payload, true)?;
    let work = verification_scratch()?;
    let system = system_directory()?;
    let venv = payload.join("venv");
    let expected = venv_home(&venv)?;
    let python = discover_python(&system, work.path(), Some(&expected), &cancel).await?;
    let mpi = required_mpi(id, &system, &cancel).await?;
    let files = Prepared::create(work.path(), id, locked)?;
    smoke(
        id,
        RunScope {
            python: &python,
            system: &system,
            work: work.path(),
            cancel: &cancel,
        },
        &venv,
        &files,
        mpi.as_ref(),
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_recipe_locks_its_exact_version_and_transfer_total() {
        assert_eq!(recipes().len(), 3);
        for recipe in recipes() {
            let files = locked_wheels(lock(recipe.id).unwrap()).unwrap();
            assert!(files
                .iter()
                .any(|w| w.name == recipe.id && w.version == recipe.version));
            assert_eq!(
                files.iter().map(|w| w.bytes).sum::<u64>(),
                recipe.download_bytes
            );
        }
        for unsupported in ["pytorch", "onnx", "triton", "--user", ""] {
            assert!(!handles(unsupported));
            assert!(lock(unsupported).is_err());
        }
    }

    #[test]
    fn missing_duplicate_evidence_is_not_a_pass() {
        assert!(expect_marker("RS_OK\tlock\r\n", "lock").is_ok());
        assert!(expect_marker("RS_OK\tlock\nRS_OK\tlock\n", "lock").is_err());
        assert!(expect_marker("RS_OK\tlock unexpectedly", "lock").is_err());
        assert!(expect_marker("prefix RS_OK\tlock", "lock").is_err());
    }

    #[test]
    fn fixed_python_arguments_never_load_site() {
        let args = interpreter_args(BATCH);
        assert!(args.iter().any(|x| x == "-I"));
        assert!(args.iter().any(|x| x == "-S"));
        assert!(!args.iter().any(|x| x == "-m"));
    }
    const BATCH: &str = "import sys";
}
