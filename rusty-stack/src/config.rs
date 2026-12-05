use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

/// Python backend for managed environments.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum PythonBackend {
    /// uv — fast, deterministic, preferred (default if on PATH)
    Uv,
    /// Python — venv module fallback
    Python,
}

impl Default for PythonBackend {
    fn default() -> Self {
        // Default to Uv if available, else Python
        if crate::platform::environment::command_on_path("uv") {
            PythonBackend::Uv
        } else {
            PythonBackend::Python
        }
    }
}

/// Resolve [`PythonBackend`] from the `MLSTACK_PYTHON_BACKEND` env override.
///
/// Centralizes the `"uv"` / `"python"` / default-fallback match so the two
/// historical call sites (`apply_from_value`'s env override and
/// `default_with_paths`'s construction-time read) cannot silently diverge if
/// the accepted spellings ever change. Unknown / empty values fall back to the
/// environment-aware default (Uv if installed, else Python).
fn python_backend_from_env() -> PythonBackend {
    match std::env::var("MLSTACK_PYTHON_BACKEND")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("uv") => PythonBackend::Uv,
        Some("python") => PythonBackend::Python,
        _ => PythonBackend::default(),
    }
}

/// Default vLLM source-build version lag — skip the newest release (supply-chain
/// gate). 1 = second-newest (mild breach/bug buffer). Overridden by user config.
fn default_vllm_version_lag() -> u32 {
    1
}

/// Default ONNX Runtime install method: PyPI prebuilt `onnxruntime-migraphx`.
fn default_onnx_install_method() -> String {
    "migraphx".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstallerConfig {
    pub scripts_dir: String,
    pub log_dir: String,
    pub install_path: String,
    pub batch_mode: bool,
    pub install_method: String,
    pub auto_confirm: bool,
    pub star_repos: bool,
    pub force_reinstall: bool,
    pub theme: String,
    pub performance_profile: String,
    /// vLLM source-build version gate (supply-chain lag): skip this many of the
    /// newest PyPI releases (0 = latest, 1 = skip newest, …). Default 1.
    #[serde(default = "default_vllm_version_lag")]
    pub vllm_version_lag: u32,
    /// vLLM source-build age gate: only adopt releases at least this many days
    /// old (0 = off). Combined with `vllm_version_lag` as "newest satisfying both".
    #[serde(default)]
    pub vllm_version_min_age_days: u32,
    /// ONNX Runtime install method (mirrors the vLLM version-lag config-row
    /// pattern). "migraphx" = PyPI prebuilt onnxruntime-migraphx (default);
    /// "prebuilt" = legacy onnxruntime-rocm; "source" = build from source.
    /// The TUI sets `MLSTACK_ONNX_INSTALL_METHOD` from this before install.
    #[serde(default = "default_onnx_install_method")]
    pub onnx_install_method: String,
    /// ONNX Runtime version override. `None` = pinned default (1.25.0). The TUI
    /// sets `MLSTACK_ONNX_VERSION` from this (when `Some`) before install.
    #[serde(default)]
    pub onnx_version: Option<String>,
    #[serde(default)]
    pub python_backend: PythonBackend,
    #[serde(skip)]
    pub config_path: PathBuf,
}

impl InstallerConfig {
    pub fn load_or_default(scripts_dir: &str) -> Result<Self> {
        Self::load(scripts_dir, false)
    }

    #[cfg(feature = "tui")]
    pub(crate) fn load_for_install_review(scripts_dir: &str) -> Result<Self> {
        Self::load(scripts_dir, true)
    }

    fn load(scripts_dir: &str, reviewed: bool) -> Result<Self> {
        let config_path = config_file_path()?;
        let log_dir = config_path
            .parent()
            .and_then(|p| p.parent())
            .map(|p| p.join("logs"))
            .unwrap_or_else(|| PathBuf::from("/tmp/mlstack/logs"));

        let mut config = InstallerConfig::default_with_paths(
            scripts_dir,
            log_dir.to_string_lossy().to_string(),
            config_path.clone(),
        );

        let existing = if reviewed {
            read_reviewed_config(&config_path)?
        } else if config_path.exists() {
            let raw = fs::read_to_string(&config_path).context("Failed to read config file")?;
            Some(serde_json::from_str(&raw).unwrap_or_else(|_| json!({})))
        } else {
            None
        };
        if let Some(ref value) = existing {
            config.apply_from_value(value);
        } else {
            // Only try to save if we can, but don't crash if we can't
            let _ = config.save(None);
        }

        Ok(config)
    }

    pub fn save(&self, existing: Option<Value>) -> Result<()> {
        self.save_preserving(existing, |_| false)
    }

    pub(crate) fn save_preserving(
        &self,
        existing: Option<Value>,
        preserve: impl Fn(&str) -> bool,
    ) -> Result<()> {
        if let Some(parent) = self.config_path.parent() {
            fs::create_dir_all(parent).context("Failed to create config directory")?;
        }
        let mut value = existing.unwrap_or_else(|| json!({}));

        value["scripts_dir"] = json!(self.scripts_dir);
        value["log_dir"] = json!(self.log_dir);
        value["batch_mode"] = json!(self.batch_mode);
        value["install_method"] = json!(self.install_method);

        let user_prefs = value
            .get("user_preferences")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let mut user_prefs = user_prefs;
        user_prefs["installation_path"] = json!(self.install_path);
        user_prefs["install_method"] = json!(self.install_method);
        user_prefs["auto_confirm"] = json!(self.auto_confirm);
        user_prefs["star_repos"] = json!(self.star_repos);
        user_prefs["force_reinstall"] = json!(self.force_reinstall);
        user_prefs["theme"] = json!(self.theme);
        user_prefs["performance_profile"] = json!(self.performance_profile);
        user_prefs["python_backend"] = json!(self.python_backend);
        for (key, current) in [
            ("vllm_version_lag", json!(self.vllm_version_lag)),
            (
                "vllm_version_min_age_days",
                json!(self.vllm_version_min_age_days),
            ),
            ("onnx_install_method", json!(self.onnx_install_method)),
            ("onnx_version", json!(self.onnx_version)),
        ] {
            if !preserve(key) {
                user_prefs[key] = current;
            }
        }
        value["user_preferences"] = user_prefs;

        fs::write(&self.config_path, serde_json::to_string_pretty(&value)?)
            .context("Failed to save config")?;

        Ok(())
    }

    fn apply_from_value(&mut self, value: &Value) {
        if let Some(dir) = value.get("scripts_dir").and_then(|v| v.as_str()) {
            self.scripts_dir = dir.to_string();
        }
        if let Some(dir) = value.get("log_dir").and_then(|v| v.as_str()) {
            self.log_dir = dir.to_string();
        }
        if let Some(batch) = value.get("batch_mode").and_then(|v| v.as_bool()) {
            self.batch_mode = batch;
        }
        if let Some(method) = value.get("install_method").and_then(|v| v.as_str()) {
            self.install_method = normalize_install_method(method);
        }

        if let Some(prefs) = value.get("user_preferences") {
            if let Some(path) = prefs.get("installation_path").and_then(|v| v.as_str()) {
                self.install_path = path.to_string();
            }
            if let Some(method) = prefs.get("install_method").and_then(|v| v.as_str()) {
                self.install_method = normalize_install_method(method);
            }
            if let Some(auto) = prefs.get("auto_confirm").and_then(|v| v.as_bool()) {
                self.auto_confirm = auto;
            }
            if let Some(star) = prefs.get("star_repos").and_then(|v| v.as_bool()) {
                self.star_repos = star;
            }
            if let Some(force) = prefs.get("force_reinstall").and_then(|v| v.as_bool()) {
                self.force_reinstall = force;
            }
            if let Some(theme) = prefs.get("theme").and_then(|v| v.as_str()) {
                self.theme = theme.to_string();
            }
            if let Some(profile) = prefs.get("performance_profile").and_then(|v| v.as_str()) {
                self.performance_profile = profile.to_string();
            }
            if let Some(backend) = prefs.get("python_backend").and_then(|v| v.as_str()) {
                self.python_backend = match backend.to_lowercase().as_str() {
                    "uv" => PythonBackend::Uv,
                    "python" => PythonBackend::Python,
                    _ => PythonBackend::default(),
                };
            }
            if let Some(lag) = prefs.get("vllm_version_lag").and_then(|v| v.as_u64()) {
                self.vllm_version_lag = lag as u32;
            }
            if let Some(age) = prefs
                .get("vllm_version_min_age_days")
                .and_then(|v| v.as_u64())
            {
                self.vllm_version_min_age_days = age as u32;
            }
            if let Some(method) = prefs.get("onnx_install_method").and_then(|v| v.as_str()) {
                self.onnx_install_method = method.to_string();
            }
            if let Some(v) = prefs.get("onnx_version").and_then(|v| v.as_str()) {
                let v = v.trim();
                self.onnx_version = if v.is_empty() {
                    None
                } else {
                    Some(v.to_string())
                };
            }
        }

        // Env override: MLSTACK_PYTHON_BACKEND (highest priority)
        if std::env::var("MLSTACK_PYTHON_BACKEND").is_ok() {
            self.python_backend = python_backend_from_env();
        }
    }

    pub fn default_with_paths(scripts_dir: &str, log_dir: String, config_path: PathBuf) -> Self {
        // Apply env override for python_backend at construction time
        let python_backend = if std::env::var("MLSTACK_PYTHON_BACKEND").is_ok() {
            python_backend_from_env()
        } else {
            PythonBackend::default()
        };

        Self {
            scripts_dir: scripts_dir.to_string(),
            log_dir,
            install_path: "/opt/rocm".into(),
            batch_mode: std::env::var("MLSTACK_BATCH_MODE").unwrap_or_default() == "1",
            install_method: normalize_install_method(
                &std::env::var("MLSTACK_INSTALL_METHOD").unwrap_or_else(|_| "auto".into()),
            ),
            auto_confirm: false,
            star_repos: true,
            force_reinstall: false,
            theme: "dark".into(),
            performance_profile: "balanced".into(),
            vllm_version_lag: 1,
            vllm_version_min_age_days: 0,
            onnx_install_method: std::env::var("MLSTACK_ONNX_INSTALL_METHOD")
                .unwrap_or_else(|_| "migraphx".into()),
            onnx_version: std::env::var("MLSTACK_ONNX_VERSION")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            python_backend,
            config_path,
        }
    }
}

fn normalize_install_method(input: &str) -> String {
    match input.trim().to_ascii_lowercase().as_str() {
        "global" => "global".into(),
        "venv" => "venv".into(),
        _ => "auto".into(),
    }
}

pub(crate) fn config_location() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".mlstack/config/config.json")
}

pub fn config_file_path() -> Result<PathBuf> {
    let path = config_location();
    if let Some(directory) = path.parent() {
        fs::create_dir_all(directory).context("Failed to create config directory")?;
    }
    Ok(path)
}

/// Preserve reviewed values only from a still-readable, valid configuration.
/// This protects against known read/parse errors, not concurrent writers:
/// the ordinary configuration read/modify/write is not an atomic transaction.
pub(crate) fn read_reviewed_config(path: &Path) -> Result<Option<Value>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if !meta.is_file() => anyhow::bail!("The existing config is not a regular file"),
        Ok(_) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err).context("Could not inspect the existing config"),
    }
    let raw = fs::read_to_string(path).context("Could not read the existing config")?;
    let existing: Value =
        serde_json::from_str(&raw).context("The existing config is not valid JSON")?;
    if !existing.is_object()
        || existing
            .get("user_preferences")
            .is_some_and(|prefs| !prefs.is_object())
    {
        anyhow::bail!("The existing config and its user_preferences must be JSON objects");
    }
    Ok(Some(existing))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onnx_config_defaults_and_apply() {
        let _env = crate::test_support::lock_env();
        std::env::remove_var("MLSTACK_ONNX_INSTALL_METHOD");
        std::env::remove_var("MLSTACK_ONNX_VERSION");

        let mut cfg = InstallerConfig::default_with_paths(
            "scripts",
            "logs".into(),
            PathBuf::from("/tmp/rusty-config-test.json"),
        );
        // Defaults: PyPI migraphx wheel, no version override (pinned 1.25.0).
        assert_eq!(cfg.onnx_install_method, "migraphx");
        assert_eq!(cfg.onnx_version, None);

        // apply_from_value reads the user_preferences fields the TUI saves.
        let raw = serde_json::json!({
            "user_preferences": {
                "onnx_install_method": "source",
                "onnx_version": "1.27.1",
            }
        });
        cfg.apply_from_value(&raw);
        assert_eq!(cfg.onnx_install_method, "source");
        assert_eq!(cfg.onnx_version.as_deref(), Some("1.27.1"));

        // Empty version string → None (treated as "use default").
        let raw = serde_json::json!({ "user_preferences": { "onnx_version": "  " } });
        cfg.apply_from_value(&raw);
        assert_eq!(cfg.onnx_version, None);
    }
}
