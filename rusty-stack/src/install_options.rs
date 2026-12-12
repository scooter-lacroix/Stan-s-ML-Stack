//! Finite, one-installation TUI prefill. Does not choose components, approve
//! work, replace the configured Python interpreter, or change saved defaults.

use crate::config::InstallerConfig;
use clap::{Args, ValueEnum};

/// Read-only discovery marker at `rusty-stack install --options-schema`.
pub const INSTALL_OPTIONS_SCHEMA: &str = "RUSTY_INSTALL_OPTIONS/1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum OnnxMethod {
    Migraphx,
    Prebuilt,
    Source,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum OnnxVersion {
    Default,
    #[value(name = "1.25.0")]
    Legacy,
    #[value(name = "1.27.1")]
    Current,
}

/// Optional defaults to show in the interactive installer for this run.
#[derive(Args, Clone, Copy, Debug, Default)]
pub struct InstallOptions {
    /// Prefill the ONNX method: MIGraphX wheel, legacy ROCm wheel, or source.
    #[arg(long, value_enum)]
    onnx_method: Option<OnnxMethod>,

    /// Prefill the MIGraphX wheel release. Requires --onnx-method migraphx.
    #[arg(long, value_enum, requires = "onnx_method")]
    onnx_version: Option<OnnxVersion>,

    /// Skip this many newest vLLM releases during source selection (0–5).
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=5))]
    vllm_version_lag: Option<u8>,

    /// Prefer vLLM source releases at least this old; 0 disables the age filter.
    #[arg(long, value_parser = parse_age)]
    vllm_min_age_days: Option<u32>,
}

fn parse_age(value: &str) -> Result<u32, &'static str> {
    match value {
        "0" => Ok(0),
        "7" => Ok(7),
        "14" => Ok(14),
        "30" => Ok(30),
        "60" => Ok(60),
        "90" => Ok(90),
        _ => Err("choose 0, 7, 14, 30, 60 or 90 days"),
    }
}

impl InstallOptions {
    /// Check option relationships before touching the user home or CLI logs.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.onnx_version.is_some() && self.onnx_method != Some(OnnxMethod::Migraphx) {
            return Err("--onnx-version is only supported with --onnx-method migraphx");
        }
        Ok(())
    }

    pub(crate) fn apply(self, config: &mut InstallerConfig) {
        if let Some(method) = self.onnx_method {
            config.onnx_install_method = match method {
                OnnxMethod::Migraphx => "migraphx",
                OnnxMethod::Prebuilt => "prebuilt",
                OnnxMethod::Source => "source",
            }
            .into();
        }
        if let Some(version) = self.onnx_version {
            config.onnx_version = match version {
                OnnxVersion::Default => None,
                OnnxVersion::Legacy => Some("1.25.0".into()),
                OnnxVersion::Current => Some("1.27.1".into()),
            };
        }
        if let Some(lag) = self.vllm_version_lag {
            config.vllm_version_lag = u32::from(lag);
        }
        if let Some(days) = self.vllm_min_age_days {
            config.vllm_version_min_age_days = days;
        }
    }

    /// Whether the invocation requests explicit one-run defaults.
    pub fn is_active(self) -> bool {
        self.onnx_method.is_some()
            || self.onnx_version.is_some()
            || self.vllm_version_lag.is_some()
            || self.vllm_min_age_days.is_some()
    }

    pub(crate) fn preserve_saved(self, key: &str) -> bool {
        match key {
            "onnx_install_method" => self.onnx_method.is_some(),
            "onnx_version" => self.onnx_version.is_some(),
            "vllm_version_lag" => self.vllm_version_lag.is_some(),
            "vllm_version_min_age_days" => self.vllm_min_age_days.is_some(),
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{app::App, state::Stage};
    use clap::Parser;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use serde_json::{json, Value};
    use std::{fs, path::PathBuf, process::Command};

    #[derive(Parser)]
    struct ParsedOptions {
        #[command(flatten)]
        install: InstallOptions,
    }

    #[test]
    fn actual_tui_prefills_after_load_without_persisting_reviewed_values() {
        const TEST: &str = "install_options::tests::actual_tui_prefills_after_load_without_persisting_reviewed_values";
        const CHILD: &str = "RUSTY_INSTALL_REVIEW_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let home = tempfile::tempdir().unwrap();
            let output = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", TEST, "--nocapture"])
                .env_clear()
                .env("HOME", home.path())
                .env("XDG_CONFIG_HOME", home.path().join("xdg"))
                .env(CHILD, "1")
                // An inherited lower-priority setting must not replace saved preferences.
                .env("MLSTACK_ONNX_INSTALL_METHOD", "prebuilt")
                .env("MLSTACK_ONNX_VERSION", "1.25.0")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stdout)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains("review-child-finished"));
            return;
        }

        let home = PathBuf::from(std::env::var_os("HOME").unwrap());
        let config_path = home.join(".mlstack/config/config.json");
        fs::create_dir_all(config_path.parent().unwrap()).unwrap();
        let original = json!({"user_preferences":{
            "onnx_install_method":"source", "onnx_version":"1.27.1",
            "vllm_version_lag":3, "vllm_version_min_age_days":30, "future_key":"preserve me"
        }});
        let original_bytes = serde_json::to_vec(&original).unwrap();
        fs::write(&config_path, &original_bytes).unwrap();
        let normal = App::new("/nonexistent-scripts".into());
        assert_eq!(normal.config.onnx_install_method, "source");
        assert_eq!(normal.config.onnx_version.as_deref(), Some("1.27.1"));
        assert_eq!(normal.config.vllm_version_lag, 3);
        assert_eq!(normal.config.vllm_version_min_age_days, 30);
        let requested = ParsedOptions::try_parse_from([
            "install",
            "--onnx-method",
            "migraphx",
            "--onnx-version",
            "default",
            "--vllm-version-lag",
            "0",
            "--vllm-min-age-days",
            "90",
        ])
        .unwrap()
        .install;
        requested.validate().unwrap();
        let mut app = App::with_install_options("/nonexistent-scripts".into(), requested);
        assert_eq!(app.config.onnx_install_method, "migraphx");
        assert_eq!(app.config.onnx_version, None);
        assert_eq!(app.config.vllm_version_lag, 0);
        assert_eq!(app.config.vllm_version_min_age_days, 90);
        assert_eq!(fs::read(&config_path).unwrap(), original_bytes);

        // A concurrent configurator's saved value must not be overwritten with
        // the prefill, even if the user saves other changes from this TUI.
        let mut saved = original;
        saved["user_preferences"]["vllm_version_min_age_days"] = json!(60);
        fs::write(&config_path, serde_json::to_vec(&saved).unwrap()).unwrap();
        app.config.theme = "light".into();
        app.stage = Stage::Configuration;
        app.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE));
        let current: Value = serde_json::from_slice(&fs::read(&config_path).unwrap()).unwrap();
        for key in [
            "onnx_install_method",
            "onnx_version",
            "vllm_version_lag",
            "vllm_version_min_age_days",
            "future_key",
        ] {
            assert_eq!(
                current["user_preferences"][key],
                saved["user_preferences"][key]
            );
        }
        assert_eq!(current["user_preferences"]["theme"], "light");
        assert_eq!(
            app.config.vllm_version_min_age_days, 90,
            "save must not discard the live prefill"
        );
        for raw in [
            b"{corrupt".as_slice(),
            b"null",
            b"[]",
            b"{\"user_preferences\":null}",
        ] {
            fs::write(&config_path, raw).unwrap();
            app.config_dirty = true;
            app.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE));
            assert_eq!(fs::read(&config_path).unwrap(), raw);
            assert!(app.config_dirty, "a blocked save did not apply");
            assert!(app
                .errors
                .last()
                .unwrap()
                .starts_with("Config save blocked: "));
        }

        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(118, 36)).unwrap();
        terminal.draw(|frame| app.draw(frame)).unwrap();
        let frame_text: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect();
        assert!(frame_text.contains("Config save blocked:"), "{frame_text}");

        #[cfg(unix)]
        if unsafe { libc::geteuid() } != 0 {
            use std::os::unix::fs::PermissionsExt;
            fs::write(&config_path, b"{}").unwrap();
            fs::set_permissions(&config_path, fs::Permissions::from_mode(0o000)).unwrap();
            app.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE));
            fs::set_permissions(&config_path, fs::Permissions::from_mode(0o600)).unwrap();
            assert_eq!(fs::read(&config_path).unwrap(), b"{}");
            assert!(app
                .errors
                .last()
                .unwrap()
                .contains("Could not read the existing config"));
        }

        fs::remove_file(&config_path).unwrap();
        fs::create_dir(&config_path).unwrap();
        let mut unavailable = App::with_install_options("/nonexistent-scripts".into(), requested);
        assert_eq!(unavailable.config.config_path, config_path);
        unavailable.stage = Stage::Configuration;
        unavailable.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE));
        assert!(config_path.is_dir());
        assert!(unavailable
            .errors
            .last()
            .unwrap()
            .contains("not a regular file"));
        fs::remove_dir(&config_path).unwrap();

        #[cfg(unix)]
        {
            let missing = home.join("not-a-created-config");
            std::os::unix::fs::symlink(&missing, &config_path).unwrap();
            unavailable.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE));
            assert!(fs::symlink_metadata(&config_path).unwrap().is_symlink());
            assert!(!missing.exists(), "a dangling link is not an absent config");
            fs::remove_file(&config_path).unwrap();
        }

        // A genuinely missing file is not a read failure. Saving creates it
        // without adding the active overlay's temporary choices.
        unavailable.config.theme = "light".into();
        unavailable.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE));
        let created: Value = serde_json::from_slice(&fs::read(&config_path).unwrap()).unwrap();
        assert_eq!(created["user_preferences"]["theme"], "light");
        for key in [
            "onnx_install_method",
            "onnx_version",
            "vllm_version_lag",
            "vllm_version_min_age_days",
        ] {
            assert!(created["user_preferences"].get(key).is_none(), "{key}");
        }
        println!("review-child-finished");
    }
}
