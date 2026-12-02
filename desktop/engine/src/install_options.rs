//! Fixed desktop wire values for one interactive v1 companion installer.
//! Keep in sync with rusty-stack/src/install_options.rs and the shell boundary.

use serde::Deserialize;

/// Only fixed, read-only schema verbs may cross the companion boundary.
#[derive(Clone, Copy)]
pub(crate) enum InstallSchema {
    Target,
    Options,
}

impl InstallSchema {
    pub(crate) const fn verb(self) -> &'static str {
        match self {
            Self::Target => "install-target-schema",
            Self::Options => "install-options-schema",
        }
    }

    pub(crate) const fn marker(self) -> &'static str {
        match self {
            Self::Target => "RUSTY_INSTALL_TARGET/1\n",
            Self::Options => "RUSTY_INSTALL_OPTIONS/1\n",
        }
    }

    pub(crate) const fn explanation(self) -> &'static str {
        match self {
            Self::Target => "The installed Rusty Stack CLI could not confirm that it preserves the reviewed install target. No installation was started. Update the CLI for a verified Desktop handoff.",
            Self::Options => "The installed Rusty Stack CLI could not confirm support for reviewed advanced choices. No installation was started. Update the CLI and review again, or choose settings manually in the terminal.",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum OnnxMethod {
    Migraphx,
    Prebuilt,
    Source,
}
#[derive(Clone, Copy, Debug, Deserialize)]
enum OnnxVersion {
    #[serde(rename = "default")]
    Default,
    #[serde(rename = "1.25.0")]
    Legacy,
    #[serde(rename = "1.27.1")]
    Current,
}

/// Narrow, per-launch installer options, never a general executable or env map.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct InstallOptions {
    onnx_method: Option<OnnxMethod>,
    onnx_version: Option<OnnxVersion>,
    vllm_version_lag: Option<u8>,
    vllm_min_age_days: Option<u8>,
}

impl InstallOptions {
    pub(crate) fn is_active(self) -> bool {
        self.onnx_method.is_some()
            || self.onnx_version.is_some()
            || self.vllm_version_lag.is_some()
            || self.vllm_min_age_days.is_some()
    }

    pub(crate) fn arguments(self) -> Result<Vec<&'static str>, String> {
        if self.onnx_version.is_some() && self.onnx_method != Some(OnnxMethod::Migraphx) {
            return Err("An explicit ONNX version requires the MIGraphX wheel method.".into());
        }
        let mut argv = Vec::new();
        if let Some(method) = self.onnx_method {
            argv.extend([
                "--onnx-method",
                match method {
                    OnnxMethod::Migraphx => "migraphx",
                    OnnxMethod::Prebuilt => "prebuilt",
                    OnnxMethod::Source => "source",
                },
            ]);
        }
        if let Some(version) = self.onnx_version {
            argv.extend([
                "--onnx-version",
                match version {
                    OnnxVersion::Default => "default",
                    OnnxVersion::Legacy => "1.25.0",
                    OnnxVersion::Current => "1.27.1",
                },
            ]);
        }
        if let Some(lag) = self.vllm_version_lag {
            const RELEASES: [&str; 6] = ["0", "1", "2", "3", "4", "5"];
            let value = RELEASES
                .get(usize::from(lag))
                .ok_or("Choose a vLLM release lag from 0 to 5.")?;
            argv.extend(["--vllm-version-lag", *value]);
        }
        if let Some(days) = self.vllm_min_age_days {
            let value = match days {
                0 => "0",
                7 => "7",
                14 => "14",
                30 => "30",
                60 => "60",
                90 => "90",
                _ => return Err("Choose 0, 7, 14, 30, 60 or 90 days for vLLM.".into()),
            };
            argv.extend(["--vllm-min-age-days", value]);
        }
        Ok(argv)
    }
}
