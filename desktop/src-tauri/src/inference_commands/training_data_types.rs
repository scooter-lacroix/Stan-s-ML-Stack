//! Only scalar dataset-preparation facts cross IPC. No path or corpus bytes.
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub(crate) enum Error {
    Unsupported,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    Busy,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    Unavailable,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    Stale,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    Canceled,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    Dataset {
        error: rusty_stack_desktop_engine::training_dataset::DatasetError,
    },
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl From<rusty_stack_desktop_engine::training_dataset::DatasetError> for Error {
    fn from(error: rusty_stack_desktop_engine::training_dataset::DatasetError) -> Self {
        use rusty_stack_desktop_engine::training_dataset::DatasetError;
        match error {
            DatasetError::Canceled => Self::Canceled,
            other => Self::Dataset { error: other },
        }
    }
}
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Receipt {
    pub(super) id: String,
    pub(super) schema: &'static str,
    pub(super) bytes: u64,
    pub(super) records: u32,
    pub(super) longest_line_bytes: u32,
    pub(super) sha256: String,
    pub(super) rechecked: bool,
}
#[derive(Clone, Serialize)]
pub(crate) struct Progress {
    pub(super) id: String,
    pub(super) stage: &'static str,
}
