//! Run both native ACL record policies on Linux.
//! Windows runs them inside the native modules alongside real filesystem
//! tests using the production directory creation and validation paths.

#[cfg(target_os = "linux")]
#[path = "../src/windows_acl/record.rs"]
pub(crate) mod record;

#[cfg(target_os = "linux")]
mod windows_acl {
    pub(crate) use super::record;
}

#[cfg(target_os = "linux")]
#[path = "../src/model_store/win_storage/acl_policy.rs"]
mod model_acl;

#[cfg(target_os = "linux")]
#[path = "../src/windows_native/graphics/files/output_stage/owner_acl.rs"]
mod graphics_acl;
