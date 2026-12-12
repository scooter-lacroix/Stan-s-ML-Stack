# Wry 0.58.2, pinned upstream source

- Crate: [wry 0.58.2](https://crates.io/crates/wry/0.58.2).
- Archive: `https://static.crates.io/crates/wry/wry-0.58.2.crate`.
- SHA-256: `a9fadb3ce0a4ec6f7acddf364af8bbf14f5a1e532e5d5eed3b8141cdd3b3a774`.
- Dual licensed `Apache-2.0 OR MIT`. The original `LICENSE-APACHE`,
  `LICENSE-MIT`, `LICENSE.spdx` and `.cargo_vcs_info.json` remain in the crate.

The local changes are confined to `src/webkitgtk/web_context.rs` and its new
`appimage_scope.rs` helper. Each Linux GTK3 persistent or ephemeral Wry context
enables the WebKit renderer sandbox and stops before any view is constructed
if WebKit refuses that policy. For the AppImage, it also adds one read-only
mount of the package's own WebKit helper directory. The canonical AppDir
is corroborated from the running executable and launcher layout; an
inherited AppDir variable cannot choose a mount on its own.
Other platform implementations are unchanged. This is not a change to the
OS sandbox policy, nor a claim that a getter proves actual confinement.
Use the installed-package renderer topology tests for that.

To verify or replace the vendor source, download the exact crate, verify
the digest above, extract with one leading component removed, and compare
against this directory. Only the two documented GTK files should differ.
Prefer removing this local patch once a pinned Wry release offers an
equivalent verified pre-construction policy hook.
