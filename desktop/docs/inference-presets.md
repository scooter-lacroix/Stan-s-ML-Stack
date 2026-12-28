# Saved inference launch presets

Presets keep explicitly selected launch options on this device. They are
available in **Inference services** when this native x86-64 Linux app can
manage Rusty Llama. Windows, WSL and Flatpak do not use these presets or
pretend to have the same native runtime.

1. Choose an owned model and edit any advanced settings. Open **Review
   service launch**. Once the normal review succeeds, expand **Save these
   launch choices as a preset**, give it a name and choose **Save preset**.
   Saving checks the exact runtime files first. You can cancel that check;
   it does not start a runtime or save a preset after cancellation.
2. Later, open **Saved launch presets**, choose a name and select **Load
   preset**. Desktop explicitly verifies the runtime files and the owned model receipt against
   current native options, including the available CPU thread range. The
   choices populate the form only. Choose a prompt format and do the normal
   review and confirmation before starting. Canceling Load leaves the form unchanged. This check does not make a
   claim about GPU selection or readiness. Later launch checks exact model
   bytes and prompt framing, and waits for the owned service’s health check.
3. To remove a preset, choose **Review preset deletion**, then **Delete
   preset** or **Keep preset**. This affects only that saved record, not
   models, installed runtimes, or other preferences.

The app-owned WebView preference record is versioned and bounded to 12 names.
The interface shows the current capacity, rejects duplicate names and never
silently evicts a record. Explicit deletion frees a slot. Oversized, malformed
and unknown versions are not rewritten on visit; unreadable storage is shown
as unavailable instead of pretending a write succeeded. The record is local
to the app, not portable between packages or devices. Import/export is
intentionally not supported.

The stored identity is the native target, exact backend, source revision and
pinned artifact digest, plus the model repository, exact revision and stable
variant identity. There are no saved session/model handles, local paths,
credentials, prompts, executable arguments, permission grants, memory
acknowledgements, or runtime health claims. Loading resolves a fresh local
model receipt without scanning the model library or attempting a download.
A missing or changed identity or setting is stale, not a reason to substitute
another installed model, binary, or thread count.

Only explicit requested context size, GPU layer count and CPU threads are
saved. Blank values remain blank. Previously applied tuning profiles and
their benchmark evidence are still separate, in-memory state. If relevant
to the next run, the ordinary launch review will disclose any such effective
override rather than quietly saving it alongside a preset.

Tests use the actual Desktop entry point with local typed IPC fixtures in
fresh browser contexts, including a compact forced-colors layout. This is
storage and interaction evidence, not a claim about a native installer,
GPU, model load, or a packaged WebView on every operating system.
