# Desktop archive preparation (not installation)

The ordinary desktop build still reports that the broker is unavailable. This is
intentional: neither the helper nor its Polkit action is registered or
distributed by the existing desktop packages. No normal build enables
acquisition merely because the policy or helper pathname exists.

The new desktop route uses the native engine's exact immutable reviewed
constraint. Only the current local view's expiring, one-use preparation ID is
sent through IPC. The separate user action has a visible download/verification
description; the fixed distro helper is invoked through /usr/bin/pkexec with
the fixed policy path binding. It receives a bounded RUSTY-ROCM/2 control frame
on stdin, not an argument, shell command, URL, path, or renderer-provided plan.
Closing the control pipe requests cancellation before admission or during
acquisition. Stop does not kill a potentially elevated helper; its existing
owner joins native workers and cleans the archive stage. An open administrator
authorization dialog must be dismissed before the request can settle.

A future **qualified distro packaging job** may build and independently review
the actual acquisition-only helper and policy, then bind the exact helper
binary SHA-256 into the desktop engine at compile time through
RUSTY_ROCM_BROKER_SHA256. This value is absent in normal builds. The helper,
policy and pkexec path must be canonical root-owned regular files under
root-owned non-writable ancestors; the policy bytes must match the source
exactly and the helper bytes must match the embedded digest. The client
rechecks this root-managed pathname evidence immediately before use and after
either successful receipt. It does not prove the actual exec inode across
pkexec or rule out a concurrent trusted root package replacement; the distro
qualification must address package replacement and version admission. Do not set the
digest merely to turn the UI on or point it at a private test helper. The
privileged broker independently re-authenticates the publisher, plan, locks,
transfer method, body hashes and its normal authorization. Distro packaging,
ordinary Polkit authentication, and installed desktop acceptance remain
separate required qualification steps. No invocation of pkexec or actual
system package modification is required by the rootless protocol tests.

A successful preparation receipt proves exact verified archive bodies and
private stage removal. It does not mean packages remain downloaded or are
installed, that any runtime can load, or that a later installation is approved.
A separate lock-bound system installation design and explicit review would
need its own implementation and qualification. No DoInstall call or mutation
path is enabled here.
