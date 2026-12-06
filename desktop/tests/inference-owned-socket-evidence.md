# Owned native inference socket

The published owner-fork x86-64 archive's pinned CLI library advertises that
`--host` supports Unix socket paths ending in `.sock`; its pinned server
library contains the AF_UNIX listening branch. The desktop supplies only a
short path in its 0700 app-owned directory, never a TCP host/port or a visible
credential. It keeps the currently owned inference child's pidfd. On each
already-connected Unix stream, Linux `SO_PEERCRED` must match the exact live
child PID and calling effective UID before Hyper can send anything. An
unavailable endpoint, credential mismatch, child death, cancellation, or
ordinary host security restriction is not an invitation to reconnect to an
unowned peer or fall back to TCP. Readiness, chat, and tuning share this
transport; readiness additionally validates health, exact model alias, and
denial of anonymous access on the one attested connection.

The normal Linux engine suite includes three named-socket child tests for
readiness, tuning/chat and no-byte refusal of an unrelated peer. There is also
a real unnamed Unix socketpair test against the same kernel authentication
gate, which independently verifies accepted identity and zero HTTP bytes on
a wrong identity. The development sandbox ran the socketpair and legacy
test-only TCP protocol fixtures but denies named socket bind with EPERM.
The named tests must run in the ordinary Linux CI environment; no bind
restriction was changed or treated as a passing test. None of these fixtures
runs the pinned inference model, installed Desktop, or real ROCm runtime.
