# HTTPX client → actual Rust wire/frame → simulated owner

This method uses actual HTTPX request serialization and the Rust listener's test-only wire entry point. No real socket, installed app, model process, or official SDK. It sends one fixed synthetic Chat Completions prompt and synthetic bearer key over a child process pipe. The listener and pinned native worker transport are simulated by Tokio duplex memory streams, while native route/header/authorization/framing, count/response validation and terminal projection are retained. Stdin is bounded to 4,096 bytes. The adapter accepts no environmental API keys, proxies, user input, alternate port, remote endpoint or clipboard. It accepts the original Rust body bytes and raw header values without changing the payload and emits only attribution and redacted counts. It requires a checked, prebuilt exact libtest binary.

## Select the libtest from this checkout

Run this from the repository root in Bash on Linux x86-64. Use an already prepared Rust toolchain matching `.github/workflows/desktop.yml` and an offline cache of the locked dependencies. The Python bridge also needs Python 3 and HTTPX (the fixture supports 0.28.1). No installed app, model, provider account or credentials are required.

Build the library test harness **without running it**. Read the single executable path from Cargo's output for that build, not from a glob over possibly stale files. The SHA-256 binds the subsequent fixture invocation to those exact local bytes; it is not a release signature.

```bash
set -euo pipefail
QA="$PWD/desktop/packaging/qa/local-serve/openai-client"
LIBTEST="$(
  cargo test --manifest-path desktop/Cargo.toml --locked --offline \
    -p rusty-stack-desktop-engine --lib --no-run --message-format=json-render-diagnostics |
  python3 -c '
import json, sys
rows = (json.loads(line) for line in sys.stdin)
paths = [r["executable"] for r in rows
         if r.get("reason") == "compiler-artifact" and r.get("executable")
         and r["target"]["name"] == "rusty_stack_desktop_engine"
         and "lib" in r["target"]["kind"] and r["profile"].get("test") is True]
if len(paths) != 1:
    sys.exit("Expected one engine library test executable from this Cargo build.")
print(paths[0])'
)"
LIBTEST_SHA256="$(sha256sum < "$LIBTEST" | cut -d ' ' -f 1)"
```

## Run the Chat fixture

In the same shell, supply those two values to the repository's driver:

```bash
python3 -B "$QA/actual_rust_httpx_bridge.py" \
  --libtest "$LIBTEST" --sha256 "$LIBTEST_SHA256"
```

Do not invoke the ignored stdin test directly in a terminal. If HTTPX is unavailable, the Rust-only fixture tests can still be run from the repository root:

```sh
cargo test --manifest-path desktop/Cargo.toml --locked --offline \
  -p rusty-stack-desktop-engine --lib local_serve::tests::openai_compatibility::
```

The bridge checks HTTP 200, object chat.completion, public model rusty-stack, the synthetic peer’s answer 4, finish_reason=stop and prompt/completion/total usage 7/2/9 (one cached prompt token). It prints a redacted result. Original raw HTTP header/body length and no-store or close headers must agree independently. This does not qualify Serve in an installed package.

The Messages and Chat selections are three distinct consent scopes: messages, chatCompletions, and messagesAndChatCompletions. Each stays bound to the approved model and port. Missing selection in an older native request defaults to Messages only. UI response must match the selected port/protocol/model before Start. OpenAI's SDK base ends /v1, its full endpoint ends /v1/chat/completions, and Anthropic remains a separately reviewed route and credential scheme. None of those legacy selections admits Responses. See the [separate stateless Responses qualification](RESPONSES-ACCEPTANCE.md) for the explicitly broader scopes.


## Installed gate (not yet witnessed)

On a qualified normal-user graphical Linux host, follow the [package, peer and worker ownership checks](../ACCEPTANCE.md#host-and-proof-source). Choose **OpenAI Chat Completions only** in the real app, review the specific model and port, and cancel once before confirming a fresh review. Use the one-time key from the running app, not this fixture. Require an ordinary client to obtain a genuine text completion through the selected app-owned loopback port with the correct model, usage and native stop result. Capture separately a real token-limited result. For the Chat-only selection, the Anthropic route must not cross into the worker, and a retired or invalid key must not authorize a request. Repeat with a deliberately selected alternate port, the exact same selected model and a fresh credential. Authenticate only to the independently established app-owned loopback peer; never log either key.

Verify Stop separately: the listener is released, a retired key cannot admit a subsequent request, and the exact model worker has settled/reaped. An uncertain model or listener is not a pass. The scope does not include OpenAI Responses, tools, images/video, streaming, LAN access, GPU acceleration or desktop frame timing.
