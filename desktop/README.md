# Rusty Stack Desktop

See [Signal Desk: actions, preferences and verification](docs/signal-desk.md) for the current desktop interface and exact qualification boundaries.
For models, local services, chat and benchmarking, use the [local inference walkthrough and control inventory](docs/inference-control-center.md).
A local Tauri 2 workbench for discovering the stack, checking an installation, and managing real native Windows components or the existing Linux CLI. The app is a new entry point; neither the CLI nor the package release workflow is replaced.

## Test a desktop build

These unsigned packages are for engineering QA. Redistribution is on hold: the repository’s root LICENSE and its existing README/CLI metadata disagree, and the desktop licensing decision is pending. A successful package smoke does not clear the separate native performance gates. For authorized local testing, use the package for the exact revision under test, unpack its CI archive, and verify the SHA-256 sidecar before installing it. Never use an internal AppImage stage as an end-user download.

- **Windows x64:** compare the value from `Get-FileHash .\rusty-stack-desktop-windows-x64-setup.exe -Algorithm SHA256` with the sidecar. Run the per-user installer if you trust its source. WebView2 is used for the interface. Native Windows setup is the default and does not invoke WSL. Choose **Existing WSL 2** explicitly only to work inside that Linux environment.
- **Linux x86_64, AppImage (Ubuntu 26.04 QA):** use the smoke-verified artifact, not the internal build stage. The standalone launch used AppImage's [built-in extract-and-run mode](https://docs.appimage.org/user-guide/troubleshooting/fuse.html#extract-and-run-type-2-appimages). The renderer also passed a separate confinement check; FUSE mounting was not tested. The host needs `bubblewrap` and `xdg-dbus-proxy`. To use the tested launch mode as your normal user, run these commands from the directory containing the artifact and its checksum:

  ```sh
  sha256sum -c rusty-stack-desktop-linux-x86_64.AppImage.sha256 &&
    chmod +x rusty-stack-desktop-linux-x86_64.AppImage &&
    APPIMAGE_EXTRACT_AND_RUN=1 ./rusty-stack-desktop-linux-x86_64.AppImage
  ```

  On Ubuntu 24.04 the same extract-and-run mode reached the sandbox helper but did not start the renderer. Extracting the file is not a fix for this denial. Leave the security settings in place and use the tested Flatpak on Ubuntu 22.04 or 24.04.
- **Linux x86_64, Flatpak (Ubuntu 22.04 and 24.04 QA):** with an up-to-date Flatpak client and Flathub configured, check the bundle, install its GNOME 51 runtime from Flathub, and then install the bundle for your account:

  ```sh
  sha256sum -c rusty-stack-desktop-linux-x86_64.flatpak.sha256 &&
    flatpak install --user flathub org.gnome.Platform/x86_64/51 &&
    flatpak install --user --no-deps --bundle ./rusty-stack-desktop-linux-x86_64.flatpak
  ```

  Open Rusty Stack from the applications menu. The app requests permission to call the host Flatpak service to launch the existing Linux CLI and tools. That's a significant trust decision, separate from renderer confinement. This package neither installs the CLI automatically nor enables the desktop's managed inference service. The Linux CLI remains available independently; see [local inference and package differences](docs/inference-control-center.md).

Open **Guided setup** if this is your first install. The Windows guide reviews the native source, transfer size, per-user destination and effect of a setup action, then asks for consent. See [native Windows setup](WINDOWS.md). It explains where Cargo and Rusty Stack run, offers a read-only first check, and shows the exact command before a terminal opens. You can skip it, resume later, or use the component library without installing anything. No app account is required. For builds, artifact contents, permission rationale, and release-signing limitations, see [Packaging](packaging/README.md). For browser QA, see [UI checks](tests/ui/README.md).

Official prerequisite guides: [Install WSL (Microsoft)](https://learn.microsoft.com/windows/wsl/install) · [Install Rust and Cargo (Rust project)](https://rust-lang.org/tools/install/). When using WSL, install Cargo in the Linux distribution that Rusty Stack will use.

To investigate performance on your own machine, open **Checks → Measure frame timing**. Start the eight-second capture and use the workbench normally. Return to Checks to see all samples and the interval during actual navigation. The recorder is off by default; it keeps no key text, sends nothing, and stops if the window is hidden or loses focus. The result measures WebView scheduling, not physical display presentation. If your screen reader cuts off the raw JSON, choose **Read report in parts**. Previous and Next expose the full report in smaller sections without dropping a sample; the capture ID, byte count and SHA-256 identify the exact report. **Read full JSON** returns to the original single-text view.

## Product and implementation contract
1. **Start without an account, network, or installed CLI.** Render the local version and bundled canonical component manifest immediately. No simulated machine status, hardware exclusion list, remote fonts, telemetry, polling or repo checkout at runtime. Resolve host capabilities asynchronously on launch or intentional refresh. Do not label an unavailable tool as unsupported hardware.
2. **Learn.** A skippable and resumable guide starts from no prerequisites: what a terminal and CLI are; native Windows versus an explicitly chosen WSL distribution, or the Linux host; why Cargo is needed for CLI setup; exactly what the app opens; which component check is safe first; where to retry errors. The guide remains accessible after dismissal. Progress is local, never a claim that an installation finished.
3. **Choose.** Search/filter the real component catalog. Show versions and validation tiers as manifest metadata, not installed versions. Validate component IDs again in Rust and reject duplicates, option-like input, and conflicting backends. Show the intended actions and preserve explicit confirmation. No generic shell/URL/file IPC.
4. **Inspect before changing.** Companion actions map to the existing CLI exactly: scan with `update --scan-only --json`, verify with `verify --full --json`, and list benchmark names with `bench --list`. Carry exit status and output through to the UI. No command runs automatically except a non-mutating runtime presence check. Support cancellation, timeouts and bounded output with a visible truncation notice; never silently cut a failure into apparent success.
5. **Apply deliberately.** Open the installed host terminal (or the Windows WSL console) for the confirmed Cargo setup, reviewed component updates, or a named/default installation whose companion proves it will retain that exact interpreter. Older companions can still be used in your own terminal: the app shows the canonical command, your choices and why it will not launch it automatically. Never pass the noninteractive `--yes` flag or handle credentials. The app acknowledges the launch request, not that a window is visible or that installation succeeded. A late launcher error appears with recovery guidance; once running, the installer reports its own status in the terminal. Finish the active launch before starting another from the app, and finish or cancel any running check first so the app does not start a host change against a still-running check. Some host launchers detach; this is not a lock on separately running terminal sessions. Verify from Checks after returning. Mirror the host's normal Rusty Llama selection, not an upstream fallback.
6. **Visual design.** Black/red editorial workbench; purple/gold communicate meaning as well as accent color. Text/icon signs accompany color. Persistent navigation grows at wide widths; concise navigation and natural scroll at minimum width. No overflow traps; real focus rings, useful accessible names, keyboard-complete dialogs with focus restoration, stable control placement. Reduced motion disables decorative transitions; idle state never repaints on an app timer.
7. **System and packaging.** A Rust IPC boundary exposes only known actions from a bundled local origin; no shell/file plugins or arbitrary executables from JS. Windows-native component controls are separate from the unchanged Linux host CLI. A Windows user may explicitly select an existing WSL 2 distribution; the app then uses that system’s default distribution and checks its identity again at handoff. Flatpak explicitly documents the host-service permission needed to manage a host ML stack. No GPU or model download during launch. Ship Windows x64 NSIS `.exe`, Linux x86_64 AppImage, Linux x86_64 Flatpak. No unsigned binary is described as signed, and nothing is published to a release by this PR.

## Test/acceptance matrix
- Test source and selection against the real manifest; test malformed/duplicate/conflicting IDs, unavailable tool/terminal/WSL, subprocess failure/output/cancellation/timeout, and OS argument boundaries.
- Exercise UI at 600×480, 768×600, 1180×790 and 1920×1080; keyboard-only, 200% text/zoom, reduced motion, interrupted/resumed guide, missing → ready, errors, selection → confirmation → handoff, verify status and cancellation. Preserve actual captures and distinguish web-renderer tests from a packaged native launch.
- Record frame time p50/p95/p99/max and >16.67/33.3 ms counts for active interactions on identified hardware/backend; idle CPU and RSS (including WebView subprocesses), peak workload RSS and the effect of compositing. No synthetic SLO “pass” from missing samples. 60 Hz smoothness is the target, not a claim about all devices or external process times. Measure bounded Rust operations separately from WSL startup, filesystem, network or package-manager latency.
- For each package, record source commit, build/run IDs, exact artifact name/hash, and an installed/expanded WebView→Rust handshake. Distinguish a disabled feature, untested OS/GPU or blocked environment from verified behavior.

### Read-only native Linux Core inventory

On a native Linux x86-64 build, open **Overview → Check or prepare Core**,
then **Check Core components**. With no CLI, network or install, Desktop
looks for Python distribution records for PyTorch, Triton, mpi4py, DeepSpeed
and ONNX Runtime in the Rusty-managed default, Desktop workspace and named MPI4Py environment.
It also checks the standard and pinned ROCm version marker paths, plus the
current CLI-created TheRock SDK release directories under `~/.mlstack/rocm`.
The latter reads the `rocm` distribution metadata in each fixed named
workspace using the existing `pyvenv.cfg` and `lib/python3.x/site-packages`
layout; other layouts remain unverified. The recorded package version may
differ from its directory label.
A user-space record does not identify an active runtime or qualify the pinned
Rusty Llama provider. Unlisted release directories are not searched. Missing
records are local to the indicated locations, not a claim that a component
is absent from the computer. Package records do not verify an import, ROCm
ABI, GPU or workload. No environment executes during this check.

Review Python preparation in the separate panel, or follow First Answer for
the pinned inference runtime, dependency checks and an actual reply. The
inventory does not adopt an external environment or enable installers for
unqualified recipes. Flatpak, Windows, WSL and CLI diagnostics are unchanged.

### Optional Linux Python workspace

On a supported native Linux x86-64 build, open **Guided setup → Prepare your workspace**,
**System checks**, or **Prepare a Python workspace** on Overview. An explicit local
check reviews one named destination (`~/.mlstack/envs/desktop-workspace`) and the
supported system Python's offline venv/pip tools. **Prepare reviewed workspace**
creates only that new named environment. It does not select a CLI default, install
drivers, manage a system Python, or add ML packages. A present or partial environment
is not replaced. Creating Python is optional for local model inference; use the
separate First Answer workflow for the pinned runtime, model and actual reply.

Older CLI verification reports use `ml-stack-core` for an optional historical Python
wrapper or checkout; that one result does not establish modern component readiness.
Keep each installed library or framework and its own functional verification separate.

On an eligible ordinary Linux x86-64 machine, the opt-in
`cargo test --locked -p rusty-stack-desktop-engine --test linux_python_workspace -- --ignored --exact public_review_prepare_and_reopen`
uses the production system-Python policy and a fresh temporary home. A refused
preflight is not a pass. The separate, explicitly selected pinned interpreter
fixture exercises process and filesystem behavior; it cannot certify the host
or override the product's interpreter selection.

### Reviewed MPI4Py binding (native Linux x86-64)

In **Overview → Check or prepare Core**, choose **MPI4Py 4.1.2 · isolated
binding**. This independent per-user Desktop recipe uses the same upstream
release as the existing Windows binding recipe, not the older 3.1.6
manifest label and not a change to CLI defaults. It supports standard
glibc CPython 3.12/3.13 and requires one previously installed, trusted
system Open MPI or MPICH library. It does not install or modify an MPI
runtime, GPU path, driver, existing Python, or default environment.

Review the exact pinned official PyPI wheel and observed library, then
install. Desktop creates a new `~/.mlstack/envs/desktop-mpi4py`, uses the
offline local pip seed, downloads one hash-pinned binary wheel without
dependencies, verifies installed package bytes and ordinary MPI ABI loading
(no MPI_Init or collective), and publishes a new named environment only
after verification. A failed transfer, conflicting destination or invalid
MPI ABI does not publish a completed environment. The result distinguishes
ancillary MPI output from a silent successful ABI query. The Core inventory
reports this third environment separately; no hidden default selection.
The CLI's existing named-environment convention can target the same path
when explicitly selected; the other CLI recipes and catalog stay unchanged.

See the upstream [mpi4py 4.1.2 release](https://pypi.org/project/mpi4py/4.1.2/#files)
for both Linux x86-64 binary wheels and the external MPI requirement.
An installed ABI is not a distributed or GPU-aware MPI qualification.

### Serve one local model to a text client

On supported native Linux x86-64, start your verified model in **Inference
services** and wait for **Ready**. You can try it in Playground before you
switch it to serving. In **Serve to local apps**, leave port **8080** selected
or choose an available port from 1024 through 65535. Select the client protocols you want. The existing Messages and Chat Completions selection does not enable Responses; choose **OpenAI Responses compatibility only** or the explicitly listed three-protocol option to add it. **Review local serving**
does not open a port. Confirm the exact model, port and APIs to switch this worker
to Serve. If the port is occupied, nothing else is stopped and Rusty Stack
does not silently choose another port.

Configure your local app using the port shown in Services. Use the model name `rusty-stack` and the key you deliberately reveal in Services. Rusty Stack never copies the key for you or returns it in status. A key belongs only to this session; don't put it in URLs, logs or issues.

| Client | Base URL at the default port | Full request path | Authentication |
| --- | --- | --- | --- |
| OpenAI Chat Completions | `http://127.0.0.1:8080/v1` | `POST /v1/chat/completions` | `Authorization: Bearer <session key>` |
| OpenAI Responses (stateless text) | `http://127.0.0.1:8080/v1` | `POST /v1/responses` | `Authorization: Bearer <session key>` |
| Anthropic Messages | `http://127.0.0.1:8080` | `POST /v1/messages` | `x-api-key: <session key>` and `anthropic-version: 2023-06-01` |

Both accept JSON. For OpenAI, the base URL ends in **/v1**, not **/v1/chat/completions**; the client adds the remainder. A minimal Chat Completions body is:

```json
{"model":"rusty-stack","max_completion_tokens":32,"messages":[{"role":"user","content":"Say hello."}]}
```

For Messages use `max_tokens` instead. The stateless **Responses** create call instead takes one nonempty text string and requires an explicit `store: false`:

```json
{"model":"rusty-stack","input":"Say hello.","store":false,"max_output_tokens":64}
```

It uses the reviewed worker’s Chat count and generation together. The worker's actual terminal distinguishes a natural finish from an output-cap stop, even when the token counts match. It never forwards to the fork's native Responses serializer. The optional output cap is 16–32768 tokens (default 512); the request still must fit the model's measured context. `usage` is null: the worker cannot supply the complete cache-write/reasoning breakdown. `store:false` means there is no stored response object or conversation to fetch; it is not a promise that model caches or diagnostic logs do not exist.

These are **nonstreaming text** subsets. Unselected protocols, tools, media, browser origins and LAN serving are not supported. Responses does not support instruction overrides, previous-response IDs, stored conversations or retrieval. Earlier Messages-only, Chat-only and Messages-plus-Chat approvals retain exactly their previous scope. Playground is paused while this worker serves.
Choose **Stop serving** and refresh the same session's status: no longer
listening is not the same as the worker having stopped. If cleanup cannot
be confirmed, do not try to reuse that worker or assume another service is
ready. A new local session requires a fresh service launch, review and key.

For the separate packaged-app/real-client acceptance procedure and its
limits, see the [Messages qualification](packaging/qa/local-serve/ACCEPTANCE.md), [Chat Completions client test and installed gate](packaging/qa/local-serve/openai-client/ACTUAL-RUST-BRIDGE.md), and [stateless Responses qualification](packaging/qa/local-serve/openai-client/RESPONSES-ACCEPTANCE.md).
