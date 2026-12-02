# Windows Python component checks

The desktop uses a published, hash-locked CPython 3.13/x64 wheel set for each of three Windows recipes. It finds Python by the native 64-bit PEP 514 registration and confirms the actual non-free-threaded ABI. The installed Python executable and runtime library must pass the local Windows Authenticode check for the Python Software Foundation. Install official Python including its standard library and pip support; Rusty does not install it, modify PATH, or import startup hooks. Windows trust-cache errors are actionable prerequisites, not a reason to bypass policy.

Run host-independent checks:

```text
python -B desktop/packaging/qa/windows-python.test.py -v
```

Regenerate locks only when consciously updating a recipe. Resolve independently per root package with uv using the flags in `windows-python-lock.py`; pass its exact pin list and intended lock path to the generator. It uses PyPI metadata and chooses one non-yanked wheel for CPython 3.13 Windows x64 per pin. Recipe bytes, lock versions, and tests must agree. During install no dependency resolver reaches the network: the updater obtains those exact wheels and checks their sizes and SHA-256; Windows Attachment Services checks the downloads, the original bytes are rechecked, and wheel-derived code retains Internet-origin markings. Bundled pip runs offline from a verified Python installation with `--require-hashes`. A separate `pip check` validates installed dependency closure before publication. No VCS, source builds, global pip, or shared Python environment. Windows venv paths are not relocatable; only the atomic CURRENT receipt/pointer may change after a successful install, never an active venv directory.

## Native release evidence required

- **W&B**: on a standard-user Windows x64 session with official PEP 514 Python 3.13, start Install from the native app and confirm the local offline experiment smoke runs without any account or upload. Verify without network access. Cancel a transfer before completion from a previously ready generation; confirm the old generation remains ready/verified. Verify that unregistered Python or path with an interpreter override is declined without executing it.
- **mpi4py**: verify that without Microsoft MPI the installer stops before any package download. Separately install the official [Microsoft MPI Runtime](https://learn.microsoft.com/en-us/message-passing-interface/microsoft-mpi-release-notes) through its normal Windows procedure; the developer SDK alone is insufficient. Verify a real Microsoft MPI local-only two-rank collective and check cancellation leaves no worker processes. This proves native local MPI, not GPU-aware MPI or a network MPI deployment.
- **ONNX Runtime (DirectML)**: independently labeled native Windows backend, not the ROCm ONNX package. With no identified AMD hardware adapter, verify an explicit prerequisite failure before download, rather than CPU success. On actual Windows + AMD hardware with unchanged Windows policies, verify real output values and the expected DirectML profile event, with CPU and Python runtime fallback disabled. The shipped test accepts exactly one identifiable AMD hardware adapter; it declines ambiguous detection rather than guessing. A GPU-less hosted runner cannot qualify this case.
- **AMD PyTorch**: not exposed as an installable recipe. The official 10.2/2.15 Windows route has no curated complete dependency digest lock in this implementation and no product evidence that the native SDK works with unchanged Windows policy. Do not swap in upstream CPU torch, WSL, an unpinned feed, or altered Windows policy.

These are verification requirements, not a claim that these native fixtures have already run. Apt, WSL, Linux ROCm, and an import-only smoke do not count as Windows package proof.
