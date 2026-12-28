# Local chat prompt-format qualification

Rusty Stack must not start a **chat** service by interpreting an embedded
template or by assuming that all GGUF models use ChatML. Browser requests
accept only two closed modes:

- `{kind:"modelMetadata"}` (default): qualify a deliberately small exact
  metadata allowlist. Unknown, oversized, malformed, conflicting or absent
  declarations do not start a process or create a Ready receipt.
- `{kind:"explicitBuiltIn",format:"chatMl"|"llama3",acknowledged:true}`: advanced
  per-launch selection, shown and confirmed independently in the review.
  This is user-selected, not a compatibility attestation. It may be used
  with unknown metadata but cannot contradict an already recognized supported
  format. No text template, option string, path, URL, new system role, or
  additional key is accepted from the renderer.

## Exact evidence and boundaries

1. [HuggingFaceTB’s pinned SmolLM2-135M-Instruct tokenizer configuration](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/raw/a5cf62c9a838db1be8f34394f02edb89f718a9ed/tokenizer_config.json)
   decodes the `chat_template` field to 368 bytes with five LF characters;
   SHA-256 `872be49dbb638044ad01b60388f48d469ff2980e5f0dccdc22ec907db54d0788`.
   It declares ChatML delimiters at IDs 1 and 2 (also the pinned BOS/EOS).
   The recognized format supplies the publisher’s short fixed default
   preamble from reviewed application code ahead of the user's first turn.
   The embedded bytes are never interpreted or printed. Explicit choices do
   not supply a model-origin preamble.
2. [HuggingFaceTB’s base variant tokenizer configuration](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/ab35b5b/tokenizer_config.json)
   is not a chat declaration, despite having tokens spelled like ChatML.
   Architecture “llama”, model/repository names and the presence of familiar
   token strings alone never select a format.
3. For the owner release at revision `8317454b64456fd372b21f6218f435376578b49c`,
   the checked archive SHA-256 is
   `2a72d51c7a251d8d5c9c4f8085da0874f5981096932b8ad09aae95ac0fec31a7`.
   Its exact `libllama.so.0.7.0` member SHA-256 is
   `3c5e24da70f535c37d36cbffbe387569aae8d9d51b00e7ff68c425682ef4c204`.
   Static ELF inspection verified that the initialized entry names **chatml**
   and **llama3** belong to the table returned by the exported builtin
   enumeration, not just isolated strings. Launch passes only the exact
   checked built-in for the owned model, with `--no-jinja`; native runtime
   initialization and output were not measured on a qualifying ROCm/GPU
   host. Neither source from the private fork nor binary files are added here.

The local GGUF verifier hashes the same byte stream used for the bounded
metadata scan. The template is at most 16 KiB for classification; larger
template data remain subject to the existing header limits and are not kept.
Exact digest **and** actual GGUF BOS/EOS IDs and delimiters must match; if
secondary shards declare a different format it cannot be automatically used.
This is a strict match of the artifact's declared framing, not a training
provenance assertion or a claim about response quality. The automatic rule
can therefore conservatively not recognize some valid differently encoded
or unsupported publisher templates. That never blocks listing, downloads,
or persistence in Model library.

The selected proof is bound to the verified local model, native slot,
immutable Ready/Stopped fingerprint, and native loopback grant. Tuning
replays only the same proof and cannot transfer a measured override onto
a new format. GUI announces “matched verified model metadata” or “manually
selected” from the native receipt, not a guess made by the browser.
No extra network, install, rehash at mount, or persisted template bytes are
introduced. Unit/loopback and browser IPC fixtures check plaintext safety,
the positive metadata classifier, unsupported/base models, actual typed
argv, acknowledgement/wrong-format refusal, stale baseline, and status
wording; those do not assert live GPU or publisher model output.
