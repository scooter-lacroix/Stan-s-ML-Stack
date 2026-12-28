# Stateless text Responses: protocol qualification

Responses is an explicit local Serve option, separate from Messages-only, Chat-only and Messages-and-Chat reviews. The pinned worker's native Responses body does not distinguish a natural stop from a token-limit ending. The compatibility route instead counts and generates through the authenticated **Chat** path on the same worker. It sends the same serialized user turn and reviewed prefix to both calls, reserves context headroom, and projects the actual terminal reason into a Responses object. It does not call a cloud provider, store conversations or implement the full hosted API.

## Contract

- POST /v1/responses, exact reviewed 127.0.0.1 port, same ephemeral local Authorization Bearer, public model rusty-stack. Prompt is one plain user string. Require explicit store:false (the hosted API would default to storage), accept omitted stream or explicit false, and accept max_output_tokens from 16 through 32,768 inclusive. Omitting the cap selects 512. The request still has to fit the checked slot without truncation. Refuse stored/conversation/previous-response, inputs with tools/media/file refs, streaming, background, new priority/instructions semantics, implicit truncation, or unsupported routing. Keep transport (headers, request shape, native consent, key) distinct from Anthropic.
- Public object response: fresh resp_ ID; valid created_at timestamp; public model; status, error and incomplete_details; access_programs:null (no hosted access program); explicit store:false; parallel_tool_calls:false, tool_choice:"none", tools:[]; effective max_output_tokens and explicitly applied temperature / top_p defaults of 1.0. Both native count and completion send those same values; do not echo adapter defaults different from the effective owned request. No continuation handle, echoed private instructions, stored result or account metadata. Top-level output_text is an SDK convenience projection, not a wire replacement.
- For nonempty text: exactly one output message with fresh msg_ ID, type message, role assistant, consistent completed/incomplete status, content containing one output_text with original text and empty annotations (no fabricated tools, citations, refusal or logprobs). Native EOS at a cap of 16 still means completed with null incomplete_details; native LENGTH with the *same 16 sampled tokens* means incomplete/reason max_output_tokens, never an artificial success. Empty attested output is not a first answer; its public output array is empty. Structured refusal is not silently converted to answer text. Unproven worker terminal remains typed failure; do not free the exact worker or mark it completed.
- Usage is explicitly null on the public schema. The owner Chat fixture independently attests 7 prompt + 16 output = 23, with one cached input token, but does not prove hosted-cache-write or separate reasoning usage. Current official generated SDK models require those fields in a non-null usage object. Null is permitted; do not claim counts from the public response or fill unsupported measurements with zeros.

## Reproduce the checks

From the repository root, the Rust-only tests exercise the route, authorization and terminal handling over in-memory transports. They need the prepared toolchain and locked dependency cache but no Python SDK, listening port or model:

```sh
cargo test --manifest-path desktop/Cargo.toml --locked --offline \
  -p rusty-stack-desktop-engine --lib local_serve::tests::responses_compatibility::
```

The standalone Python contract tests use synthetic inputs and require HTTPX. Their result is not a runtime or SDK certification:

```sh
(cd desktop/packaging/qa/local-serve/openai-client && python3 -B -m unittest -v test_responses_contract)
```

For the paired HTTPX-to-Rust check, follow [Select the libtest from this checkout](ACTUAL-RUST-BRIDGE.md#select-the-libtest-from-this-checkout). Then run this in the same shell:

```bash
python3 -B "$QA/actual_rust_responses_bridge.py" \
  --libtest "$LIBTEST" --sha256 "$LIBTEST_SHA256"
```

The driver pipes byte-identical request frames into `httpx_responses_stop_bridge` and `httpx_responses_length_bridge`. HTTPX parses the original Rust status, headers and body. The simulated owner produces the same text and output count in both cases. Only its terminal reason changes: the first must be `completed`; the second must be `incomplete` with `reason: max_output_tokens`. The IDs must be distinct and public usage must be null. The pair uses no fixed system prefix and makes no claim about a live model. The driver prints its own redacted result for **this checkout**. A local SDK-schema parse, if available and explicitly reported, is separate from any installed SDK request.

## Optional: validate against the official OpenAPI schema

The repository contains [the schema checker](verify_openapi_responses.py), not a copy of the upstream specification. To run it, supply the existing, unmodified [public OpenAI specification at the pinned revision](https://github.com/openai/openai-openapi/blob/0567c2ef8541cf0c8457af02b11f26036f393c33/openapi.json) as a local file. It requires HTTPX, `jsonschema` and `referencing`; the checker does not fetch schemas or install packages. If the exact file or dependencies are unavailable, report this optional check as not run.

Using the same local `LIBTEST` and `LIBTEST_SHA256`, set `OPENAPI_SPEC` to that file and run:

```bash
python3 -B "$QA/verify_openapi_responses.py" \
  --libtest "$LIBTEST" --sha256 "$LIBTEST_SHA256" \
  --spec "${OPENAPI_SPEC:?Select the pinned local openapi.json first}"
```

The checker verifies the specification's Git blob before using the complete file. It compares the paired request/response bodies with the actual `CreateResponse` and `Response` definitions, including nested items and nullable usage. It also checks that a cap below the allowed minimum, a missing required field and an incomplete usage breakdown are rejected. Schema validation does not demonstrate a live listener or SDK request.

## Installed gate, not yet run

Use the package identity, trusted keyboard, model and established peer ownership checks in [the local Serve qualification](../ACCEPTANCE.md#host-and-proof-source). Through the ordinary desktop UI review **OpenAI Responses compatibility only** at the default port, cancel once, then confirm a fresh review. Against the authenticated listener on that exact reviewed model, require a genuine nonempty response that finishes naturally, a separately attributable token-limited response with the correct incomplete reason, and no admission for a stored conversation, unselected protocol or retired key. Repeat on an expressly chosen alternate port. Stop must release the listener and settle/reap the same worker; observing either alone is not enough. Do not substitute native Chat output, the parser-only fixtures here, an empty capped result or a screenshot for the externally received Responses result. This tests a private local API, not a cloud account, storage service, an SDK release, AMD hardware or desktop frame timing.
