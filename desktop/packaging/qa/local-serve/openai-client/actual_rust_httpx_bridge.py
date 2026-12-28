"""Replay one fixed HTTPX request into the combined Rust fixture, without sockets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Callable

import httpx

PROGRAM = "local_serve::tests::openai_compatibility::httpx_chat_protocol_bridge"
BINARY_NAME = re.compile(r"rusty_stack_desktop_engine-[0-9a-f]{16}\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
CHAT_ID = re.compile(r"chatcmpl-[0-9a-f]{32}\Z")
SYNTHETIC_KEY = "fixture-local-openai-client-key-not-an-issued-credential"
BASE = "http://127.0.0.1:8080/v1"
PATH = b"/v1/chat/completions"
BODY = {"model": "rusty-stack", "max_completion_tokens": 8,
        "messages": [{"role": "user", "content": "What is 2+2?"}], "temperature": 0.5}
PACKET_MAX = 4096
REPORT_MAX = 65536
PREFIX = b"HTTPX_CHAT_RESPONSE="


class EvidenceError(Exception):
    """Never put packet, credentials, raw product replies or subprocess logs in errors."""


def require(condition: bool, name: str) -> None:
    if not condition:
        raise EvidenceError(name)


def unique_json(data: bytes):
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "duplicate JSON field")
            result[key] = value
        return result

    def constant(_):
        raise EvidenceError("invalid JSON constant")

    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=object_pairs, parse_constant=constant)
    except (ValueError, UnicodeError, RecursionError):
        raise EvidenceError("bridge JSON is invalid") from None


def frame(req: httpx.Request) -> bytes:
    """Preserve actual HTTPX header names, order and payload; do not rebuild the body."""
    require(req.method == "POST" and str(req.url) == BASE + "/chat/completions"
            and req.url.raw_path == PATH and not req.url.query, "wrong loopback scope")
    raw = req.read()
    require(len(raw) <= 1024 and unique_json(raw) == BODY, "not the fixed synthetic prompt")
    require(req.headers.get_list("authorization") == ["Bearer " + SYNTHETIC_KEY]
            and req.headers.get_list("content-length") == [str(len(raw))]
            and req.headers.get_list("content-type") == ["application/json"]
            and req.headers.get_list("host") == ["127.0.0.1:8080"], "wrong client framing or credential")
    require(not any(name in req.headers for name in (
        "x-api-key", "cookie", "origin", "proxy-authorization", "forwarded", "transfer-encoding",
        "anthropic-version", "openai-project", "openai-organization",
    )), "unexpected authority on client request")
    require(len(req.headers.raw) <= 32, "too many SDK headers")
    for name, value in req.headers.raw:
        require(bool(re.fullmatch(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+", name))
                and all(32 <= ch < 127 for ch in value), "noncanonical header")
    head = b"POST " + req.url.raw_path + b" HTTP/1.1\r\n"
    packet = head + b"".join(n + b": " + v + b"\r\n" for n, v in req.headers.raw) + b"\r\n" + raw
    require(len(packet) <= PACKET_MAX, "request envelope too large")
    return packet


def decode(report: bytes, request: httpx.Request) -> httpx.Response:
    require(len(report) <= REPORT_MAX, "bridge output exceeded its bound")
    libtest_prefix = b"test " + PROGRAM.encode("ascii") + b" ... "
    lines = [line.removeprefix(libtest_prefix) for line in report.splitlines()]
    found = [line.removeprefix(PREFIX) for line in lines if line.startswith(PREFIX)]
    require(len(found) == 1, "missing or repeated exact bridge receipt")
    raw = found[0]
    require(all(s.encode("ascii") not in raw for s in
                (SYNTHETIC_KEY, "rusty-private-fixture", "fixture-local-credential")),
            "response contained private fixture data")
    reply = unique_json(raw)
    require(isinstance(reply, dict) and set(reply) == {"status", "headers", "body"}
            and type(reply["status"]) is int and reply["status"] == 200
            and isinstance(reply["headers"], dict)
            and all(type(k) is str and type(v) is str for k, v in reply["headers"].items())
            and type(reply["body"]) is str, "wrong bridge envelope")
    body = reply["body"].encode("utf-8")
    require(len(body) <= REPORT_MAX and isinstance(unique_json(body), dict), "wrong native JSON body")
    header_map = httpx.Headers(reply["headers"])
    require(set(header_map.keys()) == {"content-type", "content-length", "connection", "cache-control"}
            and header_map.get_list("content-type") == ["application/json"]
            and header_map.get_list("content-length") == [str(len(body))]
            and header_map.get_list("connection") == ["close"]
            and header_map.get_list("cache-control") == ["no-store"],
            "wrong native JSON/cache/connection receipt")
    # The input to HTTPX is the original Rust body, not a reserialized Value.
    return httpx.Response(reply["status"], headers=header_map, content=body, request=request)


def product_result(reply: httpx.Response) -> dict:
    result = reply.json()
    require(reply.status_code == 200 and result.get("model") == "rusty-stack"
            and result.get("object") == "chat.completion"
            and isinstance(result.get("id"), str) and bool(CHAT_ID.fullmatch(result["id"]))
            and type(result.get("created")) is int and result["created"] > 0,
            "not a public Chat Completion")
    choices = result.get("choices")
    require(isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict),
            "not one owned Chat choice")
    choice = choices[0]
    require(type(choice.get("index")) is int and choice["index"] == 0
            and choice.get("message") == {"role": "assistant", "content": "4"}
            and choice.get("finish_reason") == "stop" and choice.get("logprobs") is None,
            "wrong synthetic answer or unproven terminal")
    usage = result.get("usage")
    require(isinstance(usage, dict) and type(usage.get("prompt_tokens")) is int
            and type(usage.get("completion_tokens")) is int and type(usage.get("total_tokens")) is int
            and (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]) == (7, 2, 9)
            and usage.get("prompt_tokens_details") == {"cached_tokens": 1},
            "wrong attested synthetic usage")
    return {"http_status": 200, "model": "rusty-stack", "finish_reason": "stop",
            "prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9, "cached_tokens": 1}


def hit_bridge(run: Callable[[bytes], bytes]) -> dict:
    seen = 0

    def on_request(req):
        nonlocal seen
        seen += 1
        require(seen == 1, "multiple outbound requests")
        report = run(frame(req))
        return decode(report, req)

    # Host/route/header serialization comes from an actual HTTPX client.
    # MockTransport is the only route; it cannot use DNS, TCP, proxies or egress.
    with httpx.Client(transport=httpx.MockTransport(on_request), base_url=BASE,
                      trust_env=False, follow_redirects=False, timeout=3) as client:
        result = client.post("chat/completions", json=BODY, headers={
            "Authorization": "Bearer " + SYNTHETIC_KEY,
            "Accept": "application/json",
            "X-Stainless-Lang": "python",
        })
    require(seen == 1, "bridge did not see the one reviewed request")
    return product_result(result)


def executable_runner(candidate: Path, expected_sha: str):
    require(bool(SHA256.fullmatch(expected_sha)) and not candidate.is_symlink(),
            "exact prebuilt binary checksum required")
    binary = candidate.resolve(strict=True)
    require(binary.is_file() and bool(BINARY_NAME.fullmatch(binary.name)),
            "expected an ordinary exact engine Rust libtest binary")
    with binary.open("rb") as file:
        require(hashlib.file_digest(file, "sha256").hexdigest() == expected_sha,
                "prebuilt fixture binary checksum mismatch")
    invocation = [str(binary), PROGRAM, "--ignored", "--exact", "--nocapture", "--test-threads=1"]

    def run(packet: bytes) -> bytes:
        require(len(packet) <= PACKET_MAX, "request envelope too large")
        try:
            result = subprocess.run(invocation, input=packet, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    env={"PATH": "/usr/bin:/bin", "LC_ALL": "C", "RUST_BACKTRACE": "0"},
                                    close_fds=True, check=False, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            raise EvidenceError("exact Rust fixture did not settle") from None
        require(result.returncode == 0 and len(result.stdout) <= REPORT_MAX
                and len(result.stderr) <= REPORT_MAX
                and b"1 passed; 0 failed" in result.stdout,
                "exact ignored Rust fixture did not pass")
        return result.stdout

    return run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--libtest", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    try:
        result = hit_bridge(executable_runner(args.libtest, args.sha256))
        print(json.dumps({"state": "actual-rust-wire-with-simulated-worker",
                          "httpx": httpx.__version__, "socket": False,
                          "engine_libtest_sha256": args.sha256, **result}, sort_keys=True))
    except (EvidenceError, OSError, httpx.HTTPError) as error:
        print(json.dumps({"state": "blocked",
                          "reason": str(error) if isinstance(error, EvidenceError) else "bridge IO failed"}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
