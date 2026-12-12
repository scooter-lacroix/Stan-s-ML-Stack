"""Two identical HTTPX Responses frames, replayed through actual Rust wire via stdin."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Callable

import httpx

from responses_contract import ContractError, Witness, require, strict_json, validate

PROGRAMS = {
    "stop": "local_serve::tests::responses_compatibility::httpx_responses_stop_bridge",
    "length": "local_serve::tests::responses_compatibility::httpx_responses_length_bridge",
}
BINARY_NAME = re.compile(r"rusty_stack_desktop_engine-[0-9a-f]{16}\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
SYNTHETIC_KEY = "fixture-local-openai-client-key-not-an-issued-credential"
BASE = "http://127.0.0.1:8080/v1"
PATH = b"/v1/responses"
BODY = {"model": "rusty-stack", "input": "What is 2+2?", "max_output_tokens": 16, "store": False}
PACKET_BOUND = 4096
REPORT_BOUND = 65536
PREFIX = b"HTTPX_RESPONSES_RESPONSE="


def request_frame(req: httpx.Request):
    require(req.method == "POST" and str(req.url) == BASE + "/responses"
            and req.url.raw_path == PATH and not req.url.query, "wrong local Responses route")
    raw = req.read()
    require(len(raw) <= 1024 and strict_json(raw) == BODY, "not the fixed synthetic JSON")
    require(req.headers.get_list("authorization") == ["Bearer " + SYNTHETIC_KEY]
            and req.headers.get_list("content-length") == [str(len(raw))]
            and req.headers.get_list("content-type") == ["application/json"]
            and req.headers.get_list("host") == ["127.0.0.1:8080"]
            and not any(name in req.headers for name in (
                "x-api-key", "cookie", "forwarded", "origin", "proxy-authorization",
                "transfer-encoding", "openai-project", "openai-organization", "anthropic-version",
            )), "wrong native request framing or public credential")
    require(len(req.headers.raw) <= 32, "too many fixture headers")
    for name, value in req.headers.raw:
        require(bool(re.fullmatch(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+", name))
                and all(32 <= ch < 127 for ch in value), "invalid header bytes")
    packet = b"POST " + req.url.raw_path + b" HTTP/1.1\r\n"
    packet += b"".join(n + b": " + v + b"\r\n" for n, v in req.headers.raw) + b"\r\n" + raw
    require(len(packet) <= PACKET_BOUND, "fixture request exceeded its stdin bound")
    return packet


def response_frame(report, request, case):
    require(type(report) is bytes and len(report) <= REPORT_BOUND, "fixture report over bound")
    progress = b"test " + PROGRAMS[case].encode("ascii") + b" ... "
    rows = [line.removeprefix(progress) for line in report.splitlines()]
    frames = [line.removeprefix(PREFIX) for line in rows if line.startswith(PREFIX)]
    require(len(frames) == 1, "missing or repeated exact Responses receipt")
    frame = strict_json(frames[0])
    require(isinstance(frame, dict) and set(frame) == {"status", "headers", "body"}
            and type(frame["status"]) is int and frame["status"] == 200
            and isinstance(frame["headers"], dict)
            and all(type(k) is str and type(v) is str for k, v in frame["headers"].items())
            and type(frame["body"]) is str, "wrong native Responses envelope")
    out = frame["body"].encode("utf-8")
    require(all(secret not in out for secret in (SYNTHETIC_KEY.encode("ascii"),
        b"rusty-private-fixture", b"fixture-local-credential", b"fixture-owner-preamble")),
        "private credential, alias or prefix leaked in projection")
    headers = httpx.Headers(frame["headers"])
    require(set(headers.keys()) == {"content-type", "content-length", "connection", "cache-control"}
            and headers.get_list("content-type") == ["application/json"]
            and headers.get_list("content-length") == [str(len(out))]
            and headers.get_list("connection") == ["close"]
            and headers.get_list("cache-control") == ["no-store"], "wrong original HTTP response framing")
    return httpx.Response(frame["status"], headers=headers, content=out, request=request)


def paired_bridge(run: Callable[[str, bytes], bytes], parse_official=True):
    packets, results = [], {}
    for case in ("stop", "length"):
        def on_request(request, observed=case):
            packet = request_frame(request)
            require(len(packets) == len(results), "one request per fixture only")
            if packets:
                require(packet == packets[0], "Responses requests were not byte-identical")
            packets.append(packet)
            return response_frame(run(observed, packet), request, observed)

        # MockTransport is the sole delivery mechanism: no sockets, redirects,
        # actual account secrets, retries, or ambient proxy-bearing environment.
        with httpx.Client(transport=httpx.MockTransport(on_request), base_url=BASE,
                          timeout=3, trust_env=False, follow_redirects=False) as session:
            response = session.post("responses", json=BODY, headers={
                "Authorization": "Bearer " + SYNTHETIC_KEY, "Accept": "application/json",
                "X-Stainless-Lang": "python",
            })
        # Parse exact HTTPX response body, not an independently reserialized Value.
        body = response.json()
        results[case] = validate(response.content, Witness(case, 7, 16, 1, 16, "4"),
                                 official_parser=parse_official)
        require(body.get("status") == results[case]["status"], "HTTPX disagreed with exact body parsing")

    a, b = results["stop"], results["length"]
    require(len(packets) == 2 and packets[0] == packets[1] and a["response_id"] != b["response_id"]
            and a["message_id"] != b["message_id"] and a["text_present"] and b["text_present"],
            "invalid paired Responses identity or text")
    return {"identical_request_bytes": True, "httpx": httpx.__version__, "socket": False,
            "eos": a["status"], "cap_stop": b["status"], "cap_reason": b["reason"], "public_usage": None,
            "cap": 16, "official_model_parser": a["official_model_parser"]}


def binary_digest(binary):
    with binary.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def executable(binary: Path, expected):
    require(bool(SHA256.fullmatch(expected)) and not binary.is_symlink(),
            "an exact prebuilt libtest checksum is required")
    path = binary.resolve(strict=True)
    require(path.is_file() and bool(BINARY_NAME.fullmatch(path.name)),
            "not a recognized Rust engine libtest binary")

    def run(case, packet):
        require(binary_digest(path) == expected, "prebuilt libtest checksum changed")
        require(len(packet) <= PACKET_BOUND, "fixture packet exceeded bound")
        try:
            result = subprocess.run(
                [str(path), PROGRAMS[case], "--ignored", "--exact", "--nocapture", "--test-threads=1"],
                input=packet, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
                timeout=20, close_fds=True, env={"PATH": "/usr/bin:/bin", "LC_ALL": "C", "RUST_BACKTRACE": "0"},
            )
        except (OSError, subprocess.TimeoutExpired):
            raise ContractError("exact synthetic Rust fixture did not settle") from None
        require(result.returncode == 0 and len(result.stdout) <= REPORT_BOUND
                and len(result.stderr) <= REPORT_BOUND
                and b"1 passed; 0 failed" in result.stdout and binary_digest(path) == expected,
                "exact Rust bridge failed or its identity changed")
        return result.stdout

    return run


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--libtest", required=True, type=Path)
    options.add_argument("--sha256", required=True)
    args = options.parse_args()
    try:
        result = paired_bridge(executable(args.libtest, args.sha256))
        print(json.dumps({"state": "actual-rust-responses-projection-with-simulated-worker",
                          "engine_libtest_sha256": args.sha256, **result}, sort_keys=True))
    except (ContractError, OSError, httpx.HTTPError, ValueError) as error:
        print(json.dumps({"state": "blocked",
                          "reason": str(error) if isinstance(error, ContractError) else "bridge rejected IO/JSON"}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
