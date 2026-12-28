"""Private Rusty Stack Serve QA contract; never starts an app or opens a socket by itself.

The explicit RequestGate integration is a future trusted installed collector input.
The CLI exposes only structural offline receipt validation, never installed success.
"""
from __future__ import annotations

from dataclasses import dataclass
import http.client
import json
import re
import sys
from typing import Callable, Protocol

IP = "127.0.0.1"
DEFAULT = 8080
ALTERNATE = 8081
ROUTE = "/v1/messages"
MODEL = "rusty-stack"
VERSION = "2023-06-01"
MAX_RESPONSE = 1024 * 1024
MAX_OUTPUT = 24
KEY = re.compile(r"[A-Za-z0-9_.~-]{24,128}\Z")
MSG_ID = re.compile(r"msg_[0-9a-f]{32}\Z")
ID = re.compile(r"[0-9a-f]{32}\Z")
HASH = re.compile(r"[0-9a-f]{64}\Z")


class ContractError(Exception):
    """Errors contain fixed diagnostic labels only, not request/response data."""


@dataclass(frozen=True)
class Scope:
    port: int
    launch_id: str
    service_id: str
    model_sha256: str


class RequestGate(Protocol):
    def before_connect(self, scope: Scope) -> bool:
        """Verify packaged app launch, selected model, active generation and listener owner."""

    def connected_peer_is_owned(self, scope: Scope, connection: object) -> bool:
        """Attest exact established peer, not merely a pre-connect port observation."""

    def after_response(self, scope: Scope) -> bool:
        """Confirm same owned generation or independently attributable failure."""


def require(ok: bool, label: str) -> None:
    if not ok:
        raise ContractError(label)


def scope_is_valid(scope: Scope) -> bool:
    return (
        type(scope.port) is int
        and scope.port in (DEFAULT, ALTERNATE)
        and all(type(v) is str and p.fullmatch(v) is not None for v, p in (
            (scope.launch_id, ID), (scope.service_id, ID), (scope.model_sha256, HASH)
        ))
    )


def strict_json(raw: bytes):
    require(len(raw) <= MAX_RESPONSE, "oversized JSON")
    def object_pairs(pairs):
        out = {}
        for key, value in pairs:
            require(key not in out, "duplicate JSON fields")
            out[key] = value
        return out
    def invalid_constant(_):
        raise ContractError("invalid JSON constant")
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=object_pairs,
                          parse_constant=invalid_constant)
    except (ValueError, UnicodeError, RecursionError):
        raise ContractError("invalid JSON") from None


def is_count(value) -> bool:
    return type(value) is int and 0 <= value <= 2**32 - 1


def safe_answer(result) -> dict:
    require(isinstance(result, dict) and set(result) == {
        "id", "type", "role", "model", "content", "stop_reason", "stop_sequence", "usage"
    }, "unexpected answer contract")
    require(isinstance(result["id"], str) and bool(MSG_ID.fullmatch(result["id"]))
            and result["type"] == "message" and result["role"] == "assistant"
            and result["model"] == MODEL and result["stop_sequence"] is None
            and result["stop_reason"] in ("end_turn", "max_tokens"),
            "wrong answer identity")
    content = result["content"]
    require(isinstance(content, list) and 0 < len(content) <= 128 and all(
        isinstance(b, dict) and set(b) == {"type", "text"}
        and b["type"] == "text" and isinstance(b["text"], str) for b in content
    ) and any(b["text"].strip() for b in content), "answer has no attributable text")
    usage = result["usage"]
    require(isinstance(usage, dict) and set(usage) == {
        "input_tokens", "cache_read_input_tokens", "output_tokens"
    } and all(is_count(n) for n in usage.values())
       and 0 < usage["output_tokens"] <= MAX_OUTPUT
       and 0 < usage["input_tokens"] + usage["cache_read_input_tokens"] <= 2**32 - 1,
       "answer usage was not proven")
    # Strip even innocuous answer text and generated message id from the receipt.
    return {"type": "message", "model": MODEL, "stop_reason": result["stop_reason"],
            "text_blocks": len(content), **usage}


def safe_error(status: int, result, case: str) -> str:
    require(isinstance(result, dict) and set(result) <= {"type", "error", "request_id"}
            and result.get("type") == "error" and isinstance(result.get("error"), dict)
            and set(result["error"]) == {"type", "message"}
            and type(result["error"]["message"]) is str, "untyped refusal")
    error_type = result["error"]["type"]
    require(type(error_type) is str, "untyped error kind")
    if case in ("wrong-auth", "retired-key"):
        require(status == 401 and error_type == "authentication_error", "wrong-auth did not refuse")
    else:
        require((status, error_type) in {
            (400, "invalid_request_error"), (404, "not_found_error")
        }, "wrong model did not refuse")
    return error_type


def probe(scope: Scope, key: str, case: str, owner: RequestGate,
          connector: Callable = http.client.HTTPConnection) -> dict:
    """Only the installed witness driver calls the real connector; no CLI entry."""
    require(scope_is_valid(scope) and type(key) is str and bool(KEY.fullmatch(key))
            and case in ("healthy", "wrong-auth", "wrong-model", "retired-key")
            and (case != "retired-key" or scope.port == ALTERNATE), "invalid probe scope")
    require(owner.before_connect(scope), "listener ownership was not established")
    response = None
    conn = None
    try:
        conn = connector(IP, scope.port, timeout=150)
        conn.set_debuglevel(0)
        conn.connect()
        require(conn.sock is not None and conn.sock.getpeername()[:2] == (IP, scope.port),
                "wrong socket peer")
        require(owner.connected_peer_is_owned(scope, conn.sock),
                "the established peer is not the exact owned listener")
        offered = ("1" if key[0] == "0" else "0") + key[1:] if case == "wrong-auth" else key
        payload = json.dumps({"model": "not-this-rusty-model" if case == "wrong-model" else MODEL,
            "max_tokens": MAX_OUTPUT, "messages": [{"role": "user",
                "content": "Give one short sentence about local software."}], "stream": False},
            separators=(",", ":")).encode("ascii")
        conn.request("POST", ROUTE, body=payload, headers={
            "content-type": "application/json",
            "anthropic-version": VERSION,
            "x-api-key": offered,
            "connection": "close",
        })
        response = conn.getresponse()
        status = response.status
        require(200 <= status < 300 if case == "healthy" else 400 <= status < 500,
                "unexpected HTTP status; no redirect or retry")
        contents = response.headers.get_all("content-type")
        require(contents is not None and len(contents) == 1
                and contents[0].partition(";")[0].strip().lower() == "application/json",
                "non-JSON response")
        result = strict_json(response.read(MAX_RESPONSE + 1))
        safe = ({"body": safe_answer(result)} if case == "healthy" else
                {"error_type": safe_error(status, result, case)})
        require(owner.after_response(scope), "worker/listener ownership changed")
        return {"case": case, "status": status, **safe}
    except (TimeoutError, OSError, http.client.HTTPException):
        raise ContractError("bounded direct loopback exchange was unconfirmed") from None
    finally:
        if response is not None:
            response.close()
        if conn is not None:
            conn.close()


def sequence(events, phases):
    require(isinstance(events, list) and len(events) == len(phases), "missing transitions")
    require(all(isinstance(row, dict) and row.get("kind") == phase
                and type(row.get("seq")) is int and row["seq"] > 0
                for row, phase in zip(events, phases)), "wrong transitions")
    require(all(a["seq"] < b["seq"] for a, b in zip(events, events[1:])),
            "replayed or reordered evidence")


def validate_round(receipt: dict) -> dict:
    """Structural classifier only. This is deliberately not proof of artifact origin."""
    require(isinstance(receipt, dict) and set(receipt) ==
        {"launch", "package_sha256", "model_sha256", "capture_scope", "events"},
        "bad receipt")
    require(all(isinstance(receipt[k], str) and pattern.fullmatch(receipt[k])
                for k, pattern in (("launch", ID), ("package_sha256", HASH),
                                   ("model_sha256", HASH), ("capture_scope", ID))),
            "unbound receipt")
    phases = ("cancelled-review", "serve-ready", "wrong-auth", "wrong-model", "healthy",
              "stop-requested", "owned-listener-released", "owned-worker-settled",
              "serve-ready", "retired-key", "healthy", "stop-requested",
              "owned-listener-released", "owned-worker-settled")
    e = receipt["events"]
    sequence(e, phases)
    require(all(row.get("launch") == receipt["launch"]
                and row.get("capture_scope") == receipt["capture_scope"] for row in e),
            "cross-launch evidence")
    cancel = e[0]
    require(cancel.get("captured_bind_events") == [] and cancel.get("trace_complete") is True,
            "cancel is missing a complete owned-bind witness")
    common = {"kind", "seq", "launch", "capture_scope"}
    require(set(cancel) == common | {"captured_bind_events", "trace_complete"}, "cancel was admitted")
    owned = common | {"service", "worker", "listener", "port"}
    allowed = {
        "serve-ready": {"path", "address", "reviewed", "model_sha256"},
        "wrong-auth": {"status", "forwarded"},
        "wrong-model": {"status", "forwarded"},
        "retired-key": {"status", "forwarded"},
        "healthy": {"status", "model", "native_call_attributed", "text_validated"},
        "stop-requested": set(),
        "owned-listener-released": {"listener_inode_absent"},
        "owned-worker-settled": {"exact_process_settled", "cleanup_uncertain"},
    }
    groups = [(e[1:8], DEFAULT), (e[8:], ALTERNATE)]
    seen_workers = set()
    seen_services = set()
    seen_listeners = set()
    for rows, port in groups:
        start = rows[0]
        service, worker, listener = (start.get(k) for k in ("service", "worker", "listener"))
        require(all(isinstance(k, str) and ID.fullmatch(k) for k in (service, worker, listener)),
                "unbound native generation")
        require(service not in seen_services and worker not in seen_workers and
                listener not in seen_listeners, "stale recycled generation")
        seen_services.add(service)
        seen_workers.add(worker)
        seen_listeners.add(listener)
        require(start.get("path") == ROUTE and start.get("port") == port
                and start.get("address") == IP and start.get("reviewed") is True
                and start.get("model_sha256") == receipt["model_sha256"],
                "listener/model scope is wrong")
        for row in rows:
            require((row.get("service"), row.get("worker"), row.get("listener"), row.get("port"))
                    == (service, worker, listener, port), "mixed worker/listener generation")
            k = row["kind"]
            require(set(row) == owned | allowed[k], "unscoped observation fields")
            if k in ("wrong-auth", "retired-key"):
                require(row.get("status") == 401 and row.get("forwarded") is False,
                        "unauthenticated request reached worker")
            elif k == "wrong-model":
                require(row.get("status") in (400, 404) and row.get("forwarded") is False,
                        "wrong model reached worker")
            elif k == "healthy":
                require(row.get("status") == 200 and row.get("model") == MODEL
                        and row.get("native_call_attributed") is True
                        and row.get("text_validated") is True, "missing native answer proof")
            elif k == "owned-listener-released":
                require(row.get("listener_inode_absent") is True, "listener cleanup unproved")
            elif k == "owned-worker-settled":
                require(row.get("exact_process_settled") is True and row.get("cleanup_uncertain") is False,
                        "worker cleanup unproved")
    return {"state": "offline-consistent-not-installed-proof", "ports": [DEFAULT, ALTERNATE]}


if __name__ == "__main__":
    # No paths or URLs on argv. Standard input is bounded, and shared output has no secrets.
    try:
        print(json.dumps(validate_round(strict_json(sys.stdin.buffer.read(MAX_RESPONSE + 1)))))
    except ContractError as e:
        print(json.dumps({"state": "blocked", "reason": str(e)}))
        sys.exit(1)
