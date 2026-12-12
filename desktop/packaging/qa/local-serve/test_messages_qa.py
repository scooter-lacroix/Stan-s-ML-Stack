"""Offline native Serve contract fixtures: no socket, subprocess, model or package."""
from copy import deepcopy
from email.message import Message
import json
from types import SimpleNamespace
import unittest

import messages_qa as m

SECRET = "test-fixture-key-do-not-use-00"
POSITIVE = {"id": "msg_" + "a" * 32, "type": "message", "role": "assistant",
            "model": m.MODEL, "content": [{"type": "text", "text": "Fixture answer only."}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 3, "cache_read_input_tokens": 0, "output_tokens": 1}}


def refusal(kind):
    return {"type": "error", "error": {"type": kind, "message": "private fixture detail"}}


class Wire:
    def __init__(self, data, status=200, peer=(m.IP, m.DEFAULT)):
        self.closed = False
        self.peer = peer
        self.sent = []
        self.raw = json.dumps(data).encode()
        self.status = status
        self.host = None
        self.headers = Message()
        self.headers.add_header("content-type", "application/json")
        self.sock = SimpleNamespace(getpeername=lambda: peer)

    def factory(self, host, port, *, timeout):
        self.host = (host, port)
        return self

    def set_debuglevel(self, level):
        assert level == 0

    def connect(self):
        pass

    def request(self, method, target, *, body, headers):
        self.sent.append((method, target, body, headers))

    def getresponse(self):
        return self

    def read(self, bound):
        return self.raw[:bound]

    def close(self):
        self.closed = True


class Owned:
    def __init__(self, before=True, during=True, after=True):
        self.before = before
        self.during = during
        self.after = after

    def before_connect(self, scope):
        return self.before

    def connected_peer_is_owned(self, scope, peer):
        return self.during

    def after_response(self, scope):
        return self.after


def scope(port=m.DEFAULT):
    return m.Scope(port, "a"*32, "b"*32, "c"*64)


def round_receipt():
    s = scope()
    r = {"launch": s.launch_id, "capture_scope": "d"*32, "package_sha256": "e"*64,
         "model_sha256": s.model_sha256, "events": []}

    def append(kind, **fields):
        r["events"].append({"kind": kind, "seq": len(r["events"])+1, "launch": r["launch"],
                            "capture_scope": r["capture_scope"], **fields})

    append("cancelled-review", captured_bind_events=[], trace_complete=True)
    for port, k, w, l in [(m.DEFAULT, "b", "1", "2"), (m.ALTERNATE, "f", "3", "4")]:
        common = {"service": k*32, "worker": w*32, "listener": l*32, "port": port}
        append("serve-ready", path=m.ROUTE, address=m.IP, reviewed=True, model_sha256=r["model_sha256"], **common)
        if port == m.DEFAULT:
            append("wrong-auth", status=401, forwarded=False, **common)
            append("wrong-model", status=400, forwarded=False, **common)
        else:
            append("retired-key", status=401, forwarded=False, **common)
        append("healthy", status=200, model=m.MODEL, text_validated=True, native_call_attributed=True, **common)
        append("stop-requested", **common)
        append("owned-listener-released", listener_inode_absent=True, **common)
        append("owned-worker-settled", exact_process_settled=True, cleanup_uncertain=False, **common)
    return r


class OfflineServe(unittest.TestCase):
    def test_default_and_alternate_redact_answer_key_and_wire_details(self):
        for port in (m.DEFAULT, m.ALTERNATE):
            with self.subTest(port=port):
                w = Wire(POSITIVE, peer=(m.IP, port))
                result = m.probe(scope(port), SECRET, "healthy", Owned(), w.factory)
                self.assertEqual((m.IP, port), w.host)
                method, route, payload, headers = w.sent[0]
                self.assertEqual(("POST", m.ROUTE), (method, route))
                self.assertEqual({"model", "messages", "stream", "max_tokens"}, set(json.loads(payload)))
                self.assertEqual(m.VERSION, headers["anthropic-version"])
                self.assertEqual(SECRET, headers["x-api-key"])
                self.assertEqual(m.MODEL, result["body"]["model"])
                self.assertNotIn(POSITIVE["content"][0]["text"], json.dumps(result))
                self.assertNotIn(SECRET, json.dumps(result))
                self.assertTrue(w.closed)

    def test_wrong_auth_and_wrong_model_are_typed_and_never_show_private_detail(self):
        for case, status, error in (("wrong-auth", 401, "authentication_error"),
                ("wrong-model", 400, "invalid_request_error")):
            with self.subTest(case=case):
                w = Wire(refusal(error), status)
                result = m.probe(scope(), SECRET, case, Owned(), w.factory)
                wire = w.sent[0]
                self.assertNotIn("private fixture detail", json.dumps(result))
                if case == "wrong-auth":
                    self.assertNotEqual(SECRET, wire[-1]["x-api-key"])
                else:
                    self.assertNotEqual(m.MODEL, json.loads(wire[2])["model"])
                self.assertEqual(error, result["error_type"])

    def test_prior_session_key_never_qualifies_as_current(self):
        w = Wire(refusal("authentication_error"), 401, peer=(m.IP, m.ALTERNATE))
        r = m.probe(scope(m.ALTERNATE), SECRET, "retired-key", Owned(), w.factory)
        self.assertEqual(r["status"], 401)
        self.assertEqual(w.sent[0][-1]["x-api-key"], SECRET)
        self.assertNotIn(SECRET, json.dumps(r))
        with self.assertRaises(m.ContractError):
            m.probe(scope(), SECRET, "retired-key", Owned(), w.factory)

    def test_does_not_connect_or_send_key_to_wrong_peer(self):
        w = Wire(POSITIVE)
        with self.assertRaisesRegex(m.ContractError, "ownership"):
            m.probe(scope(), SECRET, "healthy", Owned(before=False), w.factory)
        self.assertIsNone(w.host)
        for failing in (Wire(POSITIVE, peer=(m.IP, m.ALTERNATE)), Wire(POSITIVE)):
            with self.assertRaises(m.ContractError):
                m.probe(scope(), SECRET, "healthy", Owned(during=False), failing.factory)
            self.assertFalse(failing.sent)
            self.assertTrue(failing.closed)

    def test_no_redirect_or_mixed_model_or_stale_after_response(self):
        mixed = dict(POSITIVE, model="private-worker")
        for wire, owner in ((Wire(POSITIVE, 302), Owned()), (Wire(mixed), Owned()),
                            (Wire(POSITIVE), Owned(after=False))):
            with self.assertRaises(m.ContractError):
                m.probe(scope(), SECRET, "healthy", owner, wire.factory)
            self.assertEqual(1, len(wire.sent))
            self.assertTrue(wire.closed)

    def test_rejects_duplicate_keys_nonjson_and_oversized_response(self):
        w = Wire(POSITIVE)
        w.raw = b'{"a":1,"a":2}'
        with self.assertRaisesRegex(m.ContractError, "duplicate"):
            m.probe(scope(), SECRET, "healthy", Owned(), w.factory)
        for invalid in (b'{not json}', b'X'*(m.MAX_RESPONSE+1)):
            with self.assertRaises(m.ContractError):
                m.strict_json(invalid)

    def test_rejected_cross_run_worker_cancel_and_cleanup_false_positives(self):
        edits = [(0, {"trace_complete": False}), (0, {"captured_bind_events": ["bind"]}),
                 (2, {"forwarded": True}), (3, {"forwarded": True}), (4, {"worker": "0"*32}),
                 (4, {"model": "private-worker"}), (4, {"native_call_attributed": False}),
                 (6, {"listener_inode_absent": False}), (7, {"cleanup_uncertain": True}),
                 (7, {"exact_process_settled": False}), (8, {"reviewed": False}),
                 (8, {"port": m.DEFAULT}), (9, {"capture_scope": "0"*32}),
                 (9, {"forwarded": True}), (10, {"seq": 1}), (10, {"key": SECRET})]
        good = round_receipt()
        self.assertEqual(m.validate_round(good)["state"], "offline-consistent-not-installed-proof")
        for index, fields in edits:
            with self.subTest(index=index, keys=fields):
                r = deepcopy(good)
                r["events"][index].update(fields)
                with self.assertRaises(m.ContractError):
                    m.validate_round(r)

    def test_reviewed_addresses_and_ports_cannot_be_substituted(self):
        r = round_receipt()
        r["events"][1]["address"] = "0.0.0.0"
        with self.assertRaises(m.ContractError):
            m.validate_round(r)
        w = Wire(POSITIVE)
        with self.assertRaises(m.ContractError):
            m.probe(scope(80), SECRET, "healthy", Owned(), w.factory)
        self.assertIsNone(w.host)


if __name__ == "__main__":
    unittest.main()
