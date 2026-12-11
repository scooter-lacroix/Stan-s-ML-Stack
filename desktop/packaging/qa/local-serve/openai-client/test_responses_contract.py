"""Independent checker fixtures; this file never runs the Rust executable."""
from copy import deepcopy
import json
import unittest

import actual_rust_responses_bridge as bridge
from responses_contract import ContractError, Witness, validate


def witness(terminal="stop", text="4"):
    return Witness(terminal, 7, 16, 1, 16, text)


def document(terminal="stop"):
    status = "completed" if terminal == "stop" else "incomplete"
    stamp = "a" if terminal == "stop" else "b"
    return {"id": "resp_" + stamp*32, "object": "response", "model": "rusty-stack",
        "created_at": 1700000000, "status": status, "error": None, "access_programs": None,
        "incomplete_details": None if terminal == "stop" else {"reason": "max_output_tokens"},
        "max_output_tokens": 16, "parallel_tool_calls": False, "tool_choice": "none", "tools": [],
        "temperature": 1.0, "top_p": 1.0,
        "store": False, "usage": None, "output": [
            {"id": "msg_" + stamp*32, "type": "message", "role": "assistant", "status": status,
             "content": [{"type": "output_text", "text": "4", "annotations": []}]},
        ]}


def datum(terminal="stop"):
    # Whitespace intentionally carries through the actual HTTPX response path.
    return json.dumps(document(terminal), indent=2).encode()


def frame(case, raw, changes=None):
    result = {"status": 200, "headers": {"content-type": "application/json",
              "content-length": str(len(raw)), "connection": "close", "cache-control": "no-store"},
              "body": raw.decode()}
    if changes:
        result.update(changes)
    first = b"test " + bridge.PROGRAMS[case].encode() + b" ... "
    return first + bridge.PREFIX + json.dumps(result).encode() + b"\nok\n"


class ResponsesContract(unittest.TestCase):
    def test_same_token_counts_are_not_the_stop_reason(self):
        eos = validate(datum("stop"), witness("stop"))
        cap = validate(datum("length"), witness("length"))
        self.assertEqual((eos["status"], eos["reason"]), ("completed", None))
        self.assertEqual((cap["status"], cap["reason"]), ("incomplete", "max_output_tokens"))
        with self.assertRaisesRegex(ContractError, "terminal"):
            validate(datum("stop"), witness("length"))
        with self.assertRaisesRegex(ContractError, "terminal"):
            validate(datum("length"), witness("stop"))

    def test_missing_text_is_not_a_first_answer_and_refusal_is_not_text(self):
        empty = document() | {"output": []}
        status = validate(json.dumps(empty).encode(), witness(text=""))
        self.assertFalse(status["text_present"])
        with self.assertRaises(ContractError):
            validate(json.dumps(empty).encode(), witness())
        refusal = document()
        refusal["output"][0]["content"][0] = {"type": "refusal", "refusal": "Synthetic refusal"}
        with self.assertRaises(ContractError):
            validate(json.dumps(refusal).encode(), witness())
        refusal_as_error = document() | {"status": "failed", "error": {"message": "synthetic"}}
        with self.assertRaises(ContractError):
            validate(json.dumps(refusal_as_error).encode(), witness())

    def test_no_false_usage_or_state_and_schema_signals_are_required(self):
        base = document()
        for change in (
            {"usage": {"input_tokens": 7, "output_tokens": 16, "total_tokens": 23}},
            {"store": True}, {"previous_response_id": "resp_old_fixture"},
            {"conversation": {"id": "conv_old_fixture"}},
            {"parallel_tool_calls": True}, {"tool_choice": "auto"},
            {"instructions": "Private owner fixture prefix"},
            {"truncation": "auto"}, {"output_text": "4"}, {"choices": []}, {"finish_reason": "stop"},
            {"temperature": 0.8}, {"top_p": True}, {"created_at": 10**500},
            {"access_programs": {"cyber": "standard"}},
        ):
            with self.subTest(changes=set(change)), self.assertRaises(ContractError):
                validate(json.dumps(base | change).encode(), witness())
        for field in ("tool_choice", "parallel_tool_calls", "tools", "object", "usage", "access_programs"):
            altered = deepcopy(base)
            del altered[field]
            with self.assertRaises(ContractError):
                validate(json.dumps(altered).encode(), witness())

    def test_distinct_raw_utf8_vs_reserialized_json_and_bound_assistant_status(self):
        data = document()
        data["output"][0]["status"] = "incomplete"
        with self.assertRaisesRegex(ContractError, "typed output"):
            validate(json.dumps(data).encode(), witness())
        good = datum()
        dup = good.replace(b'"store": false', b'"store": false, "store": false', 1)
        with self.assertRaisesRegex(ContractError, "duplicate"):
            validate(dup, witness())

    def test_two_real_httpx_requests_match_in_fixture(self):
        sent = []
        def invoke(case, packet):
            sent.append(packet)
            self.assertTrue(packet.startswith(b"POST /v1/responses HTTP/1.1\r\n"))
            return frame(case, datum(case))
        r = bridge.paired_bridge(invoke, parse_official=False)
        self.assertTrue(r["identical_request_bytes"])
        self.assertEqual(sent[0], sent[1])
        self.assertEqual((r["eos"], r["cap_stop"]), ("completed", "incomplete"))
        self.assertIsNone(r["public_usage"])

    def test_wrong_length_wrong_route_in_frame_and_key_are_refused(self):
        bad_headers = {"content-type": "application/json", "content-length": "1",
                       "connection": "close", "cache-control": "no-store"}
        with self.assertRaisesRegex(ContractError, "framing"):
            bridge.paired_bridge(lambda case, _: frame(case, datum(case), {"headers": bad_headers}),
                                 parse_official=False)
        with self.assertRaisesRegex(ContractError, "receipt"):
            bridge.paired_bridge(lambda case, _: frame("length", datum(case)),
                                 parse_official=False)
        leaking = datum().replace(b'"text": "4"', b'"text": "' + bridge.SYNTHETIC_KEY.encode() + b'"')
        with self.assertRaisesRegex(ContractError, "leaked"):
            bridge.paired_bridge(lambda case, _: frame(case, leaking), parse_official=False)


if __name__ == "__main__":
    unittest.main()
