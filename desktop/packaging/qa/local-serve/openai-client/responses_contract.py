"""Strict stateless text Responses schema checker, independent of Rust projection."""
from dataclasses import dataclass
import importlib.metadata
import json
import math
import re

RESPONSE_ID = re.compile(r"resp_[0-9a-f]{32}\Z")
MESSAGE_ID = re.compile(r"msg_[0-9a-f]{32}\Z")
CONTENT_BOUND = 1 << 20
UINT_MAX = (1 << 32) - 1
REQUIRED_FIELDS = {
    "id", "object", "model", "created_at", "status", "output", "parallel_tool_calls",
    "tool_choice", "tools", "store", "error", "incomplete_details", "usage", "max_output_tokens",
    "temperature", "top_p", "access_programs",
}


class ContractError(Exception):
    """Static diagnostic labels; never raw inputs, keys or worker response data."""


def require(ok, label):
    if not ok:
        raise ContractError(label)


@dataclass(frozen=True)
class Witness:
    """Native fixture data supplied independently of the response being scored."""
    terminal: str       # explicit validated Chat finish, not inferred from counts
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    requested_cap: int
    expected_text: str


def strict_json(raw):
    require(len(raw) <= CONTENT_BOUND, "response exceeds local bound")

    def fields(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "duplicate JSON field")
            result[key] = value
        return result

    def constant(_):
        raise ContractError("invalid JSON constant")

    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=fields,
                          parse_constant=constant)
    except (ValueError, UnicodeError, RecursionError):
        raise ContractError("invalid native JSON") from None


def integer(value):
    return type(value) is int and 0 <= value <= UINT_MAX


def timestamp(value):
    return type(value) in (int, float) and 0 < value <= 9_007_199_254_740_991 and math.isfinite(value)


def good_id(value, pattern):
    return type(value) is str and bool(pattern.fullmatch(value))


def validate(raw, witness: Witness, official_parser=False):
    data = strict_json(raw)
    require(isinstance(data, dict) and REQUIRED_FIELDS <= set(data), "missing Responses fields")
    require(data["object"] == "response" and data["model"] == "rusty-stack"
            and good_id(data["id"], RESPONSE_ID)
            and timestamp(data["created_at"]), "wrong Responses object/model/identity")
    require(data["store"] is False and data["parallel_tool_calls"] is False
            and data["tool_choice"] == "none" and data["tools"] == []
            and data.get("previous_response_id") is None and data.get("conversation") is None
            and data.get("background", False) is False and data.get("truncation", "disabled") == "disabled"
            and data.get("instructions") is None and data["error"] is None and data["access_programs"] is None
            and "output_text" not in data and "choices" not in data and "finish_reason" not in data,
            "nonstateless or unreviewed projection")
    require(all(type(data[k]) in (int, float) and data[k] == 1.0 for k in ("temperature", "top_p")),
            "sampling values differ from the explicitly routed defaults")
    require(witness.terminal in ("stop", "length") and 16 <= witness.requested_cap <= 32_768
            and type(data["max_output_tokens"]) is int and data["max_output_tokens"] == witness.requested_cap,
            "invalid cap or terminal witness")
    status = "completed" if witness.terminal == "stop" else "incomplete"
    details = None if witness.terminal == "stop" else {"reason": "max_output_tokens"}
    require(data["status"] == status and data["incomplete_details"] == details,
            "terminal does not match native stop/cap proof")
    if data.get("completed_at") is not None:
        finished = data["completed_at"]
        require(status == "completed" and timestamp(finished) and finished >= data["created_at"],
                "unproved completion timestamp")
    # The owned Chat terminal has native counts, but cannot attest all of
    # the required public Responses usage details. Use the official nullable
    # shape rather than fill unknown cache/reasoning fields with synthetic 0.
    require(data["usage"] is None, "public usage must not invent unsupported accounting")
    require(all(integer(n) for n in (witness.input_tokens, witness.output_tokens, witness.cached_tokens))
            and witness.input_tokens > 0 and witness.cached_tokens <= witness.input_tokens
            and witness.output_tokens <= witness.requested_cap
            and (witness.terminal != "length" or witness.output_tokens == witness.requested_cap),
            "bad independent native fixture witness")
    output = data["output"]
    require(isinstance(output, list) and len(output) <= 1, "not a single plain-text result")
    message_id = None
    text = ""
    if output:
        item = output[0]
        require(isinstance(item, dict) and item.get("type") == "message"
                and item.get("role") == "assistant" and item.get("status") == status
                and good_id(item.get("id"), MESSAGE_ID), "wrong typed output item")
        message_id = item["id"]
        content = item.get("content")
        require(isinstance(content, list) and len(content) <= 1, "unsupported output content")
        if content:
            block = content[0]
            require(isinstance(block, dict) and block.get("type") == "output_text"
                    and type(block.get("text")) is str and block.get("annotations") == []
                    and block.get("logprobs") in (None, []), "non-text, refusal, or unproved annotations")
            text = block["text"]
    require(text == witness.expected_text, "output is not the exact fixture text")
    if witness.expected_text:
        require(bool(text.strip()) and witness.output_tokens > 0 and message_id is not None,
                "empty output is not an answer")
    sdk = "absent"
    if official_parser:
        try:
            sdk = importlib.metadata.version("openai")
        except importlib.metadata.PackageNotFoundError:
            pass
        else:
            # The model parser only. No OpenAI client, configuration or network.
            from openai.types.responses import Response
            try:
                official = Response.model_validate_json(raw)
            except Exception:
                raise ContractError("installed official OpenAI Response parser rejected the shape") from None
            require(official.status == status and official.output_text == text and official.usage is None,
                    "official parser projected a different terminal, text or usage")
    return {"status": status, "reason": details["reason"] if details else None,
        "public_usage": None, "response_id": data["id"], "message_id": message_id,
        "text_present": bool(text.strip()), "official_model_parser": sdk}
