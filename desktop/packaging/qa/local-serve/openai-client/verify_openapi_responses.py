"""Independently validate the two original Responses frames against OpenAI's pinned schema.

This opt-in QA tool accepts no URL, host credentials or user prompt. A prebuilt
private Rust libtest and a held official specification are required. Nothing
is installed; jsonschema/referencing/HTTPX must already be available.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
from pathlib import Path

import httpx
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

import actual_rust_responses_bridge as bridge
from responses_contract import ContractError, require, strict_json

# openai/openai-openapi/openapi.json at the reviewed revision, not a random
# schema download. All refs used by this workload are local JSON pointers.
REVISION = "0567c2ef8541cf0c8457af02b11f26036f393c33"
GIT_BLOB = "7e8c289de70068914a914b81285ae74d412eba6d"
# Exact reference closure of the two roots, preserving full definitions,
# all annotations, and every validation keyword. No optional/required-field edits.
CACHE_DIGEST = "af4416717da02df268db74348288b2c9ef7f04b8f97b7e062923897c77011353"
RESOURCE = "urn:rustystack:openapi:" + REVISION


def load_validators(path: Path):
    with path.open("rb") as source:
        data = source.read(12 * 1024 * 1024 + 1)
    require(0 < len(data) <= 12 * 1024 * 1024, "unqualified specification size")
    if hashlib.sha256(data).hexdigest() == CACHE_DIGEST:
        doc = strict_json(data)
        require(doc["sourceCommit"] == REVISION and doc["sourceGitBlob"] == GIT_BLOB
                and len(doc["components"]["schemas"]) == 291, "wrong cached scope")
        roots = doc["roots"]
        source_kind = "pinned-291-definition-reference-closure"
    else:
        blob = hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\x00" + data).hexdigest()
        require(blob == GIT_BLOB, "unqualified official OpenAPI Git blob")
        # The authentic full spec exceeds the one-reply wire cap. Apply its
        # own file/identity bound above, not the product response-body limit.
        doc = json.loads(data)
        op = doc["paths"]["/responses"]["post"]
        roots = {"request": op["requestBody"]["content"]["application/json"]["schema"],
                 "response": op["responses"]["200"]["content"]["application/json"]["schema"]}
        source_kind = "complete-pinned-official-specification"
    require(doc["openapi"] == "3.1.0"
            and roots == {"request": {"$ref": "#/components/schemas/CreateResponse"},
                          "response": {"$ref": "#/components/schemas/Response"}},
            "wrong operation or OpenAPI dialect")
    # Registry has no remote retrieval hook. The pinned definitions live in
    # this one resource; unknown references cannot cause network resolution.
    registry = Registry().with_resource(RESOURCE,
        Resource.from_contents({"components": doc["components"]}, default_specification=DRAFT202012))
    return ({kind: Draft202012Validator({"$ref": RESOURCE + schema["$ref"]}, registry=registry)
             for kind, schema in roots.items()}, source_kind)


def verify(libtest: Path, digest: str, spec: Path):
    validators, source_kind = load_validators(spec)
    run = bridge.executable(libtest, digest)
    checked = []
    def inspect(case, packet):
        _, body = packet.split(b"\r\n\r\n", 1)
        document = strict_json(body)
        require(validators["request"].is_valid(document), "official schema rejected request")
        # This mutation distinguishes the official lower bound from a generic
        # DTO type checker. Do not compare invalid data by echoing its bytes.
        require(not validators["request"].is_valid(dict(document, max_output_tokens=15)),
                "official request minimum was not enforced")
        result = run(case, packet)
        reply = bridge.response_frame(result, httpx.Request("POST", bridge.BASE + "/responses"), case)
        answer = strict_json(reply.content)
        require(validators["response"].is_valid(answer),
                "official schema rejected original native response")
        missing = dict(answer)
        del missing["access_programs"]
        require(not validators["response"].is_valid(missing),
                "official required response field was not enforced")
        malformed = deepcopy(answer)
        malformed["usage"] = {"input_tokens": 7, "output_tokens": 16, "total_tokens": 23}
        require(not validators["response"].is_valid(malformed),
                "official composite usage rules were not enforced")
        checked.append(case)
        return result
    result = bridge.paired_bridge(inspect, parse_official=False)
    require(checked == ["stop", "length"], "both actual native outcomes must validate")
    return {"state": "official-schema-valid-memory-wire", "source": source_kind,
            "spec_commit": REVISION, "spec_git_blob": GIT_BLOB,
            "jsonschema_version": importlib.metadata.version("jsonschema"),
            "libtest_sha256": digest, "outcomes": checked, "socket": False,
            "official_sdk_exercised": False, "public_usage": result["public_usage"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libtest", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--spec", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.libtest, args.sha256, args.spec), sort_keys=True))
    except (ContractError, OSError, ValueError, KeyError) as err:
        print(json.dumps({"state": "blocked", "reason": str(err) if isinstance(err, ContractError)
                          else "unqualified source or local test input"}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
