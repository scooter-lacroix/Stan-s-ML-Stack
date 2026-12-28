"""Read-only source and exact artifact witnessing for a one-shot QA diagnostic.

Only the independently reviewed fixture is staged into a disposable directory.
No source or package changes, raw screenshots, trace export or timing claims.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import stat
import subprocess
import tarfile
import tempfile

REPO = "scooter-lacroix/Stan-s-ML-Stack"
OWNER = "scooter-lacroix"
PR = 50
MARKER = "Verify WebKit fixture visibility at {head}."
FIXTURE_BASE = "0ce88f68eb70acf97c1667c8733587e68d138b4d"
FIXTURE_TREE = "0251c7577dfde7d6c7ce560db8c2c7c15fedf105"
WITNESS_DIGEST = "76e6b2790560ca5da645c6442cb6d60a2754c427d5501f464b3bddcfdad983b5"
PREFIX = "desktop/packaging/qa/webkit-fixture-preflight"
APPIMAGE = "rusty-stack-desktop-linux-x86_64.AppImage"
NOTICES = "rusty-stack-desktop-linux-x86_64.third-party.tar.gz"
HELPERS = ("asset-witness.json", "fixture-owned.sh", "fixture-preflight.py",
           "guards.py", "private_bus.py")
ENGINE_FILES = {
    "libwebkit2gtk-4.1.so.0": "usr/lib/libwebkit2gtk-4.1.so.0",
    "libjavascriptcoregtk-4.1.so.0": "usr/lib/libjavascriptcoregtk-4.1.so.0",
    "WebKitWebProcess": "webkit-processes/WebKitWebProcess",
}
SCOPE = "fixture visibility only; not installed UI, export, phase trace or timing"
SHA = re.compile(r"[0-9a-f]{40}\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
MAX_META = 16 * 1024 * 1024
MAX_ARCHIVE = 512 * 1024 * 1024
MAX_NOTICE = 16 * 1024 * 1024
READ_BLOCK = 1024 * 1024


class Refused(Exception):
    """Do not emit exception details or arbitrary artifact/user text."""


def need(ok):
    if not ok:
        raise Refused()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def ordinary_file(path, limit):
    # All caller paths are fixed under the canonical checkout or RUNNER_TEMP.
    path = Path(path)
    need(path.resolve(strict=True) == path)
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        st = os.fstat(fd)
        need(stat.S_ISREG(st.st_mode) and 0 < st.st_size <= limit)
        return os.fdopen(fd, "rb"), st.st_size
    except BaseException:
        os.close(fd)
        raise


def read_bounded(path, limit=MAX_META):
    stream, size = ordinary_file(path, limit)
    with stream:
        data = stream.read(limit+1)
        need(len(data) == size)
        return data


def hash_bounded(path, limit):
    stream, expected_size = ordinary_file(path, limit)
    h = hashlib.sha256()
    size = 0
    with stream:
        while block := stream.read(READ_BLOCK):
            size += len(block)
            need(size <= expected_size)
            h.update(block)
    need(size == expected_size)
    return h.hexdigest(), size


def git(root, *args):
    # No network, repository writes, checkout changes or external Git hooks.
    result = subprocess.run(["git", "--literal-pathspecs", "-C", str(root), *args],
                            check=True, capture_output=True, timeout=5)
    return result.stdout


def require_event(event, env):
    pr = event["pull_request"]
    repo = event["repository"]
    head = pr["head"]["sha"]
    base = pr["base"]["sha"]
    need(SHA.fullmatch(head) and SHA.fullmatch(base))
    need(env.get("GITHUB_EVENT_NAME") == "pull_request" and env.get("GITHUB_RUN_ATTEMPT") == "1"
         and env.get("GITHUB_REPOSITORY") == REPO
         and event.get("action") == "synchronize"
         and repo.get("full_name") == REPO and repo.get("private") is False
         and repo.get("owner", {}).get("login") == OWNER
         and pr.get("number") == PR and pr.get("user", {}).get("login") == OWNER
         and pr["head"]["repo"]["full_name"] == REPO
         and pr["base"]["repo"]["full_name"] == REPO
         and MARKER.format(head=head) in (pr.get("body") or ""))
    return head, base


def checkout_identity(root, head, base, event_checkout):
    actual = git(root, "rev-parse", "HEAD").decode().strip()
    tree = git(root, "rev-parse", "HEAD^{tree}").decode().strip()
    need(SHA.fullmatch(actual) and SHA.fullmatch(tree) and actual == event_checkout)
    if actual != head:
        # actions/checkout uses depth 1 unless requested otherwise. The
        # pretty-printer may hide parents at shallow grafts; the authenticated
        # commit object's raw parent headers are available without fetching.
        header = git(root, "cat-file", "-p", actual).split(b"\n\n", 1)[0]
        parents = [line[7:].decode() for line in header.splitlines() if line.startswith(b"parent ")]
        need(parents == [base, head])
    return actual, tree


def exact_checkout_file(root, checkout, path, mode, wanted_blob=None, wanted_size=None):
    raw = git(root, "ls-tree", "-z", checkout, "--", path)
    records = raw.rstrip(b"\0").split(b"\0")
    need(len(records) == 1)
    meta, name = records[0].split(b"\t")
    actual_mode, entry_type, object_id = meta.decode().split(" ")
    need(name.decode() == path and actual_mode == mode and entry_type == "blob"
         and SHA.fullmatch(object_id) and (wanted_blob is None or wanted_blob == object_id))
    data = read_bounded(root / path, wanted_size or MAX_META)
    need((wanted_size is None or len(data) == wanted_size)
         and blob(data) == object_id)
    # Authenticate the bytes against the actual merge/head Git tree; reject
    # drift in the ordinary checkout (including mutations after stock QA).
    return data


def stage_fixture(root, checkout, dest):
    raw = exact_checkout_file(root, checkout, PREFIX + "/asset-witness.json", "100644")
    need(digest(raw) == WITNESS_DIGEST)
    witness = json.loads(raw)
    need(witness["commit"] == FIXTURE_BASE and witness["tree"] == FIXTURE_TREE
         and len(witness["files"]) == 51)
    paths = set()
    for item in witness["files"]:
        path = item["path"]
        need(path not in paths and item["mode"] == "100644"
             and SHA.fullmatch(item["sha"]) and isinstance(item["size"], int)
             and 0 < item["size"] <= 1024*1024
             and (re.fullmatch(r"desktop/ui/[a-zA-Z0-9_-]+\.(html|css|mjs|svg)", path)
                  or path in ("desktop/tests/ui/smoke.mjs",
                              "rusty-stack/src/core/fixtures/baseline_manifest.json")))
        data = exact_checkout_file(root, checkout, path, "100644", item["sha"], item["size"])
        target = dest / "source" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        paths.add(path)
    need(len(paths) == 51)
    for name in HELPERS:
        mode = "100755" if name == "fixture-owned.sh" else "100644"
        data = exact_checkout_file(root, checkout, PREFIX + "/" + name, mode)
        target = dest / name
        target.write_bytes(data)
        target.chmod(0o500 if mode == "100755" else 0o400)


def exact_checksum(path, expected_name, actual):
    raw = read_bounded(path, 512)
    need(raw == (actual + "  " + expected_name + "\n").encode())


def notice_manifest(path, appsha):
    # Read the inventory only; never extract the notice archive.
    size = count = 0
    found = None
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            count += 1
            size += member.size
            need(count <= 2048 and size <= 64*1024*1024
                 and member.isfile() and 0 <= member.size <= MAX_META)
            if member.name == "manifest.json":
                need(found is None)
                stream = archive.extractfile(member)
                need(stream is not None)
                found = json.loads(stream.read(MAX_META+1))
    need(found is not None and found.get("schema")==1
         and found.get("appimage")==APPIMAGE and found.get("appimage_sha256")==appsha)


def actual_host():
    release = platform.freedesktop_os_release()
    host = {"id":release.get("ID"),"version_id":release.get("VERSION_ID"),
            "architecture":platform.machine()}
    need(host == {"id":"ubuntu","version_id":"26.04","architecture":"x86_64"})
    need(os.geteuid() != 0 and os.getuid() == os.geteuid())
    return host


def verify_artifact(root, host):
    dist = root/"dist"
    app, notices = dist/APPIMAGE, dist/NOTICES
    appsha, appbytes = hash_bounded(app, MAX_ARCHIVE)
    noticesha, noticebytes = hash_bounded(notices, MAX_NOTICE)
    exact_checksum(dist/(APPIMAGE+".sha256"), APPIMAGE, appsha)
    exact_checksum(dist/(NOTICES+".sha256"), NOTICES, noticesha)
    notice_manifest(notices, appsha)
    need(hash_bounded(notices, MAX_NOTICE)==(noticesha, noticebytes))
    abi_raw = read_bounded(dist/"appimage-abi.json")
    abi = json.loads(abi_raw)
    need(abi["schema"]==1 and abi["appimage_sha256"]==appsha
         and abi["source_security_suite"]=="Debian trixie-security"
         and re.fullmatch(r"2\.54\.3[-+~a-z0-9.]*", abi["engine_package_version"]))
    engine = {}
    for key, expected in ENGINE_FILES.items():
        row = abi["engine"][key]
        need(row["file"]==expected and SHA256.fullmatch(row["payload_sha256"]))
        engine[key] = row["payload_sha256"]
    # Keep the ordinary renderer/control workload provenance distinct from
    # the diagnostic. Merely passing this identity check is not a frame pass.
    evidence = root/"linux-engine-evidence"
    scope_raw = read_bounded(evidence/"appimage-qa-scope.json")
    scope = json.loads(scope_raw)
    need(scope["schema"]==1 and scope["appimage_sha256"]==appsha
         and scope["host"]==host and scope["host_identity_complete"] is True
         and scope["launch_mode"]=="extract-and-run"
         and all(scope[k]=="verified" for k in ("ordinary_launch","eager_linkage_launch","mapped_engine")))
    runtime_raw = read_bounded(evidence/"runtime-map.json")
    runtime = json.loads(runtime_raw)
    need(runtime["appimage_sha256"]==appsha
         and runtime["engine_package_version"]==abi["engine_package_version"]
         and runtime["mapped_executable"]=="usr/bin/rusty-stack-desktop")
    mapped_keys = {"libwebkit2gtk-4.1.so.0", "libjavascriptcoregtk-4.1.so.0"}
    need(set(runtime["mapped_engine"]) == mapped_keys)
    for key in sorted(mapped_keys):
        need(runtime["mapped_engine"][key]["sha256"]==engine[key]
             and re.fullmatch(re.escape(ENGINE_FILES[key])+r"(?:\.\d+)*",
                              runtime["mapped_engine"][key]["file"]))
    stock_raw = read_bounded(root/"native-ui-evidence/native-linux-ui.json")
    stock = json.loads(stock_raw)
    need(isinstance(stock, dict) and isinstance(stock.get("controls"), dict))
    for workload in (stock.get("pureFrameInteraction"), stock["controls"].get("simpleInteractive")):
        need(isinstance(workload, dict) and isinstance(workload.get("phaseTrace"), dict)
             and isinstance(workload["phaseTrace"].get("fullWorkload"), dict))
        count = workload["phaseTrace"]["fullWorkload"].get("count")
        need(type(count) is int and count >= 2)
    report = {"appimageSha256":appsha,"appimageBytes":appbytes,
              "noticeSha256":noticesha,"noticeBytes":noticebytes,
              "abiSha256":digest(abi_raw),"ordinaryScopeSha256":digest(scope_raw),
              "runtimeMapSha256":digest(runtime_raw),"stockCaptureSha256":digest(stock_raw),
              "hostWitnessSha256":digest(read_bounded(evidence/"host.txt")),
              "debianProvenanceSha256":digest(read_bounded(dist/"debian-security-webkit.txt"))}
    return app, dist/"appimage-abi.json", report, engine


def fixture_result(raw, evidence, engine):
    row = json.loads(raw)
    need(row.get("sourceCommit")==FIXTURE_BASE)
    if row.get("status")=="incomplete":
        # Accept only enumerated diagnostic reasons, not raw errors or paths.
        stage = row.get("stage")
        need(stage in INCOMPLETE)
        return {"status":"incomplete","stage":stage}
    need(row.get("status")=="preflight-observed" and row["appimageSha256"]==evidence["appimageSha256"]
         and row["engineVersion"]==[2,54,3] and row["engineSha256"]==engine["libwebkit2gtk-4.1.so.0"]
         and row["jscSha256"]==engine["libjavascriptcoregtk-4.1.so.0"]
         and row["webprocessSha256"]==engine["WebKitWebProcess"]
         and SHA256.fullmatch(row["gtkSha256"]) and SHA256.fullmatch(row["gtkHookSha256"])
         and row["visibleControls"]=={"timelines":True,"layoutRendering":True,"export":True}
         and all(type(v) is bool for v in row["visibleControls"].values()))
    return {k:row[k] for k in ("status","engineVersion","engineSha256","jscSha256",
            "webprocessSha256","gtkSha256","gtkHookSha256","visibleControls")}


INCOMPLETE = frozenset("""preflight-not-complete private-native-tool-unavailable
archive-witness-unverified archive-extraction archive-witness-changed bundle-payload-unverified
private-session-config-unavailable receipt-unverified isolated-probe-timeout private-x-or-dbus-unavailable
private-loopback-permission namespace-permission nonroot private-namespace capabilities private-network
private-mounts private-sys private-environment immutable-mounts bundle-environment canonical-helpers
private-profile private-display private-session-bus witness-digest source-revision asset-path asset-identity
asset-hash asset-count bridge-source catalog-identity bundle-witness bundle-hash gtk-display mapped-engine
engine-version renderer-context renderer-sandbox evaluate-cancellable evaluate-timeout evaluate-refused
fixture-load owned-bundled-webprocess fixture-catalog-not-ready inspector inspector-view
separate-inspector-window inspector-title-target inspector-mapping inspector-window inspector-size
inspector-pixels inspector-png ocr-bound inspector-timeline-controls-unverified preflight-runtime-error""".split())


def write_summary(output, report):
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, prefix=".fixture-summary-",
                                     encoding="utf-8", delete=False) as file:
        temp = Path(file.name)
        json.dump(report, file, sort_keys=True)
        file.write("\n")
    temp.replace(output)


def provision():
    # Ordinary hosted Ubuntu packages only; never elevate the fixture.
    result = subprocess.run(["/usr/bin/timeout","--signal=TERM","--kill-after=4s","45s",
        "sudo","-n","apt-get","-o","APT::Get::AllowUnauthenticated=false",
        "-o","Acquire::AllowInsecureRepositories=false","install","--yes","--no-install-recommends",
        "tesseract-ocr","tesseract-ocr-eng"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        timeout=51)
    need(result.returncode==0)
    return digest(read_bounded(Path("/usr/bin/tesseract"), 32*1024*1024))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path(os.environ["GITHUB_WORKSPACE"]).resolve(strict=True)
    temp = Path(os.environ["RUNNER_TEMP"]).resolve(strict=True)
    output = args.output
    need(output.parent==temp and output.name=="rusty-webkit-fixture-preflight.json"
         and not output.exists())
    report = {"schema":1,"scope":SCOPE,"status":"incomplete","stage":"event-or-checkout",
              "fixtureSourceCommit":FIXTURE_BASE,"fixtureSourceTree":FIXTURE_TREE,
              "assetWitnessSha256":WITNESS_DIGEST}
    write_summary(output, report)
    try:
        # Redundant runner-side gate: never provision or launch on a manual
        # dispatch, fork, stale marker, retry, non-owner PR or wrong checkout.
        event = json.loads(read_bounded(Path(os.environ["GITHUB_EVENT_PATH"]).resolve(strict=True)))
        head, base = require_event(event, os.environ)
        checkout, tree = checkout_identity(root, head, base, os.environ.get("GITHUB_SHA"))
        # Bind this driver to the same checked-out object as all staged helpers.
        exact_checkout_file(root, checkout, PREFIX+"/hosted.py", "100644")
        report.update(qualifiedHead=head, checkoutCommit=checkout, checkoutTree=tree,
                      stage="host-identity")
        write_summary(output, report)
        host = actual_host()
        report.update(host=host, stage="archive-or-ordinary-capture")
        write_summary(output, report)
        app, abi, evidence, engine = verify_artifact(root, host)
        report.update(evidence, stage="asset-projection")
        write_summary(output, report)
        with tempfile.TemporaryDirectory(prefix="rusty-webkit-fixture-", dir=temp) as qa_raw:
            qa = Path(qa_raw)
            stage_fixture(root, checkout, qa)
            report.update(verifiedCheckoutAssets=51, stage="signed-ocr-prerequisites")
            write_summary(output, report)
            report["ocrSha256"] = provision()
            report["stage"] = "fixture-not-complete"
            write_summary(output, report)
            result_json = qa/"fixture-receipt.json"
            result = subprocess.run(["/usr/bin/timeout","--signal=TERM","--kill-after=4s","155s",
                                     "/bin/bash", str(qa/"fixture-owned.sh"), str(app), str(abi),
                                     str(result_json)],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=161)
            if result.returncode in (124, 137):
                report["stage"] = "fixture-deadline"
                write_summary(output, report)
                return
            need(result.returncode==0 and result_json.is_file())
            verified = fixture_result(read_bounded(result_json, 32768), evidence, engine)
            report.pop("stage")
            report.update(verified)
            write_summary(output, report)
    except Exception:
        # The preceding allowlisted incomplete stage is already durable.
        # Never emit raw errors, environment, event body or archive contents.
        return


if __name__ == "__main__":
    main()
