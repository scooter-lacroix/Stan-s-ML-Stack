#!/usr/bin/env python3
"""One ordinary non-root Noble acquisition fixture, not a product installer."""
import argparse
import datetime
import email.utils
import errno
import fcntl
import gzip
import hashlib
import json
import lzma
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import time

from noble_rocm_process_owner import OwnedNativeProcess

ROOT = Path(__file__).resolve().parents[3]
QA = Path(__file__).resolve().parent
MANIFEST = QA / "owner-cpu-manifest.json"
OWNER_MANIFEST_SHA = "1a02bc5960a8074d77e2037e76888682ded942a83b801c60bdf2e67f7b921138"
AMD_ROOT = "https://repo.radeon.com/rocm/apt/7.2.1"
AMD_RELEASE = "8c0a2a0a6075f0301e01deff8b6ac3dae18bbe2b115a7a3f28dd7991197671e0"
UBUNTU = "https://security.ubuntu.com/ubuntu"
UBUNTU_FINGERPRINT = "F6ECB3762474EDA9D21B7022871920D1991BC93C"
APT_VERSION = "2.8.4ubuntu0.1"
PACKAGES = {
    "apt": (1396574, "ad2ea7f107f250ba88b0bfdba31812a341e3247589647aa2b03b9dc4e8abf8ed"),
    "libapt-pkg-dev": (118530, "d128a9b69f3092518b7fc3e62096799be14f3d7e52e2e820f34f8b9131aa77d0"),
    "libapt-pkg6.0t64": (985236, "a50f3e68a793f90b05f44a4b5f2f59f3ec7687e39b5d8bbd1da44c84671fa3d6"),
}
LIB_SHA = "582170c3fcf61a318fec500b962feb7515434d67bc07610b4978f2577896263e"
BODY_NAME = "rocm-core-rpath7.2.1"
BODY_VERSION = "7.2.1.70201-81~24.04"
BODY_LEAF = f"{BODY_NAME}_{BODY_VERSION}_amd64.deb"
BODY_SHA = "d25ef0c49da9af08fb5b3d9c05ea16369a62ddb54428cdc3518c078474d45d1a"
BODY_BYTES = 29140
LOCKS = ("lock-frontend", "lock", "cache/archives/lock")
STOCK = ("libtinfo-dev", "libzstd1", "zlib1g", "libc6", "libstdc++6", "libgcc-s1",
         "libnuma1", "libdrm-amdgpu1", "libelf1", "python3", "pciutils")
EVENT = "RUSTY_NOBLE_ACQUISITION "
ENV = {"PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C"}
OVERALL_END = None


class Failed(RuntimeError):
    pass


def require(condition, reason):
    if not condition:
        raise Failed(reason)


def remaining(seconds):
    if OVERALL_END is None:
        return seconds
    left = OVERALL_END - time.monotonic()
    require(left > 0, "qualificationDeadline")
    return min(left, seconds)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def actual_file(path, maximum, owner=None):
    """Hold original inode, then read only its same reopened regular FD."""
    pin = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
    def identity(m):
        return (m.st_dev, m.st_ino, m.st_mode, m.st_uid, m.st_gid, m.st_nlink,
                m.st_size, m.st_mtime_ns, m.st_ctime_ns)
    try:
        first = os.fstat(pin)
        require(stat.S_ISREG(first.st_mode) and first.st_nlink == 1 and
                0 <= first.st_size <= maximum and (owner is None or first.st_uid == owner),
                "nonregularOrUnboundedInput")
        fd = os.open(f"/proc/self/fd/{pin}", os.O_RDONLY | os.O_CLOEXEC)
        try:
            require(identity(os.fstat(fd)) == identity(first), "reopenedInputChanged")
            chunks = bytearray()
            while len(chunks) <= maximum:
                data = os.read(fd, min(65536, maximum + 1 - len(chunks)))
                if not data:
                    break
                chunks.extend(data)
            require(len(chunks) == first.st_size and identity(os.fstat(fd)) == identity(first)
                    and identity(os.lstat(path)) == identity(first), "heldInputChanged")
            return bytes(chunks)
        finally:
            os.close(fd)
    finally:
        os.close(pin)


def expect_file(path, size, sha):
    body = actual_file(path, size, os.getuid())
    require(len(body) == size and digest(body) == sha, "publisherBytesMismatch")
    return body


def command(argv, home, timeout=25, extra=None):
    env = dict(ENV, HOME=str(home), TMPDIR=str(home))
    env.update(extra or {})
    result = subprocess.run([str(x) for x in argv], env=env, check=False,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=remaining(timeout))
    if result.returncode:
        # Debug the precise failing stage without retaining arbitrary output or
        # private host paths in the receipt. A compiler error is public repo
        # source; expose only a short sanitized excerpt in the ordinary job log.
        if Path(argv[0]).name == "g++":
            diagnostic = result.stderr[:4096].decode("utf-8", "replace")
            diagnostic = diagnostic.replace(str(home.parent), "<fixture>").replace(str(ROOT), "<checkout>")
            print(diagnostic)
        raise Failed(f"subprocessFailed:{Path(argv[0]).name}:{result.returncode}")
    return result.stdout


def fetch(url, destination, maximum, home):
    require(url.startswith("https://") and not destination.exists(), "fetchScope")
    # One bounded HTTPS request, no redirects, retries, proxy overrides or TLS
    # exceptions. A managed/cloud proxy is never bypassed; hosted-only scope.
    # A nonstandard proxy is refused before ANY download in hosted().
    status = command(["/usr/bin/curl", "--proto", "=https", "--fail", "--silent", "--show-error",
                      "--max-time", "25", "--max-filesize", str(maximum),
                      "--output", destination, "--write-out", "%{http_code}", url],
                     home, timeout=28)
    require(status == b"200" and 0 < destination.stat().st_size <= maximum,
            "publisherHttpOrSizeMismatch")


def signed_release(inrelease, keyring, signer, output, home):
    raw = command(["/usr/bin/gpg", "--no-options", "--batch", "--no-tty", "--no-autostart",
                   "--homedir", home, "--no-default-keyring", "--no-auto-key-retrieve",
                   "--no-auto-key-import", "--no-auto-check-trustdb", "--keyring", keyring,
                   "--status-fd", "1", "--output", output, "--decrypt", inrelease], home)
    signed = [line.split() for line in raw.decode("ascii").splitlines()
              if line.startswith("[GNUPG:] VALIDSIG ")]
    require(len(signed) == 1 and signed[0][2] == signer and
            not any(line.split()[1] in {"BADSIG", "ERRSIG", "REVKEYSIG", "EXPKEYSIG", "EXPSIG",
                                         "KEYEXPIRED", "SIGEXPIRED", "NO_PUBKEY", "NODATA", "FAILURE"}
                    for line in raw.decode("ascii").splitlines() if line.startswith("[GNUPG:] ")),
            "publisherSignerMismatch")
    return actual_file(output, 1024 * 1024, os.getuid()).decode("utf-8")


def signed_index(release, index_path, maximum):
    # Only the exact path in the SHA256 section; no MD5 or partial match.
    match = re.findall(r"(?m)^SHA256:\n((?: [^\n]+\n)+)", release)
    require(len(match) == 1, "signedIndexSection")
    rows = [x.split() for x in match[0].splitlines()]
    found = [x for x in rows if len(x) == 3 and x[2] == index_path]
    require(len(found) == 1 and re.fullmatch(r"[0-9a-f]{64}", found[0][0]) is not None
            and found[0][1].isdigit(), "signedIndexRow")
    size = int(found[0][1])
    require(0 < size <= maximum, "signedIndexBound")
    return size, found[0][0]


def decompress_exact(data, kind, maximum):
    # Both authentic signed indexes are individually bounded before decode.
    import io
    stream = (lzma.LZMAFile(io.BytesIO(data)) if kind == "xz" else
              gzip.GzipFile(fileobj=io.BytesIO(data)))
    with stream:
        result = stream.read(maximum + 1)
    require(len(result) <= maximum, "expandedIndexBound")
    return result


def stanza(record):
    fields = {}
    key = None
    for line in record.splitlines():
        if line.startswith((b" ", b"\t")):
            require(key is not None, "stanzaContinuation")
            fields[key] += b"\n" + line
        else:
            name, sep, value = line.partition(b":")
            require(sep and name and name not in fields, "stanzaField")
            key = name
            fields[key] = value.strip()
    return fields


def package_stanza(index, name, version):
    found = []
    for raw in index.split(b"\n\n"):
        if not raw.startswith(b"Package: " + name.encode() + b"\n"):
            continue
        fields = stanza(raw)
        if (fields.get(b"Version") == version.encode() and
                fields.get(b"Architecture") == b"amd64"):
            found.append((raw, fields))
    require(len(found) == 1, "publisherExactPackageMissingOrAmbiguous:" + name)
    return found[0]


def check_package(fields, filename, size, sha):
    require(fields.get(b"Filename") == filename.encode() and
            fields.get(b"Size") == str(size).encode() and fields.get(b"SHA256") == sha.encode(),
            "signedPackageMismatch")


def load_amd(metadata, home):
    raw_manifest = actual_file(MANIFEST, 16384)
    require(digest(raw_manifest) == OWNER_MANIFEST_SHA, "ownerManifestChanged")
    manifest = json.loads(raw_manifest)
    key = metadata / "rocm.gpg.key"
    release = metadata / "InRelease"
    index = metadata / "Packages.gz"
    require(digest(actual_file(key, 16384)) == manifest["amdKeySha256"] and
            digest(actual_file(release, 16384)) == AMD_RELEASE, "amdPublisherPinChanged")
    keyring = home / "amd.gpg"
    command(["/usr/bin/gpg", "--no-options", "--batch", "--no-tty", "--no-autostart",
             "--homedir", home, "--no-default-keyring", "--no-auto-key-retrieve", "--dearmor",
             "--output", keyring, key], home)
    clear = signed_release(release, keyring, manifest["amdKeyFingerprint"], home / "amd.Release", home)
    size, sha = signed_index(clear, "main/binary-amd64/Packages.gz", 512 * 1024)
    require((size, sha) == (manifest["amdIndexBytes"], manifest["amdIndexSha256"]), "amdSignedIndexChanged")
    raw = decompress_exact(expect_file(index, size, sha), "gz", 4 * 1024 * 1024)
    record, fields = package_stanza(raw, BODY_NAME, BODY_VERSION)
    check_package(fields, f"pool/main/r/{BODY_NAME}/{BODY_LEAF}", BODY_BYTES, BODY_SHA)
    require(len(manifest["packages"]) == 11 and manifest["packages"][9][0] == "rocm-core", "ownerCoreIndex")
    for name, v, size, _kib, sha in manifest["packages"]:
        package = name + "-rpath7.2.1"
        version = v + ".70201-81~24.04"
        _, row = package_stanza(raw, package, version)
        check_package(row, f"pool/main/{package[0]}/{package}/{package}_{version}_amd64.deb", size, sha)
    return manifest, raw, record


def ubuntu_packages(metadata, home, scratch):
    release_url = UBUNTU + "/dists/noble-security/InRelease"
    release = metadata / "ubuntu.InRelease"
    fetch(release_url, release, 512 * 1024, home)
    keyring = home / "ubuntu-archive.gpg"
    keyring.write_bytes(actual_file(Path("/usr/share/keyrings/ubuntu-archive-keyring.gpg"), 128 * 1024, 0))
    clear = signed_release(release, keyring, UBUNTU_FINGERPRINT, home / "ubuntu.Release", home)
    require(re.search(r"(?m)^Suite: noble-security$", clear) is not None and
            re.search(r"(?m)^Codename: noble$", clear) is not None, "ubuntuSuiteMismatch")
    now = datetime.datetime.now(datetime.timezone.utc)
    def date_field(field):
        values = re.findall(r"(?m)^" + field + r": (.+)$", clear)
        require(len(values) == 1, "ubuntuReleaseDate")
        return email.utils.parsedate_to_datetime(values[0])
    require(now - datetime.timedelta(days=7) <= date_field("Date") <= now + datetime.timedelta(minutes=5),
            "ubuntuReleaseNotCurrent")
    if re.search(r"(?m)^Valid-Until:", clear):
        require(now <= date_field("Valid-Until"), "ubuntuReleaseExpired")
    index_path = "main/binary-amd64/Packages.xz"
    size, sha = signed_index(clear, index_path, 8 * 1024 * 1024)
    index = metadata / "ubuntu.Packages.xz"
    fetch(UBUNTU + "/dists/noble-security/" + index_path, index, size, home)
    raw = decompress_exact(expect_file(index, size, sha), "xz", 64 * 1024 * 1024)
    archive_evidence = {}
    sysroot = scratch / "sysroot"
    sysroot.mkdir(mode=0o700)
    for name, (size, sha) in PACKAGES.items():
        filename = f"pool/main/a/apt/{name}_{APT_VERSION}_amd64.deb"
        _, fields = package_stanza(raw, name, APT_VERSION)
        check_package(fields, filename, size, sha)
        dest = metadata / (name + ".deb")
        fetch(UBUNTU + "/" + filename, dest, size, home)
        expect_file(dest, size, sha)
        # Authenticate all three packages before executing any package member.
        archive_evidence[name] = {"bytes": size, "sha256": sha, "version": APT_VERSION}
    for name in PACKAGES:
        dest = metadata / (name + ".deb")
        # Stock authenticated distribution build prerequisites only, extracted
        # to private fixture files. No dpkg -i, sudo, scripts or host mutation.
        size, sha = PACKAGES[name]
        expect_file(dest, size, sha)
        command(["/usr/bin/dpkg-deb", "--extract", dest, sysroot], home)
    libdir = sysroot / "usr/lib/x86_64-linux-gnu"
    lib = libdir / "libapt-pkg.so.6.0.0"
    lib_bytes = actual_file(lib, 4 * 1024 * 1024)
    require(digest(lib_bytes) == LIB_SHA and libdir.resolve() == libdir, "nativeLibaptBodyMismatch")
    # The official package layout links https to its HTTP/HTTPS implementation.
    # Never copy an arbitrary method, run package scripts, or admit setid mode.
    methods = sysroot / "usr/lib/apt/methods"
    method = methods / "http"
    https = methods / "https"
    m = os.lstat(method)
    require(stat.S_ISREG(m.st_mode) and m.st_nlink == 1 and m.st_mode & 0o111 and not m.st_mode & 0o6022
            and stat.S_ISLNK(os.lstat(https).st_mode) and os.readlink(https) == "http"
            and https.resolve() == method, "nativeHttpsMethodLayoutMismatch")
    method_bytes = actual_file(method, 2 * 1024 * 1024)
    require(method_bytes.startswith(b"\x7fELF"), "nativeMethodElfMissing")
    return sysroot, libdir, method_bytes, {
        "releaseSha256": digest(actual_file(release, 512 * 1024)),
        "indexSha256": digest(actual_file(index, 8 * 1024 * 1024)),
        "packages": archive_evidence, "libaptSha256": digest(lib_bytes),
        "httpsMethodSha256": digest(method_bytes),
    }


def recorded_status(name, version, kib=1):
    return (f"Package: {name}\nStatus: install ok installed\nPriority: optional\nSection: libs\n"
            f"Installed-Size: {kib}\nMaintainer: Fixture <fixture@invalid.example>\n"
            f"Architecture: amd64\nVersion: {version}\nDescription: synthetic installed fixture record\n\n")


def host_state():
    result = {}
    for p in map(Path, ("/var/lib/dpkg/status", "/var/lib/dpkg/status-old",
                         "/var/lib/dpkg/lock-frontend", "/var/lib/dpkg/lock",
                         "/var/lib/apt/extended_states", "/var/lib/apt/lists",
                         "/var/cache/apt/archives", "/var/cache/apt/archives/lock", "/etc/apt")):
        if not p.exists():
            result[str(p)] = None
            continue
        m = p.stat()
        body = digest(p.read_bytes()) if p.name in ("status", "extended_states") and stat.S_ISREG(m.st_mode) else None
        result[str(p)] = (m.st_dev, m.st_ino, m.st_mode, m.st_size, m.st_mtime_ns, m.st_ctime_ns, body)
    return result


def make_fixture(scratch, metadata, manifest, raw_index, record, mode, method_bytes=None):
    root = Path(tempfile.mkdtemp(prefix=mode + "-", dir=scratch))
    for name in ("lists", "cache/archives/partial", "log", "parts", "updates", "home",
                 "preferences.d", "sources.d", "methods"):
        (root / name).mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in ("FIXTURE_NOT_SYSTEM", *LOCKS):
        (root / name).write_bytes(b"")
    (root / "key.asc").write_bytes(actual_file(metadata / "rocm.gpg.key", 16384))
    (root / "sources.list").write_text(
        f"deb [arch=amd64 signed-by={root/'key.asc'}] {AMD_ROOT} noble main\n")
    prefix = "repo.radeon.com_rocm_apt_7.2.1_dists_noble"
    (root / "lists" / (prefix + "_InRelease")).write_bytes(actual_file(metadata / "InRelease", 16384))
    (root / "lists" / (prefix + "_main_binary-amd64_Packages")).write_bytes(raw_index)
    status = "".join(recorded_status(n, "99.0") for n in STOCK)
    for name, v, _size, kib, _sha in manifest["packages"]:
        if name != "rocm-core":
            status += recorded_status(name + "-rpath7.2.1", v + ".70201-81~24.04", kib)
    (root / "status").write_text(status)
    (root / "extended_states").write_text("Package: rocminfo-rpath7.2.1\nArchitecture: amd64\nAuto-Installed: 1\n\n")
    for name in ("status", "extended"):
        source = root / ("status" if name == "status" else "extended_states")
        (root / (name + ".sha256")).write_text(digest(source.read_bytes()) + "\n")
    (root / "approved-record").write_bytes(record if mode != "changed-record" else record + b"\nUnreviewed: yes")
    if mode == "stop-before":
        (root / "stop").write_bytes(b"stop")
    if method_bytes is None or mode in ("stop-before", "changed-record"):
        # A genuinely executable but inert local negative witness; never
        # launch it. It is not a substitute TLS or APT implementation.
        binary = b"#!/bin/sh\nprintf invoked > method-invoked\nexit 99\n"
        method_sha = digest(binary)
    else:
        binary = method_bytes
        method_sha = "0" * 64 if mode == "bad-method" else digest(binary)
    (root / "methods/http").write_bytes(binary)
    (root / "methods/http").chmod(0o500)
    (root / "methods/https").symlink_to("http")
    (root / "method.sha256").write_text(method_sha + "\n")
    return root


def files(root):
    return {str(p.relative_to(root)): digest(p.read_bytes()) for p in root.rglob("*")
            if p.is_file() and not p.is_symlink()}


def kernel_witness(root, blocked):
    for leaf in LOCKS:
        with (root / leaf).open("r+b") as f:
            try:
                fcntl.lockf(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                require(blocked and exc.errno in (errno.EACCES, errno.EAGAIN), "kernelLockMismatch")
            else:
                require(not blocked, "kernelLockNotHeld")


def wait_marker(child, marker, timeout):
    end = time.monotonic() + remaining(timeout)
    while not marker.exists():
        require(child.poll() is None and time.monotonic() < end, "nativeWitnessMissing:" + marker.name)
        time.sleep(0.01)


def native_case(binary, root, mode, libdir=None):
    initial = files(root)
    env = dict(ENV, HOME=str(root / "home"), TMPDIR=str(root / "home"))
    if libdir is not None:
        # Exact signed extracted libapt ABI for both driver and method.
        env["LD_LIBRARY_PATH"] = str(libdir)
    # A fresh session guardian, not the outer Python caller, owns every
    # native descendant. It observes leader exit without reaping the reserved
    # group ID, cleans any inherited/escaped descendants via exact pidfds,
    # and independently verifies no children before reporting completion.
    out = root / "native.stdout"
    pending = None
    child = OwnedNativeProcess([binary, mode], root, env, timeout=55 if mode == "acquire" else 15)
    try:
        if mode in ("acquire", "stop-queued"):
            wait_marker(child, root / "queued", 8)
            kernel_witness(root, blocked=True)
            if mode == "stop-queued":
                (root / "stop").write_bytes(b"stop")
            (root / "release").write_bytes(b"release")
            if mode == "acquire":
                wait_marker(child, root / "body-held", 40)
                require(not (root / "release").exists(), "staleReleaseMarker")
                kernel_witness(root, blocked=True)
                expect_file(root / "cache/archives" / BODY_LEAF, BODY_BYTES, BODY_SHA)
                (root / "release").write_bytes(b"release")
        child.wait(timeout=remaining(10))
    except BaseException as e:
        # The guardian must clean the run even on interruption or an early
        # outer exception; preserve its failure/uncertainty in the receipt.
        pending = e
    finally:
        ownership = child.finish()
    code = ownership.get("nativeExit")
    if ownership.get("cleanupVerified") is not True:
        # A still-running or uninspectable owned worker must never become a
        # successful qualification or a falsely reassuring lock receipt.
        return {"mode": mode, "exit": code, "passed": False, "stages": [],
                "processOwner": ownership, "locksReleased": False,
                "existingFixtureFilesUnchanged": False, "cleanupUncertain": True}
    stages = [line.removeprefix(EVENT) for line in (actual_file(out, 128 * 1024, os.getuid()).decode("utf-8", "replace").splitlines() if out.exists() else [])
              if line.startswith(EVENT)]
    final = files(root)
    require(all(final.get(p) == sha for p, sha in initial.items()), "existingFixtureFileChanged")
    require(not (root / "method-invoked").exists(), "unverifiedMethodExecuted")
    kernel_witness(root, blocked=False)
    expected_stages = {
        "changed-record": ["signedRecordRejected"],
        "stop-before": ["exactOneBodyPlanLocked", "stoppedBeforeMethods"],
        "bad-method": ["exactOneBodyPlanLocked", "unverifiedMethodRejected"],
        "stop-queued": ["exactOneBodyPlanLocked", "oneAuthenticatedNativeQueue", "stoppedBeforeTransfer"],
        "acquire": ["exactOneBodyPlanLocked", "oneAuthenticatedNativeQueue", "transferEntered", "oneVerifiedBodyHeld"],
    }[mode]
    archive_entries = sorted(p for p in final if p.startswith("cache/archives/") and p != "cache/archives/lock")
    evidence = {"mode": mode, "exit": code, "stages": stages, "archiveFiles": len(archive_entries),
                "existingFixtureFilesUnchanged": True, "locksReleased": True,
                "processOwner": ownership, "cleanupUncertain": False}
    complete = (pending is None and type(code) is int and code == 0 and stages == expected_stages and
                ownership.get("termination") == "leaderExited" and
                ownership.get("descendantLeakDetected") is False)
    if mode == "acquire" and complete:
        require(archive_entries == ["cache/archives/" + BODY_LEAF], "unexpectedArchivePayload")
        expect_file(root / archive_entries[0], BODY_BYTES, BODY_SHA)
        evidence.update(verifiedBodyBytes=BODY_BYTES, verifiedBodySha256=BODY_SHA, locksWitnessed=True)
    elif mode != "acquire":
        require(not archive_entries, "unexpectedControlDownload")
    evidence["passed"] = complete
    if pending is not None:
        evidence["failure"] = str(pending) if isinstance(pending, Failed) else type(pending).__name__
    return evidence


def hosted_platform(head):
    require(os.getuid() != 0 and os.getuid() == os.geteuid() and os.getgid() == os.getegid(),
            "nonrootRequired")
    require(os.uname().machine == "x86_64", "amd64Required")
    info = Path("/etc/os-release").read_text()
    require(re.search(r"(?m)^ID=ubuntu$", info) and re.search(r'(?m)^VERSION_CODENAME=noble$', info),
            "ordinaryUbuntuNobleRequired")
    require(os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted",
            "ordinaryHostedRunnerRequired")
    require(not any(os.environ.get(k) for k in os.environ if k.lower() in ("http_proxy", "https_proxy", "all_proxy")),
            "nonstandardTransferProxyNotQualified")
    require(re.fullmatch(r"[0-9a-f]{40}", head or "") is not None, "exactHeadRequired")
    require(command(["/usr/bin/git", "-C", ROOT, "rev-parse", "HEAD"], ROOT).decode().strip() == head,
            "checkoutHeadMismatch")
    require(not command(["/usr/bin/git", "-C", ROOT, "status", "--porcelain", "--untracked-files=normal"], ROOT),
            "checkoutNotClean")


def run_all(args, receipt, scratch):
    global OVERALL_END
    OVERALL_END = time.monotonic() + 210
    home = scratch / "home"
    home.mkdir(mode=0o700)
    before = host_state()
    try:
        if args.hosted:
            receipt["stage"] = "platform"
            hosted_platform(args.head)
            metadata = scratch / "metadata"
            metadata.mkdir(mode=0o700)
            receipt["stage"] = "amdSignedCatalog"
            # Only bounded known public metadata and signed build prerequisites.
            fetch("https://repo.radeon.com/rocm/rocm.gpg.key", metadata / "rocm.gpg.key", 16384, home)
            fetch(AMD_ROOT + "/dists/noble/InRelease", metadata / "InRelease", 16384, home)
            fetch(AMD_ROOT + "/dists/noble/main/binary-amd64/Packages.gz", metadata / "Packages.gz", 61330, home)
        else:
            metadata = args.local_metadata.resolve(strict=True)
        manifest, index, record = load_amd(metadata, home)
        receipt["amdCatalog"] = {"releaseSha256": AMD_RELEASE, "indexSha256": manifest["amdIndexSha256"],
                                 "ownerManifestSha256": OWNER_MANIFEST_SHA}
        if args.hosted:
            receipt["stage"] = "officialNobleBuildPrerequisites"
            sysroot, libdir, method, packages = ubuntu_packages(metadata, home, scratch)
            receipt["noble"] = packages
            receipt["stage"] = "nativeCompile"
            binary = scratch / "probe"
            command(["/usr/bin/g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                     "-isystem", sysroot / "usr/include", QA / "noble-rocm-acquisition.cc",
                     "-L" + str(libdir), "-Wl,-rpath," + str(libdir), "-lapt-pkg", "-o", binary],
                    home, timeout=25)
            for target in (binary, sysroot / "usr/lib/apt/methods/http"):
                linked = command(["/usr/bin/ldd", target], home, extra={"LD_LIBRARY_PATH": str(libdir)})
                require(b"not found" not in linked and str(libdir / "libapt-pkg.so.6.0").encode() in linked,
                        "exactNativeLinkMismatch")
        else:
            binary, libdir = args.local_probe.resolve(strict=True), None
            # Actual wrong-SHA control must reach the digest predicate with
            # an authentic exact Noble ELF, not fail only on shell magic.
            method = actual_file(args.local_libapt.resolve(strict=True), 4 * 1024 * 1024)
            require(digest(method) == LIB_SHA and method.startswith(b"\x7fELF"), "localSignedElfWitnessMismatch")
        receipt["binarySha256"] = digest(actual_file(binary, 16 * 1024 * 1024, os.getuid()))
        receipt["sourceSha256"] = {
            p.name: digest(actual_file(p, 512 * 1024))
            for p in (QA / "noble-rocm-acquisition.cc", Path(__file__).resolve(),
                      QA / "noble_rocm_process_owner.py",
                      QA / "../linux/rocm-broker/native/locked_plan.cc",
                      QA / "../linux/rocm-broker/native/pins.inc")
        }
        receipt["stage"] = "nativeControls"
        modes = ["changed-record", "stop-before", "bad-method"]
        if args.hosted:
            modes.extend(("stop-queued", "acquire"))
        for mode in modes:
            receipt["stage"] = mode
            root = make_fixture(scratch, metadata, manifest, index, record, mode, method)
            evidence = native_case(binary, root, mode, libdir)
            receipt["cases"].append(evidence)
            if evidence.get("cleanupUncertain"):
                receipt["cleanupUncertain"] = True
            if mode == "acquire" and "transferEntered" in evidence["stages"]:
                receipt["nativeTransferEntered"] = True
            require(evidence["passed"], "nativeCaseDidNotQualify:" + mode)
        if args.hosted:
            lib = libdir / "libapt-pkg.so.6.0.0"
            require(digest(actual_file(lib, 4 * 1024 * 1024)) == receipt["noble"]["libaptSha256"],
                    "nativeLibaptChangedDuringQualification")
            require(digest(actual_file(sysroot / "usr/lib/apt/methods/http", 2 * 1024 * 1024)) ==
                    receipt["noble"]["httpsMethodSha256"], "nativeMethodChangedDuringQualification")
            hosted_platform(args.head)
            receipt["checkoutHeadUnchanged"] = True
        receipt["status"] = "oneBodyNativeAcquisitionVerified" if args.hosted else "localPreMethodControlsPassed"
        receipt["actualNativeAcquisition"] = bool(args.hosted)
        receipt["stage"] = "complete"
    finally:
        receipt["hostPackageStateUnchanged"] = before == host_state()
        require(receipt["hostPackageStateUnchanged"], "hostPackageStateChanged")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hosted", action="store_true")
    parser.add_argument("--head")
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--local-metadata", type=Path)
    parser.add_argument("--local-probe", type=Path)
    parser.add_argument("--local-libapt", type=Path)
    args = parser.parse_args()
    require(args.hosted != bool(args.local_metadata and args.local_probe and args.local_libapt), "selectExactlyOneMode")
    require(not args.hosted or (args.local_metadata is None and args.local_probe is None and args.local_libapt is None), "noHostedOverrides")
    require(args.receipt.is_absolute() and not args.receipt.exists(), "freshReceiptRequired")
    receipt = {"schema": 1, "head": args.head, "scope": "rootless synthetic installed-state native package-manager fixture",
               "status": "failed", "stage": "initial", "cases": [], "actualNativeAcquisition": False,
               "nativeTransferEntered": False, "cleanupUncertain": False,
               "actualSystemInstallation": False, "privilegedBrokerExecution": False, "installedAppQualified": False}
    code = 1
    try:
        os.umask(0o077)
        require(os.getuid() != 0 and os.getuid() == os.geteuid(), "nonrootRequired")
        work = Path(tempfile.mkdtemp(prefix="rusty-noble-rocm-", dir=args.receipt.parent)).resolve()
        try:
            run_all(args, receipt, work)
        finally:
            # Preserve the exact private fixture if its worker cannot be
            # proven gone; never remove live staging under a failed owner.
            if not receipt["cleanupUncertain"]:
                shutil.rmtree(work)
        code = 0
    except (Failed, OSError, ValueError, subprocess.TimeoutExpired) as e:
        receipt["status"] = "failed"
        receipt["actualNativeAcquisition"] = False
        receipt["failure"] = str(e) if isinstance(e, Failed) else type(e).__name__
    finally:
        args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(f"Noble native QA: {receipt['status']}; stage={receipt['stage']}; exit={code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
