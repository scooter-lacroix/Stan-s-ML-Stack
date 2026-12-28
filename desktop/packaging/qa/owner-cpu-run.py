#!/usr/bin/env python3
"""One reviewed CPU-only backend qualification; no host install or product bypass."""
import argparse
import contextlib
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import posixpath
import re
import shutil
import signal
import stat
import subprocess
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
import uuid


HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "owner-cpu-manifest.json"
AMD = "https://repo.radeon.com/rocm/"
OWNER = "https://github.com/scooter-lacroix/Stan-s-ML-Stack/releases/download"
DOCKER = ("docker", "--host", "unix:///var/run/docker.sock")
AMD_SONAMES = {
    "libamdhip64.so.7", "libhipblas.so.3", "librocblas.so.5", "librocsolver.so.0",
    "libhipblaslt.so.1", "libhsa-runtime64.so.1", "libamd_comgr.so.3",
    "librocprofiler-register.so.0",
}
# Only system libraries from stock Ubuntu's installed dpkg inventory, not paths from
# inherited environment, a registry image, or renderer input. Optional members are
# included only if the distro actually has them.
HOST_SONAMES = {
    "ld-linux-x86-64.so.2": "libc6", "libc.so.6": "libc6", "libm.so.6": "libc6",
    "libdl.so.2": "libc6", "libpthread.so.0": "libc6", "librt.so.1": "libc6",
    "libgcc_s.so.1": "libgcc-s1", "libstdc++.so.6": "libstdc++6", "libgomp.so.1": "libgomp1",
    "libssl.so.3": "libssl3t64", "libcrypto.so.3": "libssl3t64", "libelf.so.1": "libelf1t64",
    "libnuma.so.1": "libnuma1", "libdrm.so.2": "libdrm2", "libdrm_amdgpu.so.1": "libdrm-amdgpu1",
    "liblzma.so.5": "liblzma5", "libzstd.so.1": "libzstd1", "libz.so.1": "zlib1g",
    "libtinfo.so.6": "libtinfo6", "libatomic.so.1": "libatomic1", "libbz2.so.1.0": "libbz2-1.0",
    "libdw.so.1": "libdw1t64", "liblz4.so.1": "liblz4-1",
}
BASE_LIBRARY = Path("/usr/lib/x86_64-linux-gnu")
ROCM_MOUNT = "/opt/rocm-7.2.1"
HOME_MOUNT = "/qa/home"
TEST_MOUNT = "/qa/qualification"
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
HEX40 = re.compile(r"[0-9a-f]{40}\Z")
BOUND_STDOUT = 4 * 1024 * 1024


class Blocked(Exception):
    """A bounded categorical reason; never forward a remote or tool error."""


def require(condition, code):
    if not condition:
        raise Blocked(code)


def checksum(content):
    return hashlib.sha256(content).hexdigest()


def file_digest(path, algo="sha256"):
    with path.open("rb") as data:
        return hashlib.file_digest(data, algo).hexdigest()


def command(args, *, seconds=60, cwd=None, env=None, stdin=None, data=None):
    require(stdin is None or data is None, "invocation")
    with tempfile.TemporaryFile() as stdout:
        try:
            subprocess.run(args, cwd=cwd, env=env, stdin=stdin, input=data, stdout=stdout,
                           stderr=subprocess.DEVNULL, check=True, timeout=seconds)
        except (OSError, subprocess.SubprocessError):
            raise Blocked("command-refused-or-failed") from None
        require(stdout.tell() <= BOUND_STDOUT, "tool-output-bound")
        stdout.seek(0)
        return stdout.read()


def clean_environment(home=None):
    result = {
        "PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8", "LANG": "C.UTF-8",
    }
    if home is not None:
        result["HOME"] = str(home)
    return result


class Redirects(urllib.request.HTTPRedirectHandler):
    max_repeats = 1
    max_redirections = 2

    def __init__(self, allowed):
        self.allowed = allowed

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlsplit(newurl)
        require(allowed_url(parsed, self.allowed), "redirect-policy")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def allowed_url(parsed, allowed):
    return (parsed.scheme == "https" and parsed.netloc in allowed and not parsed.fragment
            and not parsed.username and not parsed.password)


def fetch(url, maximum, *, expected=None, output=None, allowed=("repo.radeon.com",)):
    require(allowed_url(urllib.parse.urlsplit(url), allowed), "source-policy")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), Redirects(allowed))
    request = urllib.request.Request(url, headers={"Accept-Encoding": "identity"})
    count, digest, deadline = 0, hashlib.sha256(), time.monotonic() + 1200
    with contextlib.ExitStack() as stack:
        try:
            response = stack.enter_context(opener.open(request, timeout=30))
            require(response.status == 200 and response.headers.get("Content-Encoding", "identity") == "identity",
                    "source-response")
            declared = response.headers.get("Content-Length")
            if declared is not None:
                require(declared.isdecimal() and 0 < int(declared) <= maximum, "source-size")
                if expected is not None:
                    require(int(declared) == maximum, "source-size")
            to = stack.enter_context(output.open("xb")) if output is not None else io.BytesIO()
            while block := response.read1(min(1024 * 1024, maximum - count + 1)):
                count += len(block)
                require(count <= maximum and time.monotonic() < deadline, "source-size-or-time")
                digest.update(block)
                to.write(block)
            require(count > 0 and (expected is None or (count == maximum and digest.hexdigest() == expected)),
                    "source-integrity")
            return to.getvalue() if output is None else count
        except (OSError, ValueError):
            raise Blocked("network-or-storage") from None


def expected_package(row):
    name, version, size, installed, sha = row
    package = f"{name}-rpath7.2.1"
    version = f"{version}.70201-81~24.04"
    relative = f"pool/main/{name[0]}/{package}/{package}_{version}_amd64.deb"
    return package, {
        "Package": package, "Version": version, "Architecture": "amd64",
        "Size": str(size), "Installed-Size": str(installed), "SHA256": sha, "Filename": relative,
    }


def package_rows(compressed, pins):
    require(len(compressed) == pins["amdIndexBytes"] and checksum(compressed) == pins["amdIndexSha256"],
            "index-integrity")
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as index:
        decoded = index.read(512 * 1024 + 1)
    require(len(decoded) <= 512 * 1024, "index-size")
    wanted = dict(expected_package(row) for row in pins["packages"])
    found = {}
    for record in decoded.decode("utf-8").strip().split("\n\n"):
        pairs = [line.split(": ", 1) for line in record.splitlines()
                 if not line.startswith((" ", "\t")) and ": " in line]
        package = next((value for key, value in pairs if key == "Package"), None)
        if package not in wanted:
            continue
        fields = dict(pairs)
        require(len(pairs) == len(fields) and package not in found
                and all(fields.get(k) == v for k, v in wanted[package].items()), "package-identity")
        # An unlisted AMD dependency must not drift into this approved closure.
        amd_deps = re.findall(r"[a-z0-9-]+-rpath7\.2\.1", fields.get("Depends", "")
                              + "," + fields.get("Pre-Depends", ""))
        require(set(amd_deps) <= wanted.keys(), "package-closure")
        found[package] = fields
    require(found.keys() == wanted.keys(), "package-closure")
    return [found[name] for name in wanted]


def official_index(pins, work):
    key = fetch(AMD + "rocm.gpg.key", 16 * 1024)
    require(checksum(key) == pins["amdKeySha256"], "key-identity")
    signing = work / "signing"
    signing.mkdir(mode=0o700)
    keyring = signing / "amd.gpg"
    clean = clean_environment(signing)
    command(("gpg", "--homedir", str(signing), "--no-options", "--batch", "--dearmor",
             "--output", str(keyring)), data=key, env=clean)
    release = signing / "InRelease"
    root = AMD + "apt/7.2.1/dists/noble/"
    release.write_bytes(fetch(root + "InRelease", 16 * 1024))
    signed = command(("gpgv", "--homedir", str(signing), "--keyring", str(keyring),
                      "--status-fd", "1", str(release)), env=clean)
    matches = [line.split()[2].decode() for line in signed.splitlines() if line.startswith(b"[GNUPG:] VALIDSIG ")]
    require(matches == [pins["amdKeyFingerprint"]], "signature-identity")
    expected = f' {pins["amdIndexSha256"]} {pins["amdIndexBytes"]} main/binary-amd64/Packages.gz'
    text = release.read_text()
    sha_section = text.split("\nSHA256:\n", 1)
    require(len(sha_section) == 2 and expected in sha_section[1].split("\n-----BEGIN PGP SIGNATURE-----", 1)[0].splitlines(),
            "signed-index-identity")
    data = fetch(root + "main/binary-amd64/Packages.gz", pins["amdIndexBytes"], expected=pins["amdIndexSha256"])
    return package_rows(data, pins)


def normalized_path(name):
    path = PurePosixPath(name)
    require(not path.is_absolute() and ".." not in path.parts and "\\" not in name, "archive-path")
    return path


def unpack(archive, destination, installed, prefix=None):
    count = total = 0
    for entry in archive:
        name = normalized_path(entry.name)
        if not name.parts or (prefix is not None and name.parts[:2] != prefix):
            continue
        count += 1
        # Debian's Installed-Size is rounded and accounts for all payload;
        # enforce an additional small metadata/filesystem margin, then preflight disk.
        total += entry.size if entry.isfile() else 0
        require(count <= 300_000 and total <= installed and (entry.isdir() or entry.isfile()
                or entry.issym() or entry.islnk()), "archive-boundary")
        final = destination.joinpath(*name.parts)
        if final.is_symlink() or final.exists():
            require(final.is_dir() and not final.is_symlink() and entry.isdir(), "archive-collision")
        if entry.islnk():
            # Streaming tar cannot look backwards by offset; only an already
            # extracted, validated, in-tree file can supply a hardlink.
            original = destination.joinpath(*normalized_path(entry.linkname).parts)
            require(original.is_file() and not original.is_symlink()
                    and original.resolve().is_relative_to(destination), "archive-hardlink")
            final.parent.mkdir(parents=True, exist_ok=True)
            require(final.parent.resolve().is_relative_to(destination), "archive-path")
            os.link(original, final, follow_symlinks=False)
        else:
            archive.extract(entry, destination, filter="data")
    require(count > 0 and total > 0, "archive-empty")


def stock_files(root):
    system = root / "usr/lib/x86_64-linux-gnu"
    system.mkdir(parents=True)
    (root / "usr/lib64").mkdir()
    (root / "lib").symlink_to("usr/lib")
    (root / "lib64").symlink_to("usr/lib64")
    (root / "usr/lib64/ld-linux-x86-64.so.2").symlink_to("../lib/x86_64-linux-gnu/ld-linux-x86-64.so.2")
    hashes = {}
    for soname, package in HOST_SONAMES.items():
        link = BASE_LIBRARY / soname
        if not link.exists():
            continue
        require(link.is_file(), "distro-elf-file")
        target = link.resolve(strict=True)
        status = target.stat()
        require(target.parent == BASE_LIBRARY and status.st_uid == 0 and stat.S_ISREG(status.st_mode)
                and not status.st_mode & 0o022, "distro-file-owner")
        receipts = [Path("/var/lib/dpkg/info") / f"{package}{arch}.md5sums" for arch in (":amd64", "")]
        info = next((receipt for receipt in receipts if receipt.is_file()), None)
        require(info is not None, "distro-package")
        md5 = {line.split(maxsplit=1)[1]: line.split()[0] for line in info.read_text().splitlines()}
        filenames = (target.as_posix().lstrip("/"), f"lib/x86_64-linux-gnu/{target.name}")
        known = next((md5[name] for name in filenames if name in md5), None)
        require(known is not None and known == file_digest(target, "md5"), "distro-file-receipt")
        shutil.copyfile(target, system / soname)
        (system / soname).chmod(0o555)
        hashes[soname] = file_digest(system / soname)
    require({"libc.so.6", "ld-linux-x86-64.so.2", "libnuma.so.1", "libdrm_amdgpu.so.1", "libelf.so.1"} <= hashes.keys(),
            "distro-abi-incomplete")
    for path in ("tmp", "qa/home", "opt/rocm-7.2.1"):
        (root / path).mkdir(parents=True)
    (root / "qa" / "qualification").touch(mode=0o644)
    return hashes


def build_test(repo):
    env = {k: os.environ[k] for k in ("PATH", "HOME", "RUSTUP_HOME", "RUSTUP_TOOLCHAIN", "CARGO_HOME", "CARGO_TARGET_DIR")
           if k in os.environ}
    result = command(("cargo", "test", "--locked", "--release", "--manifest-path",
                      str(repo / "desktop/Cargo.toml"), "-p", "rusty-stack-desktop-engine",
                      "--test", "owner_cpu_qualification", "--no-run", "--message-format=json-render-diagnostics"),
                     seconds=1200, cwd=repo, env=env)
    binaries = [r["executable"] for line in result.splitlines() if (r := json.loads(line)).get("reason") == "compiler-artifact"
                and r.get("target", {}).get("name") == "owner_cpu_qualification" and r.get("executable")]
    require(len(binaries) == 1, "test-binary-identity")
    return Path(binaries[0]).resolve(strict=True)


def graph(text):
    found = {}
    for line in text.decode("utf-8").splitlines():
        entry = line.split()
        require("not found" not in line, "abi-unresolved")
        if len(entry) >= 4 and entry[1] == "=>":
            name, path = entry[0], posixpath.normpath(entry[2])
            require(name not in found and (path.startswith(ROCM_MOUNT + "/lib/")
                    or path.startswith(HOME_MOUNT + "/.mlstack/components/llama-cpp/lib/")
                    or path.startswith("/lib/x86_64-linux-gnu/")
                    or path.startswith("/usr/lib/x86_64-linux-gnu/")), "abi-unreviewed-path")
            if name in AMD_SONAMES:
                require(path.startswith(ROCM_MOUNT + "/lib/"), "amd-abi-unreviewed-path")
            found[name] = path
    require(AMD_SONAMES <= found.keys(), "amd-abi-unresolved")
    return len(found)


def docker_run(tag, tmp_name, home, runtime, binary, runner):
    return (*DOCKER, "run", "--rm", "--pull=never", "--name", tmp_name,
            "--network=none", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--read-only", "--tmpfs=/tmp:rw,nosuid,nodev,mode=1777,size=64m",
            "--pids-limit=128", "--user", f"{os.getuid()}:{os.getgid()}",
            "--env", "HOME=" + HOME_MOUNT, "--env", "RUSTY_OWNER_CPU_STAGE=stream",
            "--env", "LANG=C.UTF-8", "--workdir", HOME_MOUNT,
            "--mount", f"type=bind,src={home},dst={HOME_MOUNT}",
            "--mount", f"type=bind,src={runtime},dst={ROCM_MOUNT},readonly",
            "--mount", f"type=bind,src={binary},dst={TEST_MOUNT},readonly",
            tag, *runner)


def clean_oci(kind, name):
    # Only exact unpredictable names minted for this invocation are used;
    # a query failure is not proof of an absent container/image.
    obj = "container" if kind == "container" else "image"
    listing = ((*DOCKER, "container", "ls", "--all", "--filter", "name=^/" + name + "$",
                "--format", "{{.Names}}") if obj == "container"
               else (*DOCKER, "image", "ls", "--filter", "reference=" + name,
                     "--format", "{{.Repository}}:{{.Tag}}"))
    output = command(listing, seconds=15).decode().splitlines()
    require(output in ([], [name]), "oci-cleanup-identification")
    if output:
        remove = ("rm", "--force") if kind == "container" else ("rm",)
        command((*DOCKER, obj, *remove, name), seconds=30)
    require(not command(listing, seconds=15).strip(), "oci-cleanup-unverified")


def stage_amd(packages, vendor, work, receipt):
    for item in packages:
        deb = work / "package.deb"
        received = fetch(AMD + "apt/7.2.1/" + item["Filename"], int(item["Size"]),
                         expected=item["SHA256"], output=deb)
        try:
            with subprocess.Popen(("dpkg-deb", "--fsys-tarfile", str(deb)), stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL) as process:
                try:
                    with tarfile.open(fileobj=process.stdout, mode="r|") as arc:
                        unpack(arc, vendor, int(item["Installed-Size"]) * 1024 + 16 * 1024 * 1024,
                               ("opt", "rocm-7.2.1"))
                    while process.stdout.read(8192):
                        pass
                    require(process.wait(timeout=15) == 0, "package-extraction")
                finally:
                    if process.poll() is None:
                        process.kill()
        finally:
            deb.unlink()
        receipt["amdPackagesVerified"] += 1
        receipt["amdVerifiedArchiveBytes"] += received


def execution(opts, pins, receipt):
    repo = opts.checkout.resolve(strict=True)
    receipt["stage"] = "host-preflight"
    status = platform.freedesktop_os_release()
    require(status.get("ID") == "ubuntu" and status.get("VERSION_ID") == "24.04"
            and platform.machine() == "x86_64" and os.getuid() != 0 and os.geteuid() == os.getuid()
            and len(os.sched_getaffinity(0)) >= 2, "stock-noble-nonroot-required")
    require(not Path("/dev/kfd").exists() and not Path("/dev/dri").exists(), "gpu-device-present")
    require(command(("git", "-C", str(repo), "rev-parse", "--verify", "HEAD")).strip().decode() == opts.head
            and not command(("git", "-C", str(repo), "status", "--porcelain", "--untracked-files=normal")).strip(),
            "checkout-not-exact-or-clean")
    require((repo / "desktop/packaging/qa/owner-cpu-run.py").resolve(strict=True) == Path(__file__).resolve(),
            "harness-not-from-reviewed-checkout")
    command((*DOCKER, "version", "--format", "{{.Server.Os}}/{{.Server.Arch}}"), seconds=20)
    require(not any("," in str(path) or "\n" in str(path) for path in (opts.work_parent, opts.evidence)),
            "unsupported-scratch-path")
    receipt["stage"] = "build-harness"
    binary = build_test(repo)
    with tempfile.TemporaryDirectory(prefix="owner-cpu-", dir=opts.work_parent) as scratch:
        work = Path(scratch).resolve(strict=True)
        home = work / "home"
        home.mkdir(mode=0o700)
        (home / ".owner-cpu-qa").write_bytes(b"owner-cpu-v1\n")
        test = work / "qualification"
        shutil.copyfile(binary, test)
        test.chmod(0o500)
        receipt["stage"] = "distro-abi"
        root = work / "oci"
        hashes = stock_files(root)
        receipt["distroElfCount"] = len(hashes)
        receipt["distroElfSetSha256"] = checksum(json.dumps(hashes, sort_keys=True).encode())
        tar = work / "rootfs.tar"
        with tarfile.open(tar, "x") as archive:
            archive.add(root, arcname=".")
        receipt["stage"] = "disk-preflight"
        receipt["freeBytes"] = shutil.disk_usage(work).free
        require(receipt["freeBytes"] >= pins["minimumFreeBytes"], "insufficient-disk")
        receipt["stage"] = "amd-metadata"
        packages = official_index(pins, work)
        receipt["signedIndexVerified"] = True
        receipt["stage"] = "managed-model"
        own_env = dict(clean_environment(home), RUSTY_OWNER_CPU_STAGE="prepare")
        model = command((str(test), "--ignored", "--exact", "owner_cpu_prepare", "--nocapture"),
                        seconds=240, cwd=home, env=own_env)
        require(model.splitlines().count(b"OWNER_CPU_MODEL_VERIFIED") == 1, "model-receipt")
        receipt["modelVerified"] = True
        receipt["stage"] = "fork-asset"
        fork = pins["fork"]
        release = f"llama-hip-{fork['revision']}"
        download = work / "fork.tar.gz"
        fetch(f"{OWNER}/{release}/llama-hip-linux-x86_64.tar.gz", fork["bytes"], expected=fork["sha256"],
              output=download, allowed=("github.com", "release-assets.githubusercontent.com"))
        install = home / ".mlstack" / "components" / "llama-cpp"
        install.mkdir(parents=True, mode=0o700)
        with tarfile.open(download, "r|gz") as archive:
            unpack(archive, install, 220 * 1024 * 1024)
        download.unlink()
        receipt["forkArchiveVerified"] = True
        receipt["stage"] = "owned-oci"
        vendor = work / "amd"
        runtime = vendor / "opt/rocm-7.2.1"
        runtime.mkdir(parents=True, mode=0o700)
        nonce = "rusty-owner-cpu-" + uuid.uuid4().hex
        tag = nonce + ":local"
        probe_name, graph_name, main_name = (nonce + suffix for suffix in ("-probe", "-abi", "-main"))
        try:
            with tar.open("rb") as image:
                command((*DOCKER, "import", "-", tag), seconds=120, stdin=image)
            receipt["stage"] = "oci-preflight"
            probe = (TEST_MOUNT, "--ignored", "--exact", "owner_cpu_oci_preflight", "--nocapture")
            report = command(docker_run(tag, probe_name, home, runtime, test, probe), seconds=60)
            require(report.splitlines().count(b"OWNER_CPU_OCI_PREFLIGHT") == 1, "oci-preflight-unverified")
            receipt["ociPolicyVerified"] = True
            receipt["stage"] = "amd-packages"
            # Normal OCI and real Unix pathname socket are proven; still recheck
            # disk immediately before the first large AMD download.
            receipt["preDownloadFreeBytes"] = shutil.disk_usage(work).free
            require(receipt["preDownloadFreeBytes"] >= pins["minimumFreeBytes"], "insufficient-disk")
            stage_amd(packages, vendor, work, receipt)
            receipt["stage"] = "loader-graph"
            runner = ("/lib64/ld-linux-x86-64.so.2", "--list",
                      HOME_MOUNT + "/.mlstack/components/llama-cpp/bin/llama-server")
            receipt["linkedLibraries"] = graph(command(docker_run(tag, graph_name, home, runtime, test, runner), seconds=60))
            receipt["stage"] = "engine-stream"
            argv = (TEST_MOUNT, "--ignored", "--exact", "owner_cpu_stream", "--nocapture")
            result = command(docker_run(tag, main_name, home, runtime, test, argv), seconds=270)
            deltas = re.findall(rb"^OWNER_CPU_STREAM_VERIFIED:([1-9][0-9]{0,2})$", result, re.MULTILINE)
            require(len(deltas) == 1 and 1 <= int(deltas[0]) <= 128, "stream-receipt")
            receipt["nonemptyTextDeltas"] = int(deltas[0])
            receipt["engineCleanStopVerified"] = True
        finally:
            cleanup = True
            for kind, name in (("container", main_name), ("container", graph_name),
                               ("container", probe_name), ("image", tag)):
                try:
                    clean_oci(kind, name)
                except (Blocked, OSError, subprocess.SubprocessError):
                    cleanup = False
            receipt["ociCleanupVerified"] = cleanup
            require(cleanup, "oci-cleanup-unverified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approval", required=True, help="independently reviewed manifest SHA-256")
    parser.add_argument("--head", required=True, help="exact approved checked-out commit SHA-1")
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--work-parent", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    opts = parser.parse_args()
    pin_bytes = MANIFEST.read_bytes()
    proof = checksum(pin_bytes)
    # No work, network or evidence write before both independently bound identities
    # and an explicit workflow opt-in are supplied.
    if not HEX64.fullmatch(opts.approval) or opts.approval != proof or not HEX40.fullmatch(opts.head):
        parser.error("independent reviewed manifest digest and full commit required")
    repo = opts.checkout.resolve()
    if opts.evidence.resolve().is_relative_to(repo) or opts.work_parent.resolve().is_relative_to(repo):
        parser.error("use fresh outside-checkout evidence and scratch")
    receipt = {"schema": 1, "scope": "linux-noble-owner-fork-cpu-backend",
               "result": "unverified", "stage": "approval", "manifestSha256": proof, "checkout": opts.head,
               "amdPackagesVerified": 0, "amdVerifiedArchiveBytes": 0, "nonemptyTextDeltas": 0,
               "modelVerified": False, "signedIndexVerified": False, "forkArchiveVerified": False,
               "engineCleanStopVerified": False, "ociCleanupVerified": False, "ociPolicyVerified": False,
               "installedAppQualified": False, "hardwareQualified": False}
    def interrupted(*_):
        raise Blocked("interrupted")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    with opts.evidence.open("x", encoding="utf-8") as output:
        try:
            execution(opts, json.loads(pin_bytes), receipt)
            receipt.update(result="passed", stage="complete")
        except Blocked as why:
            receipt["code"] = str(why)
        except (OSError, ValueError, tarfile.TarError, subprocess.SubprocessError):
            receipt["code"] = "operation-failed"
        finally:
            json.dump(receipt, output, sort_keys=True)
            output.write("\n")
    return 0 if receipt["result"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
