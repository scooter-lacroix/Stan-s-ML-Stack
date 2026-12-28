"""CI-only acquisition. Never import or execute downloaded dependency code."""
import email.parser
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import sysconfig
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

SCHEMA = "rusty-training-acquisition/v1"
BASE = "HuggingFaceTB/SmolLM2-135M@28e66ca6931668447a3bac213f23d990ad3b0e2b"
ROOTS = {"torch": "2.15.0+cpu", "transformers": "5.6.0", "peft": "0.18.1",
         "accelerate": "1.12.0", "safetensors": "0.7.0", "tokenizers": "0.22.2"}
TORCH = {
    "name": "torch-2.15.0+cpu-cp312-cp312-manylinux_2_28_x86_64.whl",
    "url": "https://download-r2.pytorch.org/whl/cpu/torch-2.15.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl",
    "size": 209530490,
    "sha256": "0955c7e3446326293f48af18fad67872fa31dee5a36a87690eb9e5be8b465be3",
}
ASSETS = [
    {
        "name": "config.json",
        "url": "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/raw/28e66ca6931668447a3bac213f23d990ad3b0e2b/config.json",
        "size": 704,
        "sha256": "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843"
    },
    {
        "name": "generation_config.json",
        "url": "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/raw/28e66ca6931668447a3bac213f23d990ad3b0e2b/generation_config.json",
        "size": 111,
        "sha256": "2056c988e990b0d13670f63f2f3b87b3b6d07edaf7a3416998ba27dab2d8a059"
    },
    {
        "name": "tokenizer.json",
        "url": "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/raw/28e66ca6931668447a3bac213f23d990ad3b0e2b/tokenizer.json",
        "size": 2104556,
        "sha256": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
    },
    {
        "name": "tokenizer_config.json",
        "url": "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/raw/28e66ca6931668447a3bac213f23d990ad3b0e2b/tokenizer_config.json",
        "size": 3658,
        "sha256": "4bb9af56a342753d39374f4016a16574cab299fe088e896f425ce3c433f61424"
    },
    {
        "name": "special_tokens_map.json",
        "url": "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/raw/28e66ca6931668447a3bac213f23d990ad3b0e2b/special_tokens_map.json",
        "size": 831,
        "sha256": "e786b595b9a23148bf1630df78d9037a048ea671e48bfd3549a1e3c233742bb3"
    },
    {
        "name": "vocab.json",
        "url": "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/raw/28e66ca6931668447a3bac213f23d990ad3b0e2b/vocab.json",
        "size": 800662,
        "sha256": "82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79"
    },
    {
        "name": "merges.txt",
        "url": "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/raw/28e66ca6931668447a3bac213f23d990ad3b0e2b/merges.txt",
        "size": 466391,
        "sha256": "0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510"
    },
    {
        "name": "model.safetensors",
        "url": "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/28e66ca6931668447a3bac213f23d990ad3b0e2b/model.safetensors",
        "size": 269060552,
        "sha256": "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"
    }
]
MAX_WHEEL = 400 * 1024 * 1024
MAX_TOTAL = 900 * 1024 * 1024
MAX_EXPANDED = 3 * 1024 * 1024 * 1024
SHA = re.compile(r"[0-9a-f]{64}\Z")
FILENAME = re.compile(r"[A-Za-z0-9_.+\-]+\Z")

def require(value, label):
    if not value:
        raise ValueError(label)

def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def exact_json(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"

def approved_url(url, category):
    p = urllib.parse.urlparse(url)
    host = p.hostname or ""
    require(p.scheme == "https" and not p.username and not p.password and not p.port,
            "invalid source URL")
    if category == "pypi":
        require(host in ("pypi.org", "files.pythonhosted.org"), "unexpected PyPI host")
    elif category == "torch":
        require(host in ("download.pytorch.org", "download-r2.pytorch.org"), "unexpected Torch host")
    elif category == "model":
        require(host == "huggingface.co" or host.endswith(".hf.co") or host.endswith(".huggingface.co"),
                "unexpected model host")
    else:
        raise ValueError("invalid source type")

class Redirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, category):
        self.category = category
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        approved_url(newurl, self.category)
        return super().redirect_request(req, fp, code, msg, headers, newurl)

def open_url(url, category):
    approved_url(url, category)
    return urllib.request.build_opener(Redirect(category)).open(url, timeout=45)

def fetch(entry, directory, category, maximum):
    name, url, size, sha = (entry[k] for k in ("name","url","size","sha256"))
    require(FILENAME.fullmatch(name) and isinstance(size, int) and 0 < size <= maximum
            and SHA.fullmatch(sha), "invalid immutable file entry")
    path = directory / name
    count = 0
    hasher = hashlib.sha256()
    with open_url(url, category) as response, path.open("xb") as output:
        while True:
            chunk = response.read(min(1024 * 1024, size - count + 1))
            if not chunk:
                break
            count += len(chunk)
            require(count <= size, "artifact larger than reviewed size")
            hasher.update(chunk)
            output.write(chunk)
    require(count == size and hasher.hexdigest() == sha, "artifact hash or size mismatch")
    return path

def wheel_metadata(path):
    require(path.name.endswith(".whl") and FILENAME.fullmatch(path.name), "non-wheel artifact")
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        require(len(entries) <= 100000, "oversized wheel member roster")
        expanded=sum(x.file_size for x in entries)
        require(expanded<=MAX_EXPANDED, "wheel expands beyond byte budget")
        names = [x.filename for x in entries]
        require(len(names) == len(set(names)), "duplicate wheel member")
        for n in names:
            require("\\" not in n and not n.startswith("/") and ".." not in n.split("/"),
                    "unsafe wheel member path")
        metadata = [x for x in entries if re.fullmatch(r"[^/]+\.dist-info/METADATA", x.filename)]
        require(len(metadata) == 1 and metadata[0].file_size <= 1024 * 1024,
                "ambiguous wheel metadata")
        raw = archive.read(metadata[0])
    msg = email.parser.BytesParser().parsebytes(raw)
    require(len(msg.get_all("Name", [])) == len(msg.get_all("Version", [])) == 1,
            "ambiguous package identity")
    package, version = canonical(msg["Name"]), msg["Version"]
    require(re.fullmatch(r"[a-z0-9][a-z0-9-]*", package)
            and re.fullmatch(r"[A-Za-z0-9.+!_\-]+", version), "invalid package identity")
    return {"package": package, "version": version, "requires": msg.get_all("Requires-Dist", []),
            "requiresPython": msg.get("Requires-Python"), "metadataSha256": hashlib.sha256(raw).hexdigest(), "expandedBytes":expanded}

def publisher_entry(path):
    m = wheel_metadata(path)
    actual = {"name": path.name, "size": path.stat().st_size, "sha256": digest(path)}
    if m["package"] == "torch":
        require(m["version"] == ROOTS["torch"] and all(actual[k] == TORCH[k] for k in actual),
                "Torch CPU pin mismatch")
        return {**m, **TORCH, "source": "torch"}
    url = f"https://pypi.org/pypi/{m['package']}/{m['version']}/json"
    with open_url(url, "pypi") as response:
        raw = response.read(8 * 1024 * 1024 + 1)
    require(len(raw) <= 8 * 1024 * 1024, "publisher metadata oversized")
    body = json.loads(raw)
    matches = [x for x in body["urls"] if x["filename"] == path.name
               and not x.get("yanked") and x["packagetype"] == "bdist_wheel"]
    require(len(matches) == 1, "publisher wheel ambiguous or yanked")
    p = matches[0]
    require(actual["sha256"] == p["digests"]["sha256"] and actual["size"] == p["size"],
            "publisher checksum mismatch")
    approved_url(p["url"], "pypi")
    return {**m, **actual, "url": p["url"], "source": "pypi"}

def interpreter():
    return {"version":platform.python_version(),"implementation":platform.python_implementation(),
            "cacheTag":sys.implementation.cache_tag,"soabi":sysconfig.get_config_var("SOABI"),
            "machine":platform.machine(),"libc":list(platform.libc_ver()),
            "binarySha256":digest(Path(sys.executable).resolve())}

def validate_manifest(manifest, commit, acquisition_run=None):
    require(manifest["schema"] == SCHEMA and manifest["commit"] == commit and
            manifest["base"] == BASE and manifest["assets"] == ASSETS and manifest["roots"] == ROOTS
            and manifest["interpreter"]==interpreter(),
            "acquisition manifest scope mismatch")
    run=manifest.get("acquisitionRun")
    require(type(run) is str and re.fullmatch(r"[1-9][0-9]{0,19}",run) and type(manifest.get("acquisitionAttempt")) is int and manifest.get("acquisitionAttempt")==1
            and (acquisition_run is None or run==acquisition_run), "wrong acquisition run identity")
    wheels = manifest["wheels"]
    require(0 < len(wheels) <= 100, "wheel closure size")
    require(len({x["name"] for x in wheels}) == len({x["package"] for x in wheels}) == len(wheels),
            "ambiguous wheel closure")
    require({x["package"]: x["version"] for x in wheels if x["package"] in ROOTS} == ROOTS,
            "missing root pin")
    require(sum(x["size"] for x in wheels) <= MAX_TOTAL, "wheel closure byte budget")
    require(sum(x["expandedBytes"] for x in wheels)<=MAX_EXPANDED, "wheel closure expanded byte budget")
    for x in wheels:
        require(FILENAME.fullmatch(x["name"]) and SHA.fullmatch(x["sha256"])
                and 0 < x["size"] <= MAX_WHEEL and 0 < x["expandedBytes"] <= MAX_EXPANDED,
                "invalid wheel receipt")
        require(re.fullmatch(r"[a-z0-9][a-z0-9-]*", x["package"])
                and re.fullmatch(r"[A-Za-z0-9.+!_\-]+", x["version"]), "invalid lock identity")
        if x["package"] == "torch":
            require(x["source"] == "torch" and all(x[k] == TORCH[k] for k in TORCH), "Torch pin mismatch")
        else:
            require(x["source"] == "pypi" and x["url"].startswith("https://files.pythonhosted.org/"),
                    "unexpected wheel source")
    return wheels

def verify_acquisition_run(run, jobs, repo, commit, run_id):
    require(str(run["id"])==run_id and run["head_sha"]==commit and run["run_attempt"]==1
            and run["event"]=="workflow_dispatch" and run["status"]=="completed"
            and run["path"]==".github/workflows/desktop.yml"
            and run["repository"]["full_name"]==run["head_repository"]["full_name"]==repo,
            "acquisition workflow identity mismatch")
    require(jobs["total_count"]==len(jobs["jobs"])<=100,"incomplete acquisition job roster")
    matches=[j for j in jobs["jobs"] if j["name"]=="Linux CPU training qualification"]
    require(len(matches)==1 and matches[0]["conclusion"]=="success","acquisition job not successful")
    j=matches[0]
    steps={x["name"]:x["conclusion"] for x in j["steps"]}
    require(len(steps)==len(j["steps"]) and
            steps.get("Acquire wheel and base bodies without executing dependency code")=="success"
            and steps.get("Evidence of record")=="success"
            and steps.get("Offline worker qualification (fail closed without network namespace)")=="skipped",
            "acquisition step evidence mismatch")
    return {"runId":run_id,"headSha":commit,"event":run["event"],"workflow":run["path"],
            "attempt":1,"jobId":j["id"],"jobConclusion":j["conclusion"],
            "overallConclusion":run["conclusion"],
            "acquisitionStep":steps["Acquire wheel and base bodies without executing dependency code"]}

def verify_run_cli():
    run_path,jobs_path,repo,commit,run_id,out=sys.argv[2:]
    def read(path):
        with Path(path).open("rb") as f: raw=f.read(2*1024*1024+1)
        require(len(raw)<=2*1024*1024,"GitHub metadata exceeds byte budget")
        return json.loads(raw)
    value=verify_acquisition_run(read(run_path),read(jobs_path),repo,commit,run_id)
    with Path(out).open("x",encoding="utf-8") as f: f.write(exact_json(value))

def main():
    phase, commit, work_arg, out_arg, *rest = sys.argv[1:]
    require(re.fullmatch(r"[0-9a-f]{40}", commit), "source SHA required")
    require(sys.version_info[:2] == (3, 12) and platform.machine() == "x86_64", "unsupported host")
    require(phase in ("acquire", "qualify"), "invalid phase")
    work, out = Path(work_arg), Path(out_arg)
    work.mkdir(mode=0o700)
    out.mkdir(mode=0o700)
    wheels_dir, model_dir = work / "wheels", work / "model"
    wheels_dir.mkdir(mode=0o700)
    model_dir.mkdir(mode=0o700)
    if phase == "acquire":
        require(not rest, "unexpected acquisition arguments")
        run=os.environ.get("GITHUB_RUN_ID","")
        require(re.fullmatch(r"[1-9][0-9]{0,19}",run) and os.environ.get("GITHUB_RUN_ATTEMPT")=="1",
                "acquisition requires first exact hosted attempt")
        cmd = [sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check", "download",
               "--no-cache-dir", "--only-binary=:all:", "--index-url", "https://pypi.org/simple",
               "--dest", str(wheels_dir), TORCH["url"] + "#sha256=" + TORCH["sha256"]]
        cmd.extend(f"{k}=={v}" for k,v in ROOTS.items() if k != "torch")
        subprocess.run(cmd, check=True, timeout=600, env={"PATH":"/usr/bin:/bin", "LC_ALL":"C.UTF-8",
                                                        "HOME":str(work)})
        wheel_paths = sorted(wheels_dir.iterdir())
        require(all(x.is_file() and not x.is_symlink() for x in wheel_paths), "unexpected download path")
        manifest = {"schema":SCHEMA, "commit":commit, "base":BASE, "roots":ROOTS,
                    "assets":ASSETS, "interpreter":interpreter(), "acquisitionRun":run, "acquisitionAttempt":1,
                    "wheels":[publisher_entry(p) for p in wheel_paths]}
        validate_manifest(manifest, commit)
    else:
        require(len(rest) == 3 and SHA.fullmatch(rest[1]) and re.fullmatch(r"[1-9][0-9]{0,19}",rest[2]),
                "reviewed manifest SHA and run ID required")
        reviewed = Path(rest[0])
        require(reviewed.stat().st_size <= 1024*1024 and digest(reviewed)==rest[1],
                "reviewed manifest digest mismatch")
        manifest = json.loads(reviewed.read_bytes())
        for x in validate_manifest(manifest, commit, rest[2]):
            path = fetch(x, wheels_dir, x["source"], MAX_WHEEL)
            require(all(x[k] == v for k,v in wheel_metadata(path).items()), "wheel metadata changed")
        lock = "".join(f"{x['package']}=={x['version']} --hash=sha256:{x['sha256']}\n"
                       for x in manifest["wheels"])
        (work / "requirements.lock").write_text(lock, encoding="utf-8")
    for entry in ASSETS:
        fetch(entry, model_dir, "model", 300*1024*1024)
    # Acquisition evidence is a small manifest, not packages or model weights.
    (out / "manifest.json").write_text(exact_json(manifest), encoding="utf-8")
    (work / "manifest.json").write_text(exact_json(manifest), encoding="utf-8")
    print("Verified exact artifact bytes; manifest SHA256", digest(out / "manifest.json"))

if __name__ == "__main__":
    if len(sys.argv)>1 and sys.argv[1]=="verify-run":
        verify_run_cli()
    else:
        main()
