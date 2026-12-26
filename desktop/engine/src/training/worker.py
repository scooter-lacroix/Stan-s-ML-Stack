"""Managed native Linux CPU training worker (fixed, versioned LoRA recipe).
Native engine owns admission, runtime installation, process group, and publication.
No dataset pathname, arbitrary command, model selection, remote code or package
installation is accepted here. The only corpus input is a read-only sealed stdin;
fd 3 is the exact native attempt's bounded optimizer-boundary control pipe.
"""
import ctypes
import errno
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import socket
import stat
import sys
from pathlib import Path

RECIPE = "smollm2-cpu-lora/v1"
BASE = "HuggingFaceTB/SmolLM2-135M@28e66ca6931668447a3bac213f23d990ad3b0e2b"
BASE_DIGEST = "977609f17a7817db2e8dbbfb85ed83c6b6ad4a17cb29313fc4f50a7444f65962"
RUNTIME_LOCK_SHA = "215ccf412273cbf6559e783eb6271b5fd8542b7866a761f231ab25d7a11282fc"
DATASET_SCHEMA = "rusty-training-text-jsonl/v1"
SEED, MAX_TOKENS, MAX_ROWS = 9012, 128, 64
MAX_DATASET = 4 * 1024 * 1024
MAX_LINE = 256 * 1024
MAX_STATE = 32 * 1024 * 1024
LR = 0.0001
SHA = re.compile(r"[0-9a-f]{64}\Z")
ID = re.compile(r"[0-9a-f]{32}\Z")
F_GET_SEALS = getattr(fcntl, "F_GET_SEALS", 1034)  # Linux UAPI
DATA_SEALS = 0x0001 | 0x0002 | 0x0004 | 0x0008


def require(value, message):
    if not value:
        raise RuntimeError(message)


def scalar(value, maximum):
    return type(value) is int and 0 < value <= maximum


def hex_value(value, pattern=SHA):
    return type(value) is str and pattern.fullmatch(value) is not None


def unique_object(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, "duplicate JSON key")
        result[k] = v
    return result


def parse_json(raw):
    return json.loads(raw.decode("utf-8", errors="strict"), object_pairs_hook=unique_object,
                      parse_constant=lambda _: (_ for _ in ()).throw(RuntimeError("nonfinite JSON")))


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def file_sha(path):
    require(path.is_file() and not path.is_symlink(), "unsafe managed file")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bounded_json(path, limit=65536):
    require(path.is_file() and not path.is_symlink(), "unsafe managed receipt")
    with path.open("rb") as stream:
        raw = stream.read(limit+1)
    require(len(raw) <= limit, "oversized managed receipt")
    return parse_json(raw)


def write_json(path, value):
    with path.open("xb") as stream:
        stream.write(encode(value))
        stream.flush()
        os.fsync(stream.fileno())


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def require_inherited_isolation():
    # A worker launched outside the native bootstrap must refuse before
    # reading data or importing any dependency. Actual negative controls
    # prove the network-deny filter survived exec; no fallback.
    require(sys.flags.isolated == 1 and os.getuid() == os.geteuid() != 0, "unisolated worker")
    with open("/proc/self/status","r",encoding="ascii") as stream:
        status=dict((k,v.strip()) for k,_,v in (line.partition(":") for line in stream))
    require(status["NoNewPrivs"]=="1" and status["Seccomp"]=="2" and
            all(int(status[k],16)==0 for k in ("CapInh","CapPrm","CapEff","CapAmb")),
            "unexpected worker process capability state")
    for family in (socket.AF_UNIX,socket.AF_INET,socket.AF_INET6):
        try:
            s=socket.socket(family,socket.SOCK_STREAM)
        except OSError as error:
            require(error.errno==errno.EACCES,"network denial differs")
        else:
            s.close()
            raise RuntimeError("socket unexpectedly admitted")
    try:
        pair=socket.socketpair()
    except OSError as error:
        require(error.errno==errno.EACCES,"socketpair denial differs")
    else:
        for s in pair:s.close()
        raise RuntimeError("socketpair unexpectedly admitted")
    sec=ctypes.CDLL("libseccomp.so.2",use_errno=True)
    sec.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p]
    sec.seccomp_syscall_resolve_name.restype=ctypes.c_int
    libc=ctypes.CDLL(None,use_errno=True)
    libc.syscall.restype=ctypes.c_long
    for name in (b"io_uring_setup",b"io_uring_enter",b"io_uring_register"):
        number=sec.seccomp_syscall_resolve_name(name)
        require(number>=0,"io_uring identity unavailable")
        ctypes.set_errno(0)
        result=libc.syscall(ctypes.c_long(number),*(ctypes.c_ulong(0) for _ in range(6)))
        require(result==-1 and ctypes.get_errno()==errno.EACCES,"io_uring denial differs")

def read_request(work):
    request = bounded_json(work/"request.json")
    require(type(request) is dict and set(request) == {"schema", "jobId", "attemptId", "identity", "resume"}
            and request["schema"] == "rusty-training-job/v1"
            and hex_value(request["jobId"], ID) and hex_value(request["attemptId"], ID)
            and request["jobId"] != request["attemptId"],
            "invalid native job request")
    ident = request["identity"]
    require(type(ident) is dict and set(ident) == {"recipe", "runtimeLockSha256", "pythonSha256", "base", "dataset", "settings"}
            and ident["recipe"] == RECIPE and ident["runtimeLockSha256"] == RUNTIME_LOCK_SHA
            and ident["base"] == BASE and hex_value(ident["pythonSha256"]), "invalid recipe identity")
    data = ident["dataset"]
    require(type(data) is dict and set(data) == {"schema", "bytes", "records", "longestLineBytes", "sha256"}
            and data["schema"] == DATASET_SCHEMA and scalar(data["bytes"], MAX_DATASET)
            and scalar(data["records"], MAX_ROWS) and scalar(data["longestLineBytes"], MAX_LINE)
            and data["longestLineBytes"] <= data["bytes"] and hex_value(data["sha256"]), "invalid admitted dataset receipt")
    settings = ident["settings"]
    require(type(settings) is dict and set(settings) == {"steps", "maxTokens", "seed", "rank", "alpha", "lr", "device"}
            and scalar(settings["steps"], data["records"]) and type(settings["maxTokens"]) is int
            and settings["maxTokens"] == MAX_TOKENS and type(settings["seed"]) is int and settings["seed"] == SEED
            and type(settings["rank"]) is int and settings["rank"] == 8 and type(settings["alpha"]) is int
            and settings["alpha"] == 16 and type(settings["lr"]) is float and settings["lr"] == LR
            and settings["device"] == "cpu", "unsupported reviewed settings")
    resume = request["resume"]
    require(resume is None or (type(resume) is dict and set(resume) == {"step", "stateSha256", "producerAttemptId"}
            and scalar(resume["step"], settings["steps"]-1) and hex_value(resume["stateSha256"])
            and hex_value(resume["producerAttemptId"], ID) and resume["producerAttemptId"] != request["attemptId"]),
            "invalid resume identity")
    return request


def read_corpus(manifest):
    # The engine passes a fresh read-only descriptor for the sealed reviewed
    # memfd. Refuse paths, pipes, a mutable ordinary file, partial streams,
    # writable handles, and offsets left over from a prior reader.
    fd = 0
    meta = os.fstat(fd)
    require(stat.S_ISREG(meta.st_mode) and meta.st_nlink == 0 and meta.st_size == manifest["bytes"]
            and fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY
            and fcntl.fcntl(fd, F_GET_SEALS) & DATA_SEALS == DATA_SEALS
            and os.lseek(fd, 0, os.SEEK_CUR) == 0, "dataset stdin is not the sealed admitted stage")
    raw = bytearray()
    while len(raw) <= manifest["bytes"]:
        part = os.read(fd, min(32768, manifest["bytes"]-len(raw)+1))
        if not part:
            break
        raw.extend(part)
    require(len(raw) == manifest["bytes"] and hashlib.sha256(raw).hexdigest() == manifest["sha256"],
            "sealed dataset digest changed")
    null = os.open("/dev/null", os.O_RDONLY | os.O_CLOEXEC)
    try:
        os.dup2(null, fd)
    finally:
        os.close(null)
    lines = raw.split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    require(len(lines) == manifest["records"] and max(map(len, lines)) == manifest["longestLineBytes"],
            "sealed dataset physical record receipt changed")
    texts = []
    for line in lines:
        require(0 < len(line) <= MAX_LINE, "invalid admitted record length")
        item = parse_json(line)
        require(type(item) is dict and set(item) == {"text"} and type(item["text"]) is str
                and item["text"].strip() and "\0" not in item["text"], "invalid admitted record")
        texts.append(item["text"])
    # Python/runtime copies are not a secure-erasure or no-swap guarantee.
    return texts


def verify_runtime_and_base(work, ident):
    require(platform.system() == "Linux" and platform.machine() == "x86_64"
            and platform.python_implementation() == "CPython" and sys.version_info[:2] == (3, 12)
            and sys.flags.isolated == 1 and sys.prefix != sys.base_prefix, "unsupported training runtime")
    require(file_sha(Path(sys.executable).resolve()) == ident["pythonSha256"], "wrong reviewed Python binary")
    lock_path = work/"runtime-lock.json"
    require(file_sha(lock_path) == RUNTIME_LOCK_SHA, "wrong pinned runtime lock")
    lock = bounded_json(lock_path)
    require(lock["schema"] == "rusty-training-runtime-lock/v1" and lock["recipe"] == RECIPE
            and lock["base"] == BASE and len(lock["wheels"]) == 41 and len(lock["modelAssets"]) == 8,
            "wrong runtime lock scope")
    # Native engine alone admits a fresh offline hash-locked venv from verified
    # wheel files; metadata versions below are a second worker-side check,
    # never a claim that a random preinstalled venv is qualified.
    for wheel in lock["wheels"]:
        require(importlib.metadata.version(wheel["package"]) == wheel["version"], "wrong runtime closure version")
    model = work/"model"
    require(model.is_dir() and not model.is_symlink() and
            {p.name for p in model.iterdir()} == {x["name"] for x in lock["modelAssets"]}, "wrong base file roster")
    for item in lock["modelAssets"]:
        p = model/item["name"]
        require(p.is_file() and not p.is_symlink() and p.stat().st_size == item["size"]
                and file_sha(p) == item["sha256"], "base body identity changed")


def tensor_sha(torch, tensors):
    digest = hashlib.sha256()
    for name, t in sorted(tensors.items()):
        t = t.detach().cpu().contiguous()
        digest.update(encode({"name": name, "shape": list(t.shape), "dtype": str(t.dtype)}))
        digest.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def model_and_tokenizer(work):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    base = AutoModelForCausalLM.from_pretrained(work/"model", local_files_only=True,
                    trust_remote_code=False, use_safetensors=True, dtype=torch.float32, device_map=None)
    require(base.config.model_type == "llama" and base.config.num_hidden_layers == 30
            and base.config.hidden_size == 576 and base.config.num_attention_heads == 9
            and base.config.num_key_value_heads == 3 and
            sum(p.numel() for p in base.parameters()) == 134515008, "unexpected pinned base architecture")
    tokenizer = AutoTokenizer.from_pretrained(work/"model", local_files_only=True, trust_remote_code=False)
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0,
                target_modules=["q_proj", "v_proj"], bias="none", task_type="CAUSAL_LM"))
    params = {n:p for n,p in model.named_parameters() if p.requires_grad}
    expected = {f"base_model.model.model.layers.{i}.self_attn.{target}.lora_{part}.default.weight"
                for i in range(30) for target in ("q_proj", "v_proj") for part in ("A", "B")}
    require(set(params) == expected and all(p.device.type=="cpu" and p.dtype==torch.float32
            for p in model.parameters()), "unexpected trainable roster/device/dtype")
    frozen = {n:p for n,p in model.named_parameters() if not p.requires_grad}
    require(sum(p.numel() for p in frozen.values()) == 134515008, "wrong frozen parameter count")
    for n,p in params.items():
        shape = (8,576) if ".lora_A." in n else ((576,8) if ".q_proj." in n else (192,8))
        require(tuple(p.shape) == shape, "wrong LoRA shape")
    require(tensor_sha(torch, frozen) == BASE_DIGEST, "wrong frozen base tensor digest")
    model.train()
    return torch, model, tokenizer, params, frozen


def batch(tokenizer, text, torch):
    tokens = tokenizer(text, return_tensors="pt", add_special_tokens=True, truncation=False)
    ids, mask = tokens["input_ids"], tokens["attention_mask"]
    require(ids.shape[0] == 1 and 2 <= ids.shape[1] <= MAX_TOKENS and
            torch.all(mask == 1).item(), "record outside reviewed token budget")
    return {"input_ids":ids,"attention_mask":mask,"labels":ids.clone()}


def state_tensors(torch, params, optimizer):
    result = {"cpu_rng":torch.get_rng_state().clone().contiguous()}
    for name,p in params.items():
        result["adapter::"+name] = p.detach().cpu().clone().contiguous()
        state = optimizer.state[p]
        require(set(state) == {"step","exp_avg","exp_avg_sq"}, "unexpected optimizer state")
        for key in sorted(state):
            result[f"adam::{name}::{key}"] = state[key].detach().cpu().clone().contiguous()
    return result


def checkpoint(path, request, step, torch, params, optimizer):
    from safetensors.torch import save_file
    path.mkdir(mode=0o700)
    state = path/"state.safetensors"
    save_file(state_tensors(torch, params, optimizer), str(state))
    with state.open("rb") as stream:
        os.fsync(stream.fileno())
    require(scalar(state.stat().st_size, MAX_STATE), "oversized state")
    receipt = {"schema":"rusty-training-checkpoint/v1","jobId":request["jobId"],
               "producerAttemptId":request["attemptId"],"identity":request["identity"],
               "step":step,"nextRow":step,"baseSha256":BASE_DIGEST,
               "stateSha256":file_sha(state),"stateBytes":state.stat().st_size}
    write_json(path/"receipt.json", receipt)
    sync_dir(path)
    return receipt


def restore(work, request, torch, params, optimizer):
    from safetensors.torch import load_file
    resume = request["resume"]
    path = work/"resume"
    require(path.is_dir() and not path.is_symlink() and
            {p.name for p in path.iterdir()} == {"receipt.json","state.safetensors"}, "wrong checkpoint roster")
    receipt = bounded_json(path/"receipt.json")
    expected = {"schema":"rusty-training-checkpoint/v1","jobId":request["jobId"],
                "producerAttemptId":resume["producerAttemptId"],"identity":request["identity"],
                "step":resume["step"],"nextRow":resume["step"],"baseSha256":BASE_DIGEST,
                "stateSha256":resume["stateSha256"],"stateBytes":receipt.get("stateBytes")}
    require(encode(receipt) == encode(expected) and scalar(receipt["stateBytes"], MAX_STATE), "checkpoint identity differs")
    file = path/"state.safetensors"
    require(file.is_file() and not file.is_symlink() and file.stat().st_size == receipt["stateBytes"]
            and file_sha(file) == receipt["stateSha256"], "checkpoint body differs")
    loaded = load_file(str(file), device="cpu")
    names = {"cpu_rng"}|{"adapter::"+n for n in params}|{f"adam::{n}::{k}" for n in params
                   for k in ("step","exp_avg","exp_avg_sq")}
    require(set(loaded) == names and file_sha(file) == receipt["stateSha256"], "checkpoint roster/body changed")
    with torch.no_grad():
        for name,p in params.items():
            value = loaded["adapter::"+name]
            require(value.shape == p.shape and value.dtype == p.dtype and torch.isfinite(value).all().item(),
                    "wrong checkpoint adapter")
            p.copy_(value)
            data = {}
            for key in ("step","exp_avg","exp_avg_sq"):
                t = loaded[f"adam::{name}::{key}"]
                require(t.dtype == torch.float32 and torch.isfinite(t).all().item(), "invalid optimizer tensor")
                if key == "step":
                    require(t.ndim == 0 and t.item() == resume["step"], "wrong optimizer position")
                else:
                    require(t.shape == p.shape, "wrong optimizer tensor shape")
                    if key == "exp_avg_sq":
                        require(torch.all(t >= 0).item(), "negative optimizer variance")
                data[key] = t.clone()
            optimizer.state[p] = data
    require(loaded["cpu_rng"].dtype == torch.uint8 and
            loaded["cpu_rng"].shape == torch.get_rng_state().shape, "wrong RNG state")
    torch.set_rng_state(loaded["cpu_rng"])
    require(tensor_sha(torch,state_tensors(torch,params,optimizer)) == tensor_sha(torch,loaded), "restore did not match state")
    return resume["step"]


def export_result(path, request, model, receipt, adapter_digest):
    # Avoid publishing a private model pathname in a portable adapter receipt.
    config = model.peft_config["default"]
    config.base_model_name_or_path, config.revision = BASE.split("@", 1)
    model.save_pretrained(path/"adapter", safe_serialization=True)
    adapter = path/"adapter"
    readme = adapter/"README.md"
    if readme.exists():
        require(readme.is_file() and not readme.is_symlink(), "unsafe adapter extra")
        readme.unlink()  # Generated documentation, not a trained tensor or receipt.
    require(adapter.is_dir() and not adapter.is_symlink() and
            {p.name for p in adapter.iterdir()} == {"adapter_config.json","adapter_model.safetensors"}, "unexpected adapter roster")
    written = bounded_json(adapter/"adapter_config.json")
    require((written["base_model_name_or_path"], written["revision"]) == tuple(BASE.split("@",1)), "adapter base identity differs")
    entries = []
    for name,limit in (("adapter/adapter_config.json",65536),("adapter/adapter_model.safetensors",MAX_STATE)):
        p = path/name
        require(p.is_file() and not p.is_symlink() and scalar(p.stat().st_size,limit), "invalid adapter output")
        with p.open("rb") as stream:
            os.fsync(stream.fileno())
        entries.append({"name":name,"bytes":p.stat().st_size,"sha256":file_sha(p)})
    sync_dir(adapter)
    result = {"schema":"rusty-training-result/v1","jobId":request["jobId"],
              "producerAttemptId":request["attemptId"],"identity":request["identity"],
              "step":receipt["step"],"baseSha256":BASE_DIGEST,"stateSha256":receipt["stateSha256"],
              "adapterSha256":adapter_digest,"files":entries}
    write_json(path/"result.json",result)
    sync_dir(path)
    return file_sha(path/"result.json")


def emit(protocol, request, event, **value):
    raw = encode({"event":event,"jobId":request["jobId"],"attemptId":request["attemptId"],**value})
    require(len(raw) <= 4096, "oversized worker event")
    while raw:
        n = os.write(protocol,raw)
        require(n > 0,"result pipe closed")
        raw = raw[n:]


def action(control):
    command = control.readline(16)
    require(command in (b"continue\n",b"pause\n",b"stop\n"),"invalid/closed attempt control")
    return command


def run(work, protocol, control, request):
    ident = request["identity"]
    texts = read_corpus(ident["dataset"])
    verify_runtime_and_base(work, ident)
    torch,model,tokenizer,params,frozen = model_and_tokenizer(work)
    # Tokenize every selected row before the first optimizer operation.
    # The explicit step setting selects this prefix; no silent truncation.
    steps = ident["settings"]["steps"]
    batches = [batch(tokenizer,text,torch) for text in texts[:steps]]
    verify_runtime_and_base(work,ident)
    optimizer = torch.optim.AdamW(list(params.values()), lr=LR, weight_decay=0.01, foreach=False, fused=False)
    initial = tensor_sha(torch,params)
    start = restore(work,request,torch,params,optimizer) if request["resume"] is not None else 0
    emit(protocol,request,"started",nextRow=start,identitySha256=hashlib.sha256(encode(ident)).hexdigest(),
         baseSha256=BASE_DIGEST,initialAdapterSha256=initial)
    command = action(control)
    if command == b"stop\n":
        emit(protocol,request,"stopped",step=start)
        return
    require(command == b"continue\n", "pause requires a completed optimizer boundary")
    previous = tensor_sha(torch,params)
    for step in range(start, steps):
        optimizer.zero_grad(set_to_none=True)
        inputs = batches[step]
        loss = model(**inputs).loss
        require(torch.isfinite(loss).item(), "nonfinite loss")
        loss.backward()
        require(all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params.values())
                and any(torch.count_nonzero(p.grad).item() > 0 for p in params.values()), "invalid or missing gradients")
        optimizer.step()
        require(all(torch.isfinite(p).all().item() for p in params.values()), "nonfinite adapter")
        adapter = tensor_sha(torch,params)
        require(adapter != previous, "optimizer did not change adapter")
        previous = adapter
        emit(protocol,request,"step",step=step+1,row=step,loss=float(loss.detach()),
             tokens=int(inputs["input_ids"].numel()),adapterSha256=adapter)
        command = action(control)
        if command == b"stop\n":
            emit(protocol,request,"stopped",step=step+1)
            return
        if command == b"pause\n":
            require(step+1 < steps, "pause requires further reviewed optimizer steps")
            require(tensor_sha(torch,frozen) == BASE_DIGEST, "frozen base changed")
            verify_runtime_and_base(work,ident)
            path = work/"checkpoint"
            receipt = checkpoint(path,request,step+1,torch,params,optimizer)
            sync_dir(work)
            emit(protocol,request,"paused",step=step+1,stateSha256=receipt["stateSha256"],
                 receiptSha256=file_sha(path/"receipt.json"))
            return
    require(tensor_sha(torch,frozen) == BASE_DIGEST, "frozen base changed")
    verify_runtime_and_base(work,ident)
    model.eval()
    path = work/"result"
    receipt = checkpoint(path,request,steps,torch,params,optimizer)
    result_digest = export_result(path,request,model,receipt,previous)
    sync_dir(work)
    emit(protocol,request,"completed",step=steps,stateSha256=receipt["stateSha256"],
         receiptSha256=file_sha(path/"receipt.json"),resultSha256=result_digest,
         adapterSha256=previous,baseSha256=BASE_DIGEST)


def main():
    # Save the typed result pipe and suppress all Python and native library
    # chatter (including potential user text in exceptions). The engine sees
    # only bounded events and categorical failure; no user corpus is logged.
    os.umask(0o077)
    protocol = os.dup(1)
    null = os.open("/dev/null",os.O_WRONLY | os.O_CLOEXEC)
    try:
        os.dup2(null,1)
        os.dup2(null,2)
    finally:
        os.close(null)
    request = None
    try:
        require(sys.argv == [sys.argv[0], "--managed-worker-v1"], "unsupported invocation")
        require_inherited_isolation()
        require(stat.S_ISFIFO(os.fstat(3).st_mode) and fcntl.fcntl(3,fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY,
                "wrong attempt control pipe")
        os.set_inheritable(3,False)
        work = Path.cwd()
        require(not (work/"checkpoint").exists() and not (work/"result").exists(), "attempt outputs already exist")
        request = read_request(work)
        with os.fdopen(3,"rb",buffering=0) as control:
            run(work,protocol,control,request)
        return 0
    except Exception:
        if request is not None:
            try:
                emit(protocol,request,"failed",reason="trainingWorkerRefused")
            except Exception:
                pass
        return 1
    finally:
        os.close(protocol)


if __name__ == "__main__":
    raise SystemExit(main())
