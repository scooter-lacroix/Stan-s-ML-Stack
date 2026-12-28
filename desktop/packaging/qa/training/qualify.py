"""Offline qualification only. Real fixed CPU LoRA recipe and process restart.
No user data, no arbitrary paths from a renderer, no unreviewed remote code.
"""
import contextlib
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import selectors
import signal
import socket
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

RECIPE = "smollm2-cpu-lora-qualification/v1"
BASE = "HuggingFaceTB/SmolLM2-135M@28e66ca6931668447a3bac213f23d990ad3b0e2b"
TRAIN = (
    "A maple leaf changes colour in autumn.", "Rain falls onto the quiet garden.",
    "The blue notebook contains a short poem.", "A small train carries passengers north.",
    "The baker makes fresh bread each morning.", "A fox walks beside the river.",
    "A telescope reveals distant stars.", "The library opens after breakfast.",
)
EVAL = ("The orchard contains ripe apples.", "The musician practices a new song.")
STEPS, SEED, MAX_TOKENS = 4, 9012, 128
LR = 0.0001
TOLERANCE = 0.000001
SHA = re.compile(r"[0-9a-f]{64}\Z")

def require(value, label):
    if not value:
        raise RuntimeError(label)

def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def unique_object(pairs):
    result={}
    for k,v in pairs:
        require(k not in result,"duplicate JSON key")
        result[k]=v
    return result

def parse_json(raw, maximum):
    require(len(raw)<=maximum,"JSON exceeds byte limit")
    return json.loads(raw,object_pairs_hook=unique_object,
                      parse_constant=lambda _: (_ for _ in ()).throw(RuntimeError("nonfinite JSON")))

def read_json(path, maximum):
    require(path.is_file() and not path.is_symlink(),"unsafe receipt file")
    with path.open("rb") as f: return parse_json(f.read(maximum+1),maximum)

def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",",":"), allow_nan=False)+"\n").encode()

def write_json(path, value):
    with path.open("xb") as f:
        f.write(encode(value))
        f.flush()
        os.fsync(f.fileno())

def identity(work):
    manifest_path = work / "manifest.json"
    manifest = read_json(manifest_path,1024*1024)
    require(manifest["base"] == BASE, "wrong trained base")
    interpreter={"version":platform.python_version(),"implementation":platform.python_implementation(),
                 "cacheTag":sys.implementation.cache_tag,"soabi":sysconfig.get_config_var("SOABI"),
                 "machine":platform.machine(),"libc":list(platform.libc_ver()),
                 "binarySha256":file_sha(Path(sys.executable).resolve())}
    require(manifest["interpreter"]==interpreter,"worker interpreter differs from reviewed manifest")
    for x in manifest["assets"]:
        p = work / "model" / x["name"]
        require(p.is_file() and not p.is_symlink() and p.stat().st_size == x["size"]
                and file_sha(p) == x["sha256"], "base verification failed")
    for wheel in manifest["wheels"]:
        require(importlib.metadata.version(wheel["package"]) == wheel["version"],
                "installed runtime version differs from reviewed manifest")
    return {"recipe":RECIPE,"base":BASE,"manifestSha256":file_sha(manifest_path),
            "datasetSha256":hashlib.sha256(encode({"train":TRAIN,"eval":EVAL})).hexdigest(),
            "seed":SEED,"steps":STEPS,"maxTokens":MAX_TOKENS,"lr":LR,
            "device":"cpu","rank":8,"alpha":16,"targets":["q_proj","v_proj"],
            "schedule":"constant","batch":1,"gradientAccumulation":1}

def tensor_sha(torch, tensors):
    sha = hashlib.sha256()
    for name,t in sorted(tensors.items()):
        t=t.detach().cpu().contiguous()
        sha.update(encode({"name":name,"shape":list(t.shape),"dtype":str(t.dtype)}))
        sha.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return sha.hexdigest()

def model_and_tokenizer(work):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    base=AutoModelForCausalLM.from_pretrained(work/"model", local_files_only=True,
                                           trust_remote_code=False, use_safetensors=True,
                                           dtype=torch.float32, device_map=None)
    require(base.config.model_type=="llama" and base.config.num_hidden_layers==30
            and base.config.hidden_size==576 and base.config.num_attention_heads==9
            and base.config.num_key_value_heads==3, "unexpected base architecture")
    require(sum(p.numel() for p in base.parameters())==134515008, "wrong trained base parameter count")
    tokenizer=AutoTokenizer.from_pretrained(work/"model", local_files_only=True, trust_remote_code=False)
    model=get_peft_model(base, LoraConfig(r=8,lora_alpha=16,lora_dropout=0,
                                        target_modules=["q_proj","v_proj"],bias="none",
                                        task_type="CAUSAL_LM"))
    trainable={n:p for n,p in model.named_parameters() if p.requires_grad}
    expected={f"base_model.model.model.layers.{i}.self_attn.{target}.lora_{part}.default.weight"
              for i in range(30) for target in ("q_proj","v_proj") for part in ("A","B")}
    require(set(trainable)==expected, "wrong LoRA target roster")
    require(all(p.device.type=="cpu" and p.dtype==torch.float32 for p in model.parameters()),
            "unexpected device or dtype")
    frozen={n:p for n,p in model.named_parameters() if not p.requires_grad}
    require(sum(p.numel() for p in frozen.values())==134515008, "wrong frozen parameter count")
    for n,p in trainable.items():
        expected_shape=(8,576) if ".lora_A." in n else ((576,8) if ".q_proj." in n else (192,8))
        require(tuple(p.shape)==expected_shape, "wrong LoRA tensor shape")
    model.train()
    return torch, model, tokenizer, trainable, frozen

def batch(tokenizer,text,torch):
    tokens=tokenizer(text,return_tensors="pt",add_special_tokens=True,truncation=False)
    ids=tokens["input_ids"]
    require(ids.shape[0]==1 and 2<=ids.shape[1]<=MAX_TOKENS, "example exceeds reviewed context")
    mask=tokens["attention_mask"]
    require(torch.all(mask==1).item(), "unexpected padding in one-example batch")
    return {"input_ids":ids,"attention_mask":mask,"labels":ids.clone()}

def state_tensors(torch,params,optimizer):
    result={"cpu_rng":torch.get_rng_state().clone().contiguous()}
    for name,p in params.items():
        result["adapter::"+name]=p.detach().cpu().clone().contiguous()
        state=optimizer.state[p]
        require(set(state)=={"step","exp_avg","exp_avg_sq"}, "unexpected optimizer state")
        for key in sorted(state):
            result[f"adam::{name}::{key}"]=state[key].detach().cpu().clone().contiguous()
    return result

def save_checkpoint(work, name, identity_value, step, torch, params, optimizer, base_digest):
    from safetensors.torch import save_file
    path=work/name
    path.mkdir(mode=0o700)
    state=state_tensors(torch,params,optimizer)
    save_file(state,str(path/"state.safetensors"))
    with (path/"state.safetensors").open("rb") as fin: os.fsync(fin.fileno())
    info={"identity":identity_value,"step":step,"nextRow":step,"baseSha256":base_digest,
          "stateSha256":file_sha(path/"state.safetensors"),"stateBytes":(path/"state.safetensors").stat().st_size}
    # Receipt is written last. Missing/incomplete receipt is never resumable.
    write_json(path/"receipt.json",info)
    return info

def verify_checkpoint(path, identity_value, step, base_digest):
    require(path.is_dir() and not path.is_symlink(),"unsafe checkpoint directory")
    receipt=read_json(path/"receipt.json",65536)
    require(type(receipt) is dict and set(receipt)=={"identity","step","nextRow","baseSha256","stateSha256","stateBytes"},
            "wrong checkpoint receipt schema")
    require(encode(receipt["identity"])==encode(identity_value) and type(receipt["step"]) is int
            and type(receipt["nextRow"]) is int and receipt["step"]==receipt["nextRow"]==step
            and receipt["baseSha256"]==base_digest and SHA.fullmatch(base_digest)
            and type(receipt["stateSha256"]) is str and SHA.fullmatch(receipt["stateSha256"]),
            "checkpoint identity mismatch")
    state_path=path/"state.safetensors"
    require(state_path.is_file() and not state_path.is_symlink() and type(receipt["stateBytes"]) is int
            and 0<state_path.stat().st_size==receipt["stateBytes"]<=32*1024*1024
            and file_sha(state_path)==receipt["stateSha256"],"checkpoint digest mismatch")
    return receipt

def restore(work, identity_value, torch, params, optimizer, base_digest):
    from safetensors.torch import load_file
    path=work/"paused"
    require({p.name for p in path.iterdir()}=={"receipt.json","state.safetensors"}, "wrong checkpoint roster")
    require(all(p.is_file() and not p.is_symlink() for p in path.iterdir()), "unsafe checkpoint file")
    receipt=verify_checkpoint(path,identity_value,2,base_digest)
    state_path=path/"state.safetensors"
    loaded=load_file(str(state_path),device="cpu")
    expected={"cpu_rng"}
    with torch.no_grad():
        for name,p in params.items():
            k="adapter::"+name
            expected.add(k)
            require(loaded[k].shape==p.shape and loaded[k].dtype==p.dtype
                    and torch.isfinite(loaded[k]).all().item(), "wrong checkpoint adapter")
            p.copy_(loaded[k])
            data={}
            for key in ("step","exp_avg","exp_avg_sq"):
                k=f"adam::{name}::{key}"
                expected.add(k)
                t=loaded[k]
                require(t.dtype==torch.float32 and torch.isfinite(t).all().item(), "invalid optimizer tensor")
                if key=="step":
                    require(t.ndim==0 and t.item()==2, "wrong optimizer step")
                else:
                    require(t.shape==p.shape, "wrong optimizer shape")
                    if key=="exp_avg_sq": require(torch.all(t>=0).item(), "negative optimizer variance")
                data[key]=t.clone()
            optimizer.state[p]=data
    require(set(loaded)==expected, "unexpected checkpoint tensors")
    require(loaded["cpu_rng"].dtype==torch.uint8 and
            loaded["cpu_rng"].shape==torch.get_rng_state().shape, "wrong RNG state")
    torch.set_rng_state(loaded["cpu_rng"])
    require(tensor_sha(torch,state_tensors(torch,params,optimizer))==tensor_sha(torch,loaded),
            "restored optimizer/adapter/RNG mismatch")
    return receipt["nextRow"]

def describe_result(path, ident):
    require(path.is_dir() and not path.is_symlink(),"unsafe result directory")
    adapter=path/"adapter"
    require(adapter.is_dir() and not adapter.is_symlink(),"unsafe adapter directory")
    require({p.name for p in adapter.iterdir()} in (
            {"adapter_config.json","adapter_model.safetensors"},
            {"adapter_config.json","adapter_model.safetensors","README.md"}),"unexpected adapter file roster")
    entries=[]
    for name,maximum in (("holdout.safetensors",64*1024*1024),
                         ("adapter/adapter_config.json",65536),
                         ("adapter/adapter_model.safetensors",32*1024*1024)):
        file=path/name
        require(file.is_file() and not file.is_symlink() and 0<file.stat().st_size<=maximum,
                "unsafe or oversized trained result file")
        entries.append({"name":name,"bytes":file.stat().st_size,"sha256":file_sha(file)})
    return {"identity":ident,"files":entries}

def verify_result(path, ident, claimed):
    receipt=read_json(path/"result.json",65536)
    require(type(claimed) is str and SHA.fullmatch(claimed) and file_sha(path/"result.json")==claimed
            and encode(receipt)==encode(describe_result(path,ident)),"trained result receipt mismatch")

def emit(value):
    print(encode(value).decode().strip(),flush=True)

def worker(work, mode):
    # Suppress library chatter from the typed result pipe. No user text.
    ident=identity(work)
    with contextlib.redirect_stdout(sys.stderr):
        torch,model,tokenizer,params,frozen=model_and_tokenizer(work)
        optimizer=torch.optim.AdamW(list(params.values()),lr=LR,weight_decay=0.01,
                                   foreach=False,fused=False)
        original=tensor_sha(torch,frozen)
        initial=tensor_sha(torch,params)
        start=restore(work,ident,torch,params,optimizer,original) if mode=="resumed" else 0
    emit({"event":"started","mode":mode,"nextRow":start,"identity":ident,
          "baseSha256":original,"initialAdapterSha256":initial})
    for step in range(start,STEPS):
        with contextlib.redirect_stdout(sys.stderr):
            optimizer.zero_grad(set_to_none=True)
            inputs=batch(tokenizer,TRAIN[step],torch)
            loss=model(**inputs).loss
            require(torch.isfinite(loss).item(), "nonfinite training loss")
            loss.backward()
            require(all(p.grad is not None and torch.isfinite(p.grad).all().item()
                        for p in params.values()), "nonfinite or missing gradient")
            require(any(torch.count_nonzero(p.grad).item()>0 for p in params.values()), "no nonzero gradient")
            optimizer.step()
            require(all(torch.isfinite(p).all().item() for p in params.values()), "nonfinite adapter")
            adapter=tensor_sha(torch,params)
            require(adapter!=initial, "adapter did not change")
        emit({"event":"step","mode":mode,"step":step+1,"row":step,"loss":float(loss.detach()),
              "tokens":int(inputs["input_ids"].numel()),"adapterSha256":adapter})
        action=sys.stdin.readline(16)
        require(action in ("continue\n","pause\n","stop\n"), "invalid or closed control pipe")
        if action=="stop\n":
            emit({"event":"stopped","mode":mode,"step":step+1})
            return
        if action=="pause\n":
            require(mode=="paused" and step+1==2, "unexpected pause boundary")
            with contextlib.redirect_stdout(sys.stderr):
                require(tensor_sha(torch,frozen)==original, "frozen base changed")
                receipt=save_checkpoint(work,mode,ident,step+1,torch,params,optimizer,original)
            emit({"event":"paused","mode":mode,"step":step+1,"stateSha256":receipt["stateSha256"]})
            return
    require(mode in ("control","resumed"), "unexpected completion")
    with contextlib.redirect_stdout(sys.stderr):
        require(tensor_sha(torch,frozen)==original, "frozen base changed")
        model.eval()
        with torch.no_grad():
            logits=[]
            for text in EVAL:
                inputs=batch(tokenizer,text,torch)
                output=model(**inputs)
                require(torch.isfinite(output.loss).item(), "nonfinite holdout loss")
                logits.append(output.logits.detach().cpu().contiguous())
        info=save_checkpoint(work,mode,ident,STEPS,torch,params,optimizer,original)
        from safetensors.torch import save_file
        save_file({f"sample-{i}":x for i,x in enumerate(logits)},str(work/mode/"holdout.safetensors"))
        model.save_pretrained(work/mode/"adapter",safe_serialization=True)
        write_json(work/mode/"result.json",describe_result(work/mode,ident))
    emit({"event":"completed","mode":mode,"step":STEPS,"stateSha256":info["stateSha256"],
          "resultSha256":file_sha(work/mode/"result.json"),
          "adapterSha256":tensor_sha(torch,params),"baseSha256":original})


def group_live_members(pgid, leader):
    # Read only process-group metadata from disposable hosted Linux /proc.
    # The direct child remains unreaped, so this group ID cannot be recycled.
    members=[]
    for index,name in enumerate(os.listdir("/proc")):
        require(index<100000,"process census exceeds bound")
        if not name.isdecimal() or int(name)==leader:
            continue
        try:
            with open(f"/proc/{name}/stat","rb") as f: raw=f.read(4096)
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            continue
        after=raw.rsplit(b")",1)[-1].split()
        if len(after)>=3 and int(after[2])==pgid and after[0] not in (b"Z",b"X"):
            members.append(int(name))
    return members

def observe_exit(child):
    # WNOWAIT retains direct child identity through group signaling. Never
    # signal a group if that exact child is already reaped/unobservable.
    require(child.returncode is None and signal.getsignal(signal.SIGCHLD)!=signal.SIG_IGN,
            "cleanup uncertain: leader identity unavailable")
    try:
        info=os.waitid(os.P_PID,child.pid,os.WEXITED|os.WNOHANG|os.WNOWAIT)
        return info if info is not None and info.si_pid==child.pid else None
    except ChildProcessError as error:
        raise RuntimeError("cleanup uncertain: leader identity unavailable") from error

def clean_owned_group(child, timeout=3):
    observe_exit(child)
    require(os.getpgid(child.pid)==child.pid,"cleanup uncertain: wrong process group")
    descendants=[]
    census_error=None
    try: descendants=group_live_members(child.pid,child.pid)
    except Exception as error: census_error=error
    # Signal even on a census error, but never qualify uncertain cleanup.
    try: os.killpg(child.pid,signal.SIGKILL)
    except ProcessLookupError: pass
    deadline=time.monotonic()+timeout
    if census_error is not None:
        child.wait(timeout=timeout)
        raise RuntimeError("cleanup uncertain: group census failed") from census_error
    # Confirm no live same-group descendants and observed direct leader exit
    # while its unreaped identity still reserves the group.
    while True:
        exited=observe_exit(child)
        live=group_live_members(child.pid,child.pid)
        descendants.extend(live)
        if exited is not None and not live:
            break
        require(time.monotonic()<deadline,"cleanup uncertain: owned group did not stop")
        time.sleep(.01)
    child.wait(timeout=max(.01,deadline-time.monotonic()))
    return bool(descendants)

def bounded_worker_result(child, actions, timeout=240, result_limit=32768):
    """Owned QA process only. Bound both pipes and verify group teardown."""
    deadline=time.monotonic()+timeout
    raw=bytearray()
    stderr_count=0
    diagnostic_tail=bytearray()
    failure=None
    try:
        require(len(actions)<=STEPS and all(x in ("continue","pause","stop") for x in actions),"invalid fixture controls")
        child.stdin.write(("".join(x+"\n" for x in actions)).encode())
        child.stdin.close()
        with selectors.DefaultSelector() as monitor:
            monitor.register(child.stdout,selectors.EVENT_READ,"stdout")
            if child.stderr is not None:
                monitor.register(child.stderr,selectors.EVENT_READ,"stderr")
            while monitor.get_map():
                remaining=deadline-time.monotonic()
                require(remaining>0,"owned worker timed out")
                ready=monitor.select(remaining)
                require(ready,"owned worker timed out")
                for key,_ in ready:
                    chunk=os.read(key.fd,4096)
                    if not chunk:
                        monitor.unregister(key.fileobj)
                    elif key.data=="stdout":
                        raw.extend(chunk)
                        require(len(raw)<=result_limit,"worker result exceeded bound")
                    else:
                        stderr_count+=len(chunk)
                        require(stderr_count<=256*1024,"worker diagnostics exceeded bound")
                        diagnostic_tail.extend(chunk)
                        if len(diagnostic_tail)>8192: del diagnostic_tail[:-8192]
        while observe_exit(child) is None:
            require(time.monotonic()<deadline,"owned worker timed out")
            time.sleep(.01)
    except BaseException as error:
        failure=error
    finally:
        try:
            descendants=clean_owned_group(child)
        finally:
            if not child.stdin.closed: child.stdin.close()
            child.stdout.close()
            if child.stderr is not None: child.stderr.close()
    if failure is not None: raise failure
    require(not descendants,"worker left live same-group descendants")
    if child.returncode!=0:
        print(diagnostic_tail.decode("utf-8","replace"),file=sys.stderr)
        raise RuntimeError("worker failed")
    return bytes(raw)

def execute(work,mode,actions):
    # One owned worker process. Fixed finite fixture commands; exact group
    # termination on timeout before reaping direct leader. No automatic retry.
    child=subprocess.Popen([sys.executable,"-I",__file__,"worker",str(work),mode],
                           stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                           start_new_session=True,env={"PATH":"/usr/bin:/bin","LC_ALL":"C.UTF-8",
                               "HOME":str(work/"home"),"HF_HUB_OFFLINE":"1",
                               "TRANSFORMERS_OFFLINE":"1","TOKENIZERS_PARALLELISM":"false",
                               "OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2"})
    raw=bounded_worker_result(child,actions)

    events=[parse_json(x,8192) for x in raw.splitlines()]
    ident=identity(work)
    expected_steps={"control":[1,2,3,4],"paused":[1,2],"resumed":[3,4],"stopped":[1]}[mode]
    require(len(events)==len(expected_steps)+2 and all(type(x) is dict and x.get("mode")==mode for x in events),
            "wrong worker event count/identity")
    first=events[0]
    require(set(first)=={"event","mode","nextRow","identity","baseSha256","initialAdapterSha256"}
            and first["event"]=="started" and type(first["nextRow"]) is int
            and first["nextRow"]==(2 if mode=="resumed" else 0)
            and encode(first["identity"])==encode(ident)
            and all(type(first[k]) is str and SHA.fullmatch(first[k])
                    for k in ("baseSha256","initialAdapterSha256")),
            "wrong worker start/schema/identity")
    steps=events[1:-1]
    for event,step in zip(steps,expected_steps):
        require(set(event)=={"event","mode","step","row","loss","tokens","adapterSha256"}
                and event["event"]=="step" and type(event["step"]) is int and event["step"]==step
                and type(event["row"]) is int and event["row"]==step-1
                and type(event["loss"]) in (float,int) and math.isfinite(event["loss"])
                and type(event["tokens"]) is int and 2<=event["tokens"]<=MAX_TOKENS
                and type(event["adapterSha256"]) is str and SHA.fullmatch(event["adapterSha256"]),
                "missing or invalid optimizer event")
    terminal=events[-1]
    expected_event={"control":"completed","paused":"paused","resumed":"completed","stopped":"stopped"}[mode]
    terminal_keys={"event","mode","step"}
    if mode!="stopped": terminal_keys.add("stateSha256")
    if mode in ("control","resumed"): terminal_keys.update(("adapterSha256","baseSha256","resultSha256"))
    require(set(terminal)==terminal_keys and terminal["event"]==expected_event
            and type(terminal["step"]) is int and terminal["step"]==expected_steps[-1],
            "unexpected terminal event schema/step")
    if mode=="stopped":
        require(not (work/mode).exists(),"stopped worker published output")
    else:
        receipt=verify_checkpoint(work/mode,ident,expected_steps[-1],first["baseSha256"])
        require(terminal["stateSha256"]==receipt["stateSha256"],"terminal checkpoint digest mismatch")
        if mode in ("control","resumed"):
            require(terminal["baseSha256"]==first["baseSha256"] and
                    terminal["adapterSha256"]==steps[-1]["adapterSha256"],"terminal model identity mismatch")
            verify_result(work/mode,ident,terminal["resultSha256"])
    return events

def compare(work,events):
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    from safetensors.torch import load_file
    states={}
    for mode in ("control","paused","resumed"):
        stop_step=2 if mode=="paused" else STEPS
        first=events[mode][0]
        verify_checkpoint(work/mode,first["identity"],stop_step,first["baseSha256"])
        state=load_file(str(work/mode/"state.safetensors"))
        adapter={k.removeprefix("adapter::"):v for k,v in state.items() if k.startswith("adapter::")}
        require(adapter and tensor_sha(torch,adapter)==events[mode][-2]["adapterSha256"],"checkpoint adapter digest differs from step")
        optimizer_steps=[v for k,v in state.items() if k.startswith("adam::") and k.endswith("::step")]
        require(len(optimizer_steps)==len(adapter) and all(v.ndim==0 and v.item()==stop_step for v in optimizer_steps),"checkpoint optimizer step mismatch")
        states[mode]=state
    a,b=states["control"],states["resumed"]
    require(set(a)==set(b),"final state roster mismatch")
    diffs={}
    for k in a:
        require(a[k].shape==b[k].shape and a[k].dtype==b[k].dtype,"state shape mismatch")
        if k=="cpu_rng" or k.endswith("::step"):
            require(torch.equal(a[k],b[k]),"RNG/optimizer position mismatch")
        else:
            d=(a[k]-b[k]).abs().max().item()
            require(math.isfinite(d) and d<=TOLERANCE,"resumed optimizer/adapter divergence")
            diffs[k]=d
    for mode in ("control","resumed"):
        verify_result(work/mode,events[mode][0]["identity"],events[mode][-1]["resultSha256"])
    control=load_file(str(work/"control"/"holdout.safetensors"))
    resumed=load_file(str(work/"resumed"/"holdout.safetensors"))
    require(set(control)==set(resumed),"holdout roster mismatch")
    gap=max((control[k]-resumed[k]).abs().max().item() for k in control)
    require(math.isfinite(gap) and gap<=TOLERANCE,"heldout logits divergence")
    # Deliberate real local reload and generation. Verify trained adapter
    # output matches resumed pre-export model on the same heldout inputs.
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import PeftModel
    base=AutoModelForCausalLM.from_pretrained(work/"model",local_files_only=True,
        trust_remote_code=False,use_safetensors=True,dtype=torch.float32,device_map=None)
    adapter=PeftModel.from_pretrained(base,work/"resumed"/"adapter",local_files_only=True,is_trainable=False)
    tokenizer=AutoTokenizer.from_pretrained(work/"model",local_files_only=True,trust_remote_code=False)
    adapter.eval()
    with torch.no_grad():
        reload_gap=max((adapter(**batch(tokenizer,text,torch)).logits.cpu()-resumed[f"sample-{i}"]).abs().max().item()
                       for i,text in enumerate(EVAL))
        require(math.isfinite(reload_gap) and reload_gap<=TOLERANCE,"adapter reload divergence")
        seed=batch(tokenizer,EVAL[0],torch)
        result=adapter.generate(input_ids=seed["input_ids"],attention_mask=seed["attention_mask"],
                                 do_sample=False,max_new_tokens=3)
        require(result.shape[1]>seed["input_ids"].shape[1],"no real generated token")
    return {"maxStateAbsDifference":max(diffs.values()),"maxHoldoutAbsDifference":gap,
            "reloadedAdapterMaxAbsDifference":reload_gap,
            "generatedTokens":int(result.shape[1]-seed["input_ids"].shape[1]),
            "adapterSha256":file_sha(work/"resumed"/"adapter"/"adapter_model.safetensors")}

def main(work,out):
    require(len(set(TRAIN+EVAL))==len(TRAIN+EVAL),"overlapping fixture split")
    # Verify empty network namespace; this is proof of routing isolation,
    # not a general malicious dependency sandbox.
    require(socket.if_nameindex()==[(1,"lo")], "network namespace exposes non-loopback interface")
    with open("/proc/net/route",encoding="ascii") as routes:
        require(len(routes.readlines())==1,"network namespace has routes")
    events={}
    for mode,actions in (("control",["continue"]*4),("paused",["continue","pause"]),
                         ("resumed",["continue"]*2),("stopped",["stop"])):
        events[mode]=execute(work,mode,actions)
    require(not (work/"stopped").exists(),"stopped worker published output")
    require(len({events[x][0]["baseSha256"] for x in events})==1,"base identity changed")
    for mode in ("paused","resumed"):
        for actual in events[mode][1:-1]:
            expected=events["control"][actual["step"]]
            require(all(actual[k]==expected[k] for k in ("step","row","tokens","adapterSha256")) and
                    abs(actual["loss"]-expected["loss"])<=TOLERANCE,
                    "pause/resume step trace diverged from uninterrupted control")
    require(events["stopped"][1]["adapterSha256"]==events["control"][1]["adapterSha256"],
            "stop path diverged before terminal")
    with contextlib.redirect_stdout(sys.stderr):
        comparison=compare(work,events)
    receipt={"schema":"rusty-training-qualification/v1","identity":identity(work),
             "status":"qualified-fixture-only","commit":read_json(work/"manifest.json",1024*1024)["commit"],
             "events":events,"comparison":comparison,
             "scope":"actual CPU optimizer, checkpoint/resume and local adapter generation on synthetic fixture; not an installed application"}
    write_json(out/"qualification.json",receipt)
    # No dataset text, checkpoint tensor bytes, model or dependency packages uploaded.
    print("Real CPU LoRA fixture qualified; receipt SHA256",file_sha(out/"qualification.json"))

if __name__=="__main__":
    if len(sys.argv)==4 and sys.argv[1]=="worker":
        worker(Path(sys.argv[2]),sys.argv[3])
    elif len(sys.argv)==3:
        try:
            main(Path(sys.argv[1]),Path(sys.argv[2]))
        except Exception as error:
            write_json(Path(sys.argv[2])/"qualification-failure.json",
                       {"schema":"rusty-training-qualification/v1","status":"unqualified",
                        "errorType":type(error).__name__,"scope":"CI fixture only; no training readiness"})
            raise
    else:
        raise SystemExit("invalid qualification invocation")
