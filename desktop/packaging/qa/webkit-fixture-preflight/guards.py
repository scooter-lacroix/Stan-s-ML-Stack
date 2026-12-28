"""Private review-only guard primitives; no GUI, launch, signal or external access."""
import hashlib
import os
from pathlib import Path
import re

def below(path, root):
    return path == root or root in path.parents

def mounts_readonly(text, roots):
    mounts = {}
    duplicates=set()
    for line in text.splitlines():
        fields = line.split()
        if "-" not in fields or len(fields) < 10:
            return False
        mount = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1),8)), fields[4]))
        if mount in mounts:
            duplicates.add(mount)
        mounts[mount] = set(fields[5].split(","))
    for root in map(Path, roots):
        if any(below(root,p) or below(p,root) for p in duplicates):
            return False  # relevant stacked mounts require exact resolution
        covering = [p for p in mounts if below(root,p)]
        if not covering:
            return False
        top = max(covering,key=lambda p:len(p.parts))
        if "ro" not in mounts[top] or "rw" in mounts[top]:
            return False
        for p, options in mounts.items():
            if below(p,root) and ("ro" not in options or "rw" in options):
                return False
    return True

def executable_mapping_rows(maps, soname):
    rows=[]
    pattern=re.compile(re.escape(soname)+r"(?:\.\d+)*\Z")
    for line in maps.splitlines():
        fields=line.split(maxsplit=5)
        if len(fields)!=6 or "x" not in fields[1]:
            continue
        path=fields[5]
        if path.endswith(" (deleted)") and pattern.fullmatch(Path(path.removesuffix(" (deleted)")).name):
            raise ValueError("deleted library map")
        if not pattern.fullmatch(Path(path).name):
            continue
        if not path.startswith("/"):
            raise ValueError("non-absolute library map")
        major,minor=(int(part,16) for part in fields[3].split(":"))
        rows.append((path,major,minor,int(fields[4])))
    return set(rows)

def exact_executable_map(maps, soname, canonical_path, device, inode):
    try:
        return executable_mapping_rows(maps,soname)=={(str(canonical_path),os.major(device),os.minor(device),inode)}
    except (ValueError,TypeError):
        return False

def verified_bundle_map(maps, soname, path, bundle, expected_digest):
    try:
        canonical=Path(path).resolve(strict=True)
        if not below(canonical,Path(bundle).resolve(strict=True)):
            return False
        with canonical.open("rb") as stream:
            info=os.fstat(stream.fileno())
            digest=hashlib.file_digest(stream,"sha256").hexdigest()
        return digest==expected_digest and exact_executable_map(maps,soname,canonical,info.st_dev,info.st_ino)
    except OSError:
        return False

def valid_child_status(fields,parent,pid,start_before,start_after,exe_matches,nested_pid,nested_mount,ancestry_proved):
    # Fields are sampled only inside an already-qualified private PID namespace.
    # Caller must bind proc reads to the same process lifetime and recheck ancestry.
    try:
        uid=fields["Uid"].split()
        own=parent["Uid"].split()
        ns=list(map(int,fields["NSpid"].split()))
        outer_ns=list(map(int,parent["NSpid"].split()))
        return bool(ancestry_proved and exe_matches and nested_pid and nested_mount and
          int(fields["Pid"])==pid and len(uid)==len(own)==4 and len(set(uid+own))==1 and
          all(v.isdecimal() for v in uid+own) and int(uid[0])>0 and
          start_before==start_after and int(start_before)>0 and
          len(ns)>len(outer_ns) and ns[0]==pid and all(x>0 for x in ns+outer_ns) and
          fields["NoNewPrivs"].strip()=="1" and re.fullmatch(r"0+",fields["CapEff"].strip()) and
          fields["Seccomp"].strip()=="2" and int(fields["Seccomp_filters"])>int(parent["Seccomp_filters"]))
    except (KeyError,ValueError,TypeError,IndexError):
        return False
