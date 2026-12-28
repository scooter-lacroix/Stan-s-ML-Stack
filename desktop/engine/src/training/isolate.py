"""Fixed native worker bootstrap; fail closed before any dependency executes."""
import ctypes
import errno
import hashlib
import json
import os
import pathlib
import re
import socket
import stat
import sys

DENIED = ("socket","socketpair","connect","accept","accept4","bind","listen","sendto","sendmsg",
          "sendmmsg","recvfrom","recvmsg","recvmmsg","getsockname","getpeername","setsockopt",
          "getsockopt","shutdown","io_uring_setup","io_uring_enter","io_uring_register")
PYTHON = pathlib.Path("/usr/bin/python3.12")


def require(value):
    if not value:
        raise RuntimeError("native training isolation unavailable")


def read(path):
    with open(path,"r",encoding="ascii") as stream:
        body = stream.read(1048577)
    require(len(body) <= 1048576)
    return body


def check_namespace(parent_net, mode, work):
    net = os.readlink("/proc/self/ns/net")
    require(re.fullmatch(r"net:\[[0-9]+\]", parent_net) and net != parent_net)
    require(os.getuid() == os.geteuid() != 0 and os.getgid() == os.getegid())
    status = dict((k,v.strip()) for k,_,v in (line.partition(":") for line in read("/proc/self/status").splitlines()))
    # Map the actual current unprivileged user; no effective/permitted/
    # ambient/inheritable capabilities over the namespace during the worker.
    require(all(int(status[k],16)==0 for k in ("CapInh","CapPrm","CapEff","CapAmb")))
    require(read("/proc/self/uid_map").split()==[str(os.getuid()),str(os.getuid()),"1"])
    devices = read("/proc/net/dev").splitlines()
    require(len(devices)>=3 and devices[0].startswith("Inter-") and devices[1].startswith(" face |")
            and [line.split(":")[0].strip() for line in devices[2:] if ":" in line]==["lo"])
    # Main-table header is absent when the fresh namespace has no main FIB.
    # Require the all-table proc inventories too; successful bounded reads,
    # not access-denied files or a failed network request alone.
    route = read("/proc/net/route")
    require(route=="" or (len(route.splitlines())==1 and route.startswith("Iface")))
    require(read("/proc/net/fib_trie")=="" and
            re.fullmatch(r"Basic info: size of leaf: [0-9]+ bytes, size of tnode: [0-9]+ bytes\.\n",
                         read("/proc/net/fib_triestat")))
    require(read("/proc/net/if_inet6")=="")
    v6 = [line.split() for line in read("/proc/net/ipv6_route").splitlines()]
    require(len(v6)==2 and all(len(row)==10 and row[0]==row[2]==row[4]=="0"*32 and
            row[1]==row[3]=="00" and row[5]=="ffffffff" and int(row[8],16)==0x00200200 and
            row[9]=="lo" for row in v6))
    require(all(len(read("/proc/net/"+k).splitlines())==1 for k in ("tcp","tcp6","udp","udp6","raw","raw6","unix")))
    descriptors = {}
    expected_fds = {0,1,2,3} if mode=="worker" else {0,1,2}
    for name in os.listdir("/proc/self/fd"):
        try:
            meta = os.fstat(int(name))
        except OSError as error:
            require(error.errno==errno.EBADF and int(name) not in expected_fds)
            continue
        require(not stat.S_ISSOCK(meta.st_mode))
        descriptors[int(name)] = stat.S_IFMT(meta.st_mode)
    require(set(descriptors)==expected_fds)
    require(descriptors[1]==descriptors[2]==stat.S_IFIFO)
    require(descriptors[0]==(stat.S_IFREG if mode=="worker" else stat.S_IFCHR))
    if mode=="worker":
        require(descriptors[3]==stat.S_IFIFO)
    expected_env = {"PATH":"/usr/bin:/bin","LC_ALL":"C.UTF-8","HOME":str(work/"home"),
        "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","TOKENIZERS_PARALLELISM":"false",
        "OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2","TORCHINDUCTOR_CACHE_DIR":str(work/"inductor-cache")}
    require(dict(os.environ)==expected_env)
    for family,address in ((socket.AF_INET,("192.0.2.1",443)),(socket.AF_INET6,("2001:db8::1",443,0,0))):
        try:
            with socket.socket(family,socket.SOCK_STREAM) as s:
                s.settimeout(1)
                result=s.connect_ex(address)
        except OSError as error:
            require(family==socket.AF_INET6 and error.errno==errno.EAFNOSUPPORT)
        else:
            require(result==errno.ENETUNREACH or (family==socket.AF_INET6 and result==errno.EADDRNOTAVAIL))
    require(os.readlink("/proc/self/ns/net")==net)
    return net


def filter_count():
    lines=[line.split(":",1)[1].strip() for line in read("/proc/self/status").splitlines() if line.startswith("Seccomp_filters:")]
    require(len(lines)==1 and lines[0].isdigit())
    return int(lines[0])


def install_filter():
    before = filter_count()
    libc=ctypes.CDLL(None,use_errno=True)
    # Scope to this child tree; never modify system/global sandbox settings.
    require(libc.prctl(38,1,0,0,0)==0)  # PR_SET_NO_NEW_PRIVS
    sec=ctypes.CDLL("libseccomp.so.2",use_errno=True)
    sec.seccomp_init.argtypes=[ctypes.c_uint32];sec.seccomp_init.restype=ctypes.c_void_p
    sec.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p];sec.seccomp_syscall_resolve_name.restype=ctypes.c_int
    sec.seccomp_rule_add.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint];sec.seccomp_rule_add.restype=ctypes.c_int
    sec.seccomp_load.argtypes=[ctypes.c_void_p];sec.seccomp_load.restype=ctypes.c_int
    sec.seccomp_release.argtypes=[ctypes.c_void_p];sec.seccomp_release.restype=None
    numbers={name:sec.seccomp_syscall_resolve_name(name.encode("ascii")) for name in DENIED}
    require(all(n>=0 for n in numbers.values()) and len(set(numbers.values()))==len(numbers))
    ctx=sec.seccomp_init(0x7fff0000)
    require(bool(ctx))
    try:
        for n in numbers.values():
            require(sec.seccomp_rule_add(ctx,0x00050000|errno.EACCES,n,0)==0)
        require(sec.seccomp_load(ctx)==0)
    finally:
        sec.seccomp_release(ctx)
    require(filter_count()==before+1)
    for family in (socket.AF_UNIX,socket.AF_INET,socket.AF_INET6):
        try:
            candidate=socket.socket(family,socket.SOCK_STREAM)
        except OSError as error:
            require(error.errno==errno.EACCES)
        else:
            candidate.close()
            require(False)
    try:
        pair=socket.socketpair()
    except OSError as error:
        require(error.errno==errno.EACCES)
    else:
        for s in pair:s.close()
        require(False)
    libc.syscall.restype=ctypes.c_long
    for name in ("io_uring_setup","io_uring_enter","io_uring_register"):
        ctypes.set_errno(0)
        result=libc.syscall(ctypes.c_long(numbers[name]),*(ctypes.c_ulong(0) for _ in range(6)))
        require(result==-1 and ctypes.get_errno()==errno.EACCES)


def main():
    require(len(sys.argv)==3 and sys.flags.isolated==1 and sys.flags.no_site==1 and sys.version_info[:2]==(3,12))
    mode,parent_net=sys.argv[1:]
    require(mode in ("preflight","venv","install","check","worker"))
    work=pathlib.Path.cwd()
    require(pathlib.Path(sys.executable).resolve()==PYTHON.resolve() and PYTHON.is_file() and not PYTHON.is_symlink())
    net=check_namespace(parent_net,mode,work)
    install_filter()
    require(os.readlink("/proc/self/ns/net")==net)
    if mode=="preflight":
        return
    if mode=="venv":
        argv=[str(PYTHON),"-I","-m","venv","venv"]
    else:
        python=work/"venv/bin/python"
        require(python.is_file() and python.resolve()==PYTHON.resolve())
        if mode=="install":
            argv=[str(python),"-I","-m","pip","--isolated","--disable-pip-version-check","install",
                  "--no-index","--no-cache-dir","--only-binary=:all:","--find-links","wheels",
                  "--require-hashes","-r","requirements.lock"]
        elif mode=="check":
            argv=[str(python),"-I","-m","pip","check"]
        else:
            argv=[str(python),"-I","worker.py","--managed-worker-v1"]
    os.execv(argv[0],argv)


if __name__=="__main__":
    try:
        main()
    except Exception:
        # Only a category is emitted; native controller never surfaces the
        # subprocess's private path details or corpus.
        raise SystemExit(1)
