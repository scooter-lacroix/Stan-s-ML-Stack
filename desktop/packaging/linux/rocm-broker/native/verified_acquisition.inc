// Included only by the distro broker's native translation unit. No DoInstall,
// FixMissing, implicit package additions, caller-provided method/path or
// package-code execution. Actual host acquisition remains separate from a
// packaged/registered privileged installer.
#include <apt-pkg/acquire.h>
#include <apt-pkg/acquire-item.h>
#include <apt-pkg/hashes.h>
#include <chrono>
#include <charconv>
#include <fstream>
#include <sstream>
#include <sys/sysmacros.h>
#include <dirent.h>
#include <dlfcn.h>
#include <grp.h>
#include <limits>
#include <vector>

namespace verified_acquisition {
constexpr const char *method_sha = "53bf726d938bff90c8ca014ba76eaf21df7592ae5459561b16da937bfdae229e";
constexpr const char *library_sha = "582170c3fcf61a318fec500b962feb7515434d67bc07610b4978f2577896263e";
constexpr const char *method_path = "/usr/lib/apt/methods/http";
constexpr const char *https_path = "/usr/lib/apt/methods/https";
constexpr const char *library_path = "/usr/lib/x86_64-linux-gnu/libapt-pkg.so.6.0.0";
constexpr const char *stock_archives = "/var/cache/apt/archives";
constexpr const char *stage_prefix = "rusty-stack-rocm-stage-";
using StopCheck=int(*)(void*);
enum Result { Rejected=0, BodiesHeld=1, Stopped=2, TransferFailed=3, CleanupUncertain=4 };
struct Fd {
    int fd=-1;
    explicit Fd(int f=-1):fd(f){}
    ~Fd(){if(fd>=0)close(fd);}
    Fd(const Fd&)=delete; Fd& operator=(const Fd&)=delete;
};
bool same_stat(const struct stat &a,const struct stat &b) {
    return a.st_dev==b.st_dev&&a.st_ino==b.st_ino&&a.st_uid==b.st_uid&&a.st_gid==b.st_gid&&
        a.st_mode==b.st_mode&&a.st_nlink==b.st_nlink&&a.st_size==b.st_size&&
        a.st_ctim.tv_sec==b.st_ctim.tv_sec&&a.st_ctim.tv_nsec==b.st_ctim.tv_nsec&&
        a.st_mtim.tv_sec==b.st_mtim.tv_sec&&a.st_mtim.tv_nsec==b.st_mtim.tv_nsec;
}
bool same_directory(const struct stat &a,const struct stat &b){
    // Creating approved files changes directory timestamps and size;
    // ownership, mode, device and inode still must match.
    return S_ISDIR(a.st_mode)&&S_ISDIR(b.st_mode)&&a.st_dev==b.st_dev&&
        a.st_ino==b.st_ino&&a.st_uid==b.st_uid&&a.st_gid==b.st_gid&&a.st_mode==b.st_mode;
}
std::string leaf(unsigned n) {
    return std::string(pins[n].name)+"_"+pins[n].version+"_amd64.deb";
}
bool canceled(StopCheck stop,void *ctx) {return !stop||stop(ctx)!=0;}
std::string hash_fd(int fd,unsigned long long bytes,StopCheck stop,void *ctx) {
    if(lseek(fd,0,SEEK_SET)!=0)return {};
    Hashes h(Hashes::SHA256SUM);
    unsigned char buf[65536];
    auto left=bytes;
    while(left){
        if(canceled(stop,ctx))return {};
        auto count=read(fd,buf,static_cast<size_t>(std::min<unsigned long long>(left,sizeof(buf))));
        if(count<0&&errno==EINTR)continue;
        if(count<=0||!h.Add(buf,static_cast<unsigned long long>(count)))return {};
        left-=static_cast<unsigned long long>(count);
    }
    unsigned char end=0;
    if(read(fd,&end,1)!=0||canceled(stop,ctx))return {};
    return h.GetHashString(Hashes::SHA256SUM).HashValue();
}
struct HeldExecutable {
    fs::path path;
    Fd pin,body;
    struct stat identity{};
    bool valid=false;
    static int reopen(int fd,uid_t owner) {
        struct stat s{};
        if(fd<0||fstat(fd,&s)!=0||!S_ISREG(s.st_mode)||s.st_uid!=owner||
           s.st_nlink!=1||(s.st_mode&06022)!=0||s.st_size<=0||s.st_size>4*1024*1024)return -1;
        return open(("/proc/self/fd/"+std::to_string(fd)).c_str(),O_RDONLY|O_NONBLOCK|O_CLOEXEC);
    }
    HeldExecutable(const fs::path &p,uid_t owner):path(p),
        pin(open(p.c_str(),O_PATH|O_NOFOLLOW|O_CLOEXEC)),body(reopen(pin.fd,owner)){
        struct stat b{};
        valid=body.fd>=0&&fstat(pin.fd,&identity)==0&&fstat(body.fd,&b)==0&&same_stat(identity,b);
    }
    bool current()const{
        struct stat a{},b{};
        return valid&&lstat(path.c_str(),&a)==0&&fstat(body.fd,&b)==0&&same_stat(identity,a)&&same_stat(identity,b);
    }
    bool matches(const char *sha,StopCheck stop,void *ctx,bool executable)const{
        char elf[4]{};
        return current()&&(!executable||(identity.st_mode&0111)!=0)&&
            pread(body.fd,elf,4,0)==4&&std::string(elf,4)=="\x7f""ELF"&&
            hash_fd(body.fd,static_cast<unsigned long long>(identity.st_size),stop,ctx)==sha&&current();
    }
};
bool no_override(const char *name) {
    const auto *item=_config->Tree(name);
    return !item||(item->Child==nullptr&&item->Value.empty());
}
bool acquisition_config_admitted(){
    // The initial exact public HTTPS recipe refuses configured proxy
    // hooks, credentials and per-method policy overrides rather than
    // bypassing them. These can cause executable launches or alter TLS.
    for(const char *key:{"Acquire::http","Acquire::https","Acquire::ProxyAutoDetect",
                         "Acquire::Proxy-Auto-Detect","Acquire::ForceHash","Binary::http",
                         "Binary::https","APT::Keep-Fds","Acquire::AllowUnsizedPackages"}){
        if(!no_override(key))return false;
    }
    for(const char *env:{"http_proxy","HTTP_PROXY","https_proxy","HTTPS_PROXY",
                         "all_proxy","ALL_PROXY","LD_PRELOAD","LD_LIBRARY_PATH","GCONV_PATH"}){
        const auto *v=getenv(env);if(v&&*v)return false;
    }
    if(_config->Find("APT::Sandbox::User")!="_apt"||
       _config->FindB("Debug::NoDropPrivs",false)||
       _config->FindB("Debug::pkgAcqArchive::NoQueue",false)||
       _config->FindDir("Dir::Bin::Methods")!="/usr/lib/apt/methods/"||
       !config_ok("/var/lib/dpkg/status",stock_archives))return false;
    // No private machine credentials are needed for the approved public
    // AMD URL. Refuse any configured auth data without reading it.
    const auto auth=fs::path(_config->FindFile("Dir::Etc::netrc","/etc/apt/auth.conf"));
    const auto parts=fs::path(_config->FindDir("Dir::Etc::netrcparts","/etc/apt/auth.conf.d"));
    if(auth!="/etc/apt/auth.conf"||parts.lexically_normal()!="/etc/apt/auth.conf.d/")return false;
    struct stat m{};
    if(lstat(auth.c_str(),&m)==0){if(!S_ISREG(m.st_mode)||m.st_uid!=0||m.st_size!=0)return false;}
    else if(errno!=ENOENT)return false;
    if(fs::exists(parts)&&(!root_directory(parts.parent_path())||!fs::is_empty(parts)))return false;
    return true;
}
bool https_link_admitted(){
    struct stat m{};
    return root_directory("/usr/lib/apt/methods")&&lstat(https_path,&m)==0&&S_ISLNK(m.st_mode)&&
        m.st_uid==0&&fs::read_symlink(https_path)=="http"&&fs::canonical(https_path)==method_path;
}
// dladdr identifies a symbol's loaded object name, not necessarily the
// inode currently at that pathname. Bind the actual executable mapping
// containing the function address to the held authenticated regular inode.
template<class Integer>
bool number(const std::string &text,int base,Integer &value){
    if(text.empty())return false;
    const auto out=std::from_chars(text.data(),text.data()+text.size(),value,base);
    return out.ec==std::errc{}&&out.ptr==text.data()+text.size();
}
bool mapping_identity(std::istream &maps,std::uintptr_t address,const fs::path &path,const struct stat &held){
    if(!S_ISREG(held.st_mode)||held.st_ino==0||!path.is_absolute())return false;
    std::string line;unsigned rows=0,covering=0;
    while(std::getline(maps,line)){
        if(++rows>8192||line.size()>8192)return false;
        std::istringstream fields(line);
        std::string interval,permissions,offset,device,inode;
        if(!(fields>>interval>>permissions>>offset>>device>>inode))return false;
        const auto dash=interval.find('-');
        std::uintptr_t first=0,last=0;
        if(dash==std::string::npos||!number(interval.substr(0,dash),16,first)||
           !number(interval.substr(dash+1),16,last)||first>=last)return false;
        if(address<first||address>=last)continue;
        // Exactly one unambiguous read-only executable private mapping.
        // No suffix such as " (deleted)", path aliases or inode-zero rows.
        if(++covering!=1||permissions!="r-xp")return false;
        const auto colon=device.find(':');
        unsigned long long dev_major=0,dev_minor=0,mapped_inode=0,file_offset=0;
        if(colon==std::string::npos||!number(device.substr(0,colon),16,dev_major)||
           !number(device.substr(colon+1),16,dev_minor)||!number(inode,10,mapped_inode)||
           !number(offset,16,file_offset)||mapped_inode==0||
           dev_major!=static_cast<unsigned long long>(major(held.st_dev))||
           dev_minor!=static_cast<unsigned long long>(minor(held.st_dev))||
           mapped_inode!=static_cast<unsigned long long>(held.st_ino))return false;
        std::string mapped_path;std::getline(fields,mapped_path);
        const auto start=mapped_path.find_first_not_of(" \t");
        if(start==std::string::npos||mapped_path.substr(start)!=path.string())return false;
    }
    return covering==1&&maps.eof()&&!maps.bad();
}
bool mapped_executable(const void *symbol,const HeldExecutable &library){
    Dl_info info{};
    if(!symbol||!library.current()||dladdr(symbol,&info)==0||!info.dli_fname||
       fs::canonical(info.dli_fname)!=library.path)return false;
    std::ifstream maps("/proc/self/maps");
    return maps&&mapping_identity(maps,reinterpret_cast<std::uintptr_t>(symbol),library.path,library.identity)&&
        library.current();
}
struct NativePins {
    HeldExecutable method{method_path,0};
    HeldExecutable library{library_path,0};
    bool current(StopCheck stop,void *ctx)const{
        const auto *symbol=reinterpret_cast<void*>(&pkgInitConfig);
        return root_file(method_path)&&root_file(library_path)&&https_link_admitted()&&
            mapped_executable(symbol,library)&&method.matches(method_sha,stop,ctx,true)&&
            library.matches(library_sha,stop,ctx,false)&&mapped_executable(symbol,library)&&
            method.current();
    }
};
bool apt_user(uid_t &uid,gid_t &gid){
    struct passwd entry{},*found=nullptr;char buffer[16384];
    if(getpwnam_r("_apt",&entry,buffer,sizeof(buffer),&found)!=0||!found||entry.pw_uid==0||entry.pw_gid==0)return false;
    uid=entry.pw_uid;gid=entry.pw_gid;return true;
}
struct Stage {
    fs::path root,partial;
    std::string native_path;
    Fd parent,dir,sub;
    struct stat identity{},partial_identity{},parent_identity{};
    uid_t owner,writer;
    bool created=false,cleanup_attempted=false,cleanup_ok=false,ready=false;
    Stage(const fs::path &base,uid_t uid,uid_t downloader,gid_t group):owner(uid),writer(downloader){
        const auto canonical=fs::canonical(base);
        if(canonical!=base)return;
        parent.fd=open(base.c_str(),O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
        if(parent.fd<0||fstat(parent.fd,&parent_identity)!=0||!S_ISDIR(parent_identity.st_mode)||
           parent_identity.st_uid!=owner||(parent_identity.st_mode&0022)!=0)return;
        auto pattern=(base/(std::string(stage_prefix)+"XXXXXX")).string();
        std::vector<char> path(pattern.begin(),pattern.end());path.push_back('\0');
        const auto *made=mkdtemp(path.data());if(!made)return;
        root=made;partial=root/"partial";native_path=root.string();created=true;
        dir.fd=openat(parent.fd,root.filename().c_str(),O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
        if(dir.fd<0||fstat(dir.fd,&identity)!=0)return;
        if(fchown(dir.fd,owner,group)!=0)return;
        if(fstat(dir.fd,&identity)!=0)return;
        if(fchmod(dir.fd,0750)!=0)return;
        if(fstat(dir.fd,&identity)!=0)return;
        if(mkdirat(dir.fd,"partial",0700)!=0)return;
        sub.fd=openat(dir.fd,"partial",O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
        if(sub.fd<0||fstat(sub.fd,&partial_identity)!=0)return;
        if(fchown(sub.fd,writer,group)!=0)return;
        if(fstat(sub.fd,&partial_identity)!=0)return;
        if(fchmod(sub.fd,0700)!=0)return;
        if(fstat(sub.fd,&partial_identity)!=0)return;
        ready=current();
    }
    Stage(const Stage&)=delete;Stage&operator=(const Stage&)=delete;
    bool root_current()const{
        struct stat a{},p{},d{};
        return created&&dir.fd>=0&&parent.fd>=0&&
            lstat(root.parent_path().c_str(),&p)==0&&same_directory(parent_identity,p)&&
            fstatat(parent.fd,root.filename().c_str(),&a,AT_SYMLINK_NOFOLLOW)==0&&
            fstat(dir.fd,&d)==0&&same_directory(identity,a)&&same_directory(identity,d);
    }
    bool current()const{
        struct stat b{},s{};
        return root_current()&&sub.fd>=0&&
            fstatat(dir.fd,"partial",&b,AT_SYMLINK_NOFOLLOW)==0&&fstat(sub.fd,&s)==0&&
            same_directory(partial_identity,b)&&same_directory(partial_identity,s);
    }
    static bool clear_known_directory(int fd,bool keep_partial){
        int duplicate=dup(fd);if(duplicate<0)return false;
        DIR *listing=fdopendir(duplicate);if(!listing){close(duplicate);return false;}
        bool ok=true;unsigned entries=0;
        while(true){
            errno=0;auto *entry=readdir(listing);
            if(!entry){if(errno)ok=false;break;}
            std::string name=entry->d_name;
            if(name=="."||name==".."||(keep_partial&&name=="partial"))continue;
            if(++entries>256){ok=false;break;}
            struct stat m{};
            if(fstatat(fd,name.c_str(),&m,AT_SYMLINK_NOFOLLOW)!=0){ok=false;continue;}
            // Never descend into directories or follow a link; only entries
            // inside this newly broker-owned private staging directory.
            if(S_ISDIR(m.st_mode)||unlinkat(fd,name.c_str(),0)!=0)ok=false;
        }
        closedir(listing);return ok;
    }
    bool cleanup(){
        if(cleanup_attempted)return cleanup_ok;
        cleanup_attempted=true;
        if(!created){cleanup_ok=true;return true;}
        if(!root_current())return false; // preserve unmistakably uncertain stage
        if(sub.fd>=0){
            if(!current()||!clear_known_directory(sub.fd,false)||!current()||
               unlinkat(dir.fd,"partial",AT_REMOVEDIR)!=0)return false;
        }else{
            // Setup may have failed before opening its own partial directory.
            // We still own its parent; remove only an empty ordinary direct
            // child. Never descend into an unheld or unverified directory.
            struct stat partial_now{};
            if(fstatat(dir.fd,"partial",&partial_now,AT_SYMLINK_NOFOLLOW)==0){
                if(!S_ISDIR(partial_now.st_mode)||(partial_now.st_uid!=owner&&partial_now.st_uid!=writer)||
                   (partial_now.st_mode&0022)!=0||unlinkat(dir.fd,"partial",AT_REMOVEDIR)!=0)return false;
            }else if(errno!=ENOENT)return false;
        }
        if(!clear_known_directory(dir.fd,false)||!root_current())return false;
        struct stat now{};
        if(fstatat(parent.fd,root.filename().c_str(),&now,AT_SYMLINK_NOFOLLOW)!=0||
           !same_directory(identity,now)||unlinkat(parent.fd,root.filename().c_str(),AT_REMOVEDIR)!=0)return false;
        cleanup_ok=true;return true;
    }
    ~Stage(){if(!cleanup_attempted)cleanup();}
    bool copy_to_owned(unsigned n,StopCheck stop,void *ctx){
        if(n>=std::size(pins)||!current()||canceled(stop,ctx))return false;
        const auto name=leaf(n);
        Fd pin(openat(dir.fd,name.c_str(),O_PATH|O_NOFOLLOW|O_CLOEXEC));struct stat before{},reader{};
        if(pin.fd<0||fstat(pin.fd,&before)!=0||!S_ISREG(before.st_mode)||before.st_nlink!=1||
           (before.st_uid!=owner&&before.st_uid!=writer)||(before.st_mode&06022)!=0||
           before.st_size<0||static_cast<unsigned long long>(before.st_size)!=pins[n].bytes)return false;
        Fd src(open(("/proc/self/fd/"+std::to_string(pin.fd)).c_str(),O_RDONLY|O_NONBLOCK|O_CLOEXEC));
        if(src.fd<0||fstat(src.fd,&reader)!=0||!same_stat(before,reader))return false;
        const auto tmp="custody-copy-"+std::to_string(n);
        Fd dest(openat(dir.fd,tmp.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600));
        if(dest.fd<0)return false;
        Hashes digest(Hashes::SHA256SUM);
        unsigned char buffer[65536];auto remaining=pins[n].bytes;
        while(remaining){
            if(canceled(stop,ctx))return false;
            auto count=read(src.fd,buffer,static_cast<size_t>(std::min<unsigned long long>(remaining,sizeof(buffer))));
            if(count<0&&errno==EINTR)continue;
            if(count<=0||!digest.Add(buffer,static_cast<unsigned long long>(count)))return false;
            ssize_t off=0;
            while(off<count){auto wrote=write(dest.fd,buffer+off,static_cast<size_t>(count-off));
                if(wrote<0&&errno==EINTR)continue;
                if(wrote<=0)return false;
                off+=wrote;
            }
            remaining-=static_cast<unsigned long long>(count);
        }
        struct stat after{},path{},copy{};
        unsigned char too_much=0;
        if(read(src.fd,&too_much,1)!=0||digest.GetHashString(Hashes::SHA256SUM).HashValue()!=pins[n].sha||
           fstat(src.fd,&after)!=0||!same_stat(before,after)||
           fstatat(dir.fd,name.c_str(),&path,AT_SYMLINK_NOFOLLOW)!=0||!same_stat(before,path)||
           !current()||canceled(stop,ctx)||fsync(dest.fd)!=0||fstat(dest.fd,&copy)!=0||
           !S_ISREG(copy.st_mode)||copy.st_uid!=owner||copy.st_nlink!=1||
           (copy.st_mode&0777)!=0600||static_cast<unsigned long long>(copy.st_size)!=pins[n].bytes)return false;
        // A previously _apt-writable inode is NOT the custody inode. This
        // atomic replacement occurs only in our new root-writable stage;
        // an old writer's retained FD cannot change the new root copy.
        if(renameat(dir.fd,tmp.c_str(),dir.fd,name.c_str())!=0)return false;
        struct stat promoted{};
        return fstatat(dir.fd,name.c_str(),&promoted,AT_SYMLINK_NOFOLLOW)==0&&
            promoted.st_dev==copy.st_dev&&promoted.st_ino==copy.st_ino&&promoted.st_uid==owner&&
            promoted.st_nlink==1&&current()&&!canceled(stop,ctx);
    }
};
bool lock_witness(const LockedPlan &plan) {
    const auto admindir=fs::path(_config->FindFile("Dir::State::status")).parent_path();
    return plan.mask!=0&&_system->IsLocked()&&kernel_parent_lock(admindir/"lock-frontend")&&
        kernel_parent_lock(admindir/"lock")&&kernel_parent_lock(fs::path(stock_archives)/"lock");
}
bool exact_queue(pkgAcquire &queue,uint16_t mask,const fs::path &root,bool finished) {
    uint16_t seen=0;
    for(auto i=queue.ItemsBegin();i!=queue.ItemsEnd();++i){
        auto *item=*i;unsigned n=0;
        for(;n<std::size(pins);++n)if(item->DescURI()==pins[n].uri)break;
        if(n==std::size(pins)||(mask&(1u<<n))==0||(seen&(1u<<n))!=0)return false;
        seen|=static_cast<uint16_t>(1u<<n);
        const auto sums=item->GetExpectedHashes();const auto *sha=sums.find("SHA256");
        if(!item->IsTrusted()||item->Local||item->FileSize!=pins[n].bytes||
           sums.FileSize()!=pins[n].bytes||!sha||sha->HashValue()!=pins[n].sha||
           item->DestFile!=(item->Complete?(root/leaf(n)):(root/"partial"/leaf(n))).string())return false;
        if(finished&&(!item->Complete||item->Status!=pkgAcquire::Item::StatDone))return false;
        if(!finished&&item->Complete&&item->Status!=pkgAcquire::Item::StatDone)return false;
    }
    return seen==mask;
}
struct AbortStart {};
struct AcquisitionExit { int code; };
struct Progress final:pkgAcquireStatus{
    StopCheck stop;void *ctx;uint16_t mask;fs::path root;
    std::chrono::steady_clock::time_point end;
    bool unexpected=false,started=false;uint16_t fetched=0,done=0;
    Progress(StopCheck s,void*c,uint16_t m,fs::path p):stop(s),ctx(c),mask(m),root(std::move(p)),
        end(std::chrono::steady_clock::now()+std::chrono::minutes(30)){MorePulses=true;}
    bool MediaChange(std::string,std::string)override{unexpected=true;return false;}
    unsigned identify(const std::string &uri){unsigned n=0;for(;n<std::size(pins);++n)if(uri==pins[n].uri)break;return n;}
    void mark(const std::string &uri,uint16_t &set){const auto n=identify(uri);if(n==std::size(pins)||(mask&(1u<<n))==0||(set&(1u<<n)))unexpected=true;else set|=static_cast<uint16_t>(1u<<n);}
    void Fetch(pkgAcquire::ItemDesc &d)override{mark(d.URI,fetched);}
    void Done(pkgAcquire::ItemDesc &d)override{mark(d.URI,done);}
    void IMSHit(pkgAcquire::ItemDesc &)override{unexpected=true;}
    void Fail(pkgAcquire::ItemDesc &)override{unexpected=true;}
    void Start()override{
        // Exact Noble Run first calls CheckDropPrivsMustBeDisabled, which
        // can silently clear Sandbox::User. It next calls this virtual
        // Start, BEFORE Queue::Startup. Abort HERE, never after bytes.
        if(_config->Find("APT::Sandbox::User")!="_apt"||
           _config->FindB("Debug::NoDropPrivs",false)||
           !_config->FindB("APT::Sandbox::Verify",false)||canceled(stop,ctx)||
           getuid()!=geteuid()||getgid()!=getegid())throw AbortStart{};
        started=true;pkgAcquireStatus::Start();
    }
    bool Pulse(pkgAcquire *owner)override{
        return pkgAcquireStatus::Pulse(owner)&&!unexpected&&!canceled(stop,ctx)&&
            std::chrono::steady_clock::now()<end&&_config->Find("APT::Sandbox::User")=="_apt"&&
            exact_queue(*owner,mask,root,false);
    }
};
struct Acquired {
    std::unique_ptr<Stage> stage;
    uint16_t mask=0;
};
[[maybe_unused]] bool no_owned_children(){
    int status=0;pid_t r=waitpid(-1,&status,WNOHANG);
    // The dedicated native child has no control-reader thread/process and
    // owns only its own helpers. Any unexpected descendant fails this gate.
    return r<0&&errno==ECHILD;
}
} // namespace verified_acquisition

// Validate actual root-owned method and transport config before the Rust
// broker fetches publisher metadata or opens a locked package plan.
extern "C" int rusty_rocm_acquisition_preflight(verified_acquisition::StopCheck stop,void *ctx) noexcept{
#ifdef RUSTY_BROKER_FIXTURE
    (void)stop;(void)ctx;return 0;
#else
    using namespace verified_acquisition;
    try{
        if(attempted||preinitialized||getuid()!=0||geteuid()!=0||canceled(stop,ctx)||
           !init_production()||!acquisition_config_admitted())return 0;
        NativePins native;if(!native.current(stop,ctx))return 0;
        preinitialized=true;return 1;
    }catch(...){return 0;}
#endif
}

// Native ABI never takes a caller path/package list. Source plan must have
// been freshly confirmed by the Rust broker before this private call.
extern "C" int rusty_rocm_plan_acquire(LockedPlan *plan,verified_acquisition::StopCheck stop,void *ctx,
                                     verified_acquisition::Acquired **out) noexcept{
    using namespace verified_acquisition;
    if(out)*out=nullptr;
    if(!out||!plan||!stop||canceled(stop,ctx))return Stopped;
#ifdef RUSTY_BROKER_FIXTURE
    // Ordinary fixture compilation cannot enter the privileged route.
    return Rejected;
#else
    std::unique_ptr<Stage> stage;
    auto fail=[&](int code){
        if(stage&&!no_owned_children()){
            // A possibly live helper must never race stage removal. Preserve
            // this private stage and let the outer owner reap its descendants.
            stage->cleanup_attempted=true;
            return static_cast<int>(CleanupUncertain);
        }
        return stage&&!stage->cleanup()?static_cast<int>(CleanupUncertain):code;
    };
    try{
        if(getuid()!=0||geteuid()!=0||!lock_witness(*plan)||!acquisition_config_admitted())return Rejected;
        NativePins native;if(!native.current(stop,ctx))return Rejected;
        uid_t apt_uid=0;gid_t apt_gid=0;if(!apt_user(apt_uid,apt_gid))return Rejected;
        stage=std::make_unique<Stage>(stock_archives,0,apt_uid,apt_gid);
        if(!stage->ready||!stage->current()||canceled(stop,ctx))return fail(canceled(stop,ctx)?Stopped:Rejected);
        // Stock cache lock remains held. Only this private fresh stage is the
        // native archive destination; no existing system archive is replaced.
        _config->Set("Dir::Cache::Archives",stage->native_path);
        _config->Set("Acquire::Retries","0");
        _config->Set("Acquire::https::AllowRedirect","false");
        _config->Set("Acquire::http::AllowRedirect","false");
        _config->Set("Acquire::https::Verify-Peer","true");
        _config->Set("Acquire::https::Verify-Host","true");
        _config->Set("Acquire::https::Timeout","20");
        _config->Set("Acquire::http::Timeout","20");
        _config->Set("APT::Sandbox::Verify","true");
        bool qualified=false;
        {
            Progress progress(stop,ctx,plan->mask,stage->root);
            pkgAcquire queue(&progress);
            // GetArchives can execute method capability handshake *before*
            // Run. Only the authenticated root-owned method and all exact
            // signed source rows have been admitted above.
            if(!native.current(stop,ctx)||!stage->current()||!lock_witness(*plan)||canceled(stop,ctx))
                throw AcquisitionExit{canceled(stop,ctx)?Stopped:Rejected};
            if(!plan->manager->GetArchives(&queue,plan->cache->GetSourceList(),plan->records.get())||
               _error->PendingError()||!exact_queue(queue,plan->mask,stage->root,false))throw AcquisitionExit{Rejected};
            unsigned long long expected_bytes=0;
            for(unsigned n=0;n<std::size(pins);++n)if(plan->mask&(1u<<n))expected_bytes+=pins[n].bytes;
            if(queue.FetchNeeded()!=expected_bytes||queue.TotalNeeded()!=expected_bytes||
               !native.current(stop,ctx)||!stage->current()||!lock_witness(*plan)||canceled(stop,ctx))
                throw AcquisitionExit{canceled(stop,ctx)?Stopped:Rejected};
            try{
                qualified=queue.Run(100000)==pkgAcquire::Continue&&progress.started&&!progress.unexpected&&
                    progress.fetched==plan->mask&&progress.done==plan->mask&&
                    exact_queue(queue,plan->mask,stage->root,true)&&!_error->PendingError()&&
                    _config->Find("APT::Sandbox::User")=="_apt"&&!canceled(stop,ctx);
            }catch(const AbortStart&){qualified=false;}
        } // actual APT worker queue/children destroyed before stage cleanup or custody
        if(!no_owned_children()){
            stage->cleanup_attempted=true;
            return CleanupUncertain;
        }
        if(!qualified||!native.current(stop,ctx)||!stage->current()||!lock_witness(*plan))
            return fail(canceled(stop,ctx)?Stopped:TransferFailed);
        for(unsigned n=0;n<std::size(pins);++n)if(plan->mask&(1u<<n)){
            if(!stage->copy_to_owned(n,stop,ctx))return fail(canceled(stop,ctx)?Stopped:TransferFailed);
        }
        if(!stage->current()||!lock_witness(*plan)||canceled(stop,ctx))return fail(canceled(stop,ctx)?Stopped:TransferFailed);
        auto receipt=std::make_unique<Acquired>();receipt->mask=plan->mask;receipt->stage=std::move(stage);
        *out=receipt.release();return BodiesHeld;
    }catch(const AcquisitionExit &e){return fail(e.code);}
    catch(...){return fail(canceled(stop,ctx)?Stopped:TransferFailed);}
#endif
}
extern "C" const char *rusty_rocm_acquired_stage(const verified_acquisition::Acquired *result) noexcept{
    try{return result&&result->stage&&result->stage->current()?result->stage->native_path.c_str():nullptr;}catch(...){return nullptr;}
}
extern "C" int rusty_rocm_acquired_close(verified_acquisition::Acquired *result) noexcept{
    if(!result)return 0;
    std::unique_ptr<verified_acquisition::Acquired> owned(result);
    try{return owned->stage&&owned->stage->cleanup()?1:0;}catch(...){return 0;}
}
