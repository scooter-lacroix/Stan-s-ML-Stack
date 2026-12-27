// Narrow native libapt admission object. This layer cannot execute an install:
// retains real package-manager locks and the exact planned acquisition set.
// The fixture configuration is compiled only into the nonprivileged test build.
#include <apt-pkg/cachefile.h>
#include <apt-pkg/configuration.h>
#include <apt-pkg/depcache.h>
#include <apt-pkg/error.h>
#include <apt-pkg/fileutl.h>
#include <apt-pkg/init.h>
#include <apt-pkg/indexfile.h>
#include <apt-pkg/packagemanager.h>
#include <apt-pkg/pkgrecords.h>
#include <apt-pkg/pkgsystem.h>
#include <apt-pkg/sourcelist.h>
#include <cstdint>
#include <cerrno>
#include <pwd.h>
#include <fcntl.h>
#include <sys/wait.h>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace fs=std::filesystem;
struct Pin{const char *name,*version,*uri,*sha; unsigned long long bytes;};
#include "pins.inc"
using RecordCheck=int (*)(void*,unsigned,const char*,size_t);
using SnapshotCheck=int (*)(void*);
struct ArchiveLock {
    int fd=-1;
    ArchiveLock()=default;
    ArchiveLock(const ArchiveLock&)=delete;
    ArchiveLock& operator=(const ArchiveLock&)=delete;
    ~ArchiveLock(){if(fd>=0)close(fd);}
};
struct SystemLock {
    bool held=false;
    ~SystemLock(){if(held)_system->UnLock(true);}
};
struct LockedPlan {
    SystemLock outer;
    std::unique_ptr<pkgCacheFile> cache;
    ArchiveLock archive;
    std::unique_ptr<pkgRecords> records;
    std::unique_ptr<pkgPackageManager> manager;
    uint16_t mask=0;
};

static bool config_ok(const fs::path &status,const fs::path &archives) {
    return _config->FindFile("Dir::State::status")==status.string()
        &&fs::canonical(_config->FindDir("Dir::Cache::Archives"))==archives
        &&!_config->FindB("Debug::NoLocking",false)
        &&_config->FindB("pkgCacheFile::Generate",true)
        &&!_config->FindB("Debug::pkgAcqArchive::NoQueue",false)
        &&_config->Find("APT::Solver","internal")=="internal"
        &&!_config->FindB("APT::Get::AllowUnauthenticated",false)
        &&!_config->FindB("Acquire::AllowInsecureRepositories",false)
        &&!_config->FindB("Acquire::AllowWeakRepositories",false)
        &&!_config->FindB("Acquire::AllowDowngradeToInsecureRepositories",false);
}
static bool root_directory(const fs::path &dir){
    if(!dir.is_absolute()||fs::canonical(dir)!=dir)return false;
    for(auto current=dir;;current=current.parent_path()){
        struct stat m{};
        if(lstat(current.c_str(),&m)!=0||!S_ISDIR(m.st_mode)||m.st_uid!=0||(m.st_mode&0022)!=0)return false;
        if(current==current.root_path())break;
    }
    return true;
}
static bool root_file(const fs::path &path,bool optional=false){
    if(!root_directory(path.parent_path()))return false;
    struct stat link{};
    if(lstat(path.c_str(),&link)!=0)return optional&&errno==ENOENT;
    if(link.st_uid!=0)return false;
    const auto target=fs::canonical(path);
    struct stat m{};
    return root_directory(target.parent_path())&&lstat(target.c_str(),&m)==0&&
        S_ISREG(m.st_mode)&&m.st_uid==0&&(m.st_mode&0022)==0;
}
static bool root_lock_path(const fs::path &path){
    if(!root_directory(path.parent_path()))return false;
    struct stat m{};
    if(lstat(path.c_str(),&m)!=0)return errno==ENOENT;
    return S_ISREG(m.st_mode)&&m.st_uid==0&&(m.st_mode&0022)==0;
}
static bool root_apt_config_tree(){
    if(!root_directory("/etc/apt"))return false;
    size_t count=0;
    for(const auto &entry:fs::recursive_directory_iterator("/etc/apt")){
        if(++count>4096)return false;
        const auto path=entry.path();
        if(entry.is_symlink()){
            if(!root_file(path))return false; // no linked directories
        }else if(entry.is_directory()){
            if(!root_directory(path))return false;
        }else if(!root_file(path))return false;
    }
    return true;
}
static bool trusted_exec(const fs::path &path,bool optional=false){
    struct stat m{};
    if(stat(path.c_str(),&m)!=0)return optional&&errno==ENOENT;
    if(!S_ISREG(m.st_mode)||(m.st_mode&0111)==0)return false;
#ifdef RUSTY_BROKER_FIXTURE
    // Fixture host's actual tools are present with sandbox-mapped ownership.
    // Never permit the executable PATH itself to differ.
    return fs::canonical(path).parent_path()=="/usr/bin";
#else
    return root_file(path)&&fs::canonical(path).parent_path()=="/usr/bin";
#endif
}
static bool native_executables_admitted(){
    // Actual libapt cache construction invokes dpkg --print-foreign-
    // architectures. GetDpkgExecutable uses the raw setting (execvp), and
    // DpkgChrootDirectory/DPkg::Path/options influence that subprocess.
    auto raw=_config->Find("Dir::Bin::dpkg","/usr/bin/dpkg");
    if(raw!="/usr/bin/dpkg"||fs::canonical(raw)!=raw||!trusted_exec(raw))return false;
    auto chroot=_config->Find("DPkg::Chroot-Directory","");
    auto path=_config->Find("DPkg::Path","");
    if((!chroot.empty()&&chroot!="/")||(!path.empty()&&path!="/usr/bin"&&path!="/usr/sbin:/usr/bin:/sbin:/bin")||
       !_config->FindVector("DPkg::Options").empty())return false;
    // The official Noble library uses built-in decompression where available,
    // otherwise its stock compressor executables from our fixed /usr/bin PATH.
    // APT::Compressor is an extensible executable+argument table, so no
    // externally configured entry is within this initial admission protocol.
    // The actual stock Noble default includes the sbin dirs. For this
    // read-only architecture/acquisition admission, narrow the validated
    // process-local dpkg PATH to the fixed directory; do not alter host config.
    _config->Set("DPkg::Path","/usr/bin");
    if(_config->ExistsAny("APT::Compressor"))return false;
    // APT GetArchives calls QueueName/GetConfig which executes the configured
    // transport method for capabilities before Run. This source-only
    // admission will not invoke it, and rejects custom method launch policy
    // rather than passing it to any future acquisition.
    if(_config->FindDir("Dir::Bin::Methods")!="/usr/lib/apt/methods/")return false;
    const auto *methods=_config->Tree("Dir::Bin::Methods");
    if(methods&&methods->Child!=nullptr)return false;

    const std::pair<const char*,const char*> standard[]={
        {"gzip","/bin/gzip"},{"bzip2","/bin/bzip2"},{"xz","/usr/bin/xz"},
        {"lz4","/usr/bin/lz4"},{"zstd","/usr/bin/zstd"},{"lzma","/usr/bin/lzma"}
    };
    for(const auto &[name,legacy]:standard){
        const auto default_path=std::string("/usr/bin/")+name;
        const auto configured=_config->Find(std::string("Dir::Bin::")+name,"");
        if(!configured.empty()&&configured!=default_path&&configured!=legacy)return false;
        if(!trusted_exec(default_path,true))return false;
    }
    return true;
}
static bool init_fixed_path(){
#ifndef RUSTY_BROKER_FIXTURE
    if(!root_directory("/usr/bin"))return false;
#endif
    return fs::canonical("/usr/bin")=="/usr/bin"&&setenv("PATH","/usr/bin",1)==0;
}
[[maybe_unused]] static bool init_production(){
    if(getuid()!=0||geteuid()!=0||getenv("PKEXEC_UID")==nullptr||
       getenv("APT_CONFIG")!=nullptr||getenv("DPKG_ROOT")!=nullptr||getenv("DPKG_ADMINDIR")!=nullptr)return false;
    // Ownership before invoking root libapt or taking/creating ANY lock.
    if(!root_apt_config_tree()||!root_directory("/var/lib/dpkg")||
       !root_file("/var/lib/dpkg/status")||!root_lock_path("/var/lib/dpkg/lock")||
       !root_lock_path("/var/lib/dpkg/lock-frontend")||!root_directory("/var/lib/apt/lists")||
       !root_file("/var/lib/apt/extended_states",true)||!root_directory("/var/cache/apt/archives")||
       !root_lock_path("/var/cache/apt/archives/lock"))return false;
    // Root helper entry checks fixed executable/action provenance and local
    // OS eligibility first. Use actual configured native APT, refuse alternate
    // roots/unsafe security switches; no persistent policy changes.
    if(!init_fixed_path()||!pkgInitConfig(*_config)||!native_executables_admitted())return false;
    if(_config->FindDir("Dir")!="/"||_config->FindDir("RootDir","/")!="/"||
       fs::canonical(_config->FindDir("Dir::Etc"))!="/etc/apt"||
       fs::canonical(_config->FindDir("Dir::State::Lists"))!="/var/lib/apt/lists"||
       _config->FindFile("Dir::State::extended_states")!="/var/lib/apt/extended_states"||
       _config->FindFile("Dir::Etc::sourcelist")!="/etc/apt/sources.list"||
       _config->FindDir("Dir::Etc::sourceparts")!="/etc/apt/sources.list.d/"||
       _config->FindFile("Dir::Etc::preferences")!="/etc/apt/preferences"||
       _config->FindDir("Dir::Etc::preferencesparts")!="/etc/apt/preferences.d/")return false;
    // External root scripts, solver options and APT-configurable helper
    // overrides are not part of this admission-only recipe.
    for(const char *key:{"DPkg::Pre-Invoke","DPkg::Post-Invoke","DPkg::Pre-Install-Pkgs",
                         "APT::Install::Pre-Invoke","DPkg::Options"}){
        if(!_config->FindVector(key).empty())return false;
    }
    if(_config->Find("APT::Architecture")!="amd64")return false;
    if(!config_ok("/var/lib/dpkg/status","/var/cache/apt/archives"))return false;
    _config->Set("Dir::Cache::pkgcache","");
    _config->Set("Dir::Cache::srcpkgcache","");
    _config->Set("APT::Install-Recommends","false");
    _config->Set("APT::Install-Suggests","false");
    _config->Set("DPkg::Lock::Timeout","0");
    if(!pkgInitSystem(*_config,_system)||!native_executables_admitted())return false;
    return config_ok("/var/lib/dpkg/status","/var/cache/apt/archives");
}
#ifdef RUSTY_BROKER_FIXTURE
static bool init_fixture(){
    const auto dir=fs::current_path();
    if(getuid()==0||geteuid()!=getuid()||fs::canonical(dir)!=dir||
       !fs::is_regular_file(dir/"FIXTURE_NOT_SYSTEM"))return false;
    _config->Set("Dir","/");
    _config->Set("RootDir","/");
    _config->Set("Dir::Etc",dir.string()+"/");
    _config->Set("Dir::Etc::main",(dir/"absent.conf").string());
    _config->Set("Dir::Etc::parts",(dir/"parts").string());
    _config->Set("Dir::Etc::sourcelist",(dir/"sources.list").string());
    _config->Set("Dir::Etc::sourceparts",(dir/"sources.d").string());
    _config->Set("Dir::Etc::preferences",(dir/"absent.pref").string());
    _config->Set("Dir::Etc::preferencesparts",(dir/"preferences.d").string());
    _config->Set("Dir::State",dir.string()+"/");
    _config->Set("Dir::State::status",(dir/"status").string());
    _config->Set("Dir::State::lists",(dir/"lists").string());
    _config->Set("Dir::State::extended_states",(dir/"extended_states").string());
    _config->Set("Dir::Cache",(dir/"cache").string());
    _config->Set("Dir::Cache::archives",(dir/"cache/archives").string());
    _config->Set("Dir::Cache::pkgcache","");
    _config->Set("Dir::Cache::srcpkgcache","");
    _config->Set("Dir::Log",(dir/"log").string());
    _config->Set("Dir::Log::solver",(dir/"log/solver.edsp").string());
    _config->Set("Dir::Log::planner",(dir/"log/planner.eipp").string());
    _config->Set("APT::Solver","internal");
    _config->Set("APT::Architecture","amd64");
    _config->Set("APT::Install-Recommends","false");
    _config->Set("APT::Install-Suggests","false");
    _config->Set("Acquire::Languages","none");
    _config->Set("Debug::NoLocking","false");
    _config->Set("pkgCacheFile::Generate","true");
    _config->Set("DPkg::Lock::Timeout","0");
    return init_fixed_path()&&pkgInitConfig(*_config)&&native_executables_admitted()&&pkgInitSystem(*_config,_system)&&native_executables_admitted()&&config_ok(dir/"status",dir/"cache/archives");
}
#endif
// APT GetLock returns dup(0) with a warning on EROFS. Checking its
// internal lock count alone would accept a non-lock. A separate process asks
// the kernel for the exact expected parent's write lock on the actual inode.
static bool kernel_parent_lock(const fs::path &path){
    const auto name=path.string();
    const auto parent=getpid();
    const auto child=fork();
    if(child<0)return false;
    if(child==0){
        int fd=open(name.c_str(),O_RDWR|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK);
        if(fd<0)_exit(1);
        struct stat m{};
        if(fstat(fd,&m)!=0||!S_ISREG(m.st_mode))_exit(2);
        struct flock lock{};
        lock.l_type=F_WRLCK;lock.l_whence=SEEK_SET;
        if(fcntl(fd,F_GETLK,&lock)!=0||lock.l_type!=F_WRLCK||lock.l_pid!=parent)_exit(3);
        _exit(0);
    }
    int status=0;pid_t got;
    do{got=waitpid(child,&status,0);}while(got<0&&errno==EINTR);
    return got==child&&WIFEXITED(status)&&WEXITSTATUS(status)==0;
}
static bool private_partial_directory(const fs::path &partial){
    struct stat m{};
    if(fs::canonical(partial)!=partial||lstat(partial.c_str(),&m)!=0||
       !S_ISDIR(m.st_mode)||(m.st_mode&0022)!=0)return false;
#ifdef RUSTY_BROKER_FIXTURE
    return m.st_uid==getuid();
#else
    if(m.st_uid==0)return true;
    struct passwd entry{},*found=nullptr;char buffer[16384];
    return getpwnam_r("_apt",&entry,buffer,sizeof(buffer),&found)==0&&found&&m.st_uid==entry.pw_uid;
#endif
}
static bool absent_cache_leaf(const fs::path &path){
    struct stat m{};
    return lstat(path.c_str(),&m)!=0&&errno==ENOENT;
}
static std::unique_ptr<LockedPlan> create(RecordCheck check,SnapshotCheck snapshot,void *ctx) {
    if(!check||!snapshot||std::string(pkgVersion)!="2.8.4"||std::string(pkgLibVersion)!="6.0.0")return {};
    auto result=std::make_unique<LockedPlan>();
    // Capture raw dpkg status and extended-state bytes under the real
    // frontend/inner locks BEFORE libapt loads its in-memory status/cache.
    // Fresh Open takes its normal nested libapt lock count; the outer RAII
    // guard releases the final count only after cache/acquire destruction.
    result->outer.held=_system->Lock(nullptr);
    if(!result->outer.held||!_system->IsLocked()||_error->PendingError())return {};
    const auto admindir=fs::path(_config->FindFile("Dir::State::status")).parent_path();
    if(!kernel_parent_lock(admindir/"lock-frontend")||!kernel_parent_lock(admindir/"lock")||snapshot(ctx)!=1)return {};
    // No GetPkgCache before a fresh locked Open; config explicitly requires
    // Generate=true and no no-lock override.
    result->cache=std::make_unique<pkgCacheFile>();
    if(!result->cache->Open(nullptr,true)||!_system->IsLocked()||_error->PendingError())return {};
    if(!kernel_parent_lock(admindir/"lock-frontend")||!kernel_parent_lock(admindir/"lock"))return {};

    auto *pc=result->cache->GetPkgCache();auto *dc=result->cache->GetDepCache();
    if(!pc||!dc||dc->BrokenCount()!=0)return {};
    result->records=std::make_unique<pkgRecords>(*pc);
    if(_error->PendingError())return {};
    std::map<unsigned int,unsigned short> flags;
    for(auto i=pc->PkgBegin();!i.end();++i)flags.emplace(i->ID,(*dc)[i].Flags);
    std::map<std::string,const Pin*> expected;
    for(unsigned n=0;n<std::size(pins);++n) {
        const auto &pin=pins[n];
        auto p=pc->FindPkg(pin.name,"amd64");
        if(p.end())return {};
        if(!p.CurrentVer().end()) {
            if(p->CurrentState!=pkgCache::State::Installed||std::string(p.CurrentVer().VerStr())!=pin.version)return {};
            continue; // preserve recorded auto/manual status; never re-mark
        }
        auto v=p.VersionList();
        for(;!v.end()&&std::string(v.VerStr())!=pin.version;++v){}
        if(v.end())return {};
        size_t records=0;
        for(auto f=v.FileList();!f.end();++f) {
            const auto pkgfile=f.File();
            pkgIndexFile *index=nullptr;
            if(pkgfile.end()||pkgfile.Flagged(pkgCache::Flag::NotSource)||
               pkgfile.Flagged(pkgCache::Flag::LocalSource)||
               !result->cache->GetSourceList()->FindIndex(pkgfile,index)||!index||
               !index->IsTrusted())return {};
            auto &rec=result->records->Lookup(f);
            // Verify the native source URI BEFORE any acquisition item can
            // queue and spawn a method. Every file record, not just a preferred
            // one, must agree; no download from alternate schemes or mirrors.
            const auto hashes=rec.Hashes();const auto *sha=hashes.find("SHA256");
            if(rec.FileName().empty()||index->ArchiveURI(rec.FileName())!=pin.uri||
               !sha||sha->HashValue()!=pin.sha||hashes.FileSize()!=pin.bytes||
               v->Size!=pin.bytes)return {};

            const char *start=nullptr,*stop=nullptr;
            rec.GetRec(start,stop);
            if(!start||!stop||stop<=start||static_cast<size_t>(stop-start)>256*1024||
               check(ctx,n,start,static_cast<size_t>(stop-start))!=1)return {};
            ++records;
        }
        if(records==0||_error->PendingError())return {};
        dc->SetCandidateVersion(v);
        if(!dc->MarkInstall(p,true,0,true,false))return {};
        dc->MarkProtected(p);
        result->mask|=static_cast<uint16_t>(1u<<n);
        expected.emplace(pin.name,&pin);
    }
    // MarkInstall's actual libapt auto-dependency resolution must already be
    // exact. Do not invoke an external repair solver or its logging/hooks.
    if(expected.empty()||_error->PendingError()||dc->BrokenCount()!=0||
       dc->DelCount()!=0||dc->InstCount()!=expected.size())return {};
    std::set<std::string> seen;
    for(auto p=pc->PkgBegin();!p.end();++p) {
        auto &state=(*dc)[p];
        if(state.Delete()||state.ReInstall()||state.Downgrade())return {};
        if(!state.Install()){
            if(!p.CurrentVer().end()&&state.Flags!=flags.at(p->ID))return {};
            continue;
        }
        auto i=expected.find(p.Name());auto v=state.InstVerIter(*pc);
        if(i==expected.end()||!state.NewInstall()||v.end()||
           std::string(p.Arch())!="amd64"||std::string(v.VerStr())!=i->second->version||
           !seen.insert(p.Name()).second)return {};
    }
    if(seen.size()!=expected.size())return {};
    result->manager.reset(_system->CreatePM(dc));
    if(!result->manager)return {};
    // Retain actual stock archive lock (without GetLock housekeeping).
    const auto archives=fs::canonical(_config->FindDir("Dir::Cache::Archives"));
    const auto partial=archives/"partial";
    if(!private_partial_directory(partial))return {};
    result->archive.fd=::GetLock((archives/"lock").string());
    if(result->archive.fd<0||!kernel_parent_lock(archives/"lock"))return {};
    for(const auto &[name,pin]:expected){
        const std::string leaf=name+"_"+pin->version+"_amd64.deb";
        if(!absent_cache_leaf(archives/leaf)||!absent_cache_leaf(partial/leaf))return {};
    }
    if(!_system->IsLocked()||!kernel_parent_lock(admindir/"lock-frontend")||
       !kernel_parent_lock(admindir/"lock")||!kernel_parent_lock(archives/"lock"))return {};
    // No pkgAcquire instance or GetArchives: source rows and native PM
    // selection have been verified, but method execution/capability handshake,
    // queued acquisition, actual byte transfer and DoInstall are unqualified.
    // The next explicitly verified acquisition phase must retain this
    // same cache/PM/locks, independently qualify method binaries and source,
    // and reconfirm body custody/review before any actual package mutation.
    return result;
}
// Process-global native library state is single-use; the broker is a fresh
// process per normal OS-authorized request, not a reusable root service.
static bool attempted=false;
[[maybe_unused]] static bool preinitialized=false;
extern "C" LockedPlan *rusty_rocm_plan_open(RecordCheck check,SnapshotCheck snapshot,void *ctx,uint16_t *mask) noexcept {
    try{
        if(attempted||!mask)return nullptr;
        attempted=true;*mask=0;
#ifdef RUSTY_BROKER_FIXTURE
        if(!init_fixture())return nullptr;
#else
        if(!preinitialized&&!init_production())return nullptr;
#endif
        auto plan=create(check,snapshot,ctx);if(!plan)return nullptr;
        *mask=plan->mask;return plan.release();
    }catch(...){return nullptr;}
}
extern "C" void rusty_rocm_plan_close(LockedPlan *plan) noexcept {delete plan;}

#include "verified_acquisition.inc"
