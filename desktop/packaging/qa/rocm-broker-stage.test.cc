// Actual non-root tests of the production native copy/stage and Start guard.
// Compile with the exact Noble libapt headers/library, no installed helper.
#define RUSTY_BROKER_FIXTURE 1
#include "../linux/rocm-broker/native/locked_plan.cc"
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace verified_acquisition;
void require(bool value,const char *reason){if(!value)throw std::runtime_error(reason);}
int stop_now(void *p){return *static_cast<bool*>(p)?1:0;}
void put(const fs::path &path,const std::vector<char>& data){
    std::ofstream out(path,std::ios::binary);
    out.write(data.data(),static_cast<std::streamsize>(data.size()));
    out.close();require(static_cast<bool>(out),"fixture write");
}
void mapped_identity_control(const fs::path &expected,bool replace_own_copy){
    bool stop=false;
    const auto *symbol=reinterpret_cast<void*>(&pkgInitConfig);
    Dl_info info{};
    require(dladdr(symbol,&info)!=0&&info.dli_fname,"actual linked libapt symbol");
    const auto path=fs::canonical(info.dli_fname);
    if(replace_own_copy)require(path==expected&&path.parent_path().filename()=="private-map-library",
                                "only disposable own mapped copy can be replaced");
    HeldExecutable held(path,getuid());
    require(held.matches(library_sha,stop_now,&stop,false)&&mapped_executable(symbol,held),
            "actual mapped artifact matches held signed inode");
    auto row=[&](unsigned long long dev_major,unsigned long long dev_minor,unsigned long long inode,const std::string &name){
        const auto address=reinterpret_cast<std::uintptr_t>(symbol);
        std::ostringstream out;
        out<<std::hex<<address-1<<"-"<<address+1<<" r-xp 00000000 "<<dev_major<<":"<<dev_minor<<" "
            <<std::dec<<inode<<" "<<name<<"\n";
        return out.str();
    };
    const auto maj=static_cast<unsigned long long>(major(held.identity.st_dev));
    const auto min=static_cast<unsigned long long>(minor(held.identity.st_dev));
    const auto ino=static_cast<unsigned long long>(held.identity.st_ino);
    const auto address=reinterpret_cast<std::uintptr_t>(symbol);
    const auto good=row(maj,min,ino,path.string());
    std::istringstream exact(good),wrong_inode(row(maj,min,ino+1,path.string())),
        wrong_device(row(maj,min+1,ino,path.string())),deleted(row(maj,min,ino,path.string()+" (deleted)")),
        ambiguous(good+good);
    require(mapping_identity(exact,address,path,held.identity)&&
            !mapping_identity(wrong_inode,address,path,held.identity)&&
            !mapping_identity(wrong_device,address,path,held.identity)&&
            !mapping_identity(deleted,address,path,held.identity)&&
            !mapping_identity(ambiguous,address,path,held.identity),"map identity grammar/ambiguity");
    std::cout<<"PASS actual libapt mapping and five exact identity controls\n";
    if(!replace_own_copy)return;
    const auto replacement=path.parent_path()/"fresh-byte-identical-copy";
    require(!fs::exists(replacement)&&fs::copy_file(path,replacement),"own private replacement copy");
    fs::rename(replacement,path);
    HeldExecutable fresh(path,getuid());
    require(fresh.matches(library_sha,stop_now,&stop,false)&&
            (fresh.identity.st_ino!=held.identity.st_ino||fresh.identity.st_dev!=held.identity.st_dev),
            "fresh pathname still contains exact authenticated bytes");
    Dl_info after{};
    require(dladdr(symbol,&after)!=0&&after.dli_fname&&fs::canonical(after.dli_fname)==path,
            "dladdr still identifies same pathname");
    require(!held.current()&&!mapped_executable(symbol,fresh),
            "byte-identical replaced pathname cannot rebind old executable mapping");
    std::cout<<"PASS own loaded inode replaced by identical bytes: pathname-only positive, mapped-identity refusal\n";
}
int main(int argc,char **argv){
    try{
        require(argc==3&&getuid()!=0&&getuid()==geteuid(),"rootless exact fixture");
        if(std::string(argv[1])=="--mapped-private"){
            mapped_identity_control(fs::canonical(argv[2]),true);
            return 0;
        }
        mapped_identity_control({},false);
        const fs::path parent=fs::canonical(argv[1]);
        const fs::path official=fs::canonical(argv[2]);
        require(fs::is_empty(parent),"fresh fixture parent");
        Fd actual(open(official.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW));bool stop=false;
        require(actual.fd>=0&&hash_fd(actual.fd,pins[9].bytes,stop_now,&stop)==pins[9].sha,"pinned actual body");
        std::ifstream in(official,std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(in)),{});
        require(bytes.size()==pins[9].bytes,"body exact bytes");
        {
            Stage stage(parent,getuid(),getuid(),getgid());
            require(stage.ready&&stage.current(),"private stage");
            const auto name=stage.root/leaf(9);
            put(name,bytes);
            Fd old(open(name.c_str(),O_RDWR|O_CLOEXEC|O_NOFOLLOW));
            struct stat before{},after{};
            require(old.fd>=0&&fstat(old.fd,&before)==0,"old writer held");
            require(stage.copy_to_owned(9,stop_now,&stop),"actual pinned body copy");
            Fd final(open(name.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW));
            require(final.fd>=0&&fstat(final.fd,&after)==0&&before.st_ino!=after.st_ino&&
                    (after.st_mode&0777)==0600&&after.st_uid==getuid(),"replacement custody inode");
            char wrong='X';require(pwrite(old.fd,&wrong,1,0)==1,"old writer mutation");
            require(hash_fd(final.fd,pins[9].bytes,stop_now,&stop)==pins[9].sha,"old fd cannot mutate new body");
            require(stage.cleanup()&&!fs::exists(stage.root),"actual clean owned stage");
            std::cout<<"PASS real signed-body fresh inode and old-writer separation\n";
        }
        for(const auto *mode:{"corrupt","oversize","symlink","hardlink","cancel"}){
            Stage stage(parent,getuid(),getuid(),getgid());require(stage.ready,"negative fresh stage");
            auto name=stage.root/leaf(9);auto corrupt=bytes;
            const std::string which=mode;
            if(which=="corrupt"){corrupt[0]^=1;put(name,corrupt);}
            else if(which=="oversize"){corrupt.push_back('X');put(name,corrupt);}
            else if(which=="symlink")fs::create_symlink(official,name);
            else if(which=="hardlink"){put(stage.root/"outside-body",bytes);fs::create_hard_link(stage.root/"outside-body",name);}
            else{put(name,bytes);stop=true;}
            require(!stage.copy_to_owned(9,stop_now,&stop),"malformed/canceled body refused");
            stop=false;require(stage.cleanup()&&!fs::exists(stage.root),"negative stage cleaned");
            std::cout<<"PASS "<<mode<<" body refused\n";
        }
        {
            Stage stage(parent,getuid(),getuid(),getgid());require(stage.ready,"unknown stage");
            fs::create_directory(stage.partial/"unexpected-directory");
            require(!stage.cleanup()&&fs::is_directory(stage.partial/"unexpected-directory"),"unknown nested data preserved");
            // Only this test's fresh owned scratch, no broker recursive cleanup.
            fs::remove(stage.partial/"unexpected-directory");fs::remove(stage.partial);fs::remove(stage.root);
            std::cout<<"PASS unexpected nested data cleanup uncertain\n";
        }
        {
            require(pkgInitConfig(*_config),"native libapt config init");
            _config->Set("APT::Sandbox::Verify","true");
            _config->Set("Debug::NoDropPrivs","false");
            _config->Set("APT::Sandbox::User","");
            Progress progress(stop_now,&stop,0,parent);pkgAcquire queue(&progress);
            bool aborted=false;
            try{queue.Run(100000);}catch(const AbortStart&){aborted=true;}
            require(aborted&&!progress.started,"actual Run rejected cleared sandbox before startup");
            std::cout<<"PASS actual Run Start refused cleared _apt\n";
        }
        {
            _config->Set("APT::Sandbox::User","_apt");stop=true;
            Progress progress(stop_now,&stop,0,parent);pkgAcquire queue(&progress);
            bool aborted=false;
            try{queue.Run(100000);}catch(const AbortStart&){aborted=true;}
            require(aborted&&!progress.started,"actual Run rejected Stop before startup");
            stop=false;std::cout<<"PASS actual Run Start refused Stop\n";
        }
        {
            _config->Set("APT::Sandbox::User","_apt");_config->Set("Debug::NoDropPrivs","true");
            Progress progress(stop_now,&stop,0,parent);pkgAcquire queue(&progress);
            bool aborted=false;
            try{queue.Run(100000);}catch(const AbortStart&){aborted=true;}
            require(aborted&&!progress.started,"actual Run rejected no-drop override");
            _config->Set("Debug::NoDropPrivs","false");std::cout<<"PASS actual Run Start refused no-drop\n";
        }
        {
            Progress progress(stop_now,&stop,0,parent);pkgAcquire queue(&progress);
            require(queue.Run(100000)==pkgAcquire::Continue&&progress.started,"valid Start on empty queue");
            std::cout<<"PASS valid empty queue Start (no transfer)\n";
        }
        require(fs::is_empty(parent),"all owned stages absent");
        return 0;
    }catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
