#pragma once
#include <spawn.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdlib>
#include <mutex>
#include <string>
#include <cerrno>
namespace qwengine::serve {
// Trusted local helper; no URL fetching, shell, named files or client-supplied arguments.
inline std::string decode_inline(const std::string& url){
    const char* helper=std::getenv("QWE_VISION_HELPER");
    if(!helper || *helper!='/' || url.size()>8*1024*1024 ||
       (!url.starts_with("data:image/png;base64,") && !url.starts_with("data:image/jpeg;base64,")))return {};
    static std::mutex lock;
    std::lock_guard guard(lock);
    struct File {int fd=memfd_create("rgb",MFD_CLOEXEC);~File(){if(fd>=0) close(fd);}} in,out;
    if(in.fd<3 || out.fd<3 || write(in.fd,url.data(),url.size())!=ssize_t(url.size()) || lseek(in.fd,0,SEEK_SET)!=0)return {};
    posix_spawn_file_actions_t actions;
    if(posix_spawn_file_actions_init(&actions))return {};
    pid_t pid;
    const char* argv[]={"python3","-E","-P","-B",helper,"--inline",nullptr};
    bool error=posix_spawn_file_actions_adddup2(&actions,in.fd,0) ||
               posix_spawn_file_actions_adddup2(&actions,out.fd,1) ||
               posix_spawnp(&pid,"python3",&actions,nullptr,const_cast<char**>(argv),environ);
    posix_spawn_file_actions_destroy(&actions);
    if(error)return {};
    int status;pid_t r;
    do{r=waitpid(pid,&status,0);}while(r<0 && errno==EINTR);
    if(r!=pid || !WIFEXITED(status) || WEXITSTATUS(status))return {};
    auto n=lseek(out.fd,0,SEEK_END);if(n<8 || n>3145736)return {};
    std::string result(n,'\0');if(pread(out.fd,result.data(),n,0)!=n)return {};
    return result;
}
}
