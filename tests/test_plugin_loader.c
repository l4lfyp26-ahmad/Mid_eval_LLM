#define _POSIX_C_SOURCE 200809L
#include "llm/plugin.h"
#include "llm/engine.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <pthread.h>

static int exists(const char*p){return access(p,F_OK)==0;}
static void marker_paths(char*shutdown_path,size_t sn,char*unload_path,size_t un){
    snprintf(shutdown_path,sn,"/tmp/llm-plugin-shutdown-%ld",(long)getpid());
    snprintf(unload_path,un,"/tmp/llm-plugin-unload-%ld",(long)getpid());
    unlink(shutdown_path);unlink(unload_path);setenv("LLM_TEST_PLUGIN_SHUTDOWN",shutdown_path,1);setenv("LLM_TEST_PLUGIN_UNLOADED",unload_path,1);
}
static void join(char*out,size_t n,const char*root,const char*leaf){snprintf(out,n,"%s/%s",root,leaf);}
static void*call_plugin_adapter(void*p){const LLM_ArchitectureAdapterV1*a=p;uint32_t score=99;LLM_Error e={0};assert(a->identify(NULL,&score,&e)==LLM_STATUS_NOT_FOUND&&score==0);return NULL;}
static LLM_RegistrySet*create(void){LLM_Error e={0};LLM_RegistrySet*r=llm_registry_set_create(&e);assert(r);return r;}
static void test_valid_and_lifetime(const char*root){
    char dir[512],shutdown_path[128],unload_path[128];size_t loaded=0;LLM_Error e={0};
    marker_paths(shutdown_path,sizeof(shutdown_path),unload_path,sizeof(unload_path));
    join(dir,sizeof(dir),root,"valid");LLM_RegistrySet*r=create();
    LLM_Status load_status=llm_plugins_load_directory(r,dir,&loaded,&e);
    if(load_status!=LLM_STATUS_OK||loaded!=1)fprintf(stderr,"valid plugin load status=%d loaded=%zu error=%s\n",load_status,loaded,e.message);
    assert(load_status==LLM_STATUS_OK&&loaded==1);
    const LLM_AdapterRegistryV1*a=llm_registry_adapters(r);const LLM_ArchitectureAdapterV1*found=NULL;
    assert(a->find_adapter(a->context,(LLM_StringView){"example.adapter",15},&found)==LLM_STATUS_OK&&found);
    assert(llm_registry_set_freeze(r,&e)==LLM_STATUS_OK);
    assert(llm_registry_set_retain(r)==LLM_STATUS_OK); /* engine/session one */
    assert(llm_registry_set_retain(r)==LLM_STATUS_OK); /* engine/session two */
    llm_registry_set_destroy(r);
    pthread_t t1,t2;assert(!pthread_create(&t1,NULL,call_plugin_adapter,(void*)found));assert(!pthread_create(&t2,NULL,call_plugin_adapter,(void*)found));assert(!pthread_join(t1,NULL));assert(!pthread_join(t2,NULL));
    assert(!exists(shutdown_path)&&!exists(unload_path));
    llm_registry_set_release(r);assert(!exists(shutdown_path)&&!exists(unload_path));
    llm_registry_set_release(r);assert(exists(shutdown_path)&&exists(unload_path));
    unlink(shutdown_path);unlink(unload_path);
}
static void test_rejected(const char*root,const char*leaf,LLM_Status expected){char dir[512];size_t n=99;LLM_Error e={0};LLM_RegistrySet*r=create();join(dir,sizeof(dir),root,leaf);LLM_Status s=llm_plugins_load_directory(r,dir,&n,&e);assert(s==expected&&n==0&&e.message[0]);llm_registry_set_destroy(r);}
static void test_init_rollback(const char*root){char dir[512],shutdown_path[128],unload_path[128];size_t n=0;LLM_Error e={0};LLM_RegistrySet*r=create();marker_paths(shutdown_path,sizeof(shutdown_path),unload_path,sizeof(unload_path));join(dir,sizeof(dir),root,"init_fail");assert(llm_plugins_load_directory(r,dir,&n,&e)==LLM_STATUS_BACKEND_ERROR&&n==0);const LLM_ArchitectureAdapterV1*found=NULL;const LLM_AdapterRegistryV1*a=llm_registry_adapters(r);assert(a->find_adapter(a->context,(LLM_StringView){"example.adapter",15},&found)==LLM_STATUS_NOT_FOUND&&!found);assert(exists(shutdown_path)&&exists(unload_path));llm_registry_set_destroy(r);unlink(shutdown_path);unlink(unload_path);}
static void test_duplicate_rollback(const char*root){char dir[512];size_t n=0;LLM_Error e={0};LLM_RegistrySet*r=create();join(dir,sizeof(dir),root,"duplicate");assert(llm_plugins_load_directory(r,dir,&n,&e)==LLM_STATUS_DUPLICATE&&n==1);const LLM_ArchitectureAdapterV1*found=NULL;const LLM_AdapterRegistryV1*a=llm_registry_adapters(r);assert(a->find_adapter(a->context,(LLM_StringView){"example.adapter",15},&found)==LLM_STATUS_OK&&found);llm_registry_set_destroy(r);}
static void test_missing_directory(const char*root){char dir[512];size_t n=0;LLM_Error e={0};LLM_RegistrySet*r=create();join(dir,sizeof(dir),root,"absent");assert(llm_plugins_load_directory(r,dir,&n,&e)==LLM_STATUS_NOT_FOUND);llm_registry_set_destroy(r);}
int main(int argc,char**argv){assert(argc==2);test_valid_and_lifetime(argv[1]);test_rejected(argv[1],"bad_abi",LLM_STATUS_UNSUPPORTED);test_rejected(argv[1],"missing",LLM_STATUS_UNSUPPORTED);test_rejected(argv[1],"bad_caps",LLM_STATUS_INVALID_ARGUMENT);test_rejected(argv[1],"bad_backend",LLM_STATUS_INVALID_ARGUMENT);test_init_rollback(argv[1]);test_duplicate_rollback(argv[1]);test_missing_directory(argv[1]);puts("plugin ABI, staged registration, duplicate/error handling, and deferred unload passed");return 0;}
