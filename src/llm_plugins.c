#define _POSIX_C_SOURCE 200809L
#include "llm/plugin.h"
#include "llm_registry_internal.h"
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void set_error(LLM_Error *e, LLM_Status s, const char *message)
{
    if (!e) return;
    e->code=s;
    snprintf(e->message,sizeof(e->message),"%s",message?message:"");
}

static int valid_text(LLM_StringView v, size_t max, int id)
{
    if(!v.data||!v.length||v.length>max)return 0;
    for(size_t i=0;i<v.length;i++){
        unsigned char c=(unsigned char)v.data[i];
        if(id && !(c>='a'&&c<='z') && !(c>='A'&&c<='Z') &&
           !(c>='0'&&c<='9') && c!='_' && c!='-' && c!='.')return 0;
        if(!id && (c<0x20||c==0x7f))return 0;
    }
    return 1;
}

static int shared_object(const char *name)
{
    size_t n=strlen(name);
    if(n>3&&!strcmp(name+n-3,".so"))return 1;
    if(n>5){const char*p=strstr(name,".so.");if(p){p+=4;if(!*p)return 0;for(;*p;p++)if((*p<'0'||*p>'9')&&*p!='.')return 0;return 1;}}
    return 0;
}

static int compare_names(const void *a,const void *b)
{
    return strcmp(*(char *const*)a,*(char *const*)b);
}

static LLM_Status load_one(LLM_RegistrySet *registry,const char *path,
                           LLM_Error *error)
{
    void *library=NULL,*state=NULL;
    LLM_PluginQueryV1 query=NULL;
    const LLM_PluginDescriptorV1 *plugin=NULL;
    LLM_RegistrySet *staging=NULL;
    LLM_PluginHostV1 host;
    LLM_Status status=LLM_STATUS_UNSUPPORTED;
    int init_called=0;
    int committed=0;
    const char *detail;
    library=dlopen(path,RTLD_NOW|RTLD_LOCAL);
    if(!library){const char *why=dlerror();char msg[256];snprintf(msg,sizeof(msg),"cannot load plugin %s: %s",path,why?why:"dynamic loader error");set_error(error,LLM_STATUS_IO_ERROR,msg);return LLM_STATUS_IO_ERROR;}
    (void)dlerror();
    *(void **)(&query)=dlsym(library,LLM_PLUGIN_QUERY_SYMBOL);
    detail=dlerror();
    if(detail||!query){char msg[256];snprintf(msg,sizeof(msg),"plugin %s is missing required symbol %s",path,LLM_PLUGIN_QUERY_SYMBOL);set_error(error,LLM_STATUS_UNSUPPORTED,msg);goto done;}
    plugin=query();
    if(!plugin||plugin->abi_version!=LLM_PLUGIN_ABI_VERSION||plugin->struct_size<sizeof(*plugin)||plugin->engine_abi_version!=LLM_API_VERSION){set_error(error,LLM_STATUS_UNSUPPORTED,"plugin ABI version or descriptor size is incompatible");goto done;}
    if(!valid_text(plugin->plugin_id,128,1)||!valid_text(plugin->plugin_version,64,0)||
       !plugin->component_mask||(plugin->component_mask&~LLM_PLUGIN_COMPONENT_ALL)||
       plugin->flags||plugin->reserved||!plugin->initialize||!plugin->shutdown){
        set_error(error,LLM_STATUS_INVALID_ARGUMENT,"plugin metadata, capability mask, or required function pointers are invalid");goto done;
    }
    staging=llm_registry_set_create(error);
    if(!staging){status=LLM_STATUS_OUT_OF_MEMORY;goto done;}
    host=(LLM_PluginHostV1){LLM_API_VERSION,sizeof(host),staging,
        llm_registry_adapters(staging),llm_registry_tokenizers(staging),
        llm_registry_formats(staging),llm_registry_backends(staging)};
    init_called=1;
    status=plugin->initialize(&host,&state,error);
    if(status!=LLM_STATUS_OK){if(!error||!error->message[0])set_error(error,status,"plugin initialization failed");goto done;}
    status=llm_registry_plugin_commit(registry,staging,plugin,library,state,error);
    if(status==LLM_STATUS_OK){committed=1;library=NULL;state=NULL;}
done:
    if(staging)llm_registry_set_destroy(staging);
    if(init_called&&!committed&&plugin&&plugin->shutdown)plugin->shutdown(state);
    if(library)dlclose(library);
    return status;
}

LLM_Status llm_plugins_load_directory(LLM_RegistrySet *registry,
                                      const char *directory,
                                      size_t *loaded_count,
                                      LLM_Error *error)
{
    DIR *dir;
    struct dirent *entry;
    char **names=NULL;
    size_t count=0,capacity=0,loaded=0;
    LLM_Status overall=LLM_STATUS_OK;
    LLM_Error first={0};
    if(loaded_count)*loaded_count=0;
    if(!registry||!directory||!*directory)return LLM_STATUS_INVALID_ARGUMENT;
    dir=opendir(directory);
    if(!dir){char msg[256];snprintf(msg,sizeof(msg),"cannot open plugin directory %s: %s",directory,strerror(errno));set_error(error,errno==ENOENT?LLM_STATUS_NOT_FOUND:LLM_STATUS_IO_ERROR,msg);return errno==ENOENT?LLM_STATUS_NOT_FOUND:LLM_STATUS_IO_ERROR;}
    for(;;){
        errno=0;entry=readdir(dir);
        if(!entry){if(errno&&overall==LLM_STATUS_OK){overall=LLM_STATUS_IO_ERROR;set_error(&first,overall,"reading plugin directory failed");}break;}
        if(!shared_object(entry->d_name))continue;
        if(count==capacity){size_t next=capacity?capacity*2:8;char**p;if(next>SIZE_MAX/sizeof(*names)){overall=LLM_STATUS_OUT_OF_MEMORY;set_error(&first,overall,"too many plugin files");break;}p=realloc(names,next*sizeof(*names));if(!p){overall=LLM_STATUS_OUT_OF_MEMORY;set_error(&first,overall,"allocating plugin path list");break;}names=p;capacity=next;}
        names[count]=strdup(entry->d_name);if(!names[count]){overall=LLM_STATUS_OUT_OF_MEMORY;set_error(&first,overall,"allocating plugin filename");break;}count++;
    }
    closedir(dir);
    if(overall==LLM_STATUS_OK)qsort(names,count,sizeof(*names),compare_names);
    for(size_t i=0;i<count;i++){
        size_t dl=strlen(directory),nl=strlen(names[i]);if(dl>SIZE_MAX-nl-2){overall=LLM_STATUS_OUT_OF_MEMORY;set_error(&first,overall,"plugin path length overflow");break;}size_t n=dl+nl+2;
        char *path=malloc(n);
        if(!path){overall=LLM_STATUS_OUT_OF_MEMORY;set_error(&first,overall,"allocating plugin path");break;}
        snprintf(path,n,"%s/%s",directory,names[i]);
        LLM_Error current={0};
        LLM_Status st=load_one(registry,path,&current);
        free(path);
        if(st==LLM_STATUS_OK)loaded++;
        else if(overall==LLM_STATUS_OK){overall=st;first=current;}
    }
    for(size_t i=0;i<count;i++)free(names[i]);
    free(names);
    if(loaded_count)*loaded_count=loaded;
    if(overall!=LLM_STATUS_OK){if(error){if(first.code==LLM_STATUS_OK)set_error(&first,overall,"one or more plugins were rejected");*error=first;}return overall;}
    set_error(error,LLM_STATUS_OK,"");
    return LLM_STATUS_OK;
}
