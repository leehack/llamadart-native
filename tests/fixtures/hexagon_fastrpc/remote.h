#pragma once

#include <stddef.h>
#include <stdint.h>

using remote_handle64 = uint64_t;
struct domain;
constexpr int CDSP_DOMAIN_ID = 3;
constexpr const char *CDSP_DOMAIN_NAME = "cdsp";

enum {
    FASTRPC_RESERVE_NEW_SESSION,
    FASTRPC_GET_EFFECTIVE_DOMAIN_ID,
    DSPRPC_CONTROL_UNSIGNED_MODULE,
    FASTRPC_GET_URI,
    DSPRPC_CONTROL_LATENCY,
    FASTRPC_GET_DOMAINS,
    FASTRPC_NSP,
};

constexpr int DOMAINS_LIST_FLAGS_SET_TYPE(int flags, int type) { return flags | type; }

struct remote_rpc_reserve_new_session {
    char *domain_name;
    size_t domain_name_len;
    char *session_name;
    size_t session_name_len;
    uint32_t session_id;
    uint32_t effective_domain_id;
};

struct remote_rpc_effective_domain_id {
    char *domain_name;
    size_t domain_name_len;
    uint32_t session_id;
    uint32_t effective_domain_id;
};

struct remote_rpc_control_unsigned_module { uint32_t domain; int enable; };
struct remote_rpc_control_latency { int enable; };

struct remote_rpc_get_uri {
    uint32_t session_id;
    char *domain_name;
    size_t domain_name_len;
    char *module_uri;
    size_t module_uri_len;
    char *uri;
    size_t uri_len;
};

struct fastrpc_domain {
    int id;
    int instance_id;
    int status;
    int type;
    char name[16];
};

struct system_req_payload {
    int id;
    struct {
        fastrpc_domain *domains;
        int max_domains;
        int num_domains;
        int flags;
    } sys;
};

enum fastrpc_map_flags {
    FASTRPC_MAP_FD,
    FASTRPC_MAP_FD_DELAYED,
    FASTRPC_MAP_FD_DELAYED_EXTENDED,
    FASTRPC_MAP_FD_EXTENDED,
};

extern "C" {
int remote_session_control(int, void *, uint32_t);
int remote_handle_control(int, void *, uint32_t);
int remote_handle64_control(remote_handle64, int, void *, uint32_t);
int fastrpc_mmap(int, int, void *, int, size_t, fastrpc_map_flags);
int fastrpc_munmap(int, int, void *, size_t);
}
