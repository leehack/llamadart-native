#include LLAMADART_HEXAGON_HOST_SOURCE
#include "htp-drv.h"
#include "htp_iface.h"
#include "llama_dart_wrapper.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

constexpr int export_error = 0x101;
constexpr int cleanup_error = 0x1c8;
int queue_count = 0;
int queue_closes = 0;
int handle_opens = 0;
int handle_closes = 0;
int stops = 0;
bool fail_close = false;
bool group_rollback = false;
bool constructed_abort = false;

}  // namespace

int htpdrv_init() { return AEE_SUCCESS; }
int htpdrv_get_arch(int, int *arch) { *arch = 75; return AEE_SUCCESS; }
bool htpdrv_has_read_noblock() { return false; }
std::string htp_lib_dir() { return {}; }
int htpdrv_set_dsp_search_path(int, const std::string &, const char *) { return AEE_EFAILED; }
void htpdrv_set_dsp_env_path(const std::string &, const char *) {}
int remote_system_request(system_req_payload *request) {
    const fastrpc_domain domains[] = {
        {3, 0, 1, FASTRPC_NSP, "cdsp"},
        {4, 1, 1, FASTRPC_NSP, "cdsp1"},
        {5, 2, 1, FASTRPC_NSP, "cdsp2"},
    };
    request->sys.num_domains = 3;
    std::copy_n(domains, std::min(request->sys.max_domains, request->sys.num_domains),
                request->sys.domains);
    return AEE_SUCCESS;
}

int remote_session_control(int request, void *, uint32_t) {
    if (request == DSPRPC_CONTROL_UNSIGNED_MODULE) {
        return AEE_SUCCESS;
    }
    return AEE_EFAILED;
}

int remote_handle64_control(remote_handle64, int, void *, uint32_t) { return AEE_SUCCESS; }
int fastrpc_mmap(int, int, void *, int, size_t, fastrpc_map_flags) { return AEE_SUCCESS; }
int fastrpc_munmap(int, int, void *, size_t) { return AEE_SUCCESS; }
void *rpcmem_alloc2(int, unsigned, size_t size) {
    void *ptr = nullptr;
    return posix_memalign(&ptr, 4096, size) == 0 ? ptr : nullptr;
}
void rpcmem_free(void *ptr) { std::free(ptr); }
int rpcmem_to_fd(void *) { return 42; }

int htp_iface_open(const char *, remote_handle64 *handle) {
    *handle = ++handle_opens;
    return AEE_SUCCESS;
}

int htp_iface_close(remote_handle64) {
    ++handle_closes;
    return AEE_SUCCESS;
}

int htp_iface_hwinfo(remote_handle64, unsigned *, unsigned *, unsigned *, unsigned long long *) {
    return AEE_EFAILED;  // Use the backend's defaults.
}
int htp_iface_start(remote_handle64, uint32_t, uint64_t, uint32_t, uint32_t, uint64_t, uint64_t, uint32_t) {
    return AEE_SUCCESS;
}
int htp_iface_stop(remote_handle64 handle) {
    ++stops;
    return group_rollback && handle == 2 ? cleanup_error : AEE_SUCCESS;
}
int htp_iface_munmap(remote_handle64, uint32_t) { return AEE_SUCCESS; }
int htp_iface_profiler(remote_handle64, uint32_t, const htp_iface_pmu_conf *) { return AEE_SUCCESS; }
int htp_iface_etm(remote_handle64, uint32_t) { return AEE_SUCCESS; }

int dspqueue_create(int, uint32_t, uint32_t, uint32_t, dspqueue_callback, dspqueue_callback,
                    void *, dspqueue_t *queue) {
    *queue = ++queue_count;
    return AEE_SUCCESS;
}

int dspqueue_export(dspqueue_t queue, uint64_t *id) {
    if (!constructed_abort && queue == (group_rollback ? 3 : 1)) {
        return export_error;
    }
    *id = queue;
    return AEE_SUCCESS;
}

int dspqueue_close(dspqueue_t queue) {
    ++queue_closes;
    return (fail_close || (group_rollback && queue == 2)) ? cleanup_error : AEE_SUCCESS;
}

int dspqueue_read(dspqueue_t, uint32_t *, uint32_t, uint32_t *, dspqueue_buffer *,
                  uint32_t, uint32_t *, uint8_t *, uint32_t) {
    std::abort();
}

int dspqueue_write(dspqueue_t, uint32_t, uint32_t, const dspqueue_buffer *,
                   uint32_t, const uint8_t *, uint32_t) {
    std::abort();
}

int main(int argc, char **argv) {
    const std::string_view scenario = argc == 2 ? argv[1] : "";
    constructed_abort = scenario == "constructed-abort";
    fail_close = scenario == "cleanup-fail" || constructed_abort;
    group_rollback = scenario == "group-rollback";
    if (scenario != "cleanup-ok" && !fail_close && !group_rollback) {
        return 2;
    }
    setenv("GGML_HEXAGON_DEVICES", group_rollback ? "HTP[0-2]" : "1", 1);
    setenv("GGML_HEXAGON_ETM", "0", 1);
    setenv("GGML_HEXAGON_PROFILE", "0", 1);
    setenv("GGML_HEXAGON_VMEM", "1073741824", 1);

    int pipe_fds[2] = {-1, -1};
    pid_t child = 0;
    if (constructed_abort) {
        if (pipe(pipe_fds) != 0 || (child = fork()) < 0) {
            return 1;
        }
        if (child > 0) {
            close(pipe_fds[1]);
            std::string output;
            char chunk[4096];
            for (ssize_t n; (n = read(pipe_fds[0], chunk, sizeof(chunk))) > 0;) {
                output.append(chunk, static_cast<size_t>(n));
            }
            close(pipe_fds[0]);
            int status = 0;
            waitpid(child, &status, 0);
            const bool aborted = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT &&
                output.find("ggml-hex: dspqueue_close failed: 0x000001c8") != std::string::npos;
            if (!aborted) {
                std::fputs(output.c_str(), stderr);
                std::fprintf(stderr, "Expected a constructed session to abort on a failed dspqueue_close. status=%d\n", status);
                return 1;
            }
            std::puts("constructed-abort: aborted on the failed dspqueue_close");
            return 0;
        }
        close(pipe_fds[0]);
        dup2(pipe_fds[1], STDERR_FILENO);
        close(pipe_fds[1]);
    }

    auto *reg = ggml_backend_hexagon_reg();
    auto *dev = reg ? ggml_backend_reg_dev_get(reg, 0) : nullptr;
    if (!dev) {
        std::fputs("Could not register the stubbed Hexagon device\n", stderr);
        return 1;
    }
    auto *backend = llama_dart_ggml_backend_dev_init(dev, nullptr);
    const char *last_error = llama_dart_last_error();
    if (constructed_abort) {
        if (!backend) {
            std::fprintf(stderr, "Expected a constructed session, got error: %s\n",
                         last_error ? last_error : "(null)");
            _exit(1);
        }
        // The upstream registry is never freed at exit, so destroy it here.
        delete static_cast<ggml_hexagon_registry *>(reg->context);
        _exit(0);
    }
    const int expected_sessions = group_rollback ? 3 : 1;
    const int expected_stops = group_rollback ? 2 : 0;
    if (backend || !last_error ||
        std::strcmp(last_error, "ggml-hex: dspqueue export failed (see log for details)") != 0 ||
        queue_count != expected_sessions || queue_closes != expected_sessions ||
        handle_opens != expected_sessions || handle_closes != expected_sessions ||
        stops != expected_stops) {
        std::fprintf(stderr,
                     "Expected a null backend, the original export error and cleanup of %d sessions. "
                     "Got backend=%p last_error=%s queues=%d/%d handles=%d/%d stops=%d\n",
                     expected_sessions,
                     static_cast<void *>(backend), last_error ? last_error : "(null)",
                     queue_count, queue_closes, handle_opens, handle_closes, stops);
        return 1;
    }
    std::printf("%s: backend=null last_error=%s queue_close=%d handle_close=%d stop=%d\n",
                argv[1], last_error, queue_closes, handle_closes, stops);
}
