#pragma once

#include "remote.h"

struct htp_iface_pmu_conf { uint32_t events[8]; };

int htp_iface_open(const char *, remote_handle64 *);
int htp_iface_close(remote_handle64);
int htp_iface_start(remote_handle64, uint32_t, uint64_t, uint32_t, uint32_t,
                    uint64_t, uint64_t, uint32_t);
int htp_iface_stop(remote_handle64);
int htp_iface_munmap(remote_handle64, uint32_t);
int htp_iface_profiler(remote_handle64, uint32_t, const htp_iface_pmu_conf *);
int htp_iface_etm(remote_handle64, uint32_t);
int htp_iface_hwinfo(remote_handle64, unsigned *, unsigned *, unsigned *, unsigned long long *);
