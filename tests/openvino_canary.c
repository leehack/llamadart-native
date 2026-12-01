#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void mark(void) __attribute__((constructor));

static void mark(void) {
    const char * marker = getenv("LLAMADART_CANARY_MARKER");
    Dl_info info;
    if (marker && dladdr((const void *) mark, &info)) {
        FILE * file = fopen(marker, "a");
        if (file) {
            const char * slash = strrchr(info.dli_fname, '/');
            fprintf(file, "%s\n", slash ? slash + 1 : info.dli_fname);
            fclose(file);
        }
    }
}
