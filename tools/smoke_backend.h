#pragma once

#include "ggml-backend.h"
#include "llama.h"

inline void llamadart_smoke_backend_init() {
#ifdef LLAMADART_SMOKE_BACKEND_DIR
    if (ggml_backend_reg_count() == 0) {
        ggml_backend_load_all_from_path(LLAMADART_SMOKE_BACKEND_DIR);
    }
#endif
    llama_backend_init();
}
