#pragma once

#include "ggml.h"

// Checks the answers of a TTS eval callback after its decode was cancelled.
// A break drops only the rest of the current scheduler split, and a graph has
// several when the backend lacks one of its ops (COS and SIN on OpenCL). So
// the decode must break at its first chunk end, and every later split must end
// its chunk at its first compute node.
struct tts_cancel_decode_check {
    bool broke = false;
    bool ran_on = false;

    void observe(const ggml_tensor *node, bool ask, bool answer) {
        if (!ask) {
            broke = broke || !answer;
            ran_on = ran_on || answer;
        } else if (broke && !answer && (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) {
            ran_on = true;
        }
    }
};
