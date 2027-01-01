#include "llama_dart_build_identity.h"

// Keep the host identity through section GC without adding a dynamic export.
[[gnu::used, gnu::retain]] static const char hexagon_build_identity[] = LLAMA_DART_BUILD_IDENTITY;
