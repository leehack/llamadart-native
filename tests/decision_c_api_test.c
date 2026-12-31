#ifdef NDEBUG
#error "Wrapper contract tests require active assertions in every configuration"
#endif

#include "llama_dart_wrapper.h"

#include <assert.h>
#include <stddef.h>

_Static_assert(LLAMA_DART_POOL_SPAN_TYPE_DEFAULT == 0, "default span");
_Static_assert(LLAMA_DART_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL == 1, "noul span");
_Static_assert(LLAMA_DART_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE == 2, "choice span");
_Static_assert(LLAMA_DART_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE == 3, "score span");
_Static_assert(LLAMA_DART_POOL_SPAN_TYPE_DECISION_OPTION == 4, "option span");

_Static_assert(_Generic(&llama_dart_model_decision_label_count,
                        int32_t (*)(const struct llama_model *): 1, default: 0),
               "decision label count ABI");
_Static_assert(_Generic(&llama_dart_model_decision_label,
                        int32_t (*)(const struct llama_model *, uint32_t, char *, int32_t): 1,
                        default: 0), "decision label ABI");
_Static_assert(_Generic(&llama_dart_batch_ext_set_pool_span,
                        bool (*)(struct llama_batch_ext *, int32_t, int32_t): 1, default: 0),
               "set pool span ABI");
_Static_assert(_Generic(&llama_dart_batch_ext_set_pool_span_type,
                        bool (*)(struct llama_batch_ext *, int32_t, int32_t): 1, default: 0),
               "set pool span type ABI");
_Static_assert(_Generic(&llama_dart_context_n_spans_max,
                        uint32_t (*)(const struct llama_context *): 1, default: 0),
               "span limit ABI");
_Static_assert(_Generic(&llama_dart_get_pool_span_score,
                        int32_t (*)(struct llama_context *, int32_t, float *): 1, default: 0),
               "pool span score ABI");

int main(void) {
    float score = 7.0f;
    assert(llama_dart_model_decision_label_count(NULL) == -1);
    assert(llama_dart_model_decision_label(NULL, 0, NULL, 0) == -1);
    assert(!llama_dart_batch_ext_set_pool_span(NULL, 0, 0));
    assert(!llama_dart_batch_ext_set_pool_span_type(NULL, 1, LLAMA_DART_POOL_SPAN_TYPE_DEFAULT));
    assert(llama_dart_context_n_spans_max(NULL) == 0);
    assert(llama_dart_get_pool_span_score(NULL, 1, &score) ==
           LLAMA_DART_POOL_SPAN_SCORE_STATUS_INVALID_ARGUMENT);
    assert(score == 7.0f && llama_dart_last_error() == NULL);
    return 0;
}
