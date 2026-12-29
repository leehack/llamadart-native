# Diffusion language model sessions

`llama_dart_diffusion_*` generates text with the architectures
`llama_model_is_diffusion` reports (`llada`, `llada-moe`, `dream`, `rnd1`). Such
a model starts from a canvas of the prompt and mask tokens and fills the masks
over a number of denoising steps. Its context has no KV memory, so the whole
canvas is decoded at once. The header holds the contract of each function.

The loop is a port of `examples/diffusion/diffusion.cpp` as a state machine,
one denoising step per `llama_dart_diffusion_step`. The library does not build
or export the example; `tests/diffusion_api_test.cpp` compiles it and compares
tokens.

## Using a session

1. `get_info` reports the mask token, the logit shift and the longest canvas.
2. Start from `params_default`, then set `max_length` (canvas, prompt included)
   and `schedule`. The schedule has no default:
   - `TIMESTEP_BASED` with `eps` (upstream's Dream example uses 0.001);
   - `BLOCK_BASED` with `block_length` (upstream's LLaDA example uses 32).
     `max_length` must be a multiple of `block_length`, and `steps` a multiple
     of the block count.
3. `init`, then `step` until `progress.state` leaves `RUNNING`.
4. `read_tokens` returns the canvas at any point. Unfilled positions hold the
   mask token, which can also remain at `DONE` when the model picked it.
5. `free`, before the context.

The context needs `n_ctx`, `n_batch` and `n_ubatch` of at least `max_length`.
The default `n_ubatch` is 512. Leave `n_outputs_max` at 0 or at least
`max_length`: a lower value aborts the first step. Causal attention must be off,
which is the default of these architectures, and the context must compute
logits.

`MARGIN_BASED` needs `top_k` or a `top_p` below 1 to compare the two most
likely tokens. Without them it compares token ids 0 and 1, as upstream.

## Differences from upstream

- `temperature <= 0` is greedy. Upstream samples from the plain softmax.
- The conditions upstream asserts, and a missing mask token, are statuses.
- A failed decode fails the session. Upstream stops and reports a full canvas
  that still holds masks.
- A step is skipped, without a decode, when its block has no mask left.
- `alg_temp` and Gumbel noise are absent: upstream's `alg_temp` can pick a
  position twice, and its noise only reaches the first position.

## Cancel and exit

A step is one call in flight for exit teardown, which waits up to 5 s by
default. It holds that call through both decodes, the sampling and
`llama_synchronize`, also when it throws. `cancel` and the cancel byte take
effect at the next step. To stop a running decode, install an abort callback on
the context, for example `llama_dart_cancel_flag_abort_callback` with the same
byte, and restore it before the context is reused. A backend may finish the
running decode first, as Metal can: that step returns OK and the next one
CANCELLED.

A step costs one decode (two with `cfg_scale > 0`) plus, per masked position,
work in proportion to the vocabulary. Step times of LLaDA-MoE Q2_K, taken on an
overloaded machine:

| Setup | Step time |
| --- | --- |
| Metal, 128 tokens | 55-100 ms |
| Metal, 512 tokens | about 190 ms |
| Metal, 832 tokens, guidance | 0.5-0.9 s |
| CPU, 128 tokens, 4 threads | about 1.3 s |
| CPU, 512 or 1024 tokens, guidance, 8 threads | 22-33 s |

Long CPU canvases can therefore outlast the 5 s exit wait. Two exits during such
a step were clean on that machine.

## Verification

`ctest -R diffusion` uses synthetic `llada` and `dream` models that the tests
write. It covers parity with upstream across the five algorithms, both
schedules, logit shift on and off, and guidance on and off, plus refusals,
cancel, decode failure and exit teardown. Synthetic weights say nothing about
output quality. With LLaDA-MoE Q2_K, five same-seed runs without guidance gave
the text of upstream's CLI; output quality is unmeasured.
