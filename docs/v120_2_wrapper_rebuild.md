# v1.2.0-2 wrapper rebuild

This rebuild keeps llama.cpp v1.2.0 at
`7b923e60af99239b876f33c192b736623ab573cf` and the same native ABI as
`v1.2.0-1`. It adds patch `0015-android-tensor-g6-sme-default-off.patch`.

## Tensor G6 CPU dispatch

On Android arm64, KleidiAI disables SME by default when `ro.soc.model` reads
`Tensor G6` or `Google Tensor G6` after ASCII case folding and trimming.
Set `GGML_KLEIDIAI_SME=1` before the first KleidiAI initialization to enable
SME with a one-thread cap. A valid positive value supplies the cap, and
`GGML_KLEIDIAI_SME=0` explicitly disables SME. Invalid values log a warning
and use the device default. Initialization is once per process.

With `v1.2.0-1`, five paired runs per model on each of `cubs-37` and
`grizzly-37` measured 17–21% faster Qwen3.5-0.8B Q4_K_M decode and 41–42%
faster Gemma 4 E2B Q4_K_S decode with SME off. Median peak RSS fell by
310 MiB for Qwen and 236 MiB for Gemma. These were four-thread CPU runs
with the persistent threadpool attached and flash attention off.

## Retirement

Remove patch 0015 after upstream fixes single-SMCU Q4_K decode contention
and the repack RSS regression, and a Tensor G6 A/B confirms automatic SME
matches or exceeds explicit SME-off. [Carry policy](../patches/llama.cpp/README.md#exception-for-native-333)
