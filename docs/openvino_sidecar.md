# Linux x64 OpenVINO sidecar

Intel NPU support is experimental and unqualified. The Linux x64 core works
without the OpenVINO archive. Windows and other platforms return
`LLAMA_DART_OPENVINO_UNSUPPORTED_PLATFORM`.

Fetch `llamadart-native-linux-x64-openvino-<tag>.tar.gz` only for an explicit
OpenVINO request. Verify the archive against the release metadata and
`SHA256SUMS`, then verify the size and SHA-256 of each file in
`llamadart-sidecar.json`. Install the listed files under their exact names
as regular files in the native library directory beside `libllamadart.so`.
Keep `plugins.xml` byte-for-byte intact and pass the shipped licenses and
notices on to users. The Intel libraries follow the Intel OpenVINO
Distribution License. oneTBB and the Khronos OpenCL ICD Loader follow
Apache-2.0. The bundle targets the release Linux x64 glibc 2.38 floor.

## Redistribution and release dependencies

The v1.1.1 candidate uses Intel’s Ubuntu 24.04 x64 SDK
`2026.5.0.23836.73088206582` and ships its runtime as `libopenvino.so.2650`.
The archive retains the NPU plugin, compiler loader, VM runtime, oneTBB and
OpenCL loader. The Intel runtime is checked for build
`2026.5.0-23836-f36b4c17f38-releases/2026/5`.

The maintainer approved shipping the Intel SDK's `libtbb.so.12` (oneTBB) under
Apache-2.0 with its notices, copied verbatim with the SDK licensing tree.
This rests on oneTBB's open-source license, not the Intel EULA or `redist.txt`,
which list only the `runtime/lib/intel64` files. A matching oneTBB source build
is the fallback if that decision changes.

The maintainer also accepted that native releases depend on the Intel SDK
download host (`storage.openvinotoolkit.org`) and on the OpenVINO pair job:
`package-and-release` needs `openvino-sidecar-pair`. A host outage, an
upstream `ggml-openvino` change that breaks the shim build, or a new upstream
`GGML_ABORT` site blocks every native release until it is handled.

## Owner API

`llama_dart_openvino_api_version()` reports ABI 1. Set both `struct_size`
fields, use an absolute `sidecar_dir`, and set `flags` to zero. An optional
`cache_dir` must be an existing absolute directory.

`llama_dart_openvino_probe()` checks the sidecar, then enumerates the
requested device. `llama_dart_openvino_open()` also initializes the private
backend and returns a device handle for a null-terminated
`llama_model_params.devices` list. A successful open fixes the process's
OpenVINO device and settings. Repeat opens for that device return its
handle, which lives until process exit. Join inference workers before a
direct `exit()`. The generic ggml module search ignores
`libllamadart-openvino.so` and the returned device stays outside the global
registry.

The sidecar is built from the same release sources as the Vulkan core.
The loader compares the owner, llama.cpp, ggml, patch set and target fields,
then checks the layout of the structs passed across the boundary.

| Result | Meaning |
| --- | --- |
| `SIDECAR_MISSING` | A required regular file is absent or is a symlink. |
| `SIDECAR_LOAD_FAILED` | The module or a dependency could not load. |
| `VERSION_MISMATCH` | The shim ABI, build identity, ggml layout, backend API or Intel runtime build differs. |
| `FOREIGN_RUNTIME` | The selected OpenVINO, oneTBB, OpenCL loader, ggml binding or plugin configuration conflicts with the sidecar. |
| `INVALID_SETTING` | A nonempty `GGML_OPENVINO_*` variable is outside the policy below. |
| `UNSUPPORTED_DEVICE` | The request is for a device other than NPU or CPU. |
| `NO_DEVICE` | The device did not enumerate and the NPU diagnosis found no `/dev/accel/accel*` node or Intel NPU PCI device. |
| `MISSING_DRIVER` | NPU enumeration failed and the evidence points to the kernel driver, Level Zero loader, or user-mode driver or firmware. |
| `DEVICE_ACCESS_DENIED` | The process lacks read/write access to its NPU device nodes. |
| `DEVICE_CONFLICT` | An earlier open selected a different device in this process. |
| `PROBE_FAILED` | The sidecar threw or could not finish the operation. |

OpenVINO resolves plugins relative to the mapped runtime. Use regular files
for optional OpenVINO libraries added beside the sidecar as well. The owner checks
the three runtime SONAMEs and their directories before and after load,
checks the module's OpenVINO and ggml bindings by address, then checks
loaded objects again after enumeration and registration. Keep the module's
`DT_RPATH=$ORIGIN` and keep the native directory free of
`openvino-*` entries. A previously mapped incompatible runtime remains a
process conflict even when it has the same version as the sidecar.

The SDK CPU plugin is an optional test and diagnostics overlay. The archive
carries the NPU plugin and driver-compiler support. Registration requires
the device to remain available between enumeration and initialization.
The Intel plugin and driver run in the host process.

## Settings

Empty values use defaults. The owner rejects every nonempty
`GGML_OPENVINO_*` variable outside this table before loading the module.

| Variable | Accepted values |
| --- | --- |
| `GGML_OPENVINO_DEVICE` | The requested device, `NPU` or `CPU`. The owner sets it on open if empty. |
| `GGML_OPENVINO_CACHE_DIR` | The exact requested cache directory. The owner sets it on open if supplied and empty. |
| `GGML_OPENVINO_STATEFUL_EXECUTION` | `0` |
| `GGML_OPENVINO_PROFILING` | `0`, `1`, `2` |
| `GGML_OPENVINO_LOG_UNSUPPORTED_OPS` | `0`, `1` |
| `GGML_OPENVINO_LOG_SUPPORTS_OP` | `0`, `1`, `2` |
| `GGML_OPENVINO_NPU_COMPILER_TYPE` | `DRIVER`, `PLUGIN`, `PREFER_PLUGIN`. The bundled configuration uses the driver compiler. |

Set any required environment variables before starting threads if your host
cannot change its environment in a multithreaded process. Keep the environment
stable across registration. A path supplied as a cache directory may appear
in upstream diagnostics. Use a path without credentials or sensitive data.

## Build and verify

Use Ubuntu 24.04 x64 with CMake, Ninja, GCC and Python 3.12 or later, with
recursive submodules initialized. The SDK fetch also pins the Khronos C++
headers compatible with the vendored OpenCL C headers.

```sh
sdk="$(python3 tools/openvino_sdk.py --output build/openvino-sdk --with-opencl-headers)"
python3 tools/build.py linux --arch x64 --backend openvino --openvino-sdk "$sdk"
python3 tools/package_openvino_sidecar.py \
  --build-dir bin/linux/x64-openvino --sdk "$sdk" \
  --directory build/linux-x64-openvino/openvino-payload --output build/openvino.tar.gz
python3 tools/validate_openvino_sidecar.py build/linux-x64-openvino/openvino-payload --sdk "$sdk"
```

The release and pull request pair jobs build the core and sidecar
independently and run the pair with the published layout. The wrapper
contract job also tests loader rejections and exit with a live context.
On an SDK bump, review the EULA and `redist.txt` changes and re-run the
byte-for-byte SDK and license checks.

## Community NPU qualification

Run on both Lunar Lake and Panther Lake and record CPU model, distro, kernel,
`ivpu` driver, firmware, Intel user-mode driver and Level Zero loader versions.
Capture the native tag, asset SHA-256, exact model and quantization, and the
owner status, detail and driver version. Use upstream `llama-cli` with the
same llama.cpp and Intel runtime versions as the control.

- Check enumeration with the kernel driver absent, with `/dev/accel` access
  denied, with the Level Zero loader absent, and with a working configuration.
- On a host with another `/dev/accel/accel*` device (for example AMD XDNA)
  and no Intel NPU, record the result of an NPU request. The diagnosis treats
  any `accel*` node as the NPU, so it can return `MISSING_DRIVER` or
  `DEVICE_ACCESS_DENIED` instead of `NO_DEVICE`. The result stays typed and
  abort-free.
- On a working device, verify actual NPU placement, decoded output against
  the control, cold and warm start with the cache directory, and a clean
  exit with a live context after joining the worker.
- Use `LD_DEBUG=files` to identify the NPU compiler loader, VM runtime and
  selected compiler. Record whether the Intel driver maps a separate
  `libopenvino*` object and whether this returns `FOREIGN_RUNTIME`.
- Try a Gated DeltaNet model and record the result of requiring the
  in-plugin compiler, which is outside the archive.
- On the Dart consumer follow-up, check the produced `flutter build linux`
  and `dart build` bundles with `readelf -d`. Confirm `DT_RPATH=$ORIGIN`,
  unchanged `plugins.xml` and a flat directory of regular files.

The hosted CPU-plugin runs cover packaging, registration and CPU inference.
NPU behavior, driver-side runtime loading and the consumer build checks
remain qualification items.
