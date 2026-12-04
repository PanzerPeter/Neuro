# Device math libraries

The GPU vendors' device math libraries, linked into every GPU kernel that calls a math function.
`gpu.rs` embeds them in `neuroc` with `include_bytes!`, so a compile links the same bits on every
machine and needs no CUDA toolkit or ROCm device libraries installed.

| File | Source | License |
| --- | --- | --- |
| `libdevice.10.bc` | CUDA Toolkit 13.5, `nvvm/libdevice/` | NVIDIA CUDA EULA, which lists the file as distributable ([LICENSE-libdevice.txt](LICENSE-libdevice.txt)) |
| `ocml.bc`, `ockl.bc` | ROCm-Device-Libs 10.2, `amdgcn/bitcode/` | University of Illinois/NCSA ([LICENSE-rocm-device-libs.txt](LICENSE-rocm-device-libs.txt)) |

The files are not covered by this repository's license. To update one, copy it from the newer
release, check that `llvm-dis` from the LLVM the build uses reads it, and record the release here.
