# Qwen4-35B-A3B (`q4_lite`) Reference Rig & Config Templates

Reference build commands, pack setup, and portable server config templates for running **Qwen4-35B-A3B-OBLITERATED** on this branch (`feat/qwen4-35b-a3b`) targeting a 12 GB VRAM / 32 GB RAM / NVMe SSD Windows CUDA (`sm_89`) rig.

## Reference Hardware & Toolchain

- **GPU:** NVIDIA RTX 4070 SUPER 12 GB (`sm_89` Ada Lovelace)
- **CPU / RAM:** 6-core AVX-512 CPU + 32 GB RAM
- **Storage:** PCIe Gen4 NVMe SSD (direct-IO external PLE/engram streaming)
- **Toolchain:** Windows x64, MSVC `14.44` (VS 2022), CUDA Toolkit `12.6`, Ninja, CMake, Python `3.14`

---

## Build From Source

Run inside a **VS 2022 x64 Native Tools Command Prompt** with CUDA 12.x on `PATH`:

### 1. Engine (`strata.exe`)
```powershell
cmake -S engine -B build-win -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_GEOMETRY=q4_lite `
  -DSTRATA_ENABLE_CUDA=ON `
  -DCMAKE_CUDA_ARCHITECTURES=89 `
  -DSTRATA_NATIVE_EXPERTS=ON `
  -DSTRATA_OWN_CPU_QUANT=ON `
  -DSTRATA_BUILD_TESTS=ON
cmake --build build-win --target strata
```
*(Adjust `-DCMAKE_CUDA_ARCHITECTURES` for other NVIDIA GPU architectures. To run KV/attention parity tests after engine changes, build and run `kv_tq_parity`, `qsa_prompt_attn_parity`, `kv_hybrid_parity`, `kv_stream_parity`, and `kv_q4_parity`.)*

### 2. Vision Sidecar (`strata-vision.exe`)
```powershell
cmake -S terminal/tools/vision -B build-vision -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_VISION_CUDA=ON `
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-vision
```

---

## External Model Assets

| Asset | Size | Source Repo | Expected Relative Path under `<MODELS_DIR>` |
| --- | ---: | --- | --- |
| **Daily Driver GGUF (`GSQ-IQ3_S-Slim`)** | `18.61 GB` | [`IceKnight/Qwen4-35B-A3B-OBLITERATED-GGUF`](https://huggingface.co/IceKnight/Qwen4-35B-A3B-OBLITERATED-GGUF) | `Qwen4-35B-A3B-OBLITERATED-GGUF/Qwen4-35B-A3B-OBLITERATED-no-ple-GSQ-IQ3_S-Slim.gguf` |
| **Baseline GGUF (`Q4_K_XL`)** | `25.40 GB` | [`IceKnight/Qwen4-35B-A3B-OBLITERATED-GGUF`](https://huggingface.co/IceKnight/Qwen4-35B-A3B-OBLITERATED-GGUF) | `Qwen4-35B-A3B-OBLITERATED-GGUF/Qwen4-35B-A3B-OBLITERATED-no-ple-Q4_K_XL.gguf` |
| **Shared `Q8_0` Engram (PLE)** | `20.75 GiB` | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file`) | `Qwen4-35B-A3B-GGUF/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` |
| **Vision Projector (`mmproj-BF16`)** | `861 MB` | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | `Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf` |
| **Looped `T=2` Adapter** | `141 MB` | [`strata-engine/Qwen4-35B-A3B-Strata`](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) | `Qwen4-35B-A3B-GGUF/loop/Qwen4-35B-A3B-Loop.safetensors` |
| **Dec 7 Updated MTP (`Q4_K`)** | `~500 MB` | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf`) | Extracted into `<PACKS_DIR>/qwen4-35b-a3b-obliterated-q4_k_xl/mtp/rt/` |

---

## Building Packs

1. **Main model pack (`dense.bin` + `tokenizer/`):**
   ```powershell
   python terminal/tools/iq_pack.py `
     --gguf <MODELS_DIR>/Qwen4-35B-A3B-OBLITERATED-GGUF/Qwen4-35B-A3B-OBLITERATED-no-ple-GSQ-IQ3_S-Slim.gguf `
     --out  <PACKS_DIR>/qwen4-35b-a3b-obliterated-gsq-iq3s-slim `
     --compat-bf16 --allow-missing-ple
   ```
   *(Repeat with `Q4_K_XL` if needed.)*

2. **Shared Dec 7 `Q4_K` MTP runtime pack:**
   ```powershell
   python terminal/tools/mtp_rt.py `
     --gguf <path-to>/mtp-Qwen4-35B-A3B-Q4_K.gguf `
     --out  <PACKS_DIR>/qwen4-35b-a3b-obliterated-q4_k_xl/mtp/rt `
     --from-model-gguf
   ```

---

## Portable Config Templates (`docs/qwen4-rig/`)

Four server config templates are included in [`docs/qwen4-rig/`](qwen4-rig/):
- `strata-qwen4-35b-a3b-obliterated-gsq-iq3s-slim.json` — Stock `T=1` + MTP `Q4_K` (`--spec 5`)
- `strata-qwen4-35b-a3b-obliterated-gsq-iq3s-slim-loop.json` — Looped `T=2` + MTP `Q4_K` (`--spec 4`, `loop_direct_t1: true`)
- `strata-qwen4-35b-a3b-obliterated-q4_k_xl.json` — Stock `T=1` + MTP `Q4_K` (`--spec 4`)
- `strata-qwen4-35b-a3b-obliterated-q4_k_xl-loop.json` — Looped `T=2` + MTP `Q4_K` (`--spec 4`, `loop_direct_t1: true`)

Copy a template outside git (or into the repo root where `strata-*.json` is gitignored) and replace these four placeholders before running `python terminal/serve/server.py --engine strata --config <config.json> --port 8080`:
- `<POLYSTRATA_DIR>` — path to this checkout
- `<PACKS_DIR>` — directory holding your generated packs
- `<MODELS_DIR>` — parent directory holding the downloaded GGUF/engram/mmproj/loop folders
- `<CUDA_BIN>` — path to your CUDA 12.x `bin/` directory

### Key Tuned Flags
- **Context & KV:** `--max-context 262144 --kv tq4p --kv-resident 32768 --resident-budget-gib 12`
- **PLE / Experts:** `--ple-io direct --expert-cache auto --mmap-experts --pcie-frac 0.45 --host-core last`
- **Speculative Decoding:** `--mtp-hnorm stream --mtp-q4 all --spec-min-p 0.55` (`--spec 5` for `GSQ-IQ3_S-Slim` `T=1`; `--spec 4` for `T=2` and `Q4_K_XL`)
- **Sampling (OBLITERATUS thinking default):** `temperature=0.7`, `top_p=0.95`, `min_p=0.08`, `top_k=0`
- **Vision:** CPU sidecar (`gpu: false`, `threads: 6`) to keep VRAM reserved for MoE experts
