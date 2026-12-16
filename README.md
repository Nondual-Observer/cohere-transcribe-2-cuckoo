# Cohere Transcribe 2.0 Cuckoo 4-bit SPH (1.15 GB 2.15B & 288 MB Nano)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[Русский README](README_RU.md)** · **[Article (EN)](article/ARTICLE_EN.md)** · **[Статья (RU)](article/ARTICLE_RU.md)** · **[Hugging Face 2.15B](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo)** · **[Hugging Face Nano](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-Nano-DOT-Cuckoo)** · **[Cuckoo Collection](https://huggingface.co/collections/Nondual-Observer/dot-cuckoo-data-free-4-bit-models-6b1d06c171bfb89b06c3bdc4)** · **[.sph Spec](docs/SPH_V30_COHERE_SPEC.md)** · **[Datasets & Licenses](DATASETS_AND_LICENSES.md)**

> **Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Base models:** [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2.15B, Apache-2.0) and [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (456M, Apache-2.0)  
> **Weights:** [2.15B repo](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo) (`cohere_transcribe_2_cuckoo.sph`) and [Nano repo](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-Nano-DOT-Cuckoo) (`cohere_transcribe_2_nano_cuckoo.sph`)  
> **Theory (DOT):** [Part I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **License:** Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)). **No patent license is granted for commercial use.**  
> **Patent Pending (FIPS, RU):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, No. 2026138397, No. 2026138399.

Cohere Transcribe 2.0 Cuckoo packs both Cohere Transcribe 2.0 (2.15B parameters, 14 languages) and Cohere Transcribe 2.0 Nano (456M parameters, 14 languages) into standalone data-free Cuckoo 4-bit SPH containers without fine-tuning or calibration audio. Weights, float64-folded BatchNorm, exact FP32 Slaney mel filterbanks, and the full 16,384-token SentencePiece vocabulary live inside a single `.sph` file, while zero-unpack engines run natively on Apple Silicon (MLX Metal), NVIDIA GPUs (CUDA C++17), and pure CPU (C++17 AVX2 / NEON). Full analysis, connectome forensics, and protocols are published in the [release article](article/ARTICLE_EN.md).

![Model Specifications: Cohere Transcribe 2.0 (2.15B)](cards/card_cohere_cuckoo_01_specs_en.png)

Cohere Transcribe 2.0 (2.15B) drops from 4.30 GB in 16-bit BF16 to a single 1.15 GB standalone `.sph` file (3.74x smaller) with only three structural 8-bit anchors and zero calibration data, while the companion Nano 456M build shrinks from 0.91 GB to 288 MB (3.16x smaller).

![Model Specifications: Cohere Transcribe 2.0 Nano (456M)](cards/card_cohere_cuckoo_01b_specs_nano_en.png)

*Cohere Transcribe 2.0 Nano (456M) shrinks from 0.91 GB in 16-bit BF16 to 288 MB (3.16x smaller) using data-free ALS-5 scale fitting plus 8-bit protection on pointwise Conv2 and the 4-layer decoder.*

- **Runtime Memory (2.15B and Nano across CPU, Apple GPU, and NVIDIA GPU):** on Intel Xeon AVX2 without GPU, standalone C++17 reduces peak RAM 3.96x for 2.15B (1.35 GB vs. 5.36 GB) and 4.25x for Nano (0.46 GB vs. 1.97 GB). On Apple M1 Max GPU, active memory drops 3.33x for 2.15B and 3.24x for Nano, while NVIDIA Tesla T4 VRAM drops 3.48x and 2.42x.

![Runtime Memory: Cohere Transcribe 2.0 & Nano (EN)](cards/card_cohere_cuckoo_02_memory_en.png)

- **GPU Inference Speed (Apple M1 Max and NVIDIA Tesla T4):** on Apple M1 Max GPU, Cuckoo MLX reaches 42.7x real-time for 2.15B (2.05x faster than 16-bit FP16) and 108.6x for Nano (2.81x faster than FP16). On NVIDIA Tesla T4, native CUDA C++17 reaches 49.7x for 2.15B (3.33x faster, 39x faster cold load) and 81.4x for Nano (3.29x faster).

![GPU Speed: Cohere Transcribe 2.0 & Nano (EN)](cards/card_cohere_cuckoo_03_speed_gpu_en.png)

- **Pure CPU Speed on x86_64 AVX2 (1 Physical Intel Xeon Core, 2 Threads):** without GPU or Python, standalone C++17 AVX2 accelerates 2.15B 2.33x to real-time parity (1.00x vs. 0.43x) and doubles Nano throughput 2.00x (3.80x vs. 1.90x; 3.59x on 1 thread).

![Pure CPU Speed on x86_64 AVX2 (EN)](cards/card_cohere_cuckoo_03b_speed_cpu_x86_en.png)

- **Pure CPU Speed on ARM64 NEON with SDOT (8 Cores, CPU Only):** C++17 ARM64 reaches 15.7x real-time on 2.15B (**5.26x faster than PyTorch FP32 BLAS**, or 23.8x vs. software-emulated PyTorch BF16) and 33.1x on Nano (**3.77x faster than PyTorch FP32 BLAS**, or 10.9x vs. software BF16; 12.4x on 1 core).

![Pure CPU Speed on ARM64 NEON (EN)](cards/card_cohere_cuckoo_03c_speed_cpu_arm_en.png)

*Why ARM64 CPU matters and why the gap is so wide: this C++17 ARM64 engine targets GPU-less ARM servers (AWS Graviton, Ampere), edge boards like Raspberry Pi 5, smartphones, and Windows ARM laptops, using Apple M1 Max CPU strictly as an 8-core ARM64 benchmark stand (on Mac, use the MLX Metal GPU engine). ARM64 provides 32 vector registers and a native single-instruction 8-bit dot product (SDOT), whereas PyTorch CPU lacks native BF16 matrix instructions on M1 and falls back to slow software conversion; even forced FP32 BLAS stays 3.77x to 5.26x slower while requiring 6x to 9x more RAM.*

- **Open ASR Leaderboard v1.18.2 (69,884 Clips, 154.6 Hours, 0% Cutoffs):** across all 7 full public splits, on the unweighted 7-split macro-average (author self-reported; not yet independently run on the leaderboard), 1.15 GB Cuckoo 2.15B measures 4.40% vs. 4.39% published 16-bit (+0.01 pp; 21/28 exact on 28-clip 14-lang golden set, 0.61% CER; rare loops: AMI 2, GigaSpeech 8, Monsoon 4), while 288 MB Cuckoo Nano measures 5.07% vs. 5.09%* under our matched `language=en` 16-bit T4 control on URGENT 2024 (8.70% vs. 8.94%, -0.02 pp, parity within noise; official leaderboard 16-bit Nano avg is 5.22% with 9.82% on URGENT 2024; rare loops: GigaSpeech 6, Monsoon 4).

![Open ASR Leaderboard v1.18.2 Benchmarks: 2.15B & Nano (EN)](cards/card_cohere_cuckoo_04_open_asr_en.png)

- **Conversational and Accented English (425 Recordings, 15,367 Words):** across Monsoon-US, LIVA Accented, and 41-minute CORAAL interviews on Apple M1 Max, Cuckoo 2.15B lowers mean WER by 0.17 pp below 16-bit (6.67% vs. 6.84%, zero loops on this 425-recording set), while Cuckoo Nano holds 7.77% vs. 7.66% and wins CORAAL (8.45% vs. 8.50%). On a 50-clip silence and noise suite without external VAD, Cuckoo 2.15B stays clean on 48 of 50 clips (96%).

![Conversational and Accented English Benchmarks: 2.15B & Nano (EN)](cards/card_cohere_cuckoo_05_conversational_en.png)

## Open ASR Leaderboard v1.18.2 Summary (100% Splits, beam = 1)

| Open ASR Split (100%) | 16-bit 2.15B ↓ | **Cuckoo 4-bit SPH 2.15B ↓** | 16-bit Nano ↓ | **Cuckoo 4-bit SPH Nano ↓** |
| :--- | :---: | :---: | :---: | :---: |
| AMI-Cleaned (7,715) | **6.52%** | 6.54% | **7.70%** | 7.73% |
| Earnings-22-Cleaned-AA (341) | 4.27% | **4.17%** | **5.05%** | 5.07% |
| GigaSpeech-Cleaned (18,757) | **7.11%** | 7.15% | 7.33% | **7.32%** |
| SPGISpeech clean (39,341) | **1.98%** | **1.98%** | **2.18%** | **2.18%** |
| URGENT 2024 noisy (1,000) | **6.77%** | 6.91% | 9.82% (8.94%*) | **8.70%** |
| Monsoon Indian EN (2,102) | 2.75% | **2.73%** | **2.85%** | 2.89% |
| VoxPopuli-Cleaned-AA (628) | 1.34% | **1.31%** | **1.60%** | **1.60%** |
| **7-Split Public Avg (69,884)** | **4.39%** | **4.40%** | **5.22% (5.09%*)** | **5.07%** |
| URGENT 2024 Clean (1,000) | n/a | **3.86%** | n/a | 4.21% |
| VoiceCodeBench (300) | n/a | **6.91%** | n/a | 7.49% |

*Official Hugging Face Open ASR Leaderboard v1.18.2 scoring (`kaldialign` with compound merging, official English normalizer, clean mode on SPGISpeech and verbatim mode elsewhere per Cohere PR #325), greedy decoding (beam = 1), zero ceiling cutoffs across all 142,368 model-clip runs. Official 16-bit 2.15B and 16-bit Nano columns follow Cohere's published Open ASR v1.18 tables; `*` denotes our apples-to-apples Tesla T4 control run of 16-bit Nano with explicit `language=en` on URGENT 2024 (8.94% WER, giving a 5.09% 7-split average vs. 5.07% for Cuckoo Nano). Full metrics live in [`benchmarks/self_reported_metrics.json`](verification/self_reported_metrics.json).*

## Conversational and Multilingual Verification

| Benchmark (100% Split) | 16-bit 2.15B ↓ | **Cuckoo 4-bit SPH 2.15B ↓** | 16-bit Nano ↓ | **Cuckoo 4-bit SPH Nano ↓** |
| :--- | :---: | :---: | :---: | :---: |
| Monsoon-US (382 clips, WER) | 2.96% | **2.90%** | 3.17% | 3.31% |
| LIVA Accented (39 turns, WER) | 9.86% | **9.38%** | 11.30% | 11.54% |
| CORAAL DCB/VLD (41 min, WER) | 7.69% | 7.73% | 8.50% | **8.45%** |
| **3-Suite Conversational Avg** | **6.84%** | **6.67%** | **7.66%** | **7.77%** |
| Official 28-Clip Golden (14 langs, CER) | 0.000% (28/28) | 0.610% (21/28) | 0.000% (28/28) | 0.451% (19/28) |

*All four models ran head-to-head on identical Apple M1 Max hardware in verbatim mode with punctuation enabled; 14-language Golden CER is measured against each base model's own NeMo reference (`tests/samples.json`). Optional Hessian converter mode (`--h64-gptq`, 116 disjoint validation clips) raises 2.15B Golden match to 25/28 (0.098% CER) and lowers conversational WER to 6.61%, while shifting corporate Earnings-22 by +0.20 pp; the shipped artifacts remain 100% data-free.*

## Weight Files

| File | Base Model | Exact Size | Compression | SHA-256 |
| :--- | :--- | ---: | :---: | :--- |
| `cohere_transcribe_2_cuckoo.sph` | Cohere Transcribe 2.0 (2.15B) | 1.15 GB (1,147,592,631 bytes) | 3.74x | `4a77e1b8c8781c91b4959d402816c40213741624c0a979781b829a0d23163eb4` |
| `cohere_transcribe_2_nano_cuckoo.sph` | Cohere Transcribe 2.0 Nano (456M) | 288 MB (288,444,919 bytes) | 3.16x | `fae08400c04b28dc55c6a8328d4cb53c324d7aed1b947282cb59b6fb2fc528d1` |
| `config.json` | Hugging Face metadata & architecture descriptor | 1.1 KB | n/a | see `SHA256SUMS.txt` |

## Engines and Quickstart

- **Apple Silicon (MLX Metal):** macOS 8 – 16 GB RAM, `pip install -r requirements-mlx.txt`, custom Metal zero-unpack kernels.
- **NVIDIA GPU (CUDA C++17):** Linux or Windows 1+ GB VRAM (Nano) or 2+ GB VRAM (2.15B), build via `CMakeLists.txt` with CUDA Toolkit.
- **Pure CPU (C++17, zero GPU):** zero Python required, build via CMake for x86_64 (AVX2) and ARM64 (NEON), thread count `-t`.

```bash
# 1. Download weight containers and config from Hugging Face (2.15B and/or Nano 456M)
huggingface-cli download Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo \
  cohere_transcribe_2_cuckoo.sph cohere_transcribe_2_nano_cuckoo.sph config.json --local-dir .
# (Nano-only repository: huggingface-cli download Nondual-Observer/Cohere-Transcribe-2.0-Nano-DOT-Cuckoo cohere_transcribe_2_nano_cuckoo.sph config.json --local-dir .)

# 2. Offline integrity and unit test check (0 GPU)
python3 verification/verify_repo_integrity.py
python3 -m unittest discover -s tests -v

# 3. Transcribe on Apple Silicon (MLX), NVIDIA GPU (CUDA), or CPU (supports 14 languages + --srt/--vtt)
python3 run_cohere.py --sph cohere_transcribe_2_cuckoo.sph --audio sample.mp3 --lang auto --srt sample.srt
python3 run_cohere.py --sph cohere_transcribe_2_nano_cuckoo.sph --audio sample.wav --lang en

# 4. Drop-in OpenAI-compatible HTTP server (/v1/audio/transcriptions, /v1/models, /health)
python3 server_cohere.py --sph cohere_transcribe_2_cuckoo.sph --port 8000
curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@sample.mp3 -F model=cohere-transcribe-2-cuckoo -F response_format=verbose_json

# 5. Reproduce Open ASR Leaderboard v1.18.2 splits (add --streaming for zero-cache runs)
python3 eval.py --sph cohere_transcribe_2_cuckoo.sph --splits voxpopuli_aa,earnings22_aa_chunked

# 6. Build native C++17 CPU (and CUDA when nvcc is available)
cmake -S . -B /tmp/cohere_build -DCMAKE_BUILD_TYPE=Release && cmake --build /tmp/cohere_build --parallel
/tmp/cohere_build/cuckoo_cohere --self-test
/tmp/cohere_build/cuckoo_cohere -m cohere_transcribe_2_nano_cuckoo.sph -w sample.wav -l en -t 4
```

Supported languages: Arabic (ar), German (de), Greek (el), English (en), Spanish (es), French (fr), Italian (it), Japanese (ja), Korean (ko), Dutch (nl), Polish (pl), Portuguese (pt), Vietnamese (vi), and Chinese (zh), plus automatic language detection (auto). Pass `--mode clean` to omit filler words or `--mode verbatim` (default) for literal transcription.

## Repository Layout

- `article/`: main release article ([EN](article/ARTICLE_EN.md), [RU](article/ARTICLE_RU.md)).
- `run_cohere.py`, `server_cohere.py`, `eval.py`, and requirements files: unified CLI, Python API, OpenAI-compatible HTTP server, and Open ASR v1.18.2 evaluator.
- `engine/`: Metal/MLX (`metal_mlx/`), native CUDA C++17 (`cuda_cpp/`), pure C++17 CPU (`cpu_cpp/`), and voice activity detection (`vad.py`) with `CMakeLists.txt`.
- `converter/`: standalone container builder ([`convert_cohere_transcribe_2_to_sph.py`](converter/convert_cohere_transcribe_2_to_sph.py)) supporting `--preset 2b`, `--preset nano`, and optional `--h64-gptq`.
- `tests/`: standalone unit and integration test suite (`python3 -m unittest discover -s tests -v`).
- `cards/`, `docs/`, `verification/`: EN/RU cards, [format specification](docs/SPH_V30_COHERE_SPEC.md), self-reported reproducible benchmark logs, and integrity verifier.

## Citation

```bibtex
@misc{zhuk2026coherecuckoo,
  author       = {Zhuk, Igor M.},
  title        = {Cohere Transcribe 2.0 Cuckoo: Data-Free 4-Bit Standalone Builds (2.15B and Nano 456M) for GPU and Pure CPU},
  year         = {2026},
  url          = {https://github.com/Nondual-Observer/cohere-transcribe-2-cuckoo}
}
```

## Research Support

This work is developed as independent open research. Support funds compute and public verification.

| Currency | Network | Address |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## License and Patent Notice

The engine code, `.sph` container format, converter, and quantized weights are distributed under the **Cuckoo Non-Commercial Research License v1.0** ([LICENSE](LICENSE)) strictly for non-commercial research and personal evaluation. **No patent license is granted for commercial use.** Priority is protected by Russian Patent Applications (FIPS) No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, No. 2026138397, and No. 2026138399. Upstream attribution for CohereLabs/cohere-transcribe-2.0 and CohereLabs/cohere-transcribe-2.0-nano (Apache-2.0) is retained in [DATASETS_AND_LICENSES.md](DATASETS_AND_LICENSES.md).
