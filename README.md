# Cohere Transcribe 2.0 Cuckoo (1.15 GB 2.15B & 288 MB Nano)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[Русский README](README_RU.md)** · **[Article (EN)](article/ARTICLE_EN.md)** · **[Статья (RU)](article/ARTICLE_RU.md)** · **[Hugging Face Weights](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo)** · **[Cuckoo Collection](https://huggingface.co/collections/Nondual-Observer/dot-cuckoo-data-free-4-bit-models-6b1d06c171bfb89b06c3bdc4)** · **[.sph Spec](docs/SPH_V30_COHERE_SPEC.md)** · **[Datasets & Licenses](DATASETS_AND_LICENSES.md)**

> **Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Base models:** [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2.15B, Apache-2.0) and [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (456M, Apache-2.0)  
> **Weights:** [Hugging Face](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo) (`cohere_transcribe_2_cuckoo.sph`, `cohere_transcribe_2_nano_cuckoo.sph`)  
> **Theory (DOT):** [Part I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **License:** Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)). **No patent license is granted for commercial use.**  
> **Patent Pending (FIPS, RU):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007.

Cohere Transcribe 2.0 Cuckoo packs both Cohere Transcribe 2.0 (2.15B parameters, 14 languages) and Cohere Transcribe 2.0 Nano (456M parameters, 14 languages) into standalone data-free 4-bit files without fine-tuning or calibration audio. Weights, float64-folded BatchNorm, exact FP32 Slaney mel filterbanks, and the full 16,384-token SentencePiece vocabulary live inside a single `.sph` container, while zero-unpack engines run natively on Apple Silicon (MLX Metal), NVIDIA GPUs (CUDA C++17), and pure CPU (C++17). Full analysis, connectome forensics, and protocols are published in the [release article](article/ARTICLE_EN.md).

![Model Specifications: 16-bit BF16, Cuckoo Nano, and Cuckoo 2.15B](cards/card_cohere_cuckoo_01_specs_en.png)

- **GPU and CPU Memory Footprint:** on NVIDIA Tesla T4, native CUDA C++17 reduces 2.15B peak VRAM 3.48x from 4.89 GB (official PyTorch FP16) down to 1.41 GB. On Apple M1 Max against official transformers 5.27 PyTorch MPS, active GPU memory drops 3.33x for 2.15B (5.17 GB to 1.55 GB) and 3.24x for Nano (1.85 GB to 0.57 GB). On pure C++17 CPU (zero GPU, zero Python), peak RAM drops 3.62x for 2.15B (5.02 GB to 1.39 GB) and 3.21x for Nano (1.58 GB to 0.49 GB).

![Runtime Memory on NVIDIA Tesla T4 and Apple M1 Max (EN)](cards/card_cohere_cuckoo_02_memory_en.png)

- **Inference Speed and Cold Start:** on NVIDIA Tesla T4, native CUDA C++17 runs 3.33x faster than official 16-bit PyTorch FP16 (49.7x vs. 14.9x real-time) with 39x faster startup (1.39 s vs. 54.3 s). On Apple M1 Max GPU, Cuckoo MLX runs 2.05x faster than official PyTorch MPS FP16 for 2.15B (42.7x vs. 20.8x, or 4.57x faster than default BF16 at 9.4x) and 2.81x faster for Nano (108.6x vs. 38.6x, or 4.02x faster than default BF16 at 27.0x). On pure C++17 CPU (8 threads), Cuckoo runs 3.26x faster than official BF16 PyTorch for 2.15B (2.15x vs. 0.66x) and 2.49x faster for Nano (7.59x vs. 3.05x, and 3.70x vs. 1.73x on one single core).

![Inference Speed on NVIDIA Tesla T4 and Apple M1 Max (EN)](cards/card_cohere_cuckoo_03_speed_en.png)

- **Pure CPU Memory (Zero GPU, Zero Python):** on Apple M1 Max ARM64 CPU against official Hugging Face transformers 5.27 PyTorch BF16, standalone C++17 Cuckoo reduces peak RAM 3.62x for 2.15B (5.02 GB to 1.39 GB) and 3.21x for Nano (1.58 GB to 0.49 GB on both 8 threads and 1 core).

![Runtime Memory on Pure CPU C++17 (EN)](cards/card_cohere_cuckoo_06_cpu_memory_en.png)

- **Pure CPU Speed (C++17 NEON / AVX2):** on 8 CPU threads without any GPU, Cuckoo 2.15B runs 3.26x faster than official 16-bit PyTorch BF16 (2.15x vs. 0.66x real-time) and Cuckoo Nano runs 2.49x faster (7.59x vs. 3.05x real-time), while beating PyTorch 2.14x even on one single core (3.70x vs. 1.73x in 0.49 GB RAM).

![Inference Speed on Pure CPU C++17 (EN)](cards/card_cohere_cuckoo_07_cpu_speed_en.png)

- **Full Open ASR Leaderboard v1.18.2 (9 Public Splits, 71,184 Clips, 162.1 Hours, 0% Cutoffs):** across all 7 public leaderboard splits, data-free Cuckoo 2.15B (1.15 GB) reaches 4.40% average WER vs. 4.39% for the 4.30 GB 16-bit original (+0.01 pp parity), beating 16-bit on VoxPopuli (1.31% vs. 1.34%), Earnings-22 (4.17% vs. 4.27%), and Monsoon (2.73% vs. 2.75%), and tying exactly on 100-hour SPGISpeech (1.98%). Data-free Cuckoo Nano (288 MB) achieves 5.07% average across the same 7 splits at 54 – 114x real-time on Apple Silicon.

![Open ASR Leaderboard v1.18.2 Benchmarks (EN)](cards/card_cohere_cuckoo_04_open_asr_en.png)

- **Conversational and Accented English (425 Recordings, 15,367 Words):** evaluated head-to-head on identical Apple M1 Max hardware across Monsoon-US, LIVA Accented (Arabic, Filipino, West African English), and 41-minute CORAAL dialectal interviews, Cuckoo 2.15B lowers mean WER by 0.17 pp below the 16-bit original (6.67% vs. 6.84%, zero loops), and Cuckoo Nano holds 7.77% vs. 7.66% for 16-bit Nano while beating 16-bit Nano on CORAAL (8.45% vs. 8.50%). On a 50-clip silence and broadband-noise stress suite without external VAD, Cuckoo 2.15B outputs clean empty transcripts on 48 of 50 clips (96%).

![Conversational and Accented English Benchmarks (EN)](cards/card_cohere_cuckoo_05_conversational_en.png)

## Open ASR Leaderboard v1.18.2 Summary (100% Splits, beam = 1)

| Open ASR Split (100%) | Samples | Audio (h) | Official 16-bit 2.15B ↓ | **Cuckoo 2.15B (1.15 GB) ↓** | **Cuckoo Nano (288 MB) ↓** | Loops (2.15B / Nano) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| AMI-Cleaned | 7,715 | 7.98 | 6.52% | **6.54%** | 7.73% | 2 / **0** |
| Earnings-22-Cleaned-AA | 341 | 1.92 | 4.27% | **4.17%** | 5.07% | **0** / **0** |
| GigaSpeech-Cleaned | 18,757 | 35.14 | 7.11% | **7.15%** | 7.32% | 8 / 6 |
| SPGISpeech (clean mode) | 39,341 | 100.00 | 1.98% | **1.98%** | 2.18% | **0** / **0** |
| URGENT 2024 (noisy) | 1,000 | 1.92 | 6.77% | **6.91%** | 8.70% | **0** / **0** |
| Monsoon Indian EN | 2,102 | 5.62 | 2.75% | **2.73%** | 2.89% | 4 / 4 |
| VoxPopuli-Cleaned-AA | 628 | 1.98 | 1.34% | **1.31%** | 1.60% | **0** / **0** |
| **7-Split Public Avg** | **69,884** | **154.56** | **4.39%** | **4.40%** | **5.07%** | **14 / 10** |
| URGENT 2024 Clean | 1,000 | 1.92 | n/a | **3.86%** | 4.21% | **0** / **0** |
| VoiceCodeBench (35 – 123 s) | 300 | 5.59 | n/a | **6.91%** | 7.49% | **0** / **0** |

*Official Hugging Face Open ASR Leaderboard v1.18.2 scoring (`kaldialign` with compound merging, official English normalizer, clean mode on SPGISpeech and verbatim mode on all other splits per Cohere PR #325), greedy decoding (beam = 1), zero ceiling cutoffs across all 142,368 evaluated model-clip runs. Full protocols live in the [release article](article/ARTICLE_EN.md) and [`METRICS_CERTIFICATE.json`](verification/METRICS_CERTIFICATE.json).*

## Conversational and Multilingual Verification

| Benchmark (100% Split) | Samples | Metric | 16-bit 2.15B ↓ | **Cuckoo 2.15B ↓** | 16-bit Nano ↓ | **Cuckoo Nano ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Monsoon-US (conversational) | 382 | WER | 2.96% | **2.90%** | 3.17% | 3.31% |
| LIVA Accented (3 accents) | 39 | WER | 9.86% | **9.38%** | 11.30% | 11.54% |
| CORAAL DCB/VLD (41 min) | 4 | WER | 7.69% | 7.73% | 8.50% | **8.45%** |
| **3-Suite Conversational Avg** | **425** | **WER** | **6.84%** | **6.67%** | **7.66%** | **7.77%** |
| Official 28-Clip Golden (14 langs) | 28 | CER vs NeMo | 0.000% | 0.610% (21/28) | 0.000% | 0.451% (19/28) |

*All 4 models evaluated head-to-head on identical Apple M1 Max hardware in verbatim mode with punctuation enabled. Optional Hessian-calibrated converter mode (`--h64-gptq`, 116 disjoint validation clips) raises 2.15B 14-language Golden match to 25/28 (0.098% CER) and lowers 3-suite conversational WER to 6.61% (VoiceCodeBench 6.60%), while shifting corporate Earnings-22 by +0.20 pp; the shipped artifacts remain 100% data-free.*

## Weight Files

| File | Base Model | Exact Size | Compression | SHA-256 |
| :--- | :--- | ---: | :---: | :--- |
| `cohere_transcribe_2_cuckoo.sph` | Cohere Transcribe 2.0 (2.15B) | 1.15 GB (1,147,592,631 bytes) | 3.74x | `4a77e1b8c8781c91b4959d402816c40213741624c0a979781b829a0d23163eb4` |
| `cohere_transcribe_2_nano_cuckoo.sph` | Cohere Transcribe 2.0 Nano (456M) | 288 MB (288,444,919 bytes) | 3.16x | `fae08400c04b28dc55c6a8328d4cb53c324d7aed1b947282cb59b6fb2fc528d1` |

## Engines and Quickstart

- **Apple Silicon (MLX Metal):** macOS 8 – 16 GB RAM, `pip install -r requirements-mlx.txt`, custom Metal zero-unpack kernels.
- **NVIDIA GPU (CUDA C++17):** Linux or Windows 2+ GB VRAM (Nano) or 4+ GB VRAM (2.15B), build via `CMakeLists.txt` with CUDA Toolkit.
- **Pure CPU (C++17, zero GPU):** zero Python required, build via CMake for x86_64 (AVX2) and ARM64 (NEON), thread count `-t`.

```bash
# 1. Download weight containers from Hugging Face (2.15B and/or Nano 456M)
huggingface-cli download Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo \
  cohere_transcribe_2_cuckoo.sph cohere_transcribe_2_nano_cuckoo.sph --local-dir .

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
- `cards/`, `docs/`, `verification/`: EN/RU cards, [format specification](docs/SPH_V30_COHERE_SPEC.md), metrics certificate, and integrity verifier.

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

The engine code, `.sph` container format, converter, and quantized weights are distributed under the **Cuckoo Non-Commercial Research License v1.0** ([LICENSE](LICENSE)) strictly for non-commercial research and personal evaluation. **No patent license is granted for commercial use.** Priority is protected by Russian Patent Applications (FIPS) No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, and No. 2026138007. Upstream attribution for CohereLabs/cohere-transcribe-2.0 and CohereLabs/cohere-transcribe-2.0-nano (Apache-2.0) is retained in [DATASETS_AND_LICENSES.md](DATASETS_AND_LICENSES.md).
