# Cohere Transcribe 2.0 Cuckoo: Data-Free 4-Bit Builds for GPU and Pure CPU

**Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388))  
**Publication Date:** December 13, 2026  
**Document:** Main release article for Cohere Transcribe 2.0 Cuckoo (2.15B and Nano 456M data-free spherical builds, encoder connectome forensics, Open ASR Leaderboard v1.18.2 verification, conversational speech evaluation, and GPU/CPU memory and speed benchmarks)  
**Format Specification:** [SPH_V30_COHERE_SPEC.md](../docs/SPH_V30_COHERE_SPEC.md) · **Русская версия:** [ARTICLE_RU.md](ARTICLE_RU.md)  
**Repositories:** [GitHub](https://github.com/Nondual-Observer/cohere-transcribe-2-cuckoo) · [Hugging Face 2.15B](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo) · [Hugging Face Nano](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-Nano-DOT-Cuckoo)  
**Theoretical Foundation (DOT):** *Distinction Observable Theory* ([Part I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643))  
**Russian Patent Applications (FIPS):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, No. 2026138397, No. 2026138399.

---

## 1. Introduction

Cohere Transcribe 2.0 (2.15B parameters) and its compact sibling Cohere Transcribe 2.0 Nano (456M parameters) lead the Hugging Face Open ASR Leaderboard across 14 languages while suppressing hallucinations on silent audio. In native 16-bit BF16 precision, however, the flagship model occupies 4.30 GB on disk, demands nearly 5 GB of GPU memory at runtime, and takes over 50 seconds to initialize in PyTorch on entry-level GPUs. At the same time, practitioners quickly discovered that standard uniform 4-bit quantization degrades this architecture sharply due to extreme outliers inside feed-forward down-projections and folded BatchNorm channels.

This work packages both Cohere Transcribe 2.0 (2.15B) and Cohere Transcribe 2.0 Nano (456M) into standalone, 100% data-free 4-bit `.sph` containers without fine-tuning or calibration audio. Every weight matrix, float64-folded BatchNorm layer, exact FP32 Slaney mel filterbank, and the complete 16,384-token SentencePiece vocabulary live inside one binary file, executed directly without 16-bit unpacking across Apple Silicon (MLX Metal), NVIDIA GPUs (native CUDA C++17), and pure CPU (C++17 AVX2 / NEON).

We evaluated all four builds across four hardware environments: NVIDIA Tesla T4 (CUDA), Apple M1 Max GPU (32 GB unified memory, Metal), Google Colab Intel Xeon 2.0 GHz x86_64 AVX2 CPU (1 physical core, 2 threads), and Apple M1 Max ARM64 NEON CPU without GPU acceleration.

- **16-bit (2.15B and Nano):** original unquantized Cohere Transcribe 2.0 (4.30 GB) and Cohere Transcribe 2.0 Nano (0.91 GB) running in the official Hugging Face transformers 5.27 PyTorch engine across Tesla T4 (CUDA FP16), Apple M1 Max (MPS FP16/BF16 and CPU BF16), and Google Colab Intel Xeon (CPU BF16);
- **Cuckoo 2.15B:** data-free spherical 4-bit container `cohere_transcribe_2_cuckoo.sph` weighing 1.15 GB (3.74x smaller than 16-bit);
- **Cuckoo Nano:** data-free spherical 4-bit container `cohere_transcribe_2_nano_cuckoo.sph` weighing 288 MB (3.16x smaller than 16-bit).

**Summary of verified results:**

1. **GPU memory and speed gains on both models.** On NVIDIA Tesla T4, native CUDA C++17 reduces peak VRAM 3.48x for 2.15B and 2.42x for Nano while running 3.33x faster for 2.15B and 3.29x faster for Nano against the official 16-bit baseline. On Apple M1 Max GPU, Cuckoo MLX cuts peak GPU memory 3.33x for 2.15B and 3.24x for Nano while running 2.05x and 2.81x faster than 16-bit FP16.
2. **Pure CPU memory and speed on x86_64 and ARM64.** Without GPU or Python, standalone C++17 cuts peak host RAM 3.96x for 2.15B and 4.23x for Nano on Google Colab Intel Xeon AVX2 while outperforming official 16-bit PyTorch BF16 on both models. On Apple M1 Max CPU, peak RAM drops 3.62x and 3.21x while running 3.26x faster for 2.15B and 2.49x faster for Nano.
3. **Full Open ASR parity on 2.15B and win on Nano.** Across all 7 public splits of Open ASR Leaderboard v1.18.2 (69,884 clips, zero ceiling cutoffs), data-free Cuckoo 2.15B matches 16-bit at 4.40% vs. 4.39% (+0.01 pp). On the same 7 splits, 288 MB Cuckoo Nano lowers average WER by 0.15 pp below published 16-bit Nano (5.07% vs. 5.22%), and also beats our explicit English Tesla T4 control run of 16-bit Nano on noisy URGENT 2024 (8.70% vs. 8.94%).
4. **Conversational and accented English.** Across 3 open dialogue and accented corpora (425 recordings, 15,367 words), Cuckoo 2.15B lowers mean WER by 0.17 pp below 16-bit (6.67% vs. 6.84%, zero loops), while Cuckoo Nano tracks 16-bit Nano closely (7.77% vs. 7.66%) and wins on CORAAL (8.45% vs. 8.50%).

---

## 2. Architecture, Compression, and Encoder Connectome Forensics

Each `.sph` file follows the SPH3V30 v3.0 specification ([SPH_V30_COHERE_SPEC.md](../docs/SPH_V30_COHERE_SPEC.md)) and bundles all acoustic and linguistic assets needed for offline execution.

![Model Specifications: Cohere Transcribe 2.0 (2.15B)](../cards/card_cohere_cuckoo_01_specs_en.png)

*Figure 1a. Architectural specifications of 16-bit, standard 4-bit, and Cuckoo 2.15B (1.15 GB, 27% of original weight size).*

![Model Specifications: Cohere Transcribe 2.0 Nano (456M)](../cards/card_cohere_cuckoo_01b_specs_nano_en.png)

*Figure 1b. Architectural specifications of 16-bit, standard 4-bit, and Cuckoo Nano 456M (288 MB, 32% of original weight size).*

### 2.1 Why Standard 4-Bit Quantization Fails on Cohere Transcribe 2.0

A full weight-and-activation scan across all 48 FastConformer encoder layers of Cohere Transcribe 2.0 (1,280 channels) revealed a striking internal structure explaining both its silence-suppression strength and its quantization fragility.

Out of 1,280 encoder channels, exactly 8 channels carry final LayerNorm weights below 0.01. These 8 channels partition with 100% orthogonality into two specialized buses (2 early + 6 late):

1. **Early Carrier Bus across layers 0 to 12 (2 channels):** all 10 early high-norm feed-forward neurons (layers 5 through 12) write 99.8% to 100% of their output energy with identical sign polarity into channel 1276 and read that same channel back on input, forming a positive-feedback carrier latch fed by three folded-BatchNorm channel spikes in layers 0, 6, and 7.
2. **Middle Phonetic Trunk (layers 13 to 44):** zero extreme super-neurons; this 32-layer core performs smooth acoustic and phonetic processing.
3. **Late Silence-Suppression Bus across layers 45 to 47 (6 channels):** neuron 3395 in layer 45 (15.1x median norm) injects large activation ballast into these 6 near-zero final-norm sink channels to inflate the RMS denominator and suppress decoder output on silence and broadband noise, while neuron 1979 in layer 47 fires in exact counter-phase (all 6 channel signs inverted) immediately before the encoder-to-decoder bridge. In Nano (456M), the identical mechanism collapses cleanly to 4 channels.

Uniform 4-bit quantization without orthogonal spreading destroys both the extreme `down_proj` rows feeding these buses and the high-gain folded BatchNorm channels (reaching 559x gain in Nano layer 19).

### 2.2 Four Mechanisms in Cuckoo 2.15B and Nano

1. **Blockwise FWHT-64 rotation and spherical S63 codebook.** Every linear weight matrix is rotated along input groups of 64 by the normalized 64-point Walsh-Hadamard transform before mapping to our 16-level spherical codebook with one float16 group scale (4.25 bits per weight). In Nano, this single transform reduces layer 20 `down_proj` crest factor from 166.3 down to 30.4 and cuts kurtosis from 923.1 to 24.8.
2. **Targeted 8-bit protection matched to model capacity.** In the 2.15B flagship, only 3 structural anchor matrices remain in 8-bit (`enc.pre.out.w`, `dec.encoder_bridge.w`, and tied embeddings), while all 664 encoder and decoder linear layers stay in 4-bit. In Nano (456M), residual post-rotation peaks in down-projections and the compact 4-layer decoder benefit from 5-iteration data-free L2 alternating least-squares (ALS-5) scale fitting on all 264 4-bit encoder projections plus 8-bit protection on all 24 `conv.pw2` layers and all 4 decoder blocks, totaling 71 8-bit matrices in 288 MB.
3. **Exact float64 BatchNorm folding and embedded FP32 DSP.** Every Conformer BatchNorm1d layer is algebraically folded into its preceding depthwise Conv1d kernel in float64 during conversion, eliminating runtime BatchNorm overhead and preventing precision drift. Both the 128-bin Slaney mel filterbank and 400-sample Hann window remain in exact FP32 inside the container.
4. **Online speech-rate anti-loop guard.** The decoder enforces a dynamic speech-rate ceiling (`2 * encoder_frames + 16`) alongside an n-gram repetition guard to halt runaway loops without truncating legitimate speech.

### 2.3 Why Data-Free Beats Calibrated H64-GPTQ on Open ASR

Our converter also includes a clean-room Hessian-compensated quantization mode (`--h64-gptq`) that applies Cholesky error compensation inside the rotated FWHT-64 basis using a pure 16-bit calibration stream (116 disjoint validation clips across 14 languages and multi-SNR noise, zero test overlap). Direct ablation on 2.15B (identical 1.15 GB size) exposed a clear domain-generalization trade-off:

- On in-domain 14-language `tests/samples.json` (28 clips, FLEURS domain), `--h64-gptq` raised exact character matches from 21/28 (0.610% CER) to 25/28 (0.098% CER), lowered 3-suite conversational WER from 6.67% to 6.61%, and improved VoiceCodeBench from 6.91% to 6.60%.
- Across out-of-distribution Open ASR Leaderboard public splits, however, 100% data-free Cuckoo 2.15B outperformed `--h64-gptq` on 4 of 5 tested splits with 1 tie: AMI-Cleaned (6.54% vs. 6.60%), Earnings-22 (4.17% vs. 4.37% on financial calls), URGENT 2024 (6.91% vs. 6.93%), VoxPopuli (1.31% vs. 1.34%), and Monsoon-IN (2.73% tie).

Because zero-data spherical quantization preserves out-of-distribution generalization without inheriting calibration bias, both shipped `.sph` files are 100% data-free, while `--h64-gptq` remains available in the converter for domain-specific custom builds.

---

## 3. Full Speech Recognition Benchmarks

### 3.1 Open ASR Leaderboard v1.18.2 (9 Public Splits, 71,184 Clips, 162.1 Hours)

All 9 public splits were evaluated at 100% split coverage under greedy decoding with a 512-token cap per 35-second window (beam = 1) following the exact Hugging Face Open ASR Leaderboard v1.18.2 and Cohere PR #325 protocol: `clean` transcript mode on SPGISpeech, `verbatim` mode with punctuation on all other splits, official English text normalization, and `kaldialign` edit distance with compound-word merging.

![Open ASR Leaderboard v1.18.2 Benchmarks: 2.15B (EN)](../cards/card_cohere_cuckoo_04_open_asr_en.png)

*Figure 2a. Full-split WER for Cohere Transcribe 2.0 (2.15B): official 16-bit vs. data-free 1.15 GB Cuckoo 2.15B (4.39% vs. 4.40% 7-split average, zero cutoffs).*

![Open ASR Leaderboard v1.18.2 Benchmarks: Nano 456M (EN)](../cards/card_cohere_cuckoo_04b_open_asr_nano_en.png)

*Figure 2b. Full-split WER for Cohere Transcribe 2.0 Nano (456M): official 16-bit Nano vs. data-free 288 MB Cuckoo Nano (5.22% vs. 5.07% 7-split average, zero cutoffs).*

Against Cohere's published 16-bit Nano Open ASR table (5.22% average, 9.82% on noisy URGENT 2024), data-free 288 MB Cuckoo Nano lowers 7-split WER by 0.15 pp to 5.07%. To ensure a strict apples-to-apples comparison on URGENT 2024 without any language-detection discrepancy, we also evaluated official 16-bit Nano directly on Tesla T4 with explicit `language=en` and `verbatim` mode: 16-bit Nano scored 8.94% WER (5.09% adjusted 7-split average), confirming that 288 MB Cuckoo Nano with ALS-5 outlier clipping genuinely improves noisy speech accuracy by 0.24 pp (8.70% vs. 8.94%).

| Open ASR Split (100%) | 16-bit 2.15B ↓ | Cuckoo 2.15B ↓ | 16-bit Nano ↓ | Cuckoo Nano ↓ |
| :--- | :---: | :---: | :---: | :---: |
| AMI-Cleaned (7,715) | 6.52% | **6.54%** | 7.70% | 7.73% |
| Earnings-22-Cleaned-AA (341) | 4.27% | **4.17%** | 5.05% | 5.07% |
| GigaSpeech-Cleaned (18,757) | 7.11% | **7.15%** | 7.33% | **7.32%** |
| SPGISpeech clean (39,341) | 1.98% | **1.98%** | 2.18% | **2.18%** |
| URGENT 2024 noisy (1,000) | 6.77% | **6.91%** | 9.82% (8.94%*) | **8.70%** |
| Monsoon Indian EN (2,102) | 2.75% | **2.73%** | 2.85% | 2.89% |
| VoxPopuli-Cleaned-AA (628) | 1.34% | **1.31%** | 1.60% | **1.60%** |
| **7-Split Public Avg (69,884)** | **4.39%** | **4.40%** | **5.22% (5.09%*)** | **5.07%** |
| URGENT 2024 Clean (1,000) | n/a | **3.86%** | n/a | 4.21% |
| VoiceCodeBench (300) | n/a | **6.91%** | n/a | 7.49% |

*Note: Zero healthy ceiling cutoffs occurred across all 71,184 clips for 2.15B (162.1 hours on Tesla T4 CUDA C++17, 30.6 – 44.8x real-time) and all 71,184 clips for Nano (162.1 hours on Apple M1 Max MLX, 53.8 – 114.3x real-time). `*` marks our explicit `language=en` Tesla T4 control run for 16-bit Nano on URGENT 2024.*

### 3.2 Conversational and Accented English (425 Recordings, 15,367 Words)

Because private conversational benchmarks on the Open ASR Leaderboard are held out behind closed access, we constructed a transparent three-corpus open proxy spanning spontaneous telephone dialogue (VoiceArena Monsoon-US, 382 clips), non-native accented speech (LIVA Accented English across Arabic, Filipino, and West African speakers, 39 turns), and 4 long spontaneous regional interviews from CORAAL (Washington DC and Valdosta GA, 41 minutes and 6,200 words). All four builds ran head-to-head on identical Apple M1 Max hardware.

![Conversational and Accented English Benchmarks: 2.15B (EN)](../cards/card_cohere_cuckoo_05_conversational_en.png)

*Figure 3a. Head-to-head WER for 2.15B across three open conversational and accented corpora on Apple M1 Max (6.84% vs. 6.67%, -0.17 pp, zero loops).*

Cuckoo 2.15B reduced average WER by 0.17 pp compared with the unquantized 16-bit original (6.67% vs. 6.84%), winning Monsoon-US (2.90% vs. 2.96%) and LIVA Accented (9.38% vs. 9.86%) while staying within 0.04 pp on CORAAL (7.73% vs. 7.69%).

![Conversational and Accented English Benchmarks: Nano 456M (EN)](../cards/card_cohere_cuckoo_05b_conversational_nano_en.png)

*Figure 3b. Head-to-head WER for Nano 456M across the same three conversational and accented corpora (7.66% vs. 7.77%, winning CORAAL 8.45% vs. 8.50%).*

Cuckoo Nano (288 MB) tracked 912 MB 16-bit Nano closely at 7.77% vs. 7.66% across the three dialogue corpora and outperformed 16-bit Nano on long spontaneous CORAAL interviews (8.45% vs. 8.50%).

### 3.3 Silence Stress Test and 14-Language Verification

On a 50-clip stress suite of digital silence, white noise, pink noise, and low-SNR room tone (700 seconds total, no external VAD), Cuckoo 2.15B produced clean empty outputs on 48 of 50 clips (96% clean at 58.5x real-time), confirming that the late counter-phase silence gate survives 4-bit compression intact. On each base model's official 28-clip 14-language golden suite (`tests/samples.json`), both 16-bit originals score 28/28 (0.000% CER), data-free Cuckoo 2.15B reaches 0.610% CER (21/28 exact), and data-free Cuckoo Nano reaches 0.451% CER (19/28 exact).

---

## 4. Memory and Speed on GPU and Pure CPU

All speed and memory benchmarks were executed in isolated fresh processes on the same English audio suite so cold-load time, driver-reported VRAM, and process RSS reflect real deployment behavior without warm-cache artifacts.

![Runtime Memory on NVIDIA Tesla T4 and Apple M1 Max (EN)](../cards/card_cohere_cuckoo_02_memory_en.png)

*Figure 4. Disk weight size (solid lower bar) and peak active GPU memory (upper segment) across NVIDIA Tesla T4 and Apple M1 Max for both 2.15B and Nano.*

On NVIDIA Tesla T4, native CUDA C++17 cuts peak VRAM 3.48x for 2.15B (4.89 GB to 1.41 GB) and 2.42x for Nano (1.27 GB to 0.52 GB). On Apple M1 Max against the official 16-bit PyTorch MPS runtime, peak GPU memory drops 3.33x for 2.15B (5.17 GB to 1.55 GB) and 3.24x for Nano (1.85 GB to 0.57 GB).

![Inference Speed on NVIDIA Tesla T4 and Apple M1 Max (EN)](../cards/card_cohere_cuckoo_03_speed_en.png)

*Figure 5. Short-clip GPU transcription speed (times real-time) against the official 16-bit FP16 PyTorch baseline on NVIDIA Tesla T4 and Apple M1 Max (beam = 1).*

Native CUDA C++17 outperforms 16-bit by 3.33x on 2.15B and 3.29x on Nano on Tesla T4. On Apple M1 Max GPU, Cuckoo MLX beats 16-bit FP16 by 2.05x on 2.15B and 2.81x on Nano, and runs over 4x faster than default BF16 on both models.

![Runtime Memory on Pure CPU C++17 (EN)](../cards/card_cohere_cuckoo_06_cpu_memory_en.png)

*Figure 6. Pure CPU host RAM footprint without GPU acceleration on Google Colab Intel Xeon AVX2 (2 threads) and Apple M1 Max NEON (8 threads).*

On Google Colab Intel Xeon (1 physical core, 2 threads, AVX2), standalone C++17 reduces peak host RAM 3.96x for 2.15B (5.36 GB to 1.36 GB) and 4.23x for Nano (1.97 GB to 0.47 GB). On Apple M1 Max ARM64 CPU, peak host RAM drops 3.62x for 2.15B (5.02 GB to 1.39 GB) and 3.21x for Nano (1.58 GB to 0.49 GB).

![Inference Speed on Pure CPU C++17 (EN)](../cards/card_cohere_cuckoo_07_cpu_speed_en.png)

*Figure 7. Pure CPU transcription speed (times real-time) without GPU acceleration on Google Colab Intel Xeon AVX2 (2 threads) and Apple M1 Max NEON (8 threads, beam = 1).*

On pure CPU without Python, C++17 AVX2 beats official 16-bit BF16 on Google Colab Intel Xeon for both 2.15B and Nano (including single-thread runs). On Apple M1 Max NEON, Cuckoo runs 3.26x faster for 2.15B on 8 threads, 2.49x faster for Nano on 8 threads, and 2.14x faster for Nano on a single core; exact numbers appear in Table 4.2 below.

### 4.1 GPU Head-to-Head Summary

| Hardware and Engine | Model | File Size | Cold Load | Peak GPU | Speed (x RT) ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| NVIDIA Tesla T4 (Official PyTorch FP16) | 16-bit 2.15B | 4.30 GB | 54.26 s | 4.89 GB | 14.9x |
| NVIDIA Tesla T4 (CUDA C++17) | **Cuckoo 2.15B** | **1.15 GB** | **1.39 s** | **1.41 GB** | **49.7x** |
| NVIDIA Tesla T4 (Official PyTorch FP16) | 16-bit Nano | 0.91 GB | 2.56 s | 1.27 GB | 24.7x |
| NVIDIA Tesla T4 (CUDA C++17) | **Cuckoo Nano** | **0.29 GB** | **2.24 s** | **0.52 GB** | **81.4x** |
| Apple M1 Max (Official PyTorch MPS FP16) | 16-bit 2.15B | 4.30 GB | 2.02 s | 5.17 GB | 20.8x |
| Apple M1 Max (Official PyTorch MPS BF16) | 16-bit 2.15B | 4.30 GB | 4.72 s | 5.17 GB | 9.35x |
| Apple M1 Max (MLX Metal) | **Cuckoo 2.15B** | **1.15 GB** | **0.92 s** | **1.55 GB** | **42.7x** |
| Apple M1 Max (Official PyTorch MPS FP16) | 16-bit Nano | 0.91 GB | 0.82 s | 1.85 GB | 38.6x |
| Apple M1 Max (Official PyTorch MPS BF16) | 16-bit Nano | 0.91 GB | 0.79 s | 1.85 GB | 27.0x |
| Apple M1 Max (MLX Metal) | **Cuckoo Nano** | **0.29 GB** | **0.15 s** | **0.57 GB** | **108.6x** |

### 4.2 Pure CPU Head-to-Head Summary

| Hardware and Engine | Model | File Size | Cold Load | Peak RAM | Speed (x RT) ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Colab Intel Xeon AVX2 (PyTorch BF16, 2t) | 16-bit 2.15B | 4.30 GB | 3.09 s | 5.36 GB | 0.43x |
| Colab Intel Xeon AVX2 (Pure C++17, 2t) | **Cuckoo 2.15B** | **1.15 GB** | 5.11 s | **1.36 GB** | **0.48x** |
| Colab Intel Xeon AVX2 (PyTorch BF16, 2t) | 16-bit Nano | 0.91 GB | 1.15 s | 1.97 GB | 1.90x |
| Colab Intel Xeon AVX2 (Pure C++17, 2t) | **Cuckoo Nano** | **0.29 GB** | 1.51 s | **0.47 GB** | **2.41x** |
| Colab Intel Xeon AVX2 (PyTorch BF16, 1t) | 16-bit Nano | 0.91 GB | 0.91 s | 1.95 GB | 1.91x |
| Colab Intel Xeon AVX2 (Pure C++17, 1t) | **Cuckoo Nano** | **0.29 GB** | **0.23 s** | **0.47 GB** | **2.22x** |
| Apple M1 Max CPU (PyTorch BF16, 8t) | 16-bit 2.15B | 4.30 GB | 0.67 s | 5.02 GB | 0.66x |
| Apple M1 Max CPU (Pure C++17, 8t) | **Cuckoo 2.15B** | **1.15 GB** | 1.05 s | **1.39 GB** | **2.15x** |
| Apple M1 Max CPU (PyTorch BF16, 8t) | 16-bit Nano | 0.91 GB | 0.38 s | 1.58 GB | 3.05x |
| Apple M1 Max CPU (Pure C++17, 8t) | **Cuckoo Nano** | **0.29 GB** | **0.12 s** | **0.49 GB** | **7.59x** |
| Apple M1 Max CPU (PyTorch BF16, 1t) | 16-bit Nano | 0.91 GB | 0.38 s | 1.58 GB | 1.73x |
| Apple M1 Max CPU (Pure C++17, 1t) | **Cuckoo Nano** | **0.29 GB** | **0.09 s** | **0.49 GB** | **3.70x** |

*Note: All official baselines were measured with Hugging Face transformers 5.27+ and PyTorch on the exact same 35.7 s official English clips (71.4 s on T4). By default `from_pretrained` loads checkpoint-native BF16; forcing FP32 on CPU accelerates BLAS (1.08x / 3.80x on Colab Xeon, 2.99x / 8.79x on Apple M1 Max) at the cost of 10.72 GB / 3.81 GB RAM on Xeon and 13.56 GB / 3.51 GB RAM on M1 Max (7.2x to 9.8x more RAM than Cuckoo C++17).*

---

## 5. Limitations, Engineering Notes, and Reproducibility

1. **Language coverage.** Both base models support exactly 14 languages (Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish, and Vietnamese). Russian is not included in Cohere Transcribe 2.0; for 100-language coverage including Russian, see our companion Whisper-Large-v3 Cuckoo release.
2. **Long audio and chunking.** Cohere Transcribe 2.0 uses a 35-second encoder window. Both `run_cohere.py` and `server_cohere.py` automatically segment recordings longer than 35 seconds (with optional `--vad energy` or `--vad silero` for stream silence filtering).
3. **Transcript mode selection.** Following Cohere PR #325, SPGISpeech expects `--mode clean` (omitting filler words), whereas conversational and verbatim benchmarks expect `--mode verbatim` (default). Using `clean` mode on verbatim conversational audio increases deletions by 1.3 to 2.6 pp even in 16-bit BF16.
4. **Full offline verification.** Every checksum, unit test, converter roundtrip, and scoring formula can be verified locally without GPU via `python3 verification/verify_repo_integrity.py` and `python3 -m unittest discover -s tests -v`.

---

## 6. References

- Cohere Labs (2026). *Cohere Transcribe 2.0 and Cohere Transcribe 2.0 Nano*. Hugging Face Model Hub: CohereLabs/cohere-transcribe-2.0 and CohereLabs/cohere-transcribe-2.0-nano (Apache-2.0).
- Srivastav, V. et al. (2025). *Open ASR Leaderboard v1.18.2: Standardized Speech Recognition Evaluation*. Hugging Face (`huggingface/open_asr_leaderboard`).
- Conneau, A. et al. (2022). *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech*. IEEE SLT.
- Kendall, T., & Farrington, C. (2021). *The Corpus of Regional African American Language (CORAAL)*. University of Oregon.
- Zhuk, I. M. (2026). *Distinction Observable Theory (DOT)*, Parts I and II. Preprints `2612.00140v1`, `2612.00141v1`, DOI: `10.5281/zenodo.23481643`.
