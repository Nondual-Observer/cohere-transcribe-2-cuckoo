# Cohere Transcribe 2.0 Cuckoo: Data-Free Spherical Builds (4-8s-4 4.6 bpw & Nano 4-8-8 5.1 bpw)

**Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388))  
**Publication Date:** December 13, 2026 (Updated December 27, 2026 for Cuckoo Runtime v0.2.3)  
**Document:** Main release article for Cohere Transcribe 2.0 Cuckoo (2.15B and Nano 456M data-free spherical builds, encoder connectome forensics, Open ASR Leaderboard v1.18.2 verification, conversational speech evaluation, and GPU/CPU memory and speed benchmarks)  
**Format Specification:** [SPH_V30_COHERE_SPEC.md](../docs/SPH_V30_COHERE_SPEC.md) · **Русская версия:** [ARTICLE_RU.md](ARTICLE_RU.md)  
**Repositories:** [GitHub](https://github.com/Nondual-Observer/cohere-transcribe-2-cuckoo) · [Hugging Face 2.15B](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo) · [Hugging Face Nano](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-Nano-DOT-Cuckoo)  
**Theoretical Foundation (DOT):** *Distinction Observable Theory* ([Part I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643))  
**Russian Patent Applications (FIPS):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, No. 2026138397, No. 2026138399.

---

## 1. Introduction

Cohere Transcribe 2.0 (2.15B parameters) and its compact sibling Cohere Transcribe 2.0 Nano (456M parameters) lead the Hugging Face Open ASR Leaderboard across 14 languages while suppressing hallucinations on silent audio. In native 16-bit BF16 precision, however, the flagship model occupies 4.30 GB on disk, demands nearly 5 GB of GPU memory at runtime, and takes over 50 seconds to initialize in PyTorch on entry-level GPUs. At the same time, practitioners quickly discovered that standard uniform 4-bit quantization degrades this architecture sharply due to extreme outliers inside feed-forward down-projections and folded BatchNorm channels.

This work packages both Cohere Transcribe 2.0 (2.15B) and Cohere Transcribe 2.0 Nano (456M) into standalone, 100% data-free 4-bit `.sph` containers without fine-tuning or calibration audio. Every weight matrix, float64-folded BatchNorm layer, exact FP32 Slaney mel filterbank, and the complete 16,384-token SentencePiece vocabulary live inside one binary file, executed directly without 16-bit unpacking across Apple Silicon (MLX Metal), NVIDIA GPUs (native CUDA C++17), and pure CPU (C++17 AVX2 / NEON).

We evaluated all four builds across four practical environments: NVIDIA Tesla T4 (CUDA), Apple M1 Max GPU (Metal), Google Colab Intel Xeon 2.0 GHz x86_64 AVX2 CPU (1 physical core, 2 threads), and ARM64 NEON with SDOT CPU without GPU acceleration (8 cores, measured on Apple M1 Max).

- **16-bit (2.15B and Nano):** original unquantized Cohere Transcribe 2.0 (4.30 GB) and Cohere Transcribe 2.0 Nano (0.91 GB) running in the official Hugging Face transformers 5.27 PyTorch engine across Tesla T4 (CUDA FP16), Apple M1 Max GPU (MPS FP16/BF16), Intel Xeon (x86_64 CPU BF16), and ARM64 CPU (BF16);
- **Cuckoo 4-8s-4 (4.6 bpw) 2.15B:** data-free spherical container `cohere_transcribe_2_cuckoo.sph` weighing 1.15 GB at 4.59 bpw total (3.74x smaller than 16-bit);
- **Cuckoo 4-8-8 (5.1 bpw) Nano:** data-free spherical container `cohere_transcribe_2_nano_cuckoo.sph` weighing 288 MB at 5.06 bpw total (3.16x smaller than 16-bit).

**Summary of verified results:**

1. **GPU memory and speed gains on both models.** Under Cuckoo Runtime v0.2.3 (`6ccfdc6`, C11 ABI v1.7), packed multi-clip GPU batching on NVIDIA Tesla T4 reaches **95.0x real-time** for 2.15B and **177.6x real-time** for Nano across 5 full Open ASR splits totaling 17.0 h (`benchmarks/cohere_open_asr_t4_batched.json`), alongside 10-ms word alignment ABI and SentencePiece byte-fallback fixes. Peak GPU memory drops 3.48x on Tesla T4 and 3.33x on Apple M1 Max for 2.15B (full tables in Section 4.1).
2. **Pure CPU memory and speed without GPU.** Without GPU or Python, standalone C++17 cuts peak host RAM 3.96x for 2.15B and 4.25x for Nano on Intel Xeon AVX2 while accelerating 2.15B 2.33x to real-time parity (1.00x) and Nano 2.00x (3.80x); on 8-core ARM64 NEON with SDOT, Cuckoo reaches 15.7x on 2.15B and 33.1x on Nano.
3. **Full Open ASR parity on 2.15B and win on Nano.** Across all 7 public splits of Open ASR Leaderboard v1.18.2 (69,884 clips, zero ceiling cutoffs), data-free Cuckoo 2.15B matches 16-bit at 4.40% vs. 4.39% (+0.01 pp). On the same 7 splits, 288 MB Cuckoo Nano lowers average WER by 0.15 pp below published 16-bit Nano (5.07% vs. 5.22%), and also beats our explicit English Tesla T4 control run of 16-bit Nano on noisy URGENT 2024 (8.70% vs. 8.94%).
4. **Conversational and accented English.** Across 3 open dialogue and accented corpora (425 recordings), Cuckoo 2.15B lowers mean WER by 0.17 pp below 16-bit at 6.67% vs. 6.84% with zero loops on this set, while Cuckoo Nano tracks 16-bit Nano closely (7.77% vs. 7.66%) and wins on CORAAL (8.45% vs. 8.50%).

---

## 2. Architecture, Compression, and Encoder Connectome Forensics

Each `.sph` file follows the SPH3V30 v3.0 specification ([SPH_V30_COHERE_SPEC.md](../docs/SPH_V30_COHERE_SPEC.md)) and bundles all acoustic and linguistic assets needed for offline execution.

![Model Specifications: Cohere Transcribe 2.0 (2.15B)](../cards/card_cohere_cuckoo_01_specs_en.png)

*Figure 1a. Architectural specifications of 16-bit, standard 4-bit, and Cuckoo 4-bit SPH 2.15B (1.15 GB, 27% of original weight size).*

The companion Nano 456M variant applies the same self-contained container design with capacity-matched 8-bit protection on pointwise convolutions and its compact 4-layer decoder.

![Model Specifications: Cohere Transcribe 2.0 Nano (456M)](../cards/card_cohere_cuckoo_01b_specs_nano_en.png)

*Figure 1b. Architectural specifications of 16-bit, standard 4-bit, and Cuckoo 4-bit SPH Nano 456M (288 MB, 32% of original weight size).*

### 2.1 Quantization Sensitivity of Cohere Transcribe 2.0

A full weight-and-activation scan across all 48 FastConformer encoder layers of Cohere Transcribe 2.0 (1,280 channels) revealed a striking internal structure explaining both its silence-suppression strength and its quantization fragility.

Out of 1,280 encoder channels, exactly 8 channels carry final RMSNorm weights below 0.01. These 8 channels partition with 100% orthogonality into two specialized buses (2 early + 6 late):

1. **Early Carrier Bus across layers 0 to 12 (2 channels):** all 10 early high-norm feed-forward neurons (layers 5 through 12) write 99.8% to 100% of their output energy with identical sign polarity into channel 1276 and read that same channel back on input, forming a positive-feedback carrier latch fed by three folded-BatchNorm channel spikes in layers 0, 6, and 7.
2. **Middle Phonetic Trunk (layers 13 to 44):** zero extreme super-neurons; this 32-layer core performs smooth acoustic and phonetic processing.
3. **Late Silence-Suppression Bus across layers 45 to 47 (6 channels):** neuron 3395 in layer 45 (15.1x median norm) injects large activation ballast into these 6 near-zero final-norm sink channels to inflate the RMS denominator and suppress decoder output on silence and broadband noise, while neuron 1979 in layer 47 fires in exact counter-phase (all 6 channel signs inverted) immediately before the encoder-to-decoder bridge. In Nano (456M), the identical mechanism collapses cleanly to 4 channels.

Uniform 4-bit quantization without orthogonal spreading destroys both the extreme `down_proj` rows feeding these buses and the high-gain folded BatchNorm channels (reaching 559x gain in Nano layer 19).

### 2.2 Four Mechanisms in Cuckoo 2.15B and Nano

1. **Blockwise FWHT-64 rotation and spherical S63 codebook.** Every linear weight matrix is rotated along input groups of 64 by the normalized 64-point Walsh-Hadamard transform before mapping to our 16-level spherical codebook with one float16 group scale (4.25 bits per weight). In Nano, this single transform reduces layer 20 `down_proj` crest factor from 166.3 down to 30.4 and cuts kurtosis from 923.1 to 24.8.
2. **Targeted 8-bit protection matched to model capacity.** In the 2.15B flagship, only 3 structural anchor matrices remain in 8-bit (`enc.pre.out.w`, `dec.encoder_bridge.w`, and tied embeddings), while all 664 encoder and decoder linear layers stay in 4-bit. In Nano (456M), residual post-rotation peaks in down-projections and the compact 4-layer decoder benefit from 5-iteration data-free L2 alternating least-squares (ALS-5) scale fitting on all 264 4-bit encoder projections plus 8-bit protection on all 24 `conv.pw2` layers and all 4 decoder blocks, totaling 71 8-bit matrices in 288 MB.
3. **Exact float64 BatchNorm folding and embedded FP32 DSP.** Every Conformer BatchNorm1d layer is algebraically folded into its preceding depthwise Conv1d kernel in float64 during conversion, eliminating runtime BatchNorm overhead and preventing precision drift. Both the 128-bin Slaney mel filterbank and 400-sample Hann window remain in exact FP32 inside the container.
4. **Online speech-rate anti-loop guard.** The decoder enforces a dynamic speech-rate ceiling (`2 * encoder_frames + 16`) alongside an n-gram repetition guard to halt runaway loops without truncating legitimate speech.

### 2.3 Generalization of Data-Free vs. Calibrated H64-GPTQ on Open ASR

Our converter also includes a clean-room Hessian-compensated quantization mode (H64-GPTQ) that applies Cholesky error compensation inside the rotated FWHT-64 basis using a pure 16-bit calibration stream (116 disjoint validation clips across 14 languages and multi-SNR noise, zero test overlap). Direct ablation on 2.15B (identical 1.15 GB size) exposed a clear domain-generalization trade-off:

- On in-domain 14-language `tests/samples.json` (28 clips, FLEURS domain), H64-GPTQ raised exact character matches from 21/28 (0.610% CER) to 25/28 (0.098% CER), lowered 3-suite conversational WER from 6.67% to 6.61%, and improved VoiceCodeBench from 6.91% to 6.60%.
- Across out-of-distribution Open ASR Leaderboard public splits, however, 100% data-free Cuckoo 2.15B outperformed H64-GPTQ on 4 of 5 tested splits with 1 tie: AMI-Cleaned (6.54% vs. 6.60%), Earnings-22 (4.17% vs. 4.37% on financial calls), URGENT 2024 (6.91% vs. 6.93%), VoxPopuli (1.31% vs. 1.34%), and Monsoon-IN (2.73% tie).

Because zero-data spherical quantization preserves out-of-distribution generalization without inheriting calibration bias, both shipped `.sph` files are 100% data-free, while H64-GPTQ remains available in the converter for domain-specific custom builds.

---

## 3. Full Speech Recognition Benchmarks

### 3.1 Open ASR Leaderboard v1.18.2 (9 Public Splits, 71,184 Clips, 162.1 Hours)

All 9 public splits were evaluated at 100% split coverage under greedy decoding with a 512-token cap per 35-second window (beam = 1) following the exact Hugging Face Open ASR Leaderboard v1.18.2 and Cohere PR #325 protocol: `clean` transcript mode on SPGISpeech, `verbatim` mode with punctuation on all other splits, official English text normalization, and `kaldialign` edit distance with compound-word merging.

![Open ASR Leaderboard v1.18.2 Benchmarks: 2.15B & Nano (EN)](../cards/card_cohere_cuckoo_04_open_asr_en.png)

*Figure 2. Full-split WER on Open ASR Leaderboard v1.18.2 for both 2.15B (4.39% vs. 4.40%) and Nano 456M (5.22% vs. 5.07%), zero cutoffs.*

Against Cohere's published 16-bit Nano Open ASR table (5.22% average, 9.82% on noisy URGENT 2024), data-free 288 MB Cuckoo Nano lowers 7-split WER by 0.15 pp to 5.07%. To ensure a strict apples-to-apples comparison on URGENT 2024 without any language-detection discrepancy, we also evaluated official 16-bit Nano directly on Tesla T4 with explicit `language=en` and `verbatim` mode: 16-bit Nano scored 8.94% WER (5.09% adjusted 7-split average), confirming that 288 MB Cuckoo Nano with ALS-5 outlier clipping genuinely improves noisy speech accuracy by 0.24 pp (8.70% vs. 8.94%).

| Open ASR Split (100%) | 16-bit 2.15B ↓ | Cuckoo 4-bit SPH 2.15B ↓ | 16-bit Nano ↓ | Cuckoo 4-bit SPH Nano ↓ |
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

*Note: Zero healthy ceiling cutoffs occurred across all 71,184 clips for 2.15B (162.1 hours on Tesla T4 CUDA C++17, 30.6 – 44.8x real-time) and all 71,184 clips for Nano (162.1 hours on Apple M1 Max MLX, 53.8 – 114.3x real-time). `*` marks our explicit `language=en` Tesla T4 control run for 16-bit Nano on URGENT 2024.*

### 3.2 Conversational and Accented English (425 Recordings, 15,367 Words)

Because private conversational benchmarks on the Open ASR Leaderboard are held out behind closed access, we constructed a transparent three-corpus open proxy spanning spontaneous telephone dialogue (VoiceArena Monsoon-US, 382 clips), non-native accented speech (LIVA Accented English across Arabic, Filipino, and West African speakers, 39 turns), and 4 long spontaneous regional interviews from CORAAL (Washington DC and Valdosta GA, 41 minutes and 6,200 words). All four builds ran head-to-head on identical Apple M1 Max hardware.

![Conversational and Accented English Benchmarks: 2.15B & Nano (EN)](../cards/card_cohere_cuckoo_05_conversational_en.png)

*Figure 3. Head-to-head WER across three open conversational and accented corpora on Apple M1 Max for 2.15B (6.84% vs. 6.67%) and Nano (7.66% vs. 7.77%).*

Cuckoo 2.15B reduced average WER by 0.17 pp compared with the unquantized 16-bit original (6.67% vs. 6.84%), winning Monsoon-US (2.90% vs. 2.96%) and LIVA Accented (9.38% vs. 9.86%) while staying within 0.04 pp on CORAAL. Cuckoo Nano (288 MB) tracked 912 MB 16-bit Nano closely overall (7.77% vs. 7.66%) and outperformed 16-bit Nano on long spontaneous CORAAL interviews (8.45% vs. 8.50%).

### 3.3 Silence Stress Test and 14-Language Verification

On a 50-clip stress suite of digital silence, white noise, pink noise, and low-SNR room tone (700 seconds total, no external VAD), Cuckoo 2.15B produced clean empty outputs on 48 of 50 clips (96% clean at 58.5x real-time), confirming that the late counter-phase silence gate survives 4-bit compression intact. On each base model's official 28-clip 14-language golden suite (`tests/samples.json`), both 16-bit originals score 28/28 (0.000% CER), data-free Cuckoo 2.15B reaches 0.610% CER (21/28 exact), and data-free Cuckoo Nano reaches 0.451% CER (19/28 exact).

---

## 4. Memory and Speed on GPU and Pure CPU

All speed and memory benchmarks were executed in isolated fresh processes on the same English audio suite so cold-load time, driver-reported VRAM, and process RSS reflect real deployment behavior without warm-cache artifacts.

![Runtime Memory: Cohere Transcribe 2.0 & Nano (EN)](../cards/card_cohere_cuckoo_02_memory_en.png)

*Figure 4. Disk weight size (solid lower bar) and peak active footprint (upper segment) for both 2.15B and Nano across Intel Xeon AVX2 CPU, Apple M1 Max GPU, and NVIDIA Tesla T4.*

For the flagship 2.15B build, Cuckoo cuts peak RAM 3.96x on Intel Xeon AVX2 (1.35 GB vs. 5.36 GB), cuts peak GPU memory 3.33x on Apple M1 Max (1.55 GB vs. 5.17 GB), and cuts peak VRAM 3.48x on NVIDIA Tesla T4 (1.41 GB vs. 4.89 GB). For Nano (456M), peak memory drops 4.25x on Xeon CPU, 3.24x on Apple M1 Max GPU, and 2.42x on Tesla T4.

![GPU Speed: Cohere Transcribe 2.0 & Nano (EN)](../cards/card_cohere_cuckoo_03_speed_gpu_en.png)

*Figure 5. Short-clip GPU transcription speed (times real-time) for both 2.15B and Nano on Apple M1 Max and NVIDIA Tesla T4 (beam = 1).*

On Apple M1 Max GPU, Cuckoo runs 2.05x faster than 16-bit FP16 on 2.15B and 2.81x faster on Nano, beating default BF16 by over 4x. On NVIDIA Tesla T4, native CUDA C++17 accelerates transcription 3.33x on 2.15B (with a 39x faster cold load) and 3.29x on Nano.

![Pure CPU Speed on x86_64 AVX2 (EN)](../cards/card_cohere_cuckoo_03b_speed_cpu_x86_en.png)

*Figure 6. Pure CPU transcription speed (times real-time) without GPU acceleration on x86_64 AVX2 (Google Colab Intel Xeon 2.0 GHz, 1 physical core / 2 threads, beam = 1).*

Without GPU or Python on a single physical Intel Xeon core, integer SIMD unpacking in standalone C++17 AVX2 accelerates the full 2.15B model 2.33x to real-time parity (1.00x vs. 0.43x) and doubles Nano throughput 2.00x (3.80x vs. 1.90x), cutting cold-load latency 3.7x to 5.3x at the same time.

![Pure CPU Speed on ARM64 NEON (EN)](../cards/card_cohere_cuckoo_03c_speed_cpu_arm_en.png)

*Figure 7. Pure CPU transcription speed (times real-time) without GPU acceleration on ARM64 NEON with SDOT (8 performance cores on Apple M1 Max CPU stand, beam = 1).*

This separate ARM64 CPU benchmark represents GPU-less ARM deployments such as cloud ARM servers (AWS Graviton, Ampere), single-board computers (Raspberry Pi 5), smartphones, and Windows ARM laptops, using Apple M1 Max CPU strictly as an 8-core ARM64 reference stand (Mac users should run the MLX Metal GPU engine in Figure 5). Two hardware factors explain the 23.8x speedup on 2.15B and 10.9x speedup on Nano over official 16-bit BF16: first, ARM64 offers 32 vector registers and a native single-instruction signed 8-bit dot product (SDOT), whereas x86 AVX2 requires a 4-instruction sequence; second, PyTorch CPU lacks native BF16 matrix instructions on M1 and falls back to slow software conversion. Even when official PyTorch is forced into 32-bit FP32 BLAS (expanding 2.15B memory to 13.56 GB RAM), Cuckoo C++17 remains 5.26x faster on 2.15B and 3.77x faster on Nano; full figures appear in Tables 4.1 and 4.2 below.

### 4.1 GPU Head-to-Head Summary

| Hardware and Engine | Model | File Size, GB | Cold Load, s | Peak GPU, GB | Speed (x RT) ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| NVIDIA Tesla T4 (Official 16-bit FP16) | 16-bit 2.15B | 4.30 | 54.26 | 4.89 | 14.9x |
| NVIDIA Tesla T4 (Standalone CUDA C++17) | Cuckoo 4-8s-4 2.15B | 1.15 | 1.39 | 1.41 | 49.7x |
| NVIDIA Tesla T4 (Cuckoo Runtime v0.2.3 Batched) | **Cuckoo 4-8s-4 2.15B** | **1.15** | **1.39** | **1.41** | **95.0x** |
| NVIDIA Tesla T4 (Official 16-bit FP16) | 16-bit Nano | 0.91 | 2.56 | 1.27 | 24.7x |
| NVIDIA Tesla T4 (Standalone CUDA C++17) | Cuckoo 4-8-8 Nano | 0.29 | 2.24 | 0.52 | 81.4x |
| NVIDIA Tesla T4 (Cuckoo Runtime v0.2.3 Batched) | **Cuckoo 4-8-8 Nano** | **0.29** | **2.24** | **0.52** | **177.6x** |
| Apple M1 Max GPU (Official 16-bit FP16) | 16-bit 2.15B | 4.30 | 2.02 | 5.17 | 20.8x |
| Apple M1 Max GPU (Official 16-bit BF16) | 16-bit 2.15B | 4.30 | 4.72 | 5.17 | 9.35x |
| Apple M1 Max GPU (MLX Metal) | **Cuckoo 2.15B** | **1.15** | **0.92** | **1.55** | **42.7x** |
| Apple M1 Max GPU (Official 16-bit FP16) | 16-bit Nano | 0.91 | 0.82 | 1.85 | 38.6x |
| Apple M1 Max GPU (Official 16-bit BF16) | 16-bit Nano | 0.91 | 0.79 | 1.85 | 27.0x |
| Apple M1 Max GPU (MLX Metal) | **Cuckoo Nano** | **0.29** | **0.15** | **0.57** | **108.6x** |

### 4.2 Pure CPU Head-to-Head Summary (x86_64 AVX2 and ARM64 NEON)

| Hardware and Engine | Model | File Size, GB | Cold Load, s | Peak RAM, GB | Speed (x RT) ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| x86_64 AVX2 Xeon 2.0 GHz (Official BF16, 2t) | 16-bit 2.15B | 4.30 | 3.09 | 5.36 | 0.43x |
| x86_64 AVX2 Xeon 2.0 GHz (Pure C++17, 2t) | **Cuckoo 2.15B** | **1.15** | **0.84** | **1.35** | **1.00x** |
| x86_64 AVX2 Xeon 2.0 GHz (Official BF16, 2t) | 16-bit Nano | 0.91 | 1.15 | 1.97 | 1.90x |
| x86_64 AVX2 Xeon 2.0 GHz (Pure C++17, 2t) | **Cuckoo Nano** | **0.29** | **0.22** | **0.46** | **3.80x** |
| x86_64 AVX2 Xeon 2.0 GHz (Official BF16, 1t) | 16-bit Nano | 0.91 | 0.91 | 1.95 | 1.91x |
| x86_64 AVX2 Xeon 2.0 GHz (Pure C++17, 1t) | **Cuckoo Nano** | **0.29** | **0.23** | **0.46** | **3.59x** |
| ARM64 NEON on M1 Max CPU (Official BF16, 8t) | 16-bit 2.15B | 4.30 | 0.67 | 5.02 | 0.66x |
| ARM64 NEON on M1 Max CPU (Pure C++17, 8t) | **Cuckoo 2.15B** | **1.15** | **0.57** | **1.49** | **15.74x** |
| ARM64 NEON on M1 Max CPU (Official BF16, 8t) | 16-bit Nano | 0.91 | 0.38 | 1.58 | 3.05x |
| ARM64 NEON on M1 Max CPU (Pure C++17, 8t) | **Cuckoo Nano** | **0.29** | **0.13** | **0.58** | **33.13x** |
| ARM64 NEON on M1 Max CPU (Official BF16, 1t) | 16-bit Nano | 0.91 | 0.38 | 1.58 | 1.73x |
| ARM64 NEON on M1 Max CPU (Pure C++17, 1t) | **Cuckoo Nano** | **0.29** | **0.09** | **0.59** | **12.38x** |

*Note: All official baselines were measured with Hugging Face transformers 5.27+ on the exact same 35.7 s official English clips (71.4 s on T4). By default `from_pretrained` loads checkpoint-native BF16; forcing FP32 on Xeon CPU reaches 1.08x for 2.15B and 3.80x for Nano at 10.72 GB and 3.81 GB RAM, while forcing FP32 on 8-core ARM64 reaches 2.99x for 2.15B (13.56 GB RAM) and 8.79x for Nano (3.51 GB RAM), still 3.77x to 5.26x slower than Cuckoo C++17.*

---

## 5. Limitations, Engineering Notes, and Reproducibility

1. **Language coverage.** Both base models support exactly 14 languages (Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish, and Vietnamese). Russian is not included in Cohere Transcribe 2.0; for 100-language coverage including Russian, see our companion Whisper-Large-v3 Cuckoo release.
2. **Long audio, subtitles, and loop guard.** Cohere Transcribe 2.0 uses a 35-second encoder window. Both `run_cohere.py` and `server_cohere.py` cut long recordings at a low-energy pause inside the final 5 seconds of each 35-second window without overlapping text. Exported SRT and VTT subtitles carry segment-level pause timestamps rather than word-level cross-attention alignments. An online repetition guard trims sustained 1-to-8-gram loops on noisy audio and can be turned off via a CLI option when transcribing deliberate verbatim repetitions.
3. **Transcript mode and cross-backend precision.** Following Cohere PR #325, SPGISpeech expects `clean` transcript mode (omitting filler words), whereas conversational and verbatim benchmarks expect `verbatim` transcript mode (default). Using `clean` mode on verbatim conversational audio increases deletions by 1.3 to 2.6 pp even in 16-bit BF16. All three runtimes apply the official deterministic 1e-5 feature-extractor dither before preemphasis; CUDA and Apple Metal MLX evaluate linear projections in 16-bit floating point, whereas the pure-CPU C++17 runtime additionally quantizes per-layer activations to 64-element 8-bit integer blocks for vector dot products, so borderline tokens can differ slightly between CPU and GPU or Metal.
4. **Full offline verification.** Every checksum, unit test, converter roundtrip, and scoring formula can be verified locally without GPU via `python3 verification/verify_repo_integrity.py` and `python3 -m unittest discover -s tests -v`.

---

## 6. References

- Cohere Labs (2026). *Cohere Transcribe 2.0 and Cohere Transcribe 2.0 Nano*. Hugging Face Model Hub: CohereLabs/cohere-transcribe-2.0 and CohereLabs/cohere-transcribe-2.0-nano (Apache-2.0).
- Srivastav, V. et al. (2025). *Open ASR Leaderboard v1.18.2: Standardized Speech Recognition Evaluation*. Hugging Face (`huggingface/open_asr_leaderboard`).
- Conneau, A. et al. (2022). *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech*. IEEE SLT.
- Kendall, T., & Farrington, C. (2021). *The Corpus of Regional African American Language (CORAAL)*. University of Oregon.
- Zhuk, I. M. (2026). *Distinction Observable Theory (DOT)*, Parts I and II. Preprints [2612.00140v1](https://hexagonmath.org/2612.00140v1), [2612.00141v1](https://hexagonmath.org/2612.00141v1), DOI: [10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643).
