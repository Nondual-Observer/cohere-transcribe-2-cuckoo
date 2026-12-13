# Cohere Transcribe 2.0 Cuckoo: Data-Free 4-Bit Builds for GPU and Pure CPU

**Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388))  
**Publication Date:** December 13, 2026  
**Document:** Main release article for Cohere Transcribe 2.0 Cuckoo (2.15B and Nano 456M data-free spherical builds, encoder connectome forensics, Open ASR Leaderboard v1.18.2 verification, conversational speech evaluation, and GPU/CPU memory and speed benchmarks)  
**Format Specification:** [SPH_V30_COHERE_SPEC.md](../docs/SPH_V30_COHERE_SPEC.md) · **Русская версия:** [ARTICLE_RU.md](ARTICLE_RU.md)  
**Repositories:** [GitHub: Nondual-Observer/cohere-transcribe-2-cuckoo](https://github.com/Nondual-Observer/cohere-transcribe-2-cuckoo) · [Hugging Face: Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo](https://huggingface.co/Nondual-Observer/Cohere-Transcribe-2.0-DOT-Cuckoo)  
**Theoretical Foundation (DOT):** *Distinction Observable Theory* ([Part I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643))  
**Russian Patent Applications (FIPS):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007.

---

## 1. Introduction

Cohere Transcribe 2.0 (2.15B parameters) and its compact sibling Cohere Transcribe 2.0 Nano (456M parameters) lead the Hugging Face Open ASR Leaderboard across 14 languages while suppressing hallucinations on silent audio. In native 16-bit BF16 precision, however, the flagship model occupies 4.30 GB on disk, demands nearly 5 GB of GPU memory at runtime, and takes over 50 seconds to initialize in PyTorch on entry-level GPUs. At the same time, practitioners quickly discovered that standard uniform 4-bit quantization degrades this architecture sharply due to extreme outliers inside feed-forward down-projections and folded BatchNorm channels.

This work packages both Cohere Transcribe 2.0 (2.15B) and Cohere Transcribe 2.0 Nano (456M) into standalone, 100% data-free 4-bit `.sph` containers without fine-tuning or calibration audio. Every weight matrix, float64-folded BatchNorm layer, exact FP32 Slaney mel filterbank, and the complete 16,384-token SentencePiece vocabulary live inside one binary file, executed directly without 16-bit unpacking across Apple Silicon (MLX Metal), NVIDIA GPUs (native CUDA C++17), and pure CPU (C++17).

We evaluated three model variants across three hardware environments: NVIDIA Tesla T4 (CUDA), Apple M1 Max (32 GB unified memory, Metal), and pure CPU C++17 on Apple M1 Max ARM64 without GPU acceleration.

- **16-bit:** original unquantized Cohere Transcribe 2.0 (4.30 GB) and Nano (0.91 GB) running in the official Hugging Face transformers 5.27 PyTorch engine on NVIDIA Tesla T4 (CUDA FP16) and Apple M1 Max (MPS FP16/BF16 and CPU BF16);
- **Cuckoo 2.15B:** data-free spherical 4-bit container `cohere_transcribe_2_cuckoo.sph` weighing 1.15 GB (3.74x smaller than 16-bit);
- **Cuckoo Nano:** data-free spherical 4-bit container `cohere_transcribe_2_nano_cuckoo.sph` weighing 288 MB (3.16x smaller than 16-bit).

**Summary of verified results:**

1. **Memory reduction across GPU and CPU.** On NVIDIA Tesla T4, native CUDA C++17 lowers 2.15B peak VRAM 3.48x from 4.89 GB down to 1.41 GB. On Apple M1 Max against official transformers 5.27 PyTorch MPS, peak GPU memory drops 3.33x for 2.15B (5.17 GB to 1.55 GB) and 3.24x for Nano (1.85 GB to 0.57 GB). On pure C++17 CPU without Python, peak host RAM drops 3.62x for 2.15B (5.02 GB to 1.39 GB) and 3.21x for Nano (1.58 GB to 0.49 GB).
2. **GPU speedup and near-instant startup.** On Tesla T4, native CUDA C++17 runs 3.33x faster than 16-bit (49.7x vs. 14.9x real-time) and loads 39x faster. On Apple M1 Max GPU, Cuckoo MLX beats official PyTorch MPS FP16 by 2.05x for 2.15B and by 2.81x for Nano, and runs over 4x faster than default BF16.
3. **Pure CPU speedup without GPU or Python.** On Apple M1 Max CPU against official PyTorch BF16, the standalone C++17 NEON/AVX2 engine runs 3.26x faster for 2.15B on 8 threads, 2.49x faster for Nano on 8 threads, and 2.14x faster for Nano on a single core.
4. **Full Open ASR parity and conversational lead.** Across all 7 public splits of Open ASR Leaderboard v1.18.2 (69,884 clips, 154.6 hours, zero ceiling cutoffs), data-free Cuckoo 2.15B matches the 16-bit original at 4.40% vs. 4.39% average WER (+0.01 pp), winning 3 of 7 splits and tying 100-hour SPGISpeech at 1.98%. Across 3 open conversational and accented English corpora (425 recordings, 15,367 words), Cuckoo 2.15B lowers average WER by 0.17 pp below 16-bit (6.67% vs. 6.84%, zero loops).

---

## 2. Architecture, Compression, and Encoder Connectome Forensics

Each `.sph` file follows the SPH3V30 v3.0 specification ([SPH_V30_COHERE_SPEC.md](../docs/SPH_V30_COHERE_SPEC.md)) and bundles all acoustic and linguistic assets needed for offline execution.

![Model Specifications: 16-bit BF16, Cuckoo Nano, and Cuckoo 2.15B](../cards/card_cohere_cuckoo_01_specs_en.png)

*Figure 1. Architectural specifications of 16-bit BF16, Cuckoo Nano (456M), and Cuckoo 2.15B.*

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

![Open ASR Leaderboard v1.18.2 Benchmarks (EN)](../cards/card_cohere_cuckoo_04_open_asr_en.png)

*Figure 2. Full-split WER on the four highest-variance Open ASR Leaderboard benchmarks and the 7-split public average (beam = 1, zero healthy cutoffs).*

| Open ASR Split (100%) | Samples | Audio (h) | Official 16-bit 2.15B ↓ | Cuckoo 2.15B (1.15 GB) ↓ | Cuckoo Nano (288 MB) ↓ | Loops (2.15B / Nano) | Speed (2.15B T4 / Nano M1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AMI-Cleaned | 7,715 | 7.98 | 6.52% | **6.54%** | 7.73% | 2 / **0** | 30.6x / 53.8x |
| Earnings-22-Cleaned-AA | 341 | 1.92 | 4.27% | **4.17%** | 5.07% | **0** / **0** | 43.9x / 101.2x |
| GigaSpeech-Cleaned | 18,757 | 35.14 | 7.11% | **7.15%** | 7.32% | 8 / 6 | 36.3x / 66.6x |
| SPGISpeech (clean) | 39,341 | 100.00 | 1.98% | **1.98%** | 2.18% | **0** / **0** | 40.3x / 82.2x |
| URGENT 2024 (noisy) | 1,000 | 1.92 | 6.77% | **6.91%** | 8.70% | **0** / **0** | 39.7x / 71.3x |
| Monsoon Indian EN | 2,102 | 5.62 | 2.75% | **2.73%** | 2.89% | 4 / 4 | 43.2x / 84.0x |
| VoxPopuli-Cleaned-AA | 628 | 1.98 | 1.34% | **1.31%** | 1.60% | **0** / **0** | 44.4x / 91.6x |
| **7-Split Public Avg** | **69,884** | **154.56** | **4.39%** | **4.40%** | **5.07%** | **14 / 10** | **30.6 – 44.4x / 54 – 101x** |
| URGENT 2024 Clean | 1,000 | 1.92 | n/a | **3.86%** | 4.21% | **0** / **0** | 39.1x / 71.1x |
| VoiceCodeBench (35 – 123 s) | 300 | 5.59 | n/a | **6.91%** | 7.49% | **0** / **0** | 44.8x / 114.3x |

*Note: Zero healthy ceiling cutoffs occurred across all 71,184 clips for 2.15B (162.1 hours on Tesla T4 CUDA C++17) and all 71,184 clips for Nano (162.1 hours on Apple M1 Max MLX).*

### 3.2 Conversational and Accented English (425 Recordings, 15,367 Words)

Because private conversational benchmarks on the Open ASR Leaderboard are held out behind closed access, we constructed a transparent three-corpus open proxy spanning spontaneous telephone dialogue (VoiceArena Monsoon-US, 382 clips), non-native accented speech (LIVA Accented English across Arabic, Filipino, and West African speakers, 39 turns), and 4 long spontaneous regional interviews from CORAAL (Washington DC and Valdosta GA, 41 minutes and 6,200 words). All four builds ran head-to-head on identical Apple M1 Max hardware.

![Conversational and Accented English Benchmarks (EN)](../cards/card_cohere_cuckoo_05_conversational_en.png)

*Figure 3. Head-to-head WER across three open conversational and accented corpora on Apple M1 Max (425 recordings, 15,367 words, zero loops).*

Cuckoo 2.15B reduced average WER by 0.17 pp compared with the unquantized 16-bit original (6.67% vs. 6.84%), winning Monsoon-US (2.90% vs. 2.96%) and LIVA Accented (9.38% vs. 9.86%, improving both Arabic-influenced and West African English) while staying within 0.04 pp on CORAAL (7.73% vs. 7.69%). Cuckoo Nano (288 MB) tracked 16-bit Nano closely at 7.77% vs. 7.66% and beat 16-bit Nano on CORAAL (8.45% vs. 8.50%).

### 3.3 Silence Stress Test and 14-Language Verification

On a 50-clip stress suite of digital silence, white noise, pink noise, and low-SNR room tone (700 seconds total, no external VAD), Cuckoo 2.15B produced clean empty outputs on 48 of 50 clips (96% clean at 58.5x real-time), confirming that the late counter-phase silence gate survives 4-bit compression intact. On the official 28-clip 14-language golden suite from `CohereLabs/cohere-transcribe-2.0` (`tests/samples.json`), data-free Cuckoo 2.15B reached 0.610% CER vs. NeMo (21/28 exact) and Cuckoo Nano reached 0.451% CER (19/28 exact).

---

## 4. Memory and Speed on GPU and Pure CPU

All speed and memory benchmarks were executed in isolated fresh processes on the same English audio suite so cold-load time, driver-reported VRAM, and process RSS reflect real deployment behavior without warm-cache artifacts.

![Runtime Memory on NVIDIA Tesla T4 and Apple M1 Max (EN)](../cards/card_cohere_cuckoo_02_memory_en.png)

*Figure 4. Disk weight size (solid lower bar) and peak active GPU memory (upper segment) across NVIDIA Tesla T4 and Apple M1 Max.*

On NVIDIA Tesla T4, native CUDA C++17 cuts 2.15B peak VRAM 3.48x from 4.89 GB (16-bit) to 1.41 GB and eliminates framework overhead entirely. On Apple M1 Max against the official 16-bit runtime, peak Metal driver GPU memory drops 3.33x from 5.17 GB to 1.55 GB for 2.15B and 3.24x from 1.85 GB to 0.57 GB for Nano.

![Inference Speed on NVIDIA Tesla T4 and Apple M1 Max (EN)](../cards/card_cohere_cuckoo_03_speed_en.png)

*Figure 5. Short-clip transcription throughput (times real-time) against the official 16-bit FP16 baseline across NVIDIA Tesla T4 and Apple M1 Max (beam = 1).*

![Runtime Memory on Pure CPU C++17 (EN)](../cards/card_cohere_cuckoo_06_cpu_memory_en.png)

*Figure 6. Pure CPU host RAM footprint without GPU acceleration: disk weights (solid lower segment) and peak process RAM (upper segment).*

![Inference Speed on Pure CPU C++17 (EN)](../cards/card_cohere_cuckoo_07_cpu_speed_en.png)

*Figure 7. Pure CPU transcription speed (times real-time) without GPU acceleration on 8 threads and 1 core (beam = 1).*

| Hardware and Engine | Model | File Size | Cold Load | Peak GPU / RAM | Speed (x RT) ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| NVIDIA Tesla T4 (Official PyTorch FP16) | Official 16-bit 2.15B | 4.30 GB | 54.26 s | 4.89 GB VRAM | 14.9x |
| NVIDIA Tesla T4 (CUDA C++17) | **Cuckoo 2.15B** | **1.15 GB** | **1.39 s** | **1.41 GB VRAM** | **49.7x** |
| Apple M1 Max GPU (Official PyTorch MPS FP16) | Official 16-bit 2.15B | 4.30 GB | 2.02 s | 5.17 GB GPU | 20.8x |
| Apple M1 Max GPU (Official PyTorch MPS BF16) | Official 16-bit 2.15B | 4.30 GB | 4.72 s | 5.17 GB GPU | 9.35x |
| Apple M1 Max GPU (MLX Metal) | **Cuckoo 2.15B** | **1.15 GB** | **0.92 s** | **1.55 GB GPU** | **42.7x** |
| Apple M1 Max GPU (Official PyTorch MPS FP16) | Official 16-bit Nano | 0.91 GB | 0.82 s | 1.85 GB GPU | 38.6x |
| Apple M1 Max GPU (Official PyTorch MPS BF16) | Official 16-bit Nano | 0.91 GB | 0.79 s | 1.85 GB GPU | 27.0x |
| Apple M1 Max GPU (MLX Metal) | **Cuckoo Nano** | **0.29 GB** | **0.15 s** | **0.57 GB GPU** | **108.6x** |
| Apple M1 Max CPU (Official PyTorch BF16, 8t) | Official 16-bit 2.15B | 4.30 GB | 0.67 s | 5.02 GB RAM | 0.66x |
| Apple M1 Max CPU (Pure C++17, 8t) | **Cuckoo 2.15B** | **1.15 GB** | **1.05 s** | **1.39 GB RAM** | **2.15x** |
| Apple M1 Max CPU (Official PyTorch BF16, 8t) | Official 16-bit Nano | 0.91 GB | 0.38 s | 1.58 GB RAM | 3.05x |
| Apple M1 Max CPU (Pure C++17, 8t) | **Cuckoo Nano** | **0.29 GB** | **0.12 s** | **0.49 GB RAM** | **7.59x** |
| Apple M1 Max CPU (Official PyTorch BF16, 1t) | Official 16-bit Nano | 0.91 GB | 0.38 s | 1.58 GB RAM | 1.73x |
| Apple M1 Max CPU (Pure C++17, 1t) | **Cuckoo Nano** | **0.29 GB** | **0.09 s** | **0.49 GB RAM** | **3.70x** |

*Note: All official baselines were measured with Hugging Face transformers 5.27.1 and PyTorch 2.15.0 on the exact same 35.7 s official English clips (71.4 s on T4). By default `from_pretrained` in transformers 5.27 loads checkpoint-native BF16; forcing FP32 on Apple M1 Max CPU unlocks Apple AMX BLAS (2.99x for 2.15B, 8.79x for Nano) at the cost of 13.56 GB and 3.51 GB RAM (9.8x and 7.2x more memory than Cuckoo C++17).*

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
