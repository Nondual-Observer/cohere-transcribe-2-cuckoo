# SPH3V30 v3.0 Container Specification for Cohere Transcribe 2.0 and Nano

## 1. Binary Layout
Each `.sph` artifact (`cohere_transcribe_2_cuckoo.sph` at 1.15 GB for 2.15B; `cohere_transcribe_2_nano_cuckoo.sph` at 288 MB for Nano 456M) is a single self-contained binary file requiring zero external weight, tokenizer, or filterbank files at runtime:

| Byte Range | Description |
| :--- | :--- |
| 0 to 7 | Magic `SPH3V30\0` (8 bytes) |
| 8 to 11 | Little-endian uint32 format version (3) |
| 12 to 15 | Little-endian uint32 space-padded UTF-8 JSON header length H (`(16 + H) % 64 == 0`) |
| 16 to 16+H-1 | UTF-8 JSON manifest (`format`, `version`, `arch`, `lut16`, `quant_policy`, `toc`) |
| 16+H to EOF | 64-byte aligned binary payload; all `toc` offsets (`offset`, `off_w`, `off_sc`) are relative to `data_base = 16 + H` |

## 2. Quantization and Folding Policy
- **Orthogonal Rotation (FWHT-64):** Every quantized linear matrix [R, C] (C divisible by 64) is rotated blockwise by the normalized 64-point Fast Walsh-Hadamard Transform (H_64 / 8) along input groups of 64 (`fwht_axis=1`, `scale_group=64`). At runtime, input activations pass through the identical involution FWHT-64 inside fused register/warp kernels.
- **4-bit Spherical LUT16 (`sph3_u4_fp16`, S63 codebook):** Each group of 64 rotated weights stores 32 packed nibble bytes (uint8, low nibble = even index, high nibble = odd index) plus one float16 group scale (4.25 bits/weight effective).
  - *2.15B (`cohere_transcribe_2_cuckoo.sph`, 1.15 GB):* 100% data-free spherical quantization (`als_iters=0`, exact max-abs group scale inside the rotated FWHT-64 basis, zero calibration audio and zero domain bias) across all 48 Conformer encoder blocks and all 8 GQA decoder blocks (664 matrices in `sph3_u4_fp16`, 3 structural anchor matrices in `sph3_i8_fp16`). The converter also supports optional Hessian-compensated `--h64-gptq` mode for domain-calibrated builds.
  - *Nano 456M (`cohere_transcribe_2_nano_cuckoo.sph`, 288 MB):* 5-iteration data-free L2-optimal ALS scale fitting (`als_iters=5`) on 4-bit encoder projections (264 matrices), with all 24 `conv.pw2` matrices and all 4 GQA decoder blocks protected in `sph3_i8_fp16` (71 INT8 matrices total).
- **8-bit Structural Anchors (`sph3_i8_fp16`):** Symmetric signed int8 ([-127, 127]) after FWHT-64 with one float16 group scale per 64 weights. Always applied to `enc.pre.out.w`, `dec.encoder_bridge.w`, and tied `dec.embed_tokens`.
- **Exact Float64 BatchNorm Folding:** Every Conformer `BatchNorm1d` (eps = 1e-5) is folded algebraically in float64 into its preceding depthwise `Conv1d` (kernel size 9, groups equal to `enc_hidden`) at conversion time (`enc.{i}.conv.dw.w` as `raw_fp16`, `enc.{i}.conv.dw.b` as `raw_fp32`).
- **Embedded Exact-FP32 DSP and Vocabulary:** The exact 128-bin Slaney mel filterbank (`featurizer.fb`, 128x257 `raw_fp32`), 400-sample symmetric (`periodic=False`) Hann window (`featurizer.window`, 400 `raw_fp32`), and complete 16,384-token SentencePiece vocabulary JSON (`cohere_vocab_json`, `raw_u8`) are embedded directly inside the `.sph` payload.

## 3. Model Architecture Profiles (Dynamic Header Driven)
All three runtimes (MLX Metal, CUDA C++17, CPU C++17) read dimensions dynamically from `header["arch"]`:

| Parameter | Cohere Transcribe 2.0 (2.15B) | Cohere Transcribe 2.0 Nano (456M) |
| :--- | :--- | :--- |
| Audio Front-End | 16 kHz mono, preemphasis 0.97, n_fft 512, win 400, hop 160, log(mel + 2^-24), per-bin ddof=1 norm (eps = 1e-5) | Identical |
| Subsampler (`enc.pre`) | 3-stage depthwise-separable Conv2d (8x reduction, 4096 to 1280) | Identical (4096 to 768) |
| Encoder (FastConformer) | 48 layers, d=1280, d_ff=3840, 8 heads, head_dim=160, QK-Norm, RoPE 10000, ff_scale=0.5 | 24 layers, d=768, d_ff=2304, 8 heads, head_dim=96, QK-Norm, RoPE 10000, ff_scale=0.5 |
| Decoder (GQA Transformer) | 8 layers, d=1024, d_ff=3072, 8 Q / 4 KV heads, head_dim=128, QK-Norm, RoPE 10000, vocab=16384 | 4 layers, d=1024, d_ff=3072, 8 Q / 4 KV heads, head_dim=128, QK-Norm, RoPE 10000, vocab=16384 |
| Prompt and Anti-Loop | 6-token prompt (`start`, `startofcontext`, `startoftranscript`, `pnc/nopnc`, `verbatim/clean`, `lang/unklang`) across 14 languages; online speech-rate `token_cap = 2*T_enc + 16` plus 1 to 8-gram repetition guard | Identical |
