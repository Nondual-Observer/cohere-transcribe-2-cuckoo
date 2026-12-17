#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int cuckoo_cohere_cuda_self_test(int device_id, char *out_buf, size_t out_sz);

int cuckoo_cohere_cuda_create(
    const char *sph_path,
    int device_id,
    void **out_handle,
    char *err_buf,
    size_t err_sz
);

void cuckoo_cohere_cuda_destroy(void *handle);

void cuckoo_cohere_cuda_get_stats(
    void *handle,
    double *load_s,
    double *weights_gib,
    double *peak_alloc_gib
);

/**
 * Transcribe a single 16 kHz mono float32 PCM waveform.
 * Returns JSON object allocated via malloc() in *out_json (free with cuckoo_cohere_cuda_free_str).
 */
int cuckoo_cohere_cuda_transcribe_pcm_json(
    void *handle,
    const float *pcm,
    size_t n_samples,
    const char *lang,
    const char *mode,
    int pnc,
    int max_tokens,
    char **out_json,
    char *err_buf,
    size_t err_sz
);

/**
 * True GPU-batched transcription for `batch_size` 16 kHz mono float32 PCM waveforms.
 * - `pcm_concat`: concatenated float32 samples of length `offsets[batch_size]` (may be NULL if total == 0).
 * - `offsets`: monotonic array of length `batch_size + 1` with `offsets[0] == 0`.
 * - `enc_batch_size` / `dec_batch_size`: 0 = dynamic VRAM auto-scaling (up to 256/1024 on H200, auto-clamped on L4/T4).
 * - `strict_gemv`: 0 = fast cuBLAS TensorCore GEMM (default); 1 = row-independent batched warp GEMV.
 * - `anti_loop`: 1 = conservative repetition guard (default); 0 = disable anti-loop truncation.
 * Returns a JSON array `[obj_0, ..., obj_{batch_size-1}]` in original input order (free with cuckoo_cohere_cuda_free_str).
 */
int cuckoo_cohere_cuda_transcribe_pcm_batch_json(
    void *handle,
    const float *pcm_concat,
    const size_t *offsets,
    size_t batch_size,
    const char *lang,
    const char *mode,
    int pnc,
    int max_tokens,
    int enc_batch_size,
    int dec_batch_size,
    int strict_gemv,
    int anti_loop,
    char **out_json_array,
    char *err_buf,
    size_t err_sz
);

void cuckoo_cohere_cuda_free_str(char *p);

#ifdef __cplusplus
}
#endif
