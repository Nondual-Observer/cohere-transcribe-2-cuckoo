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
 * Transcribe 16 kHz mono float32 PCM samples.
 * Returns JSON string allocated via malloc() in *out_json (free with cuckoo_cohere_cuda_free_str).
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

void cuckoo_cohere_cuda_free_str(char *p);

#ifdef __cplusplus
}
#endif
