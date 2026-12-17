/*
 * cohere_c_api.inl - Pure C ABI exports for Cohere Transcribe 2.0 Cuckoo CUDA engine (2.15B & Nano)
 * =================================================================================================
 */
#pragma once

#include "cohere_selftest.cuh"

extern "C" {

int cuckoo_cohere_cuda_self_test(int device_id, char *out_buf, size_t out_sz) {
    try {
        std::string rep;
        bool ok = cuckoo_cohere::run_cohere_self_test_impl(device_id, rep);
        cuckoo_cohere::set_err(out_buf, out_sz, rep);
        return ok ? 0 : -1;
    } catch (const std::exception &ex) {
        cuckoo_cohere::set_err(out_buf, out_sz, std::string("[FAIL] Exception: ") + ex.what());
        return -1;
    } catch (...) {
        cuckoo_cohere::set_err(out_buf, out_sz, "[FAIL] Unknown exception in cuckoo_cohere_cuda_self_test");
        return -1;
    }
}

int cuckoo_cohere_cuda_create(const char *sph_path, int device_id, void **out_handle, char *err_buf, size_t err_sz) {
    using cuckoo_cohere::set_err;
    if (!sph_path || !out_handle) { set_err(err_buf, err_sz, "Null argument"); return -1; }
    cuckoo_cohere::CuckooCohereCUDA *eng = nullptr;
    try {
        eng = new cuckoo_cohere::CuckooCohereCUDA();
        std::string err;
        if (!eng->load(sph_path, device_id, err)) {
            delete eng;
            set_err(err_buf, err_sz, err);
            return -1;
        }
        *out_handle = eng;
        return 0;
    } catch (const std::exception &ex) {
        delete eng;
        set_err(err_buf, err_sz, std::string("Exception in cuda_create: ") + ex.what());
        return -1;
    } catch (...) {
        delete eng;
        set_err(err_buf, err_sz, "Unknown exception in cuda_create");
        return -1;
    }
}

void cuckoo_cohere_cuda_destroy(void *handle) {
    delete static_cast<cuckoo_cohere::CuckooCohereCUDA *>(handle);
}

void cuckoo_cohere_cuda_get_stats(void *handle, double *load_s, double *weights_gib, double *peak_alloc_gib) {
    auto *eng = static_cast<cuckoo_cohere::CuckooCohereCUDA *>(handle);
    if (!eng) return;
    std::lock_guard<std::mutex> lk(eng->infer_mtx_);
    if (load_s) *load_s = eng->load_s;
    if (weights_gib) *weights_gib = double(eng->weights_bytes) / double(1ULL << 30);
    if (peak_alloc_gib) *peak_alloc_gib = double(eng->peak_alloc_bytes) / double(1ULL << 30);
}

int cuckoo_cohere_cuda_transcribe_pcm_json(
    void *handle, const float *pcm, size_t n_samples,
    const char *lang, const char *mode, int pnc, int max_tokens,
    char **out_json, char *err_buf, size_t err_sz
) {
    using cuckoo_cohere::set_err;
    if (!handle || (!pcm && n_samples > 0) || !out_json) { set_err(err_buf, err_sz, "Null argument"); return -1; }
    try {
        auto *eng = static_cast<cuckoo_cohere::CuckooCohereCUDA *>(handle);
        std::string js, err;
        const float dummy_zero = 0.0f;
        const float *pcm_safe = (n_samples > 0) ? pcm : &dummy_zero;
        if (!eng->transcribe_pcm_json(
                pcm_safe, n_samples,
                lang ? std::string(lang) : std::string("en"),
                mode ? std::string(mode) : std::string("verbatim"),
                pnc != 0, max_tokens > 0 ? max_tokens : 512,
                js, err)) {
            set_err(err_buf, err_sz, err);
            return -1;
        }
        char *copy = static_cast<char *>(std::malloc(js.size() + 1));
        if (!copy) { set_err(err_buf, err_sz, "OOM"); return -1; }
        std::memcpy(copy, js.data(), js.size() + 1);
        *out_json = copy;
        return 0;
    } catch (const std::exception &ex) {
        set_err(err_buf, err_sz, std::string("Exception in cuda_transcribe: ") + ex.what());
        return -1;
    } catch (...) {
        set_err(err_buf, err_sz, "Unknown exception in cuda_transcribe");
        return -1;
    }
}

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
) {
    using cuckoo_cohere::set_err;
    if (!handle || !out_json_array) { set_err(err_buf, err_sz, "Null argument"); return -1; }
    if (batch_size > 0 && (!offsets || offsets[0] != 0)) {
        set_err(err_buf, err_sz, "Invalid offsets array (must be non-null with offsets[0] == 0)");
        return -1;
    }
    try {
        auto *eng = static_cast<cuckoo_cohere::CuckooCohereCUDA *>(handle);
        std::vector<const float *> ptrs(batch_size, nullptr);
        std::vector<size_t> lens(batch_size, 0);
        const float dummy_zero = 0.0f;
        for (size_t i = 0; i < batch_size; ++i) {
            if (offsets[i + 1] < offsets[i]) {
                set_err(err_buf, err_sz, "Non-monotonic offsets in batch");
                return -1;
            }
            lens[i] = offsets[i + 1] - offsets[i];
            if (lens[i] > 0) {
                if (!pcm_concat) { set_err(err_buf, err_sz, "Null pcm_concat with non-zero sample count"); return -1; }
                ptrs[i] = pcm_concat + offsets[i];
            } else {
                ptrs[i] = &dummy_zero;
            }
        }
        std::vector<cuckoo_cohere::CohereBatchItemResult> results;
        std::string err;
        if (!eng->transcribe_pcm_batch(
                ptrs.data(), lens.data(), batch_size,
                lang ? std::string(lang) : std::string("auto"),
                mode ? std::string(mode) : std::string("verbatim"),
                pnc != 0,
                max_tokens > 0 ? max_tokens : 512,
                enc_batch_size,
                dec_batch_size,
                strict_gemv != 0,
                anti_loop != 0,
                results,
                err)) {
            set_err(err_buf, err_sz, err);
            return -1;
        }
        std::string out_js;
        out_js.reserve(results.size() * 192 + 16);
        out_js.push_back('[');
        for (size_t i = 0; i < results.size(); ++i) {
            if (i > 0) out_js.push_back(',');
            const auto &r = results[i];
            const double tot_s = r.enc_s + r.dec_s;
            const double rtfx = r.audio_s / std::max(tot_s, 1e-9);
            out_js += cuckoo_cohere::format_cohere_result_json(
                r.text, r.audio_s, r.enc_s, r.dec_s, tot_s, rtfx, r.tokens, r.chunks);
        }
        out_js.push_back(']');
        char *copy = static_cast<char *>(std::malloc(out_js.size() + 1));
        if (!copy) { set_err(err_buf, err_sz, "OOM"); return -1; }
        std::memcpy(copy, out_js.data(), out_js.size() + 1);
        *out_json_array = copy;
        return 0;
    } catch (const std::exception &ex) {
        set_err(err_buf, err_sz, std::string("Exception in cuda_transcribe_batch: ") + ex.what());
        return -1;
    } catch (...) {
        set_err(err_buf, err_sz, "Unknown exception in cuda_transcribe_batch");
        return -1;
    }
}

void cuckoo_cohere_cuda_free_str(char *p) { std::free(p); }

} // extern "C"
