/*
 * cohere_arena.hpp - Contiguous GPU arenas, layer descriptors, and dynamic batched workspace
 * ==========================================================================================
 */
#pragma once

#include "cohere_arch.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace cuckoo_cohere {

struct GpuArena {
    uint8_t *base = nullptr;
    size_t capacity = 0;
    size_t cursor = 0;
    bool counting = true;

    void begin_count() { counting = true; cursor = 0; }
    bool allocate(std::string &err) {
        size_t want = cursor;
        free_arena();
        capacity = want;
        if (capacity > 0) {
            cudaError_t ce = cudaMalloc(reinterpret_cast<void **>(&base), capacity);
            if (ce != cudaSuccess) {
                err = "cudaMalloc(" + std::to_string(capacity) + ") failed: " + cudaGetErrorString(ce);
                base = nullptr;
                capacity = 0;
                return false;
            }
        }
        counting = false;
        cursor = 0;
        return true;
    }
    bool ensure_capacity(std::string &err) {
        if (cursor <= capacity) {
            counting = false;
            cursor = 0;
            return true;
        }
        return allocate(err);
    }
    void reset_assign() { counting = false; cursor = 0; }
    template <typename T>
    T *reserve(size_t cnt) {
        size_t bytes = align256(cnt * sizeof(T));
        size_t off = cursor;
        cursor += bytes;
        return (counting || !base || cnt == 0) ? nullptr : reinterpret_cast<T *>(base + off);
    }
    uint8_t *reserve_bytes(size_t bytes) {
        size_t ab = align256(bytes);
        size_t off = cursor;
        cursor += ab;
        return (counting || !base || bytes == 0) ? nullptr : (base + off);
    }
    void free_arena() {
        if (base) { cudaFree(base); base = nullptr; }
        capacity = 0;
        cursor = 0;
    }
};

struct GpuLinearQ {
    bool is_i8 = false;
    int R = 0, C = 0;
    void *w = nullptr;
    half *sc = nullptr;
    float *bias = nullptr;
};

struct GpuEncLayer {
    float *norm_ff1 = nullptr, *norm_attn = nullptr, *norm_conv = nullptr, *norm_ff2 = nullptr;
    float *q_norm = nullptr, *k_norm = nullptr;
    GpuLinearQ ff1_gate, ff1_up, ff1_down;
    GpuLinearQ attn_q, attn_k, attn_v, attn_o;
    GpuLinearQ conv_pw1, conv_pw2;
    half *conv_dw_w = nullptr;
    float *conv_dw_b = nullptr;
    GpuLinearQ ff2_gate, ff2_up, ff2_down;
};

struct GpuDecLayer {
    float *self_norm = nullptr, *cross_norm = nullptr, *ffn_norm = nullptr;
    float *sa_q_norm = nullptr, *sa_k_norm = nullptr;
    float *ca_q_norm = nullptr, *ca_k_norm = nullptr;
    GpuLinearQ sa_q, sa_k, sa_v, sa_o;
    GpuLinearQ ca_q, ca_k, ca_v, ca_o;
    GpuLinearQ ffn_gate, ffn_up, ffn_down;
};

struct SphQuantMeta {
    bool is_i8 = false;
    int R = 0, C = 0;
    size_t off_w = 0, len_w = 0, off_sc = 0, len_sc = 0;
};

struct SphRawMeta {
    std::string fmt;
    size_t off = 0, len = 0;
};

/** Dynamic reusable workspace for batched Cohere GPU inference (streamed subsampler + B_enc/B_dec). */
struct CohereBatchWorkspace {
    GpuArena kv_arena;
    GpuArena scratch_arena;

    // Cross-KV: [n_dec, B_dec, dec_heads, T3_cap, dec_hd]
    half *d_cross_k = nullptr;
    half *d_cross_v = nullptr;
    int32_t *d_t3_slot = nullptr; // [B_dec]

    // Self-KV: [n_dec, B_dec, dec_kv_heads, T_self_cap, dec_hd]
    half *d_self_k = nullptr;
    half *d_self_v = nullptr;

    // Batched GPU Mel scratch
    float *d_wav_raw = nullptr;
    float *d_wav_dith = nullptr;
    int32_t *d_wav_off = nullptr;
    int32_t *d_wav_raw_len = nullptr;
    int32_t *d_wav_pad_len = nullptr;
    int32_t *d_frame_clip = nullptr;
    int32_t *d_frame_local_t = nullptr;
    int32_t *d_mel_frame_off = nullptr;
    int32_t *d_mel_nframes = nullptr;
    float *d_pwr_f32 = nullptr;   // [tot_frames, 257]
    float *d_mel_f32 = nullptr;   // [tot_frames, 128]
    half *d_mel_f16 = nullptr;    // [B_enc, T_mel_cap, 128]

    // Streamed Subsampler scratch (micro-batched by b_sub <= 8 -> < 0.6 GiB even at B_enc=256!)
    int32_t *d_sub_t0 = nullptr;
    int32_t *d_sub_t1 = nullptr;
    int32_t *d_sub_t2 = nullptr;
    int32_t *d_sub_t3 = nullptr;
    half *d_sub_a = nullptr;      // [b_sub, 256, T1_max, 64]
    half *d_sub_b = nullptr;      // [b_sub, 256, T2_max, 32]

    // Batched Conformer Encoder activations ([B_enc, T3_cap, ...])
    int32_t *d_enc_t3 = nullptr;  // [B_enc]
    half *d_enc_x = nullptr;      // [B_enc, T3_cap, enc_h]
    half *d_enc_rot = nullptr;    // [B_enc, T3_cap, max(4096, enc_inter)]
    half *d_enc_a = nullptr;      // [B_enc, T3_cap, max(enc_inter, 2*enc_h)]
    half *d_enc_b = nullptr;      // [B_enc, T3_cap, max(enc_inter, 2*enc_h)]
    half *d_enc_c = nullptr;      // [B_enc, T3_cap, enc_h]
    half *d_enc_q = nullptr;      // [B_enc, enc_heads, T3_cap, enc_hd]
    half *d_enc_k = nullptr;      // [B_enc, enc_heads, T3_cap, enc_hd]
    half *d_enc_v = nullptr;      // [B_enc, enc_heads, T3_cap, enc_hd]
    half *d_enc_proj = nullptr;   // [B_enc, T3_cap, dec_h]

    // Batched Decoder state & scratch ([B_dec, ...])
    int32_t *d_active_slots = nullptr; // [B_dec]
    int32_t *d_tok = nullptr;          // [B_dec]
    int32_t *d_pos = nullptr;          // [B_dec]
    int32_t *d_argmax = nullptr;       // [B_dec]
    half *d_dec_x = nullptr;           // [B_dec, dec_h]
    half *d_dec_rot = nullptr;         // [B_dec, max(dec_inter, dec_h)]
    half *d_dec_q = nullptr;           // [B_dec, dec_h]
    half *d_dec_k = nullptr;           // [B_dec, dec_kv_heads * dec_hd]
    half *d_dec_v = nullptr;           // [B_dec, dec_kv_heads * dec_hd]
    half *d_dec_att = nullptr;         // [B_dec, dec_h]
    half *d_dec_g = nullptr;           // [B_dec, dec_inter]
    half *d_dec_u = nullptr;           // [B_dec, dec_inter]
    half *d_dec_tmp = nullptr;         // [B_dec, dec_h]
    float *d_logits = nullptr;         // [B_dec, vocab_size]

    size_t total_capacity() const { return kv_arena.capacity + scratch_arena.capacity; }
    void free_all() {
        kv_arena.free_arena();
        scratch_arena.free_arena();
    }
};

} // namespace cuckoo_cohere
