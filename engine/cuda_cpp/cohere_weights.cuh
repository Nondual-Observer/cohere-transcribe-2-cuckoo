/*
 * cohere_weights.cuh - SPH3V30 weight loader, geometry checks, and GPU table precomputation
 * =========================================================================================
 */
#pragma once

#include "cohere_engine.cuh"

#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace cuckoo_cohere {

inline bool CuckooCohereCUDA::load(const std::string &sph_path, int dev_id, std::string &err) {
    std::lock_guard<std::mutex> lk(infer_mtx_);
    destroy_unlocked();

    auto t0 = std::chrono::steady_clock::now();
    device_id = dev_id;
    CHECK_CUDA(cudaSetDevice(device_id), err);
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), err);
    CHECK_CUBLAS(cublasCreate(&cublas), err);
    CHECK_CUBLAS(cublasSetStream(cublas, stream), err);

    std::ifstream fin(sph_path, std::ios::binary | std::ios::ate);
    if (!fin) { err = "Cannot open .sph file: " + sph_path; return false; }
    std::streamoff pos_end = fin.tellg();
    if (pos_end < 16) { err = "Invalid or empty .sph file: " + sph_path; return false; }
    const size_t file_sz = size_t(pos_end);
    fin.seekg(0, std::ios::beg);
    char magic[8];
    uint32_t ver = 0, hdr_len = 0;
    fin.read(magic, 8);
    fin.read(reinterpret_cast<char *>(&ver), 4);
    fin.read(reinterpret_cast<char *>(&hdr_len), 4);
    if (!fin || std::memcmp(magic, "SPH3V30\0", 8) != 0 || ver != 3 || hdr_len == 0 ||
        hdr_len > (64U << 20) || size_t(hdr_len) > file_sz - 16ULL) {
        err = "Invalid SPH3V30 v3 file header";
        return false;
    }
    std::string hdr_str(hdr_len, '\0');
    fin.read(&hdr_str[0], std::streamsize(hdr_len));
    if (!fin) { err = "Truncated SPH3V30 JSON header"; return false; }
    const size_t data_base = 16ULL + size_t(hdr_len);
    const size_t data_sz = file_sz - data_base;

    JsonParser jp(hdr_str.data(), hdr_str.size());
    JsonVal hdr;
    if (!jp.parse(hdr) || hdr.type != JsonVal::J_OBJ) { err = "Failed to parse SPH3 JSON header"; return false; }
    const JsonVal *jfam = hdr.get("model_family");
    std::string fam = jfam ? jfam->as_str() : "";
    if (fam != "cohere-transcribe-2.0" && fam != "cohere-transcribe-2.0-nano") {
        err = "Expected model_family=cohere-transcribe-2.0";
        return false;
    }
    const JsonVal *arch = hdr.get("arch");
    const JsonVal *lut_arr = hdr.get("lut16");
    const JsonVal *toc = hdr.get("toc");
    if (!arch || arch->type != JsonVal::J_OBJ || !lut_arr || lut_arr->type != JsonVal::J_ARR ||
        lut_arr->arr.size() < 16 || !toc || toc->type != JsonVal::J_ARR) {
        err = "Malformed SPH3 header (missing arch, lut16, or toc)";
        return false;
    }
    auto a_int = [&](const char *k, int def) { const JsonVal *v = arch->get(k); return v ? v->as_int(def) : def; };
    auto a_dbl = [&](const char *k, double def) { const JsonVal *v = arch->get(k); return v ? v->as_double(def) : def; };
    n_enc = a_int("enc_layers", 48);
    n_dec = a_int("dec_layers", 8);
    enc_h = a_int("enc_hidden", 1280);
    enc_inter = a_int("enc_inter", 3840);
    enc_heads = a_int("enc_heads", 8);
    enc_hd = a_int("enc_head_dim", 160);
    dec_h = a_int("dec_hidden", 1024);
    dec_inter = a_int("dec_inter", 3072);
    dec_heads = a_int("dec_heads", 8);
    dec_kv_heads = a_int("dec_kv_heads", 4);
    dec_hd = a_int("dec_head_dim", 128);
    vocab_size = a_int("vocab_size", 16384);
    eps = float(a_dbl("rms_norm_eps", 2.44140625e-10));
    enc_ff_scale = float(a_dbl("enc_ff_scale", 0.5));
    enc_theta = float(a_dbl("enc_rope_theta", 10000.0));
    dec_theta = float(a_dbl("dec_rope_theta", 10000.0));
    if (n_enc < 1 || n_enc > 256 || n_dec < 1 || n_dec > 128 || vocab_size < 1 || vocab_size > (1 << 20) ||
        enc_inter <= 0 || (enc_inter & 63) != 0 || dec_inter <= 0 || (dec_inter & 63) != 0 ||
        dec_inter > 24576 ||
        (enc_hd != 160 && enc_hd != 96) || enc_heads != 8 || enc_h != enc_heads * enc_hd ||
        dec_h != kDecHidden || dec_heads != kDecHeads || dec_kv_heads != kDecKvHeads || dec_hd != kDecHeadDim ||
        !(eps > 0.0f && std::isfinite(eps)) || !(enc_theta > 0.0f && std::isfinite(enc_theta)) ||
        !(dec_theta > 0.0f && std::isfinite(dec_theta))) {
        err = "Unsupported or invalid encoder/decoder geometry in SPH3 header";
        return false;
    }

    for (int i = 0; i < 16; ++i) {
        lut16[i] = float(lut_arr->arr[size_t(i)].as_double());
        if (!std::isfinite(lut16[i])) { err = "Non-finite LUT16 entry"; return false; }
    }
    CHECK_CUDA(cudaMemcpyToSymbol(c_lut16, lut16, sizeof(lut16)), err);
    CHECK_CUDA(cudaDeviceSynchronize(), err);

    auto range_ok = [&](int64_t off, size_t len) -> bool {
        if (off < 0) return false;
        size_t uoff = size_t(off);
        return uoff <= data_sz && len <= data_sz - uoff;
    };

    std::unordered_map<std::string, SphQuantMeta> qmeta;
    std::unordered_map<std::string, SphRawMeta> rmeta;
    for (const auto &it : toc->arr) {
        const JsonVal *jnm = it.get("name"), *jfmt = it.get("fmt");
        if (!jnm || !jfmt) { err = "Malformed TOC entry"; return false; }
        std::string nm = jnm->as_str();
        std::string fmt = jfmt->as_str();
        if (fmt == "sph3_u4_fp16" || fmt == "sph3_i8_fp16") {
            const JsonVal *sh = it.get("stored_shape");
            const JsonVal *jow = it.get("off_w"), *jlw = it.get("len_w"), *josc = it.get("off_sc"), *jlsc = it.get("len_sc");
            if (!sh || sh->type != JsonVal::J_ARR || sh->arr.size() < 2 || !jow || !jlw || !josc || !jlsc) {
                err = "Malformed quantized TOC entry: " + nm;
                return false;
            }
            SphQuantMeta qm;
            qm.is_i8 = (fmt == "sph3_i8_fp16");
            qm.R = sh->arr[0].as_int();
            qm.C = sh->arr[1].as_int();
            int64_t ow = jow->as_i64(-1), lw = jlw->as_i64(-1), osc = josc->as_i64(-1), lsc = jlsc->as_i64(-1);
            if (qm.R <= 0 || qm.C <= 0 || (qm.C & 63) != 0 || lw < 0 || lsc < 0) {
                err = "Invalid quant metadata: " + nm;
                return false;
            }
            size_t need_w = size_t(qm.R) * size_t(qm.is_i8 ? qm.C : (qm.C >> 1));
            size_t need_sc = size_t(qm.R) * size_t(qm.C >> 6) * sizeof(uint16_t);
            if (size_t(lw) < need_w || size_t(lsc) < need_sc || !range_ok(ow, size_t(lw)) || !range_ok(osc, size_t(lsc))) {
                err = "Out-of-bounds quantized tensor in SPH3: " + nm;
                return false;
            }
            qm.off_w = size_t(ow); qm.len_w = size_t(lw);
            qm.off_sc = size_t(osc); qm.len_sc = size_t(lsc);
            qmeta.emplace(std::move(nm), qm);
        } else {
            const JsonVal *joff = it.get("offset"), *jnb = it.get("nbytes");
            if (!joff || !jnb) { err = "Malformed raw TOC entry: " + nm; return false; }
            int64_t off = joff->as_i64(-1), nb = jnb->as_i64(-1);
            if (nb < 0 || !range_ok(off, size_t(nb))) {
                err = "Out-of-bounds raw tensor in SPH3: " + nm;
                return false;
            }
            SphRawMeta rm;
            rm.fmt = fmt;
            rm.off = size_t(off);
            rm.len = size_t(nb);
            rmeta.emplace(std::move(nm), rm);
        }
    }

    auto read_file_bytes = [&](size_t rel_off, size_t len, void *dst) -> bool {
        if (rel_off > data_sz || len > data_sz - rel_off) return false;
        fin.seekg(std::streamoff(data_base + rel_off), std::ios::beg);
        fin.read(static_cast<char *>(dst), std::streamsize(len));
        return bool(fin) && size_t(fin.gcount()) == len;
    };
    auto find_raw = [&](const std::string &nm, size_t min_bytes, SphRawMeta &out_m) -> bool {
        auto it = rmeta.find(nm);
        if (it == rmeta.end() || it->second.len < min_bytes) {
            err = "Missing or truncated raw tensor: " + nm;
            return false;
        }
        out_m = it->second;
        return true;
    };

    SphRawMeta m_fb, m_win, m_voc;
    if (!find_raw("featurizer.fb", size_t(kMelBins) * size_t(kFftBins) * 4ULL, m_fb) ||
        !find_raw("featurizer.window", size_t(kWinLen) * 4ULL, m_win) ||
        !find_raw("cohere_vocab_json", 2ULL, m_voc)) return false;

    h_mel_fb.resize(size_t(kMelBins) * size_t(kFftBins));
    if (!read_file_bytes(m_fb.off, h_mel_fb.size() * 4, h_mel_fb.data())) {
        err = "Failed reading featurizer.fb"; return false;
    }
    std::vector<float> win400(kWinLen);
    if (!read_file_bytes(m_win.off, size_t(kWinLen) * 4, win400.data())) {
        err = "Failed reading featurizer.window"; return false;
    }
    h_win512.assign(kNfft, 0.0f);
    std::memcpy(h_win512.data() + 56, win400.data(), size_t(kWinLen) * sizeof(float));
    {
        std::string vraw(m_voc.len, '\0');
        if (!read_file_bytes(m_voc.off, m_voc.len, &vraw[0])) { err = "Failed reading vocab"; return false; }
        if (!vocab.load_from_json(vraw, err)) return false;
        if (int(vocab.pieces.size()) > vocab_size) { err = "Vocab exceeds vocab_size"; return false; }
    }

    enc.resize(size_t(n_enc));
    dec.resize(size_t(n_dec));
    const int pre_ids[5] = {0, 2, 3, 5, 6};
    const size_t pre_min_w[5] = {256ULL * 9ULL, 256ULL * 9ULL, 256ULL * 256ULL, 256ULL * 9ULL, 256ULL * 256ULL};

    auto check_raw = [&](const std::string &nm, size_t need_bytes) -> bool {
        SphRawMeta tmp_m;
        return find_raw(nm, need_bytes, tmp_m);
    };
    auto layout_q = [&](const std::string &wn, const std::string &bn, int exp_r, int exp_c, GpuLinearQ &g) -> bool {
        auto it = qmeta.find(wn);
        if (it == qmeta.end()) { err = "Missing quant tensor: " + wn; return false; }
        const auto &m = it->second;
        if ((exp_r > 0 && m.R != exp_r) || (exp_c > 0 && m.C != exp_c)) {
            err = "Shape mismatch for quant tensor: " + wn;
            return false;
        }
        if (!bn.empty() && !check_raw(bn, size_t(m.R) * sizeof(float))) return false;
        g.is_i8 = m.is_i8; g.R = m.R; g.C = m.C;
        g.w = weights_arena.reserve_bytes(m.len_w);
        g.sc = weights_arena.reserve<half>(m.len_sc / 2);
        g.bias = bn.empty() ? nullptr : weights_arena.reserve<float>(size_t(m.R));
        return true;
    };

    auto layout_weights = [&]() -> bool {
        for (int i = 0; i < 5; ++i) {
            std::string k = "enc.pre.conv." + std::to_string(pre_ids[i]);
            if (!check_raw(k + ".w", pre_min_w[i] * sizeof(half)) ||
                !check_raw(k + ".b", 256ULL * sizeof(float))) return false;
            d_pre_w[i] = weights_arena.reserve<half>(pre_min_w[i]);
            d_pre_b[i] = weights_arena.reserve<float>(256ULL);
        }
        if (!layout_q("enc.pre.out.w", "enc.pre.out.b", enc_h, kSubOutDim, pre_out)) return false;
        for (int li = 0; li < n_enc; ++li) {
            std::string p = "enc." + std::to_string(li) + ".";
            auto &L = enc[size_t(li)];
            if (!check_raw(p + "norm_ff1", size_t(enc_h) * sizeof(float)) ||
                !check_raw(p + "norm_attn", size_t(enc_h) * sizeof(float)) ||
                !check_raw(p + "norm_conv", size_t(enc_h) * sizeof(float)) ||
                !check_raw(p + "norm_ff2", size_t(enc_h) * sizeof(float)) ||
                !check_raw(p + "q_norm", size_t(enc_hd) * sizeof(float)) ||
                !check_raw(p + "k_norm", size_t(enc_hd) * sizeof(float)) ||
                !check_raw(p + "conv.dw.w", size_t(enc_h) * 9ULL * sizeof(half)) ||
                !check_raw(p + "conv.dw.b", size_t(enc_h) * sizeof(float))) return false;
            L.norm_ff1 = weights_arena.reserve<float>(size_t(enc_h));
            L.norm_attn = weights_arena.reserve<float>(size_t(enc_h));
            L.norm_conv = weights_arena.reserve<float>(size_t(enc_h));
            L.norm_ff2 = weights_arena.reserve<float>(size_t(enc_h));
            L.q_norm = weights_arena.reserve<float>(size_t(enc_hd));
            L.k_norm = weights_arena.reserve<float>(size_t(enc_hd));
            if (!layout_q(p + "ff1.gate_proj.w", p + "ff1.gate_proj.b", enc_inter, enc_h, L.ff1_gate)) return false;
            if (!layout_q(p + "ff1.up_proj.w", p + "ff1.up_proj.b", enc_inter, enc_h, L.ff1_up)) return false;
            if (!layout_q(p + "ff1.down_proj.w", p + "ff1.down_proj.b", enc_h, enc_inter, L.ff1_down)) return false;
            if (!layout_q(p + "attn.q.w", "", enc_h, enc_h, L.attn_q)) return false;
            if (!layout_q(p + "attn.k.w", "", enc_h, enc_h, L.attn_k)) return false;
            if (!layout_q(p + "attn.v.w", "", enc_h, enc_h, L.attn_v)) return false;
            if (!layout_q(p + "attn.o.w", p + "attn.o.b", enc_h, enc_h, L.attn_o)) return false;
            if (!layout_q(p + "conv.pw1.w", p + "conv.pw1.b", 2 * enc_h, enc_h, L.conv_pw1)) return false;
            L.conv_dw_w = weights_arena.reserve<half>(size_t(enc_h) * 9);
            L.conv_dw_b = weights_arena.reserve<float>(size_t(enc_h));
            if (!layout_q(p + "conv.pw2.w", p + "conv.pw2.b", enc_h, enc_h, L.conv_pw2)) return false;
            if (!layout_q(p + "ff2.gate_proj.w", p + "ff2.gate_proj.b", enc_inter, enc_h, L.ff2_gate)) return false;
            if (!layout_q(p + "ff2.up_proj.w", p + "ff2.up_proj.b", enc_inter, enc_h, L.ff2_up)) return false;
            if (!layout_q(p + "ff2.down_proj.w", p + "ff2.down_proj.b", enc_h, enc_inter, L.ff2_down)) return false;
        }
        if (!check_raw("enc.final_norm", size_t(enc_h) * sizeof(float))) return false;
        d_enc_final_norm = weights_arena.reserve<float>(size_t(enc_h));
        if (!layout_q("dec.encoder_bridge.w", "", dec_h, enc_h, enc_bridge)) return false;
        if (qmeta.count("dec.embed_tokens")) {
            embed_is_fp16 = false;
            if (!layout_q("dec.embed_tokens", "", vocab_size, dec_h, embed_tokens)) return false;
        } else {
            if (!check_raw("dec.embed_tokens", size_t(vocab_size) * size_t(dec_h) * sizeof(half))) return false;
            embed_is_fp16 = true;
            d_embed_fp16 = weights_arena.reserve<half>(size_t(vocab_size) * size_t(dec_h));
        }
        for (int li = 0; li < n_dec; ++li) {
            std::string p = "dec." + std::to_string(li) + ".";
            auto &L = dec[size_t(li)];
            if (!check_raw(p + "self_norm", size_t(dec_h) * sizeof(float)) ||
                !check_raw(p + "cross_norm", size_t(dec_h) * sizeof(float)) ||
                !check_raw(p + "ffn_norm", size_t(dec_h) * sizeof(float)) ||
                !check_raw(p + "sa.q_norm", size_t(dec_hd) * sizeof(float)) ||
                !check_raw(p + "sa.k_norm", size_t(dec_hd) * sizeof(float)) ||
                !check_raw(p + "ca.q_norm", size_t(dec_hd) * sizeof(float)) ||
                !check_raw(p + "ca.k_norm", size_t(dec_hd) * sizeof(float))) return false;
            L.self_norm = weights_arena.reserve<float>(size_t(dec_h));
            L.cross_norm = weights_arena.reserve<float>(size_t(dec_h));
            L.ffn_norm = weights_arena.reserve<float>(size_t(dec_h));
            L.sa_q_norm = weights_arena.reserve<float>(size_t(dec_hd));
            L.sa_k_norm = weights_arena.reserve<float>(size_t(dec_hd));
            L.ca_q_norm = weights_arena.reserve<float>(size_t(dec_hd));
            L.ca_k_norm = weights_arena.reserve<float>(size_t(dec_hd));
            if (!layout_q(p + "sa.q.w", "", dec_h, dec_h, L.sa_q)) return false;
            if (!layout_q(p + "sa.k.w", "", dec_kv_heads * dec_hd, dec_h, L.sa_k)) return false;
            if (!layout_q(p + "sa.v.w", "", dec_kv_heads * dec_hd, dec_h, L.sa_v)) return false;
            if (!layout_q(p + "sa.o.w", "", dec_h, dec_h, L.sa_o)) return false;
            if (!layout_q(p + "ca.q.w", "", dec_h, dec_h, L.ca_q)) return false;
            if (!layout_q(p + "ca.k.w", "", dec_h, dec_h, L.ca_k)) return false;
            if (!layout_q(p + "ca.v.w", "", dec_h, dec_h, L.ca_v)) return false;
            if (!layout_q(p + "ca.o.w", "", dec_h, dec_h, L.ca_o)) return false;
            if (!layout_q(p + "ffn.gate_proj.w", "", dec_inter, dec_h, L.ffn_gate)) return false;
            if (!layout_q(p + "ffn.up_proj.w", "", dec_inter, dec_h, L.ffn_up)) return false;
            if (!layout_q(p + "ffn.down_proj.w", "", dec_h, dec_inter, L.ffn_down)) return false;
        }
        if (!check_raw("dec.final_norm", size_t(dec_h) * sizeof(float))) return false;
        d_dec_final_norm = weights_arena.reserve<float>(size_t(dec_h));
        return true;
    };

    weights_arena.begin_count();
    if (!layout_weights()) return false;
    if (!weights_arena.allocate(err)) return false;
    weights_arena.reset_assign();
    if (!layout_weights()) return false;
    weights_bytes = weights_arena.capacity;

    std::vector<uint8_t> stage;
    StreamSyncOnExit load_sync{stream, false};
    auto upload_raw = [&](const std::string &nm, void *dst, size_t copy_bytes) -> bool {
        auto it = rmeta.find(nm);
        if (it == rmeta.end() || it->second.len < copy_bytes) {
            err = "Missing or truncated raw tensor on upload: " + nm;
            return false;
        }
        const auto &m = it->second;
        if (stage.size() < copy_bytes) stage.resize(copy_bytes);
        if (!read_file_bytes(m.off, copy_bytes, stage.data())) { err = "Read failed: " + nm; return false; }
        CHECK_CUDA(cudaMemcpyAsync(dst, stage.data(), copy_bytes, cudaMemcpyHostToDevice, stream), err);
        CHECK_CUDA(cudaStreamSynchronize(stream), err);
        return true;
    };
    auto upload_q = [&](const std::string &wn, const std::string &bn, const GpuLinearQ &g) -> bool {
        const auto &m = qmeta.at(wn);
        if (stage.size() < m.len_w) stage.resize(m.len_w);
        if (!read_file_bytes(m.off_w, m.len_w, stage.data())) { err = "Read failed: " + wn; return false; }
        CHECK_CUDA(cudaMemcpyAsync(g.w, stage.data(), m.len_w, cudaMemcpyHostToDevice, stream), err);
        if (m.is_i8) {
            int64_t ng = int64_t(m.R) * (m.C >> 6);
            permute_i8_planar32_kernel<<<int((ng + 7) / 8), 256, 0, stream>>>(static_cast<int8_t *>(g.w), ng);
            CHECK_CUDA(cudaGetLastError(), err);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream), err);
        if (stage.size() < m.len_sc) stage.resize(m.len_sc);
        if (!read_file_bytes(m.off_sc, m.len_sc, stage.data())) { err = "Read sc failed: " + wn; return false; }
        CHECK_CUDA(cudaMemcpyAsync(g.sc, stage.data(), m.len_sc, cudaMemcpyHostToDevice, stream), err);
        CHECK_CUDA(cudaStreamSynchronize(stream), err);
        if (!bn.empty() && g.bias) {
            if (!upload_raw(bn, g.bias, size_t(m.R) * sizeof(float))) return false;
        }
        return true;
    };

    for (int i = 0; i < 5; ++i) {
        std::string k = "enc.pre.conv." + std::to_string(pre_ids[i]);
        if (!upload_raw(k + ".w", d_pre_w[i], pre_min_w[i] * sizeof(half)) ||
            !upload_raw(k + ".b", d_pre_b[i], 256ULL * sizeof(float))) return false;
    }
    if (!upload_q("enc.pre.out.w", "enc.pre.out.b", pre_out)) return false;
    for (int li = 0; li < n_enc; ++li) {
        std::string p = "enc." + std::to_string(li) + ".";
        auto &L = enc[size_t(li)];
        if (!upload_raw(p + "norm_ff1", L.norm_ff1, size_t(enc_h) * sizeof(float)) ||
            !upload_raw(p + "norm_attn", L.norm_attn, size_t(enc_h) * sizeof(float)) ||
            !upload_raw(p + "norm_conv", L.norm_conv, size_t(enc_h) * sizeof(float)) ||
            !upload_raw(p + "norm_ff2", L.norm_ff2, size_t(enc_h) * sizeof(float)) ||
            !upload_raw(p + "q_norm", L.q_norm, size_t(enc_hd) * sizeof(float)) ||
            !upload_raw(p + "k_norm", L.k_norm, size_t(enc_hd) * sizeof(float))) return false;
        if (!upload_q(p + "ff1.gate_proj.w", p + "ff1.gate_proj.b", L.ff1_gate) ||
            !upload_q(p + "ff1.up_proj.w", p + "ff1.up_proj.b", L.ff1_up) ||
            !upload_q(p + "ff1.down_proj.w", p + "ff1.down_proj.b", L.ff1_down) ||
            !upload_q(p + "attn.q.w", "", L.attn_q) || !upload_q(p + "attn.k.w", "", L.attn_k) ||
            !upload_q(p + "attn.v.w", "", L.attn_v) || !upload_q(p + "attn.o.w", p + "attn.o.b", L.attn_o) ||
            !upload_q(p + "conv.pw1.w", p + "conv.pw1.b", L.conv_pw1) ||
            !upload_raw(p + "conv.dw.w", L.conv_dw_w, size_t(enc_h) * 9ULL * sizeof(half)) ||
            !upload_raw(p + "conv.dw.b", L.conv_dw_b, size_t(enc_h) * sizeof(float)) ||
            !upload_q(p + "conv.pw2.w", p + "conv.pw2.b", L.conv_pw2) ||
            !upload_q(p + "ff2.gate_proj.w", p + "ff2.gate_proj.b", L.ff2_gate) ||
            !upload_q(p + "ff2.up_proj.w", p + "ff2.up_proj.b", L.ff2_up) ||
            !upload_q(p + "ff2.down_proj.w", p + "ff2.down_proj.b", L.ff2_down)) return false;
    }
    if (!upload_raw("enc.final_norm", d_enc_final_norm, size_t(enc_h) * sizeof(float))) return false;
    if (!upload_q("dec.encoder_bridge.w", "", enc_bridge)) return false;
    if (embed_is_fp16) {
        if (!upload_raw("dec.embed_tokens", d_embed_fp16, size_t(vocab_size) * size_t(dec_h) * sizeof(half))) return false;
    } else {
        if (!upload_q("dec.embed_tokens", "", embed_tokens)) return false;
    }
    for (int li = 0; li < n_dec; ++li) {
        std::string p = "dec." + std::to_string(li) + ".";
        auto &L = dec[size_t(li)];
        if (!upload_raw(p + "self_norm", L.self_norm, size_t(dec_h) * sizeof(float)) ||
            !upload_raw(p + "cross_norm", L.cross_norm, size_t(dec_h) * sizeof(float)) ||
            !upload_raw(p + "ffn_norm", L.ffn_norm, size_t(dec_h) * sizeof(float)) ||
            !upload_raw(p + "sa.q_norm", L.sa_q_norm, size_t(dec_hd) * sizeof(float)) ||
            !upload_raw(p + "sa.k_norm", L.sa_k_norm, size_t(dec_hd) * sizeof(float)) ||
            !upload_raw(p + "ca.q_norm", L.ca_q_norm, size_t(dec_hd) * sizeof(float)) ||
            !upload_raw(p + "ca.k_norm", L.ca_k_norm, size_t(dec_hd) * sizeof(float))) return false;
        if (!upload_q(p + "sa.q.w", "", L.sa_q) || !upload_q(p + "sa.k.w", "", L.sa_k) ||
            !upload_q(p + "sa.v.w", "", L.sa_v) || !upload_q(p + "sa.o.w", "", L.sa_o) ||
            !upload_q(p + "ca.q.w", "", L.ca_q) || !upload_q(p + "ca.k.w", "", L.ca_k) ||
            !upload_q(p + "ca.v.w", "", L.ca_v) || !upload_q(p + "ca.o.w", "", L.ca_o) ||
            !upload_q(p + "ffn.gate_proj.w", "", L.ffn_gate) || !upload_q(p + "ffn.up_proj.w", "", L.ffn_up) ||
            !upload_q(p + "ffn.down_proj.w", "", L.ffn_down)) return false;
    }
    if (!upload_raw("dec.final_norm", d_dec_final_norm, size_t(dec_h) * sizeof(float))) return false;

    // Compact static runtime arena (~36 MiB: cuBLAS ws + single-shot LM-head d_w_scratch + GPU Mel & RoPE tables)
    const size_t lm_scratch = size_t(std::min(vocab_size, 16384)) * size_t(dec_h);
    max_w_elems_cap = std::max({
        size_t(kSubOutDim) * size_t(enc_h),
        size_t(enc_inter) * size_t(enc_h),
        size_t(2 * enc_h) * size_t(enc_h),
        size_t(dec_inter) * size_t(dec_h),
        size_t(dec_h) * size_t(enc_h),
        size_t(dec_h) * size_t(dec_h),
        lm_scratch,
    });
    const size_t enc_rope_elems = size_t(kMaxEncFrames) * size_t(enc_hd / 2);
    const size_t dec_rope_elems = size_t(kMaxDecLen) * size_t(dec_hd / 2);

    auto layout_rt = [&]() {
        d_cublas_ws = runtime_arena.reserve_bytes(32ULL << 20);
        d_w_scratch = runtime_arena.reserve<half>(max_w_elems_cap);
        d_win512 = runtime_arena.reserve<float>(kNfft);
        d_fft_tw_r = runtime_arena.reserve<float>(kNfft);
        d_fft_tw_i = runtime_arena.reserve<float>(kNfft);
        d_mel_fb = runtime_arena.reserve<float>(size_t(kMelBins) * size_t(kFftBins));
        d_enc_rope_cos = runtime_arena.reserve<float>(enc_rope_elems);
        d_enc_rope_sin = runtime_arena.reserve<float>(enc_rope_elems);
        d_dec_rope_cos = runtime_arena.reserve<float>(dec_rope_elems);
        d_dec_rope_sin = runtime_arena.reserve<float>(dec_rope_elems);
    };
    runtime_arena.begin_count();
    layout_rt();
    if (!runtime_arena.allocate(err)) return false;
    runtime_arena.reset_assign();
    layout_rt();
    runtime_bytes = runtime_arena.capacity;
    CHECK_CUBLAS(cublasSetWorkspace(cublas, d_cublas_ws, 32ULL << 20), err);

    // Upload GPU Mel tables & precomputed RoPE cos/sin tables
    std::vector<float> h_tw_r(kNfft), h_tw_i(kNfft);
    fill_fft512_twiddles_host(h_tw_r.data(), h_tw_i.data());
    std::vector<float> h_erc(enc_rope_elems), h_ers(enc_rope_elems);
    for (int t = 0; t < kMaxEncFrames; ++t) {
        for (int j = 0; j < enc_hd / 2; ++j) {
            float inv_f = std::pow(enc_theta, -float(2 * j) / float(enc_hd));
            float ang = float(t) * inv_f;
            h_erc[size_t(t) * size_t(enc_hd / 2) + j] = std::cos(ang);
            h_ers[size_t(t) * size_t(enc_hd / 2) + j] = std::sin(ang);
        }
    }
    std::vector<float> h_drc(dec_rope_elems), h_drs(dec_rope_elems);
    for (int t = 0; t < kMaxDecLen; ++t) {
        for (int j = 0; j < dec_hd / 2; ++j) {
            float inv_f = std::pow(dec_theta, -float(2 * j) / float(dec_hd));
            float ang = float(t) * inv_f;
            h_drc[size_t(t) * size_t(dec_hd / 2) + j] = std::cos(ang);
            h_drs[size_t(t) * size_t(dec_hd / 2) + j] = std::sin(ang);
        }
    }
    StreamSyncOnExit tbl_sync{stream, false};
    CHECK_CUDA(cudaMemcpyAsync(d_win512, h_win512.data(), size_t(kNfft) * sizeof(float), cudaMemcpyHostToDevice, stream), err);
    CHECK_CUDA(cudaMemcpyAsync(d_fft_tw_r, h_tw_r.data(), size_t(kNfft) * sizeof(float), cudaMemcpyHostToDevice, stream), err);
    CHECK_CUDA(cudaMemcpyAsync(d_fft_tw_i, h_tw_i.data(), size_t(kNfft) * sizeof(float), cudaMemcpyHostToDevice, stream), err);
    CHECK_CUDA(cudaMemcpyAsync(d_mel_fb, h_mel_fb.data(), h_mel_fb.size() * sizeof(float), cudaMemcpyHostToDevice, stream), err);
    CHECK_CUDA(cudaMemcpyAsync(d_enc_rope_cos, h_erc.data(), enc_rope_elems * sizeof(float), cudaMemcpyHostToDevice, stream), err);
    CHECK_CUDA(cudaMemcpyAsync(d_enc_rope_sin, h_ers.data(), enc_rope_elems * sizeof(float), cudaMemcpyHostToDevice, stream), err);
    CHECK_CUDA(cudaMemcpyAsync(d_dec_rope_cos, h_drc.data(), dec_rope_elems * sizeof(float), cudaMemcpyHostToDevice, stream), err);
    CHECK_CUDA(cudaMemcpyAsync(d_dec_rope_sin, h_drs.data(), dec_rope_elems * sizeof(float), cudaMemcpyHostToDevice, stream), err);
    CHECK_CUDA(cudaStreamSynchronize(stream), err);
    tbl_sync.disarm = true;
    load_sync.disarm = true;

    loaded_ = true;
    peak_alloc_bytes = weights_bytes + runtime_bytes;
    load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

} // namespace cuckoo_cohere
