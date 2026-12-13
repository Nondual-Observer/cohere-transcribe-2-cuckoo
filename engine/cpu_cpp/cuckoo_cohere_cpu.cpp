/*
 * cuckoo_cohere_cpu.cpp - Pure Zero-GPU C++17 SIMD Runtime for Cohere Transcribe 2.0 Cuckoo (SPH3V30 v3)
 * ======================================================================================================
 * Runs 2.15B CohereLabs/cohere-transcribe-2.0 from a single 1.15 GB .sph file on pure CPU
 * (x86_64 AVX2+FMA or ARM64 NEON), zero Python / PyTorch / ONNX / external libraries required.
 *
 * Build:
 *   macOS ARM64: clang++ -O3 -std=c++17 -mcpu=native cuckoo_cohere_cpu.cpp -o cuckoo_cohere -pthread
 *   Linux x86:   g++ -O3 -std=c++17 -march=native cuckoo_cohere_cpu.cpp -o cuckoo_cohere -pthread
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace cuckoo_cpu {

static constexpr int kSampleRate = 16000;
[[maybe_unused]] static constexpr int kNfft = 512;
[[maybe_unused]] static constexpr int kWinLen = 400;
[[maybe_unused]] static constexpr int kHopLen = 160;
static constexpr float kPreemphasis = 0.97f;
static constexpr float kLogZeroGuard = 5.960464477539063e-8f;
static constexpr float kMelNormEps = 1e-5f;

// =================================================================================================
// Minimal JSON parser + RFC 3629 UTF-8 sanitizer + SentencePiece BPE decoder
// =================================================================================================
struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::unordered_map<std::string, JsonVal> obj;

    const JsonVal *get(const std::string &k) const {
        if (type != J_OBJ) return nullptr;
        auto it = obj.find(k);
        return (it != obj.end()) ? &it->second : nullptr;
    }
    int as_int(int def = 0) const { return (type == J_NUM) ? int(std::llround(num)) : def; }
    int64_t as_i64(int64_t def = 0) const { return (type == J_NUM) ? int64_t(std::llround(num)) : def; }
    double as_double(double def = 0.0) const { return (type == J_NUM) ? num : def; }
    std::string as_str(const std::string &def = "") const { return (type == J_STR) ? str : def; }
};

class JsonParser {
    const char *s;
    size_t n, p = 0;
    void skip_ws() { while (p < n && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p; }
    static void append_utf8(std::string &out, uint32_t cp) {
        if (cp <= 0x7Fu) out.push_back(char(cp));
        else if (cp <= 0x7FFu) { out.push_back(char(0xC0u | (cp >> 6))); out.push_back(char(0x80u | (cp & 0x3Fu))); }
        else if (cp <= 0xFFFFu) {
            out.push_back(char(0xE0u | (cp >> 12))); out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back(char(0xF0u | (cp >> 18))); out.push_back(char(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu))); out.push_back(char(0x80u | (cp & 0x3Fu)));
        }
    }
    bool parse_hex4(uint32_t &out) {
        if (p + 4 > n) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s[p++]; v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= uint32_t(10 + c - 'A');
            else return false;
        }
        out = v; return true;
    }
    bool parse_str(std::string &out) {
        if (p >= n || s[p] != '"') return false;
        ++p; out.clear();
        while (p < n) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= n) return false;
                char e = s[p++];
                switch (e) {
                    case '"': out.push_back('"'); break; case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break; case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break; case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break; case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu && p + 6 <= n && s[p] == '\\' && s[p + 1] == 'u') {
                            p += 2; uint32_t lo = 0; if (!parse_hex4(lo)) return false;
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                        append_utf8(out, cp); break;
                    }
                    default: out.push_back(e); break;
                }
            } else out.push_back(c);
        }
        return false;
    }
public:
    JsonParser(const char *d, size_t l) : s(d), n(l) {}
    bool parse(JsonVal &out, int depth = 0) {
        if (depth > 64) return false;
        skip_ws(); if (p >= n) return false;
        char c = s[p];
        if (c == '"') { out.type = JsonVal::J_STR; return parse_str(out.str); }
        if (c == '{') {
            ++p; out.type = JsonVal::J_OBJ; skip_ws();
            if (p < n && s[p] == '}') { ++p; return true; }
            while (p < n) {
                skip_ws(); std::string k; if (!parse_str(k)) return false;
                skip_ws(); if (p >= n || s[p] != ':') return false; ++p;
                JsonVal v; if (!parse(v, depth + 1)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p < n && s[p] == ',') { ++p; continue; }
                if (p < n && s[p] == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p; out.type = JsonVal::J_ARR; skip_ws();
            if (p < n && s[p] == ']') { ++p; return true; }
            while (p < n) {
                JsonVal v; if (!parse(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < n && s[p] == ',') { ++p; continue; }
                if (p < n && s[p] == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && p + 4 <= n && std::memcmp(s + p, "true", 4) == 0) { p += 4; out.type = JsonVal::J_BOOL; out.b = true; return true; }
        if (c == 'f' && p + 5 <= n && std::memcmp(s + p, "false", 5) == 0) { p += 5; out.type = JsonVal::J_BOOL; out.b = false; return true; }
        if (c == 'n' && p + 4 <= n && std::memcmp(s + p, "null", 4) == 0) { p += 4; out.type = JsonVal::J_NULL; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            char *ep = nullptr;
            std::string tmp(s + p, std::min<size_t>(64, n - p));
            out.num = std::strtod(tmp.c_str(), &ep);
            if (ep == tmp.c_str()) return false;
            p += size_t(ep - tmp.c_str()); out.type = JsonVal::J_NUM; return true;
        }
        return false;
    }
};

static std::string sanitize_utf8(const std::string &in) {
    std::string out; out.reserve(in.size() + 16);
    const unsigned char *b = reinterpret_cast<const unsigned char *>(in.data());
    size_t i = 0, n = in.size();
    auto rep = [&]() { out.append("\xEF\xBF\xBD", 3); };
    while (i < n) {
        unsigned char c0 = b[i];
        if (c0 == 0x00) { rep(); ++i; }
        else if (c0 < 0x80) { out.push_back(char(c0)); ++i; }
        else if (c0 >= 0xC2 && c0 <= 0xDF && i + 1 < n && (b[i + 1] & 0xC0) == 0x80) { out.append(reinterpret_cast<const char *>(b + i), 2); i += 2; }
        else if (c0 >= 0xE0 && c0 <= 0xEF && i + 2 < n && (b[i + 1] & 0xC0) == 0x80 && (b[i + 2] & 0xC0) == 0x80 &&
                 !((c0 == 0xE0 && b[i + 1] < 0xA0) || (c0 == 0xED && b[i + 1] >= 0xA0))) { out.append(reinterpret_cast<const char *>(b + i), 3); i += 3; }
        else if (c0 >= 0xF0 && c0 <= 0xF4 && i + 3 < n && (b[i + 1] & 0xC0) == 0x80 && (b[i + 2] & 0xC0) == 0x80 && (b[i + 3] & 0xC0) == 0x80 &&
                 !((c0 == 0xF0 && b[i + 1] < 0x90) || (c0 == 0xF4 && b[i + 1] >= 0x90))) { out.append(reinterpret_cast<const char *>(b + i), 4); i += 4; }
        else { rep(); ++i; }
    }
    return out;
}

struct CohereVocab {
    std::vector<std::string> pieces;
    std::unordered_set<int> special_ids;
    std::unordered_map<std::string, int> tokens;
    std::unordered_map<std::string, int> languages;

    bool load_from_json(const std::string &raw) {
        JsonParser jp(raw.data(), raw.size()); JsonVal root;
        if (!jp.parse(root) || root.type != JsonVal::J_OBJ) return false;
        const JsonVal *v = root.get("vocab"); if (!v || v->type != JsonVal::J_ARR) return false;
        for (const auto &it : v->arr) pieces.push_back(it.as_str());
        if (const JsonVal *sp = root.get("special_ids"); sp && sp->type == JsonVal::J_ARR)
            for (const auto &it : sp->arr) special_ids.insert(it.as_int());
        if (const JsonVal *tk = root.get("tokens"); tk && tk->type == JsonVal::J_OBJ)
            for (const auto &kv : tk->obj) tokens[kv.first] = kv.second.as_int();
        if (const JsonVal *lg = root.get("languages"); lg && lg->type == JsonVal::J_OBJ)
            for (const auto &kv : lg->obj) languages[kv.first] = kv.second.as_int();
        static const char *kReqToks[] = {
            "decoder_start", "startofcontext", "startoftranscript",
            "pnc", "nopnc", "clean", "verbatim", "unklang", "eos"
        };
        for (const char *rk : kReqToks) {
            auto it = tokens.find(rk);
            if (it == tokens.end() || it->second < 0 || size_t(it->second) >= pieces.size()) return false;
        }
        for (const auto &kv : languages) {
            if (kv.second < 0 || size_t(kv.second) >= pieces.size()) return false;
        }
        return !pieces.empty();
    }
    std::vector<int> build_prompt(const std::string &lang, const std::string &mode, bool pnc) const {
        if (mode != "clean" && mode != "verbatim") {
            throw std::invalid_argument("Unsupported mode: " + mode);
        }
        int lid = tokens.at("unklang");
        if (!lang.empty() && lang != "auto" && lang != "detect") {
            auto it = languages.find(lang);
            if (it == languages.end()) {
                throw std::invalid_argument("Unsupported language: " + lang);
            }
            lid = it->second;
        }
        int mid = (mode == "verbatim") ? tokens.at("verbatim") : tokens.at("clean");
        return {tokens.at("decoder_start"), tokens.at("startofcontext"), tokens.at("startoftranscript"),
                pnc ? tokens.at("pnc") : tokens.at("nopnc"), mid, lid};
    }
    std::string decode(const std::vector<int> &ids) const {
        std::string raw; raw.reserve(ids.size() * 6);
        for (int tid : ids) {
            if (special_ids.count(tid) || tid < 0 || size_t(tid) >= pieces.size()) continue;
            const std::string &pc = pieces[size_t(tid)];
            if (pc.size() == 6 && pc[0] == '<' && pc[1] == '0' && pc[2] == 'x' && pc[5] == '>') {
                auto hx = [](char c) -> int {
                    if (c >= '0' && c <= '9') return c - '0';
                    if (c >= 'a' && c <= 'f') return 10 + c - 'a';
                    if (c >= 'A' && c <= 'F') return 10 + c - 'A';
                    return -1;
                };
                int hi = hx(pc[3]), lo = hx(pc[4]);
                if (hi >= 0 && lo >= 0) { raw.push_back(char((hi << 4) | lo)); continue; }
            }
            for (size_t i = 0; i < pc.size(); ) {
                if (i + 2 < pc.size() && static_cast<unsigned char>(pc[i]) == 0xE2 &&
                    static_cast<unsigned char>(pc[i + 1]) == 0x96 && static_cast<unsigned char>(pc[i + 2]) == 0x81) {
                    raw.push_back(' '); i += 3;
                } else raw.push_back(pc[i++]);
            }
        }
        std::string s = sanitize_utf8(raw);
        if (!s.empty() && s[0] == ' ') s.erase(0, 1);
        return s;
    }
};

// =================================================================================================
// FP16 conversion + Math + SIMD kernels (ARM64 NEON + x86_64 AVX2/F16C)
// =================================================================================================
static inline float f16_to_f32(uint16_t h) {
#if defined(__aarch64__) && (defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC) || defined(__APPLE__))
    __fp16 hv;
    std::memcpy(&hv, &h, sizeof(hv));
    return float(hv);
#elif defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
#endif
}

static inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }

static inline void fwht64_inplace(float *v) {
    // Stages len=1, 2 (scalar, fits completely in registers)
    for (int i = 0; i < 64; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    for (int i = 0; i < 64; i += 4) {
        float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 1] = a1 + b1; v[i + 2] = a0 - b0; v[i + 3] = a1 - b1;
    }
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (int len = 4; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; j += 4) {
                float32x4_t a = vld1q_f32(v + i + j);
                float32x4_t b = vld1q_f32(v + i + j + len);
                vst1q_f32(v + i + j, vaddq_f32(a, b));
                vst1q_f32(v + i + j + len, vsubq_f32(a, b));
            }
        }
    }
    const float32x4_t vs = vdupq_n_f32(0.125f);
    for (int i = 0; i < 64; i += 4) vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), vs));
#elif defined(__AVX2__)
    for (int i = 0; i < 64; i += 8) {
        __m128 a = _mm_loadu_ps(v + i), b = _mm_loadu_ps(v + i + 4);
        _mm_storeu_ps(v + i, _mm_add_ps(a, b));
        _mm_storeu_ps(v + i + 4, _mm_sub_ps(a, b));
    }
    for (int len = 8; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; j += 8) {
                __m256 a = _mm256_loadu_ps(v + i + j);
                __m256 b = _mm256_loadu_ps(v + i + j + len);
                _mm256_storeu_ps(v + i + j, _mm256_add_ps(a, b));
                _mm256_storeu_ps(v + i + j + len, _mm256_sub_ps(a, b));
            }
        }
    }
    const __m256 vs = _mm256_set1_ps(0.125f);
    for (int i = 0; i < 64; i += 8) _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), vs));
#else
    for (int len = 4; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i) v[i] *= 0.125f;
#endif
}

static void fwht64_rows(const float *x, float *y, int M, int D) {
    std::memcpy(y, x, size_t(M) * D * sizeof(float));
    int ng = M * (D >> 6);
    for (int g = 0; g < ng; ++g) fwht64_inplace(y + size_t(g) * 64);
}

static void rmsnorm_row(const float *x, const float *w, float *y, int D, float eps) {
    if (D <= 0) return;
    double sq = 0.0;
    for (int i = 0; i < D; ++i) sq += double(x[i]) * double(x[i]);
    float rstd = 1.0f / std::sqrt(float(sq / double(D)) + eps);
    for (int i = 0; i < D; ++i) y[i] = x[i] * rstd * w[i];
}

// Fast SIMD 1-row dot product for Q4_LUT16_G64 (unpacked 2 nibbles/byte in [0..63] order)
static inline float dot_u4_row(const float *x, const uint8_t *w, const uint16_t *sc, const float *lut16, int C) {
    const int ng = C >> 6;
    float acc = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const uint8_t *wg = w + g * 32;
        const float *xg = x + g * 64;
        float s = f16_to_f32(sc[g]);
#if defined(__AVX2__)
        __m256 vacc0 = _mm256_setzero_ps(), vacc1 = _mm256_setzero_ps();
        for (int k = 0; k < 32; k += 8) {
            alignas(32) float wl0[8], wl1[8];
            for (int j = 0; j < 4; ++j) {
                uint8_t b0 = wg[k + j], b1 = wg[k + 4 + j];
                wl0[j * 2] = lut16[b0 & 0x0F]; wl0[j * 2 + 1] = lut16[b0 >> 4];
                wl1[j * 2] = lut16[b1 & 0x0F]; wl1[j * 2 + 1] = lut16[b1 >> 4];
            }
            vacc0 = _mm256_fmadd_ps(_mm256_load_ps(wl0), _mm256_loadu_ps(xg + k * 2), vacc0);
            vacc1 = _mm256_fmadd_ps(_mm256_load_ps(wl1), _mm256_loadu_ps(xg + k * 2 + 8), vacc1);
        }
        __m256 vs = _mm256_add_ps(vacc0, vacc1);
        __m128 hi = _mm256_extractf128_ps(vs, 1), lo = _mm256_castps256_ps128(vs);
        __m128 sm = _mm_add_ps(lo, hi);
        sm = _mm_hadd_ps(sm, sm); sm = _mm_hadd_ps(sm, sm);
        acc += _mm_cvtss_f32(sm) * s;
#elif defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
        float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
        for (int k = 0; k < 32; k += 8) {
            uint8_t b0 = wg[k], b1 = wg[k + 1], b2 = wg[k + 2], b3 = wg[k + 3];
            uint8_t b4 = wg[k + 4], b5 = wg[k + 5], b6 = wg[k + 6], b7 = wg[k + 7];
            float32x4_t w0 = {lut16[b0 & 0xF], lut16[b0 >> 4], lut16[b1 & 0xF], lut16[b1 >> 4]};
            float32x4_t w1 = {lut16[b2 & 0xF], lut16[b2 >> 4], lut16[b3 & 0xF], lut16[b3 >> 4]};
            float32x4_t w2 = {lut16[b4 & 0xF], lut16[b4 >> 4], lut16[b5 & 0xF], lut16[b5 >> 4]};
            float32x4_t w3 = {lut16[b6 & 0xF], lut16[b6 >> 4], lut16[b7 & 0xF], lut16[b7 >> 4]};
            v0 = vfmaq_f32(v0, w0, vld1q_f32(xg + k * 2));
            v1 = vfmaq_f32(v1, w1, vld1q_f32(xg + k * 2 + 4));
            v2 = vfmaq_f32(v2, w2, vld1q_f32(xg + k * 2 + 8));
            v3 = vfmaq_f32(v3, w3, vld1q_f32(xg + k * 2 + 12));
        }
        acc += vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3))) * s;
#else
        float p = 0.0f;
        for (int k = 0; k < 32; ++k) {
            uint8_t b = wg[k];
            p += lut16[b & 0x0F] * xg[k * 2] + lut16[b >> 4] * xg[k * 2 + 1];
        }
        acc += p * s;
#endif
    }
    return acc;
}

// Fast SIMD 1-row dot product for Q8_G64 (ARM64 NEON + x86_64 AVX2)
static inline float dot_i8_row(const float *x, const int8_t *w, const uint16_t *sc, int C) {
    const int ng = C >> 6;
    float acc = 0.0f;
    constexpr float kInv127 = 1.0f / 127.0f;
    for (int g = 0; g < ng; ++g) {
        const int8_t *wg = w + g * 64;
        const float *xg = x + g * 64;
        float s = f16_to_f32(sc[g]) * kInv127;
#if defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
        float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
        for (int j = 0; j < 64; j += 16) {
            int8x16_t b = vld1q_s8(wg + j);
            int16x8_t lo16 = vmovl_s8(vget_low_s8(b));
            int16x8_t hi16 = vmovl_s8(vget_high_s8(b));
            v0 = vfmaq_f32(v0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vld1q_f32(xg + j));
            v1 = vfmaq_f32(v1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vld1q_f32(xg + j + 4));
            v2 = vfmaq_f32(v2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vld1q_f32(xg + j + 8));
            v3 = vfmaq_f32(v3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vld1q_f32(xg + j + 12));
        }
        acc += vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3))) * s;
#elif defined(__AVX2__)
        __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
        for (int j = 0; j < 64; j += 16) {
            __m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(wg + j));
            __m128i b1 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(wg + j + 8));
            v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0)), _mm256_loadu_ps(xg + j), v0);
            v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1)), _mm256_loadu_ps(xg + j + 8), v1);
        }
        __m256 vs = _mm256_add_ps(v0, v1);
        __m128 hi = _mm256_extractf128_ps(vs, 1), lo = _mm256_castps256_ps128(vs);
        __m128 sm = _mm_add_ps(lo, hi);
        sm = _mm_hadd_ps(sm, sm); sm = _mm_hadd_ps(sm, sm);
        acc += _mm_cvtss_f32(sm) * s;
#else
        float p = 0.0f;
        for (int j = 0; j < 64; ++j) p += float(wg[j]) * xg[j];
        acc += p * s;
#endif
    }
    return acc;
}

// Fast 4-row simultaneous Q8_G64 dot product (M == 1): reads x ONCE for 4 output rows!
static inline void dot_i8_4rows(
    const float *x,
    const int8_t *w0, const uint16_t *sc0,
    const int8_t *w1, const uint16_t *sc1,
    const int8_t *w2, const uint16_t *sc2,
    const int8_t *w3, const uint16_t *sc3,
    int C, float out[4]
) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    const int ng = C >> 6;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    constexpr float kInv127 = 1.0f / 127.0f;
    for (int g = 0; g < ng; ++g) {
        const float *xg = x + g * 64;
        const int8_t *p0 = w0 + g * 64, *p1 = w1 + g * 64, *p2 = w2 + g * 64, *p3 = w3 + g * 64;
        float32x4_t s0a = vdupq_n_f32(0.0f), s0b = vdupq_n_f32(0.0f);
        float32x4_t s1a = vdupq_n_f32(0.0f), s1b = vdupq_n_f32(0.0f);
        float32x4_t s2a = vdupq_n_f32(0.0f), s2b = vdupq_n_f32(0.0f);
        float32x4_t s3a = vdupq_n_f32(0.0f), s3b = vdupq_n_f32(0.0f);
        for (int j = 0; j < 64; j += 8) {
            float32x4_t x0 = vld1q_f32(xg + j);
            float32x4_t x1 = vld1q_f32(xg + j + 4);
            int16x8_t q0 = vmovl_s8(vld1_s8(p0 + j));
            int16x8_t q1 = vmovl_s8(vld1_s8(p1 + j));
            int16x8_t q2 = vmovl_s8(vld1_s8(p2 + j));
            int16x8_t q3 = vmovl_s8(vld1_s8(p3 + j));
            s0a = vfmaq_f32(s0a, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0))), x0);
            s0b = vfmaq_f32(s0b, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0))), x1);
            s1a = vfmaq_f32(s1a, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1))), x0);
            s1b = vfmaq_f32(s1b, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1))), x1);
            s2a = vfmaq_f32(s2a, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q2))), x0);
            s2b = vfmaq_f32(s2b, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q2))), x1);
            s3a = vfmaq_f32(s3a, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q3))), x0);
            s3b = vfmaq_f32(s3b, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q3))), x1);
        }
        a0 += vaddvq_f32(vaddq_f32(s0a, s0b)) * (f16_to_f32(sc0[g]) * kInv127);
        a1 += vaddvq_f32(vaddq_f32(s1a, s1b)) * (f16_to_f32(sc1[g]) * kInv127);
        a2 += vaddvq_f32(vaddq_f32(s2a, s2b)) * (f16_to_f32(sc2[g]) * kInv127);
        a3 += vaddvq_f32(vaddq_f32(s3a, s3b)) * (f16_to_f32(sc3[g]) * kInv127);
    }
    out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
#elif defined(__AVX2__)
    const int ng = C >> 6;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    constexpr float kInv127 = 1.0f / 127.0f;
    for (int g = 0; g < ng; ++g) {
        const float *xg = x + g * 64;
        const int8_t *p0 = w0 + g * 64, *p1 = w1 + g * 64, *p2 = w2 + g * 64, *p3 = w3 + g * 64;
        __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps(), v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();
        for (int j = 0; j < 64; j += 8) {
            __m256 xv = _mm256_loadu_ps(xg + j);
            v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p0 + j)))), xv, v0);
            v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p1 + j)))), xv, v1);
            v2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p2 + j)))), xv, v2);
            v3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p3 + j)))), xv, v3);
        }
        auto hsum8 = [](__m256 vv) -> float {
            __m128 sm = _mm_add_ps(_mm256_castps256_ps128(vv), _mm256_extractf128_ps(vv, 1));
            sm = _mm_hadd_ps(sm, sm); sm = _mm_hadd_ps(sm, sm);
            return _mm_cvtss_f32(sm);
        };
        a0 += hsum8(v0) * (f16_to_f32(sc0[g]) * kInv127);
        a1 += hsum8(v1) * (f16_to_f32(sc1[g]) * kInv127);
        a2 += hsum8(v2) * (f16_to_f32(sc2[g]) * kInv127);
        a3 += hsum8(v3) * (f16_to_f32(sc3[g]) * kInv127);
    }
    out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
#else
    out[0] = dot_i8_row(x, w0, sc0, C);
    out[1] = dot_i8_row(x, w1, sc1, C);
    out[2] = dot_i8_row(x, w2, sc2, C);
    out[3] = dot_i8_row(x, w3, sc3, C);
#endif
}

// Fast 4-row simultaneous Q4_LUT16_G64 dot product (M == 1): reads x ONCE for 4 output rows
static inline void dot_u4_4rows(
    const float *x,
    const uint8_t *w0, const uint16_t *sc0,
    const uint8_t *w1, const uint16_t *sc1,
    const uint8_t *w2, const uint16_t *sc2,
    const uint8_t *w3, const uint16_t *sc3,
    const float *lut16, int C, float out[4]
) {
#if defined(__ARM_NEON) || defined(__aarch64__)
    const int ng = C >> 6;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const float *xg = x + g * 64;
        const uint8_t *p0 = w0 + g * 32, *p1 = w1 + g * 32, *p2 = w2 + g * 32, *p3 = w3 + g * 32;
        float32x4_t s0a = vdupq_n_f32(0.0f), s0b = vdupq_n_f32(0.0f);
        float32x4_t s1a = vdupq_n_f32(0.0f), s1b = vdupq_n_f32(0.0f);
        float32x4_t s2a = vdupq_n_f32(0.0f), s2b = vdupq_n_f32(0.0f);
        float32x4_t s3a = vdupq_n_f32(0.0f), s3b = vdupq_n_f32(0.0f);
        for (int k = 0; k < 32; k += 4) {
            float32x4_t x0 = vld1q_f32(xg + k * 2);
            float32x4_t x1 = vld1q_f32(xg + k * 2 + 4);
            auto load_u4_8 = [&](const uint8_t *p, float32x4_t &va, float32x4_t &vb) {
                uint8_t b0 = p[0], b1 = p[1], b2 = p[2], b3 = p[3];
                float32x4_t u0 = {lut16[b0 & 0xF], lut16[b0 >> 4], lut16[b1 & 0xF], lut16[b1 >> 4]};
                float32x4_t u1 = {lut16[b2 & 0xF], lut16[b2 >> 4], lut16[b3 & 0xF], lut16[b3 >> 4]};
                va = vfmaq_f32(va, u0, x0);
                vb = vfmaq_f32(vb, u1, x1);
            };
            load_u4_8(p0 + k, s0a, s0b);
            load_u4_8(p1 + k, s1a, s1b);
            load_u4_8(p2 + k, s2a, s2b);
            load_u4_8(p3 + k, s3a, s3b);
        }
        a0 += vaddvq_f32(vaddq_f32(s0a, s0b)) * f16_to_f32(sc0[g]);
        a1 += vaddvq_f32(vaddq_f32(s1a, s1b)) * f16_to_f32(sc1[g]);
        a2 += vaddvq_f32(vaddq_f32(s2a, s2b)) * f16_to_f32(sc2[g]);
        a3 += vaddvq_f32(vaddq_f32(s3a, s3b)) * f16_to_f32(sc3[g]);
    }
    out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
#else
    out[0] = dot_u4_row(x, w0, sc0, lut16, C);
    out[1] = dot_u4_row(x, w1, sc1, lut16, C);
    out[2] = dot_u4_row(x, w2, sc2, lut16, C);
    out[3] = dot_u4_row(x, w3, sc3, lut16, C);
#endif
}

struct CpuLinearQ {
    bool is_i8 = false;
    int R = 0, C = 0;
    const uint8_t *w = nullptr;
    const uint16_t *sc = nullptr;
    const float *bias = nullptr;
};

// Reusable persistent worker pool (eliminates >1,200 OS thread spawns per clip; OS-friendly cv wait)
class ReusableThreadPool {
    std::vector<std::thread> workers_;
    std::mutex call_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    const std::function<void(int, int)> *cur_fn_ = nullptr;
    int cur_n_ = 0;
    int cur_nt_ = 1;
    uint64_t gen_ = 0;
    int done_cnt_ = 0;
    bool stop_ = false;

    void ensure(int n_workers) {
        if (int(workers_.size()) >= n_workers) return;
        const uint64_t init_gen = gen_;
        int start_id = int(workers_.size()) + 1;
        for (int tid = start_id; tid <= n_workers; ++tid) {
            workers_.emplace_back([this, tid, init_gen]() {
                uint64_t my_gen = init_gen;
                for (;;) {
                    const std::function<void(int, int)> *fn = nullptr;
                    int n = 0, nt = 1;
                    {
                        std::unique_lock<std::mutex> lk(mtx_);
                        cv_work_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
                        if (stop_) return;
                        my_gen = gen_;
                        fn = cur_fn_;
                        n = cur_n_;
                        nt = cur_nt_;
                    }
                    if (tid < nt) {
                        int chunk = (n + nt - 1) / nt;
                        int s = tid * chunk, e = std::min(n, s + chunk);
                        if (s < e) (*fn)(s, e);
                    }
                    {
                        std::lock_guard<std::mutex> lk(mtx_);
                        ++done_cnt_;
                        if (done_cnt_ == int(workers_.size())) cv_done_.notify_one();
                    }
                }
            });
        }
    }

public:
    ~ReusableThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto &th : workers_) if (th.joinable()) th.join();
    }

    void run(int n, int n_threads, const std::function<void(int, int)> &fn) {
        if (n_threads <= 1 || n <= 1) { fn(0, n); return; }
        std::lock_guard<std::mutex> call_lk(call_mtx_);
        int nt = std::min(std::clamp(n_threads, 1, 256), n);
        if (nt <= 1) { fn(0, n); return; }
        ensure(nt - 1);
        const int n_all = int(workers_.size());
        {
            std::lock_guard<std::mutex> lk(mtx_);
            cur_fn_ = &fn;
            cur_n_ = n;
            cur_nt_ = nt;
            done_cnt_ = 0;
            ++gen_;
        }
        cv_work_.notify_all();
        int chunk = (n + nt - 1) / nt;
        fn(0, std::min(n, chunk));
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&]() { return done_cnt_ == n_all; });
        }
    }
};

static ReusableThreadPool &global_pool() {
    static ReusableThreadPool pool;
    return pool;
}

static void parallel_for(int n, int n_threads, const std::function<void(int, int)> &fn) {
    if (n_threads <= 1 || n <= 1) { fn(0, n); return; }
    global_pool().run(n, n_threads, fn);
}

static inline void dequant_row_to_f32(
    const CpuLinearQ &lin, int r, float *dst, const float *lut16
) {
    const int C = lin.C, ng = C >> 6;
    const uint16_t *sr = lin.sc + size_t(r) * ng;
    if (lin.is_i8) {
        const int8_t *wr = reinterpret_cast<const int8_t *>(lin.w) + size_t(r) * C;
        constexpr float kInv127 = 1.0f / 127.0f;
        for (int g = 0; g < ng; ++g) {
            float s = f16_to_f32(sr[g]) * kInv127;
            const int8_t *wg = wr + g * 64;
            float *dg = dst + g * 64;
#if defined(__ARM_NEON) || defined(__aarch64__)
            float32x4_t vs = vdupq_n_f32(s);
            for (int j = 0; j < 64; j += 16) {
                int8x16_t b = vld1q_s8(wg + j);
                int16x8_t lo16 = vmovl_s8(vget_low_s8(b));
                int16x8_t hi16 = vmovl_s8(vget_high_s8(b));
                vst1q_f32(dg + j, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vs));
                vst1q_f32(dg + j + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vs));
                vst1q_f32(dg + j + 8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vs));
                vst1q_f32(dg + j + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vs));
            }
#elif defined(__AVX2__)
            __m256 vs = _mm256_set1_ps(s);
            for (int j = 0; j < 64; j += 8) {
                __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(wg + j));
                _mm256_storeu_ps(dg + j, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)), vs));
            }
#else
            for (int j = 0; j < 64; ++j) dg[j] = float(wg[j]) * s;
#endif
        }
    } else {
        const uint8_t *wr = lin.w + size_t(r) * (C >> 1);
        for (int g = 0; g < ng; ++g) {
            float s = f16_to_f32(sr[g]);
            const uint8_t *wg = wr + g * 32;
            float *dg = dst + g * 64;
            for (int k = 0; k < 32; ++k) {
                uint8_t b = wg[k];
                dg[k * 2] = lut16[b & 0x0F] * s;
                dg[k * 2 + 1] = lut16[b >> 4] * s;
            }
        }
    }
}

static void lin_forward(
    const float *x_rot, const CpuLinearQ &lin, float *y, int M, const float *lut16, int n_threads, bool add_bias = true
) {
    const int R = lin.R, C = lin.C, ng = C >> 6;
    if (M <= 0 || R <= 0 || C <= 0 || (C & 63) != 0) return;
    const size_t w_stride = size_t(lin.is_i8 ? C : (C >> 1));
    if (M == 1) {
        const size_t ops = size_t(R) * size_t(C);
        const int eff_threads = (ops < 350000ULL) ? 1 : n_threads;
        parallel_for(R, eff_threads, [&](int r0, int r1) {
            int r = r0;
            if (lin.is_i8) {
                const int8_t *wb = reinterpret_cast<const int8_t *>(lin.w);
                for (; r + 4 <= r1; r += 4) {
                    float v[4];
                    dot_i8_4rows(
                        x_rot,
                        wb + size_t(r + 0) * w_stride, lin.sc + size_t(r + 0) * ng,
                        wb + size_t(r + 1) * w_stride, lin.sc + size_t(r + 1) * ng,
                        wb + size_t(r + 2) * w_stride, lin.sc + size_t(r + 2) * ng,
                        wb + size_t(r + 3) * w_stride, lin.sc + size_t(r + 3) * ng,
                        C, v
                    );
                    if (add_bias && lin.bias) {
                        for (int j = 0; j < 4; ++j) v[j] += lin.bias[r + j];
                    }
                    y[r] = v[0]; y[r + 1] = v[1]; y[r + 2] = v[2]; y[r + 3] = v[3];
                }
                for (; r < r1; ++r) {
                    float v = dot_i8_row(x_rot, wb + size_t(r) * w_stride, lin.sc + size_t(r) * ng, C);
                    if (add_bias && lin.bias) v += lin.bias[r];
                    y[r] = v;
                }
            } else {
                for (; r + 4 <= r1; r += 4) {
                    float v[4];
                    dot_u4_4rows(
                        x_rot,
                        lin.w + size_t(r + 0) * w_stride, lin.sc + size_t(r + 0) * ng,
                        lin.w + size_t(r + 1) * w_stride, lin.sc + size_t(r + 1) * ng,
                        lin.w + size_t(r + 2) * w_stride, lin.sc + size_t(r + 2) * ng,
                        lin.w + size_t(r + 3) * w_stride, lin.sc + size_t(r + 3) * ng,
                        lut16, C, v
                    );
                    if (add_bias && lin.bias) {
                        for (int j = 0; j < 4; ++j) v[j] += lin.bias[r + j];
                    }
                    y[r] = v[0]; y[r + 1] = v[1]; y[r + 2] = v[2]; y[r + 3] = v[3];
                }
                for (; r < r1; ++r) {
                    float v = dot_u4_row(x_rot, lin.w + size_t(r) * w_stride, lin.sc + size_t(r) * ng, lut16, C);
                    if (add_bias && lin.bias) v += lin.bias[r];
                    y[r] = v;
                }
            }
        });
    } else {
        // 4x4 (NEON) / 4x2 (AVX2) register-blocked micro-kernel:
        // Dequantizes 4 rows into L1 cache once and multiplies against 4 frames at once (4x fewer X & W loads!)
        parallel_for(R, n_threads, [&](int r0, int r1) {
            std::vector<float> w_buf(size_t(4) * C);
            float *w0 = w_buf.data();
            float *w1 = w0 + C;
            float *w2 = w1 + C;
            float *w3 = w2 + C;

            int r = r0;
            for (; r + 4 <= r1; r += 4) {
                dequant_row_to_f32(lin, r + 0, w0, lut16);
                dequant_row_to_f32(lin, r + 1, w1, lut16);
                dequant_row_to_f32(lin, r + 2, w2, lut16);
                dequant_row_to_f32(lin, r + 3, w3, lut16);
                const float b0 = (add_bias && lin.bias) ? lin.bias[r + 0] : 0.0f;
                const float b1 = (add_bias && lin.bias) ? lin.bias[r + 1] : 0.0f;
                const float b2 = (add_bias && lin.bias) ? lin.bias[r + 2] : 0.0f;
                const float b3 = (add_bias && lin.bias) ? lin.bias[r + 3] : 0.0f;

                int m = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
                for (; m + 4 <= M; m += 4) {
                    const float *x0 = x_rot + size_t(m + 0) * C;
                    const float *x1 = x_rot + size_t(m + 1) * C;
                    const float *x2 = x_rot + size_t(m + 2) * C;
                    const float *x3 = x_rot + size_t(m + 3) * C;
                    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
                    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
                    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
                    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
                    for (int c = 0; c < C; c += 4) {
                        float32x4_t vx0 = vld1q_f32(x0 + c);
                        float32x4_t vx1 = vld1q_f32(x1 + c);
                        float32x4_t vx2 = vld1q_f32(x2 + c);
                        float32x4_t vx3 = vld1q_f32(x3 + c);
                        float32x4_t vw0 = vld1q_f32(w0 + c);
                        float32x4_t vw1 = vld1q_f32(w1 + c);
                        float32x4_t vw2 = vld1q_f32(w2 + c);
                        float32x4_t vw3 = vld1q_f32(w3 + c);
                        c00 = vfmaq_f32(c00, vw0, vx0); c01 = vfmaq_f32(c01, vw0, vx1); c02 = vfmaq_f32(c02, vw0, vx2); c03 = vfmaq_f32(c03, vw0, vx3);
                        c10 = vfmaq_f32(c10, vw1, vx0); c11 = vfmaq_f32(c11, vw1, vx1); c12 = vfmaq_f32(c12, vw1, vx2); c13 = vfmaq_f32(c13, vw1, vx3);
                        c20 = vfmaq_f32(c20, vw2, vx0); c21 = vfmaq_f32(c21, vw2, vx1); c22 = vfmaq_f32(c22, vw2, vx2); c23 = vfmaq_f32(c23, vw2, vx3);
                        c30 = vfmaq_f32(c30, vw3, vx0); c31 = vfmaq_f32(c31, vw3, vx1); c32 = vfmaq_f32(c32, vw3, vx2); c33 = vfmaq_f32(c33, vw3, vx3);
                    }
                    float *ym0 = y + size_t(m + 0) * R + r;
                    float *ym1 = y + size_t(m + 1) * R + r;
                    float *ym2 = y + size_t(m + 2) * R + r;
                    float *ym3 = y + size_t(m + 3) * R + r;
                    ym0[0] = b0 + vaddvq_f32(c00); ym0[1] = b1 + vaddvq_f32(c10); ym0[2] = b2 + vaddvq_f32(c20); ym0[3] = b3 + vaddvq_f32(c30);
                    ym1[0] = b0 + vaddvq_f32(c01); ym1[1] = b1 + vaddvq_f32(c11); ym1[2] = b2 + vaddvq_f32(c21); ym1[3] = b3 + vaddvq_f32(c31);
                    ym2[0] = b0 + vaddvq_f32(c02); ym2[1] = b1 + vaddvq_f32(c12); ym2[2] = b2 + vaddvq_f32(c22); ym2[3] = b3 + vaddvq_f32(c32);
                    ym3[0] = b0 + vaddvq_f32(c03); ym3[1] = b1 + vaddvq_f32(c13); ym3[2] = b2 + vaddvq_f32(c23); ym3[3] = b3 + vaddvq_f32(c33);
                }
                for (; m < M; ++m) {
                    const float *xm = x_rot + size_t(m) * C;
                    float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f), c2 = vdupq_n_f32(0.0f), c3 = vdupq_n_f32(0.0f);
                    for (int c = 0; c < C; c += 4) {
                        float32x4_t vx = vld1q_f32(xm + c);
                        c0 = vfmaq_f32(c0, vld1q_f32(w0 + c), vx);
                        c1 = vfmaq_f32(c1, vld1q_f32(w1 + c), vx);
                        c2 = vfmaq_f32(c2, vld1q_f32(w2 + c), vx);
                        c3 = vfmaq_f32(c3, vld1q_f32(w3 + c), vx);
                    }
                    float *ym = y + size_t(m) * R + r;
                    ym[0] = b0 + vaddvq_f32(c0); ym[1] = b1 + vaddvq_f32(c1); ym[2] = b2 + vaddvq_f32(c2); ym[3] = b3 + vaddvq_f32(c3);
                }
#elif defined(__AVX2__)
                auto hsum8 = [](__m256 vv) -> float {
                    __m128 sm = _mm_add_ps(_mm256_castps256_ps128(vv), _mm256_extractf128_ps(vv, 1));
                    sm = _mm_hadd_ps(sm, sm); sm = _mm_hadd_ps(sm, sm);
                    return _mm_cvtss_f32(sm);
                };
                for (; m + 2 <= M; m += 2) {
                    const float *x0 = x_rot + size_t(m + 0) * C;
                    const float *x1 = x_rot + size_t(m + 1) * C;
                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
                    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
                    for (int c = 0; c < C; c += 8) {
                        __m256 vx0 = _mm256_loadu_ps(x0 + c), vx1 = _mm256_loadu_ps(x1 + c);
                        __m256 vw0 = _mm256_loadu_ps(w0 + c), vw1 = _mm256_loadu_ps(w1 + c);
                        __m256 vw2 = _mm256_loadu_ps(w2 + c), vw3 = _mm256_loadu_ps(w3 + c);
                        c00 = _mm256_fmadd_ps(vw0, vx0, c00); c01 = _mm256_fmadd_ps(vw0, vx1, c01);
                        c10 = _mm256_fmadd_ps(vw1, vx0, c10); c11 = _mm256_fmadd_ps(vw1, vx1, c11);
                        c20 = _mm256_fmadd_ps(vw2, vx0, c20); c21 = _mm256_fmadd_ps(vw2, vx1, c21);
                        c30 = _mm256_fmadd_ps(vw3, vx0, c30); c31 = _mm256_fmadd_ps(vw3, vx1, c31);
                    }
                    float *ym0 = y + size_t(m + 0) * R + r, *ym1 = y + size_t(m + 1) * R + r;
                    ym0[0] = b0 + hsum8(c00); ym0[1] = b1 + hsum8(c10); ym0[2] = b2 + hsum8(c20); ym0[3] = b3 + hsum8(c30);
                    ym1[0] = b0 + hsum8(c01); ym1[1] = b1 + hsum8(c11); ym1[2] = b2 + hsum8(c21); ym1[3] = b3 + hsum8(c31);
                }
                for (; m < M; ++m) {
                    const float *xm = x_rot + size_t(m) * C;
                    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
                    for (int c = 0; c < C; c += 8) {
                        __m256 vx = _mm256_loadu_ps(xm + c);
                        c0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + c), vx, c0);
                        c1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + c), vx, c1);
                        c2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + c), vx, c2);
                        c3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + c), vx, c3);
                    }
                    float *ym = y + size_t(m) * R + r;
                    ym[0] = b0 + hsum8(c0); ym[1] = b1 + hsum8(c1); ym[2] = b2 + hsum8(c2); ym[3] = b3 + hsum8(c3);
                }
#else
                for (; m < M; ++m) {
                    const float *xm = x_rot + size_t(m) * C;
                    float a0 = b0, a1 = b1, a2 = b2, a3 = b3;
                    for (int c = 0; c < C; ++c) {
                        float xv = xm[c];
                        a0 += w0[c] * xv; a1 += w1[c] * xv; a2 += w2[c] * xv; a3 += w3[c] * xv;
                    }
                    float *ym = y + size_t(m) * R + r;
                    ym[0] = a0; ym[1] = a1; ym[2] = a2; ym[3] = a3;
                }
#endif
            }
            for (; r < r1; ++r) {
                dequant_row_to_f32(lin, r, w0, lut16);
                const float bval = (add_bias && lin.bias) ? lin.bias[r] : 0.0f;
                for (int m = 0; m < M; ++m) {
                    const float *xm = x_rot + size_t(m) * C;
                    float acc = bval;
#if defined(__ARM_NEON) || defined(__aarch64__)
                    float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
                    for (int c = 0; c < C; c += 8) {
                        v0 = vfmaq_f32(v0, vld1q_f32(w0 + c), vld1q_f32(xm + c));
                        v1 = vfmaq_f32(v1, vld1q_f32(w0 + c + 4), vld1q_f32(xm + c + 4));
                    }
                    acc += vaddvq_f32(vaddq_f32(v0, v1));
#elif defined(__AVX2__)
                    __m256 va = _mm256_setzero_ps();
                    for (int c = 0; c < C; c += 8) va = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + c), _mm256_loadu_ps(xm + c), va);
                    __m128 sm = _mm_add_ps(_mm256_castps256_ps128(va), _mm256_extractf128_ps(va, 1));
                    sm = _mm_hadd_ps(sm, sm); sm = _mm_hadd_ps(sm, sm);
                    acc += _mm_cvtss_f32(sm);
#else
                    for (int c = 0; c < C; ++c) acc += w0[c] * xm[c];
#endif
                    y[size_t(m) * R + r] = acc;
                }
            }
        });
    }
}

// =================================================================================================
// Mel Extractor + WAV Reader
// =================================================================================================
static void fft512_radix2(float *re, float *im) {
    for (int i = 1, j = 0; i < 512; ++i) {
        int bit = 256;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
    }
    const double pi = 3.14159265358979323846;
    for (int len = 2; len <= 512; len <<= 1) {
        double ang = -2.0 * pi / double(len);
        float wlr = float(std::cos(ang)), wli = float(std::sin(ang));
        int half = len >> 1;
        for (int i = 0; i < 512; i += len) {
            float wr = 1.0f, wi = 0.0f;
            for (int j = 0; j < half; ++j) {
                int u = i + j, v = i + j + half;
                float vr = re[v] * wr - im[v] * wi, vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr; im[v] = im[u] - vi;
                re[u] += vr; im[u] += vi;
                float nw = wr * wlr - wi * wli; wi = wr * wli + wi * wlr; wr = nw;
            }
        }
    }
}

static uint16_t rd_u16_le(const uint8_t *p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
static uint32_t rd_u32_le(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

static bool load_wav_16k_mono(const std::string &path, std::vector<float> &out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    std::streamoff pos_end = ifs.tellg();
    if (pos_end < 44 || pos_end > std::streamoff(1ULL << 31)) return false;
    size_t sz = size_t(pos_end);
    std::vector<uint8_t> buf(sz);
    ifs.seekg(0);
    ifs.read(reinterpret_cast<char *>(buf.data()), std::streamsize(sz));
    if (!ifs || size_t(ifs.gcount()) != sz) return false;
    if (std::memcmp(buf.data(), "RIFF", 4) != 0 || std::memcmp(buf.data() + 8, "WAVE", 4) != 0) return false;
    uint16_t fmt = 0, ch = 0, bits = 0;
    uint32_t sr = 0;
    const uint8_t *data_ptr = nullptr;
    uint32_t data_sz = 0;
    size_t pos = 12;
    while (pos + 8 <= sz) {
        uint32_t csz = rd_u32_le(buf.data() + pos + 4);
        if (size_t(csz) > sz - (pos + 8)) break;
        if (std::memcmp(buf.data() + pos, "fmt ", 4) == 0 && csz >= 16) {
            fmt = rd_u16_le(buf.data() + pos + 8);
            ch = rd_u16_le(buf.data() + pos + 10);
            sr = rd_u32_le(buf.data() + pos + 12);
            bits = rd_u16_le(buf.data() + pos + 22);
            if (fmt == 0xFFFE && csz >= 26) fmt = rd_u16_le(buf.data() + pos + 8 + 24);
        } else if (std::memcmp(buf.data() + pos, "data", 4) == 0) {
            data_ptr = buf.data() + pos + 8;
            data_sz = csz;
        }
        size_t adv = 8ULL + size_t(csz) + size_t(csz & 1U);
        if (adv > sz - pos) break;
        pos += adv;
    }
    if (!data_ptr || ch == 0 || ch > 64 || sr == 0 || sr > 768000 || (fmt != 1 && fmt != 3)) return false;
    size_t bps = bits / 8;
    if (bps == 0) return false;
    size_t frames = data_sz / (bps * ch);
    if (frames == 0) { out.clear(); return true; }
    std::vector<float> mono(frames, 0.0f);
    for (size_t i = 0; i < frames; ++i) {
        double acc = 0.0;
        for (uint16_t c = 0; c < ch; ++c) {
            const uint8_t *s = data_ptr + (i * ch + c) * bps;
            if (fmt == 3 && bits == 32) { float v = 0.0f; std::memcpy(&v, s, 4); acc += std::isfinite(v) ? double(v) : 0.0; }
            else if (fmt == 3 && bits == 64) { double v = 0.0; std::memcpy(&v, s, 8); acc += std::isfinite(v) ? v : 0.0; }
            else if (fmt == 1 && bits == 16) { acc += double(int16_t(rd_u16_le(s))) / 32768.0; }
            else if (fmt == 1 && bits == 24) {
                int32_t v = int32_t(s[0]) | (int32_t(s[1]) << 8) | (int32_t(s[2]) << 16);
                if (v & 0x800000) v |= ~0xFFFFFF;
                acc += double(v) / 8388608.0;
            } else if (fmt == 1 && bits == 32) { acc += double(int32_t(rd_u32_le(s))) / 2147483648.0; }
            else if (fmt == 1 && bits == 8) { acc += (double(s[0]) - 128.0) / 128.0; }
            else return false;
        }
        float mv = float(acc / double(ch));
        mono[i] = std::isfinite(mv) ? mv : 0.0f;
    }
    if (sr == 16000) { out = std::move(mono); return true; }
    size_t out_n = std::max<size_t>(1, size_t(std::llround(double(frames) * 16000.0 / double(sr))));
    out.resize(out_n);
    const double ratio = double(sr) / 16000.0;
    const double cutoff = std::min(1.0, 16000.0 / double(sr));
    const int taps = 16;
    for (size_t i = 0; i < out_n; ++i) {
        double src = double(i) * ratio;
        int64_t center = int64_t(std::floor(src));
        double sum = 0.0, wsum = 0.0;
        for (int k = -taps + 1; k <= taps; ++k) {
            int64_t idx = std::clamp<int64_t>(center + k, 0, int64_t(frames) - 1);
            double x = (double(center + k) - src) * cutoff;
            double sinc = (std::abs(x) < 1e-9) ? 1.0 : std::sin(3.14159265358979323846 * x) / (3.14159265358979323846 * x);
            double win = 0.5 * (1.0 + std::cos(3.14159265358979323846 * (double(center + k) - src) / double(taps)));
            double w = sinc * win * cutoff;
            sum += double(mono[size_t(idx)]) * w;
            wsum += w;
        }
        out[i] = float(wsum != 0.0 ? (sum / wsum) : 0.0);
    }
    return true;
}

static std::vector<std::pair<size_t, size_t>> split_audio_energy(const float *pcm, size_t n) {
    const size_t fast_t = 30ULL * kSampleRate, chunk = 35ULL * kSampleRate, ctx = 5ULL * kSampleRate, win = 1600ULL;
    if (n <= fast_t || n <= chunk) return {{0, n}};
    std::vector<std::pair<size_t, size_t>> spans;
    size_t idx = 0;
    while (idx < n) {
        if (idx + chunk >= n) { spans.emplace_back(idx, n); break; }
        size_t s0 = (idx + chunk > ctx) ? std::max(idx, idx + chunk - ctx) : idx;
        size_t s1 = std::min(idx + chunk, n);
        size_t sp = s0;
        if (s1 - s0 <= win) sp = (s0 + s1) / 2;
        else {
            double best = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < (s1 - s0) - win; i += win) {
                double s2 = 0.0;
                for (size_t k = 0; k < win; ++k) { double v = pcm[s0 + i + k]; s2 += v * v; }
                double e = std::sqrt(s2 / double(win));
                if (e < best) { best = e; sp = s0 + i; }
            }
        }
        sp = std::max(idx + 1, std::min(sp, n));
        spans.emplace_back(idx, sp);
        idx = sp;
    }
    return spans;
}

// =================================================================================================
// Cohere Transcribe 2.0 Pure CPU Engine
// =================================================================================================
struct CpuEncLayer {
    const float *norm_ff1, *norm_attn, *norm_conv, *norm_ff2, *q_norm, *k_norm;
    CpuLinearQ ff1_gate, ff1_up, ff1_down, attn_q, attn_k, attn_v, attn_o, conv_pw1, conv_pw2, ff2_gate, ff2_up, ff2_down;
    std::vector<float> conv_dw_w; // [1280 * 9]
    const float *conv_dw_b;
};

struct CpuDecLayer {
    const float *self_norm, *cross_norm, *ffn_norm, *sa_q_norm, *sa_k_norm, *ca_q_norm, *ca_k_norm;
    CpuLinearQ sa_q, sa_k, sa_v, sa_o, ca_q, ca_k, ca_v, ca_o, ffn_gate, ffn_up, ffn_down;
};

class CuckooCohereCPU {
public:
    std::vector<uint8_t> blob;
    int n_enc = 48, n_dec = 8, enc_h = 1280, enc_inter = 3840, enc_heads = 8, enc_hd = 160;
    int dec_h = 1024, dec_inter = 3072, dec_heads = 8, dec_kv_heads = 4, dec_hd = 128, vocab_size = 16384;
    float eps = 2.44140625e-10f, enc_ff_scale = 0.5f, enc_theta = 10000.0f, dec_theta = 10000.0f;
    float lut16[16] = {};
    double load_s = 0.0;

    CohereVocab vocab;
    const float *mel_fb = nullptr;
    std::vector<float> win512;
    std::vector<float> pre_w[5];
    const float *pre_b[5] = {};
    CpuLinearQ pre_out, enc_bridge, embed_tokens;
    bool embed_is_fp16 = false;
    const uint16_t *embed_fp16_ptr = nullptr;
    const float *enc_final_norm = nullptr, *dec_final_norm = nullptr;
    std::vector<CpuEncLayer> enc;
    std::vector<CpuDecLayer> dec;

    bool load(const std::string &path, std::string &err) {
        auto t0 = std::chrono::steady_clock::now();
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { err = "Cannot open " + path; return false; }
        std::streamoff pos_end = f.tellg();
        if (pos_end < 16) { err = "Invalid or empty SPH3 file: " + path; return false; }
        size_t fsz = size_t(pos_end);
        f.seekg(0);
        blob.resize(fsz);
        f.read(reinterpret_cast<char *>(blob.data()), std::streamsize(fsz));
        if (!f || size_t(f.gcount()) != fsz || std::memcmp(blob.data(), "SPH3V30\0", 8) != 0) { err = "Bad SPH3V30 header"; return false; }
        uint32_t ver = 0, hlen = 0;
        std::memcpy(&ver, blob.data() + 8, 4);
        std::memcpy(&hlen, blob.data() + 12, 4);
        if (ver != 3) { err = "Unsupported SPH3 version"; return false; }
        if (hlen == 0 || hlen > (64U << 20) || size_t(hlen) > fsz - 16ULL) { err = "Truncated or oversized SPH3 header"; return false; }
        const size_t data_sz = fsz - (16ULL + size_t(hlen));
        const uint8_t *base = blob.data() + 16 + hlen;

        JsonParser jp(reinterpret_cast<const char *>(blob.data() + 16), hlen);
        JsonVal hdr;
        if (!jp.parse(hdr) || hdr.type != JsonVal::J_OBJ) { err = "Bad header JSON"; return false; }
        const JsonVal *jfam = hdr.get("model_family");
        std::string fam = jfam ? jfam->as_str() : "";
        if (fam != "cohere-transcribe-2.0" && fam != "cohere-transcribe-2.0-nano") { err = "Unexpected model_family"; return false; }
        const JsonVal *arch = hdr.get("arch");
        const JsonVal *la = hdr.get("lut16");
        const JsonVal *toc = hdr.get("toc");
        if (!arch || arch->type != JsonVal::J_OBJ || !la || la->type != JsonVal::J_ARR || la->arr.size() < 16 || !toc || toc->type != JsonVal::J_ARR) {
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
        if (n_enc < 1 || n_enc > 256 || n_dec < 1 || n_dec > 128 || vocab_size < 1 ||
            enc_h <= 0 || (enc_h & 63) != 0 || enc_inter <= 0 || (enc_inter & 63) != 0 ||
            dec_h <= 0 || (dec_h & 63) != 0 || dec_inter <= 0 || (dec_inter & 63) != 0 ||
            enc_heads < 1 || enc_hd < 2 || (enc_hd & 1) != 0 || enc_heads * enc_hd != enc_h ||
            dec_heads < 1 || dec_kv_heads < 1 || (dec_heads % dec_kv_heads) != 0 ||
            dec_hd < 2 || (dec_hd & 1) != 0 || dec_heads * dec_hd != dec_h ||
            !(eps > 0.0f && std::isfinite(eps)) || !(enc_theta > 0.0f && std::isfinite(enc_theta)) ||
            !(dec_theta > 0.0f && std::isfinite(dec_theta))) {
            err = "Invalid architecture dimensions in SPH3 header";
            return false;
        }
        for (int i = 0; i < 16; ++i) {
            lut16[i] = float(la->arr[size_t(i)].as_double());
            if (!std::isfinite(lut16[i])) { err = "Non-finite LUT16 entry"; return false; }
        }

        auto range_ok = [&](int64_t off, size_t len) -> bool {
            if (off < 0) return false;
            size_t uoff = size_t(off);
            return uoff <= data_sz && len <= data_sz - uoff;
        };

        std::unordered_map<std::string, CpuLinearQ> qm;
        std::unordered_map<std::string, std::pair<const uint8_t *, size_t>> rm;
        for (const auto &it : toc->arr) {
            const JsonVal *jnm = it.get("name"), *jfmt = it.get("fmt");
            if (!jnm || !jfmt) { err = "Malformed TOC entry"; return false; }
            std::string nm = jnm->as_str(), fmt = jfmt->as_str();
            if (fmt == "sph3_u4_fp16" || fmt == "sph3_i8_fp16") {
                const JsonVal *jsh = it.get("stored_shape"), *jow = it.get("off_w"), *josc = it.get("off_sc");
                if (!jsh || jsh->type != JsonVal::J_ARR || jsh->arr.size() < 2 || !jow || !josc) {
                    err = "Malformed quantized TOC entry: " + nm;
                    return false;
                }
                CpuLinearQ q;
                q.is_i8 = (fmt == "sph3_i8_fp16");
                q.R = jsh->arr[0].as_int();
                q.C = jsh->arr[1].as_int();
                if (q.R <= 0 || q.C <= 0 || (q.C & 63) != 0) { err = "Invalid quant shape: " + nm; return false; }
                size_t need_w = size_t(q.R) * size_t(q.is_i8 ? q.C : (q.C >> 1));
                size_t need_sc = size_t(q.R) * size_t(q.C >> 6) * sizeof(uint16_t);
                int64_t ow = jow->as_i64(-1), osc = josc->as_i64(-1);
                if (!range_ok(ow, need_w) || !range_ok(osc, need_sc)) {
                    err = "Out-of-bounds quantized tensor in SPH3: " + nm;
                    return false;
                }
                q.w = base + size_t(ow);
                q.sc = reinterpret_cast<const uint16_t *>(base + size_t(osc));
                qm.emplace(std::move(nm), q);
            } else {
                const JsonVal *joff = it.get("offset"), *jnb = it.get("nbytes");
                if (!joff || !jnb) { err = "Malformed raw TOC entry: " + nm; return false; }
                int64_t off = joff->as_i64(-1), nb = jnb->as_i64(-1);
                if (nb < 0 || !range_ok(off, size_t(nb))) {
                    err = "Out-of-bounds raw tensor in SPH3: " + nm;
                    return false;
                }
                rm.emplace(std::move(nm), std::make_pair(base + size_t(off), size_t(nb)));
            }
        }
        auto get_f32 = [&](const std::string &k, size_t min_elems) -> const float * {
            auto it = rm.find(k);
            if (it == rm.end() || it->second.second < min_elems * sizeof(float)) {
                err = "Missing or truncated float32 tensor: " + k;
                return nullptr;
            }
            return reinterpret_cast<const float *>(it->second.first);
        };
        auto get_f16_vec = [&](const std::string &k, size_t min_elems, std::vector<float> &out_v) -> bool {
            auto it = rm.find(k);
            if (it == rm.end() || it->second.second < min_elems * sizeof(uint16_t)) {
                err = "Missing or truncated float16 tensor: " + k;
                return false;
            }
            const uint16_t *h = reinterpret_cast<const uint16_t *>(it->second.first);
            out_v.resize(it->second.second / 2);
            for (size_t i = 0; i < out_v.size(); ++i) out_v[i] = f16_to_f32(h[i]);
            return true;
        };
        auto get_q = [&](const std::string &wk, const std::string &bk, int exp_r, int exp_c, CpuLinearQ &out_q) -> bool {
            auto it = qm.find(wk);
            if (it == qm.end()) { err = "Missing quantized tensor: " + wk; return false; }
            out_q = it->second;
            if ((exp_r > 0 && out_q.R != exp_r) || (exp_c > 0 && out_q.C != exp_c)) {
                err = "Shape mismatch for tensor: " + wk;
                return false;
            }
            if (!bk.empty()) {
                out_q.bias = get_f32(bk, size_t(out_q.R));
                if (!out_q.bias) return false;
            }
            return true;
        };

        mel_fb = get_f32("featurizer.fb", 128ULL * 257ULL);
        const float *w400 = get_f32("featurizer.window", 400ULL);
        if (!mel_fb || !w400) return false;
        win512.assign(512, 0.0f);
        std::memcpy(win512.data() + 56, w400, 400 * sizeof(float));
        auto vit = rm.find("cohere_vocab_json");
        if (vit == rm.end() || !vocab.load_from_json(std::string(reinterpret_cast<const char *>(vit->second.first), vit->second.second))) {
            err = "Missing or invalid cohere_vocab_json";
            return false;
        }
        if (int(vocab.pieces.size()) > vocab_size) { err = "Vocab exceeds vocab_size"; return false; }

        const int pids[5] = {0, 2, 3, 5, 6};
        const size_t pmin_w[5] = {256ULL * 9ULL, 256ULL * 9ULL, 256ULL * 256ULL, 256ULL * 9ULL, 256ULL * 256ULL};
        for (int i = 0; i < 5; ++i) {
            std::string k = "enc.pre.conv." + std::to_string(pids[i]);
            if (!get_f16_vec(k + ".w", pmin_w[i], pre_w[i])) return false;
            pre_b[i] = get_f32(k + ".b", 256ULL);
            if (!pre_b[i]) return false;
        }
        if (!get_q("enc.pre.out.w", "enc.pre.out.b", enc_h, 4096, pre_out)) return false;

        enc.resize(size_t(n_enc));
        for (int li = 0; li < n_enc; ++li) {
            std::string p = "enc." + std::to_string(li) + ".";
            auto &L = enc[size_t(li)];
            L.norm_ff1 = get_f32(p + "norm_ff1", size_t(enc_h));
            L.norm_attn = get_f32(p + "norm_attn", size_t(enc_h));
            L.norm_conv = get_f32(p + "norm_conv", size_t(enc_h));
            L.norm_ff2 = get_f32(p + "norm_ff2", size_t(enc_h));
            L.q_norm = get_f32(p + "q_norm", size_t(enc_hd));
            L.k_norm = get_f32(p + "k_norm", size_t(enc_hd));
            if (!L.norm_ff1 || !L.norm_attn || !L.norm_conv || !L.norm_ff2 || !L.q_norm || !L.k_norm) return false;
            if (!get_q(p + "ff1.gate_proj.w", p + "ff1.gate_proj.b", enc_inter, enc_h, L.ff1_gate) ||
                !get_q(p + "ff1.up_proj.w", p + "ff1.up_proj.b", enc_inter, enc_h, L.ff1_up) ||
                !get_q(p + "ff1.down_proj.w", p + "ff1.down_proj.b", enc_h, enc_inter, L.ff1_down) ||
                !get_q(p + "attn.q.w", "", enc_h, enc_h, L.attn_q) ||
                !get_q(p + "attn.k.w", "", enc_h, enc_h, L.attn_k) ||
                !get_q(p + "attn.v.w", "", enc_h, enc_h, L.attn_v) ||
                !get_q(p + "attn.o.w", p + "attn.o.b", enc_h, enc_h, L.attn_o) ||
                !get_q(p + "conv.pw1.w", p + "conv.pw1.b", 2 * enc_h, enc_h, L.conv_pw1) ||
                !get_f16_vec(p + "conv.dw.w", size_t(enc_h) * 9ULL, L.conv_dw_w)) return false;
            L.conv_dw_b = get_f32(p + "conv.dw.b", size_t(enc_h));
            if (!L.conv_dw_b) return false;
            if (!get_q(p + "conv.pw2.w", p + "conv.pw2.b", enc_h, enc_h, L.conv_pw2) ||
                !get_q(p + "ff2.gate_proj.w", p + "ff2.gate_proj.b", enc_inter, enc_h, L.ff2_gate) ||
                !get_q(p + "ff2.up_proj.w", p + "ff2.up_proj.b", enc_inter, enc_h, L.ff2_up) ||
                !get_q(p + "ff2.down_proj.w", p + "ff2.down_proj.b", enc_h, enc_inter, L.ff2_down)) return false;
        }
        enc_final_norm = get_f32("enc.final_norm", size_t(enc_h));
        if (!enc_final_norm) return false;
        if (!get_q("dec.encoder_bridge.w", "", dec_h, enc_h, enc_bridge)) return false;
        if (qm.count("dec.embed_tokens")) {
            if (!get_q("dec.embed_tokens", "", vocab_size, dec_h, embed_tokens)) return false;
            embed_is_fp16 = false;
        } else {
            auto eit = rm.find("dec.embed_tokens");
            if (eit == rm.end() || eit->second.second < size_t(vocab_size) * size_t(dec_h) * sizeof(uint16_t)) {
                err = "Missing or truncated dec.embed_tokens";
                return false;
            }
            embed_fp16_ptr = reinterpret_cast<const uint16_t *>(eit->second.first);
            embed_is_fp16 = true;
        }
        dec.resize(size_t(n_dec));
        for (int li = 0; li < n_dec; ++li) {
            std::string p = "dec." + std::to_string(li) + ".";
            auto &L = dec[size_t(li)];
            L.self_norm = get_f32(p + "self_norm", size_t(dec_h));
            L.cross_norm = get_f32(p + "cross_norm", size_t(dec_h));
            L.ffn_norm = get_f32(p + "ffn_norm", size_t(dec_h));
            L.sa_q_norm = get_f32(p + "sa.q_norm", size_t(dec_hd));
            L.sa_k_norm = get_f32(p + "sa.k_norm", size_t(dec_hd));
            L.ca_q_norm = get_f32(p + "ca.q_norm", size_t(dec_hd));
            L.ca_k_norm = get_f32(p + "ca.k_norm", size_t(dec_hd));
            if (!L.self_norm || !L.cross_norm || !L.ffn_norm || !L.sa_q_norm || !L.sa_k_norm || !L.ca_q_norm || !L.ca_k_norm) return false;
            if (!get_q(p + "sa.q.w", "", dec_h, dec_h, L.sa_q) ||
                !get_q(p + "sa.k.w", "", dec_kv_heads * dec_hd, dec_h, L.sa_k) ||
                !get_q(p + "sa.v.w", "", dec_kv_heads * dec_hd, dec_h, L.sa_v) ||
                !get_q(p + "sa.o.w", "", dec_h, dec_h, L.sa_o) ||
                !get_q(p + "ca.q.w", "", dec_h, dec_h, L.ca_q) ||
                !get_q(p + "ca.k.w", "", dec_h, dec_h, L.ca_k) ||
                !get_q(p + "ca.v.w", "", dec_h, dec_h, L.ca_v) ||
                !get_q(p + "ca.o.w", "", dec_h, dec_h, L.ca_o) ||
                !get_q(p + "ffn.gate_proj.w", "", dec_inter, dec_h, L.ffn_gate) ||
                !get_q(p + "ffn.up_proj.w", "", dec_inter, dec_h, L.ffn_up) ||
                !get_q(p + "ffn.down_proj.w", "", dec_h, dec_inter, L.ffn_down)) return false;
        }
        dec_final_norm = get_f32("dec.final_norm", size_t(dec_h));
        if (!dec_final_norm) return false;
        load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    void embed_lookup(int tok_id, float *out) const {
        if (tok_id < 0 || tok_id >= vocab_size) {
            std::memset(out, 0, size_t(dec_h) * sizeof(float));
            return;
        }
        if (embed_is_fp16) {
            const uint16_t *row = embed_fp16_ptr + size_t(tok_id) * dec_h;
            for (int j = 0; j < dec_h; ++j) out[j] = f16_to_f32(row[j]);
            return;
        }
        const int ng = dec_h >> 6;
        const uint16_t *sr = embed_tokens.sc + size_t(tok_id) * ng;
        if (embed_tokens.is_i8) {
            const int8_t *wr = reinterpret_cast<const int8_t *>(embed_tokens.w) + size_t(tok_id) * dec_h;
            for (int g = 0; g < ng; ++g) {
                float s = f16_to_f32(sr[g]) * (1.0f / 127.0f);
                for (int j = 0; j < 64; ++j) out[g * 64 + j] = float(wr[g * 64 + j]) * s;
                fwht64_inplace(out + g * 64);
            }
        } else {
            const uint8_t *wr = embed_tokens.w + size_t(tok_id) * (dec_h >> 1);
            for (int g = 0; g < ng; ++g) {
                float s = f16_to_f32(sr[g]);
                for (int k = 0; k < 32; ++k) {
                    uint8_t b = wr[g * 32 + k];
                    out[g * 64 + k * 2] = lut16[b & 0x0F] * s;
                    out[g * 64 + k * 2 + 1] = lut16[b >> 4] * s;
                }
                fwht64_inplace(out + g * 64);
            }
        }
    }

    std::string transcribe_chunk(const float *pcm, size_t n_samples, const std::string &lang, const std::string &mode, bool pnc, int max_tokens, int n_threads, double &enc_s, double &dec_s, int &n_toks) const {
        auto t0 = std::chrono::steady_clock::now();
        // 1. Mel
        size_t L = std::max<size_t>(n_samples, 160);
        std::vector<float> wav(L, 0.0f);
        for (size_t i = 0; i < n_samples; ++i) wav[i] = std::isfinite(pcm[i]) ? pcm[i] : 0.0f;
        for (size_t i = L - 1; i >= 1; --i) wav[i] -= kPreemphasis * wav[i - 1];
        std::vector<float> xp(L + 512, 0.0f);
        std::memcpy(xp.data() + 256, wav.data(), L * sizeof(float));
        int T = std::max(1, std::min(int((xp.size() - 512) / 160 + 1), int(L / 160)));
        std::vector<float> mel(size_t(T) * 128, 0.0f);
        float re[512], im[512], pwr[257];
        for (int t = 0; t < T; ++t) {
            const float *fr = xp.data() + size_t(t) * 160;
            for (int i = 0; i < 512; ++i) { re[i] = fr[i] * win512[i]; im[i] = 0.0f; }
            fft512_radix2(re, im);
            for (int k = 0; k < 257; ++k) pwr[k] = re[k] * re[k] + im[k] * im[k];
            for (int m = 0; m < 128; ++m) {
                float acc = 0.0f;
                const float *fb = mel_fb + m * 257;
                for (int k = 0; k < 257; ++k) acc += fb[k] * pwr[k];
                mel[size_t(t) * 128 + m] = std::log(acc + kLogZeroGuard);
            }
        }
        for (int m = 0; m < 128; ++m) {
            double mu = 0.0; for (int t = 0; t < T; ++t) mu += mel[size_t(t) * 128 + m]; mu /= T;
            double sv = 0.0;
            if (T > 1) { double vr = 0.0; for (int t = 0; t < T; ++t) { double d = mel[size_t(t) * 128 + m] - mu; vr += d * d; } sv = std::sqrt(vr / (T - 1)); }
            double inv = 1.0 / (sv + kMelNormEps);
            for (int t = 0; t < T; ++t) mel[size_t(t) * 128 + m] = float((mel[size_t(t) * 128 + m] - mu) * inv);
        }

        // 2. Conv2d Subsampler (NCHW)
        int T1 = (T - 1) / 2 + 1, T2 = (T1 - 1) / 2 + 1, T3 = (T2 - 1) / 2 + 1;
        std::vector<float> a(size_t(256) * T1 * 64, 0.0f);
        parallel_for(256, n_threads, [&](int c0, int c1) {
            for (int c = c0; c < c1; ++c) {
                const float *wc = pre_w[0].data() + c * 9; float bc = pre_b[0][c];
                for (int oh = 0; oh < T1; ++oh) for (int ow = 0; ow < 64; ++ow) {
                    float acc = bc;
                    for (int kh = 0; kh < 3; ++kh) {
                        int ih = oh * 2 + kh - 1; if (ih < 0 || ih >= T) continue;
                        for (int kw = 0; kw < 3; ++kw) {
                            int iw = ow * 2 + kw - 1; if (iw < 0 || iw >= 128) continue;
                            acc += mel[size_t(ih) * 128 + iw] * wc[kh * 3 + kw];
                        }
                    }
                    a[(size_t(c) * T1 + oh) * 64 + ow] = silu_f(acc);
                }
            }
        });
        auto run_dw_pw = [&](const std::vector<float> &in, int Hin, int Win, int Hout, int Wout, int dw_i, int pw_i) {
            std::vector<float> tmp(size_t(256) * Hout * Wout, 0.0f), out(size_t(256) * Hout * Wout, 0.0f);
            parallel_for(256, n_threads, [&](int c0, int c1) {
                for (int c = c0; c < c1; ++c) {
                    const float *xc = in.data() + size_t(c) * Hin * Win;
                    const float *wc = pre_w[dw_i].data() + c * 9; float bc = pre_b[dw_i][c];
                    for (int oh = 0; oh < Hout; ++oh) for (int ow = 0; ow < Wout; ++ow) {
                        float acc = bc;
                        for (int kh = 0; kh < 3; ++kh) {
                            int ih = oh * 2 + kh - 1; if (ih < 0 || ih >= Hin) continue;
                            for (int kw = 0; kw < 3; ++kw) {
                                int iw = ow * 2 + kw - 1; if (iw < 0 || iw >= Win) continue;
                                acc += xc[size_t(ih) * Win + iw] * wc[kh * 3 + kw];
                            }
                        }
                        tmp[(size_t(c) * Hout + oh) * Wout + ow] = acc;
                    }
                }
            });
            int HW = Hout * Wout;
            // Transpose tmp[256][HW] -> tmp_t[HW][256] for contiguous SIMD pointwise conv
            std::vector<float> tmp_t(size_t(HW) * 256);
            for (int ci = 0; ci < 256; ++ci) {
                const float *src = tmp.data() + size_t(ci) * HW;
                for (int hw = 0; hw < HW; ++hw) tmp_t[size_t(hw) * 256 + ci] = src[hw];
            }
            parallel_for(256, n_threads, [&](int c0, int c1) {
                for (int co = c0; co < c1; ++co) {
                    const float *wr = pre_w[pw_i].data() + co * 256; float bc = pre_b[pw_i][co];
                    float *oc = out.data() + size_t(co) * HW;
                    for (int hw = 0; hw < HW; ++hw) {
                        const float *xt = tmp_t.data() + size_t(hw) * 256;
                        float acc = bc;
#if defined(__ARM_NEON) || defined(__aarch64__)
                        float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f), v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
                        for (int ci = 0; ci < 256; ci += 16) {
                            v0 = vfmaq_f32(v0, vld1q_f32(xt + ci), vld1q_f32(wr + ci));
                            v1 = vfmaq_f32(v1, vld1q_f32(xt + ci + 4), vld1q_f32(wr + ci + 4));
                            v2 = vfmaq_f32(v2, vld1q_f32(xt + ci + 8), vld1q_f32(wr + ci + 8));
                            v3 = vfmaq_f32(v3, vld1q_f32(xt + ci + 12), vld1q_f32(wr + ci + 12));
                        }
                        acc += vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)));
#elif defined(__AVX2__)
                        __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
                        for (int ci = 0; ci < 256; ci += 16) {
                            v0 = _mm256_fmadd_ps(_mm256_loadu_ps(xt + ci), _mm256_loadu_ps(wr + ci), v0);
                            v1 = _mm256_fmadd_ps(_mm256_loadu_ps(xt + ci + 8), _mm256_loadu_ps(wr + ci + 8), v1);
                        }
                        __m256 vs = _mm256_add_ps(v0, v1);
                        __m128 sm = _mm_add_ps(_mm256_castps256_ps128(vs), _mm256_extractf128_ps(vs, 1));
                        sm = _mm_hadd_ps(sm, sm); sm = _mm_hadd_ps(sm, sm);
                        acc += _mm_cvtss_f32(sm);
#else
                        for (int ci = 0; ci < 256; ++ci) acc += xt[ci] * wr[ci];
#endif
                        oc[hw] = silu_f(acc);
                    }
                }
            });
            return out;
        };
        auto b2 = run_dw_pw(a, T1, 64, T2, 32, 1, 2);
        auto b3 = run_dw_pw(b2, T2, 32, T3, 16, 3, 4);
        std::vector<float> flat(size_t(T3) * 4096), flat_rot(size_t(T3) * 4096), x(size_t(T3) * enc_h);
        for (int t = 0; t < T3; ++t) for (int c = 0; c < 256; ++c) for (int f = 0; f < 16; ++f)
            flat[size_t(t) * 4096 + c * 16 + f] = b3[(size_t(c) * T3 + t) * 16 + f];
        fwht64_rows(flat.data(), flat_rot.data(), T3, 4096);
        lin_forward(flat_rot.data(), pre_out, x.data(), T3, lut16, n_threads);

        // 3. 48 Conformer Encoder Blocks
        std::vector<float> u(size_t(T3) * enc_h), ur(size_t(T3) * enc_h);
        std::vector<float> g1(size_t(T3) * enc_inter), u1(size_t(T3) * enc_inter), gr(size_t(T3) * enc_inter), tmp(size_t(T3) * enc_h);
        std::vector<float> q(size_t(T3) * enc_h), k(size_t(T3) * enc_h), v(size_t(T3) * enc_h), pw1(size_t(T3) * 2 * enc_h);
        const float attn_scale = 1.0f / std::sqrt(float(enc_hd));
        // Precompute encoder RoPE cos/sin tables ONCE (eliminates millions of pow/cos/sin calls)
        const int enc_half = enc_hd / 2;
        std::vector<float> enc_cos(size_t(T3) * enc_half), enc_sin(size_t(T3) * enc_half);
        {
            std::vector<float> inv_freq(static_cast<size_t>(enc_half));
            for (int j = 0; j < enc_half; ++j) inv_freq[size_t(j)] = std::pow(enc_theta, -float(2 * j) / float(enc_hd));
            for (int t = 0; t < T3; ++t) {
                float *cs_row = enc_cos.data() + size_t(t) * enc_half;
                float *sn_row = enc_sin.data() + size_t(t) * enc_half;
                for (int j = 0; j < enc_half; ++j) {
                    float ang = float(t) * inv_freq[size_t(j)];
                    cs_row[j] = std::cos(ang);
                    sn_row[j] = std::sin(ang);
                }
            }
        }
        auto apply_rope_tab = [](float *vec, const float *cs_row, const float *sn_row, int half) {
            for (int j = 0; j < half; ++j) {
                float cs = cs_row[j], sn = sn_row[j];
                float v0 = vec[j], v1 = vec[j + half];
                vec[j] = v0 * cs - v1 * sn;
                vec[j + half] = v1 * cs + v0 * sn;
            }
        };

        for (int li = 0; li < n_enc; ++li) {
            const auto &Ly = enc[size_t(li)];
            // FFN1
            for (int t = 0; t < T3; ++t) rmsnorm_row(x.data() + t * enc_h, Ly.norm_ff1, u.data() + t * enc_h, enc_h, eps);
            fwht64_rows(u.data(), ur.data(), T3, enc_h);
            lin_forward(ur.data(), Ly.ff1_gate, g1.data(), T3, lut16, n_threads);
            lin_forward(ur.data(), Ly.ff1_up, u1.data(), T3, lut16, n_threads);
            for (size_t i = 0; i < g1.size(); ++i) g1[i] = silu_f(g1[i]) * u1[i];
            fwht64_rows(g1.data(), gr.data(), T3, enc_inter);
            lin_forward(gr.data(), Ly.ff1_down, tmp.data(), T3, lut16, n_threads);
            for (size_t i = 0; i < x.size(); ++i) x[i] += enc_ff_scale * tmp[i];

            // Self-Attn
            for (int t = 0; t < T3; ++t) rmsnorm_row(x.data() + t * enc_h, Ly.norm_attn, u.data() + t * enc_h, enc_h, eps);
            fwht64_rows(u.data(), ur.data(), T3, enc_h);
            lin_forward(ur.data(), Ly.attn_q, q.data(), T3, lut16, n_threads);
            lin_forward(ur.data(), Ly.attn_k, k.data(), T3, lut16, n_threads);
            lin_forward(ur.data(), Ly.attn_v, v.data(), T3, lut16, n_threads);
            for (int t = 0; t < T3; ++t) {
                const float *cs_r = enc_cos.data() + size_t(t) * enc_half;
                const float *sn_r = enc_sin.data() + size_t(t) * enc_half;
                for (int h = 0; h < enc_heads; ++h) {
                    float *qh = q.data() + t * enc_h + h * enc_hd, *kh = k.data() + t * enc_h + h * enc_hd;
                    rmsnorm_row(qh, Ly.q_norm, qh, enc_hd, eps); apply_rope_tab(qh, cs_r, sn_r, enc_half);
                    rmsnorm_row(kh, Ly.k_norm, kh, enc_hd, eps); apply_rope_tab(kh, cs_r, sn_r, enc_half);
                }
            }
            parallel_for(enc_heads, n_threads, [&](int h0, int h1) {
                std::vector<float> sc((size_t)T3);
                for (int h = h0; h < h1; ++h) {
                    for (int qt = 0; qt < T3; ++qt) {
                        const float *qh = q.data() + qt * enc_h + h * enc_hd;
                        float mx = -1e30f;
                        for (int kt = 0; kt < T3; ++kt) {
                            const float *kh = k.data() + kt * enc_h + h * enc_hd;
                            float d = 0.0f; for (int i = 0; i < enc_hd; ++i) d += qh[i] * kh[i];
                            sc[kt] = d * attn_scale; if (sc[kt] > mx) mx = sc[kt];
                        }
                        float sm = 0.0f; for (int kt = 0; kt < T3; ++kt) { sc[kt] = std::exp(sc[kt] - mx); sm += sc[kt]; }
                        float inv = 1.0f / std::max(sm, 1e-12f);
                        float *oh = u.data() + qt * enc_h + h * enc_hd;
                        std::memset(oh, 0, size_t(enc_hd) * sizeof(float));
                        for (int kt = 0; kt < T3; ++kt) {
                            float p = sc[kt] * inv;
                            const float *vh = v.data() + kt * enc_h + h * enc_hd;
                            for (int i = 0; i < enc_hd; ++i) oh[i] += p * vh[i];
                        }
                    }
                }
            });
            fwht64_rows(u.data(), ur.data(), T3, enc_h);
            lin_forward(ur.data(), Ly.attn_o, tmp.data(), T3, lut16, n_threads);
            for (size_t i = 0; i < x.size(); ++i) x[i] += tmp[i];

            // ConvModule
            for (int t = 0; t < T3; ++t) rmsnorm_row(x.data() + t * enc_h, Ly.norm_conv, u.data() + t * enc_h, enc_h, eps);
            fwht64_rows(u.data(), ur.data(), T3, enc_h);
            lin_forward(ur.data(), Ly.conv_pw1, pw1.data(), T3, lut16, n_threads);
            for (int t = 0; t < T3; ++t) for (int c = 0; c < enc_h; ++c) {
                float va = pw1[t * 2 * enc_h + c], vb = pw1[t * 2 * enc_h + enc_h + c];
                tmp[t * enc_h + c] = va / (1.0f + std::exp(-vb));
            }
            for (int t = 0; t < T3; ++t) for (int c = 0; c < enc_h; ++c) {
                float acc = Ly.conv_dw_b[c];
                for (int kk = 0; kk < 9; ++kk) {
                    int ti = t + kk - 4;
                    if (ti >= 0 && ti < T3) acc += tmp[ti * enc_h + c] * Ly.conv_dw_w[c * 9 + kk];
                }
                u[t * enc_h + c] = silu_f(acc);
            }
            fwht64_rows(u.data(), ur.data(), T3, enc_h);
            lin_forward(ur.data(), Ly.conv_pw2, tmp.data(), T3, lut16, n_threads);
            for (size_t i = 0; i < x.size(); ++i) x[i] += tmp[i];

            // FFN2
            for (int t = 0; t < T3; ++t) rmsnorm_row(x.data() + t * enc_h, Ly.norm_ff2, u.data() + t * enc_h, enc_h, eps);
            fwht64_rows(u.data(), ur.data(), T3, enc_h);
            lin_forward(ur.data(), Ly.ff2_gate, g1.data(), T3, lut16, n_threads);
            lin_forward(ur.data(), Ly.ff2_up, u1.data(), T3, lut16, n_threads);
            for (size_t i = 0; i < g1.size(); ++i) g1[i] = silu_f(g1[i]) * u1[i];
            fwht64_rows(g1.data(), gr.data(), T3, enc_inter);
            lin_forward(gr.data(), Ly.ff2_down, tmp.data(), T3, lut16, n_threads);
            for (size_t i = 0; i < x.size(); ++i) x[i] += enc_ff_scale * tmp[i];
        }

        for (int t = 0; t < T3; ++t) rmsnorm_row(x.data() + t * enc_h, enc_final_norm, u.data() + t * enc_h, enc_h, eps);
        fwht64_rows(u.data(), ur.data(), T3, enc_h);
        std::vector<float> enc_proj(size_t(T3) * dec_h), er(size_t(T3) * dec_h);
        lin_forward(ur.data(), enc_bridge, enc_proj.data(), T3, lut16, n_threads);
        fwht64_rows(enc_proj.data(), er.data(), T3, dec_h);

        std::vector<std::vector<float>> ck((size_t)n_dec), cv((size_t)n_dec);
        for (int li = 0; li < n_dec; ++li) {
            ck[li].resize(size_t(T3) * dec_h); cv[li].resize(size_t(T3) * dec_h);
            lin_forward(er.data(), dec[li].ca_k, ck[li].data(), T3, lut16, n_threads);
            lin_forward(er.data(), dec[li].ca_v, cv[li].data(), T3, lut16, n_threads);
            for (int t = 0; t < T3; ++t) for (int h = 0; h < dec_heads; ++h)
                rmsnorm_row(ck[li].data() + t * dec_h + h * dec_hd, dec[li].ca_k_norm, ck[li].data() + t * dec_h + h * dec_hd, dec_hd, eps);
        }
        auto t1 = std::chrono::steady_clock::now();
        enc_s = std::chrono::duration<double>(t1 - t0).count();

        // 4. GQA Decoder
        std::vector<int> prompt = vocab.build_prompt(lang, mode, pnc);
        int eos_id = vocab.tokens.at("eos");
        const int max_pos = std::max(530, int(prompt.size()) + max_tokens + 8);
        const int gqa_ratio = std::max(1, dec_heads / std::max(1, dec_kv_heads));
        std::vector<std::vector<float>> sk(size_t(n_dec), std::vector<float>(size_t(max_pos) * dec_kv_heads * dec_hd));
        std::vector<std::vector<float>> sv(size_t(n_dec), std::vector<float>(size_t(max_pos) * dec_kv_heads * dec_hd));
        std::vector<float> dx(dec_h), du(dec_h), dur(dec_h), dq(dec_h), dk(dec_kv_heads * dec_hd), dv(dec_kv_heads * dec_hd);
        std::vector<float> datt(dec_h), dtmp(dec_h), dg(dec_inter), dup(dec_inter), dgr(dec_inter), logits(vocab_size);
        const float d_scale = 1.0f / std::sqrt(float(dec_hd));
        const int dec_half = dec_hd / 2;
        std::vector<float> dec_cos(size_t(max_pos) * dec_half), dec_sin(size_t(max_pos) * dec_half);
        {
            std::vector<float> inv_freq(static_cast<size_t>(dec_half));
            for (int j = 0; j < dec_half; ++j) inv_freq[size_t(j)] = std::pow(dec_theta, -float(2 * j) / float(dec_hd));
            for (int p = 0; p < max_pos; ++p) {
                float *cs_r = dec_cos.data() + size_t(p) * dec_half;
                float *sn_r = dec_sin.data() + size_t(p) * dec_half;
                for (int j = 0; j < dec_half; ++j) {
                    float ang = float(p) * inv_freq[size_t(j)];
                    cs_r[j] = std::cos(ang); sn_r[j] = std::sin(ang);
                }
            }
        }

        auto step = [&](int tok_id, int pos, bool need_logits) -> int {
            embed_lookup(tok_id, dx.data());
            const float *dcs_r = dec_cos.data() + size_t(pos) * dec_half;
            const float *dsn_r = dec_sin.data() + size_t(pos) * dec_half;
            for (int li = 0; li < n_dec; ++li) {
                const auto &Ly = dec[size_t(li)];
                // SA
                rmsnorm_row(dx.data(), Ly.self_norm, du.data(), dec_h, eps);
                fwht64_rows(du.data(), dur.data(), 1, dec_h);
                lin_forward(dur.data(), Ly.sa_q, dq.data(), 1, lut16, n_threads);
                lin_forward(dur.data(), Ly.sa_k, dk.data(), 1, lut16, n_threads);
                lin_forward(dur.data(), Ly.sa_v, dv.data(), 1, lut16, n_threads);
                for (int h = 0; h < dec_heads; ++h) {
                    rmsnorm_row(dq.data() + h * dec_hd, Ly.sa_q_norm, dq.data() + h * dec_hd, dec_hd, eps);
                    apply_rope_tab(dq.data() + h * dec_hd, dcs_r, dsn_r, dec_half);
                }
                for (int h = 0; h < dec_kv_heads; ++h) {
                    rmsnorm_row(dk.data() + h * dec_hd, Ly.sa_k_norm, dk.data() + h * dec_hd, dec_hd, eps);
                    apply_rope_tab(dk.data() + h * dec_hd, dcs_r, dsn_r, dec_half);
                }
                std::memcpy(sk[li].data() + size_t(pos) * dec_kv_heads * dec_hd, dk.data(), dk.size() * sizeof(float));
                std::memcpy(sv[li].data() + size_t(pos) * dec_kv_heads * dec_hd, dv.data(), dv.size() * sizeof(float));
                std::vector<float> sc((size_t)(pos + 1));
                for (int h = 0; h < dec_heads; ++h) {
                    int kvh = h / gqa_ratio;
                    const float *qh = dq.data() + h * dec_hd;
                    float mx = -1e30f;
                    for (int t = 0; t <= pos; ++t) {
                        const float *kh = sk[li].data() + (size_t(t) * dec_kv_heads + kvh) * dec_hd;
                        float d = 0.0f; for (int i = 0; i < dec_hd; ++i) d += qh[i] * kh[i];
                        sc[t] = d * d_scale; if (sc[t] > mx) mx = sc[t];
                    }
                    float sm = 0.0f; for (int t = 0; t <= pos; ++t) { sc[t] = std::exp(sc[t] - mx); sm += sc[t]; }
                    float inv = 1.0f / std::max(sm, 1e-12f);
                    float *oh = datt.data() + h * dec_hd; std::memset(oh, 0, size_t(dec_hd) * sizeof(float));
                    for (int t = 0; t <= pos; ++t) {
                        float p = sc[t] * inv;
                        const float *vh = sv[li].data() + (size_t(t) * dec_kv_heads + kvh) * dec_hd;
                        for (int i = 0; i < dec_hd; ++i) oh[i] += p * vh[i];
                    }
                }
                fwht64_rows(datt.data(), dur.data(), 1, dec_h);
                lin_forward(dur.data(), Ly.sa_o, dtmp.data(), 1, lut16, n_threads);
                for (int i = 0; i < dec_h; ++i) dx[i] += dtmp[i];

                // CA
                rmsnorm_row(dx.data(), Ly.cross_norm, du.data(), dec_h, eps);
                fwht64_rows(du.data(), dur.data(), 1, dec_h);
                lin_forward(dur.data(), Ly.ca_q, dq.data(), 1, lut16, n_threads);
                std::vector<float> csc((size_t)T3);
                for (int h = 0; h < dec_heads; ++h) {
                    float *qh = dq.data() + h * dec_hd;
                    rmsnorm_row(qh, Ly.ca_q_norm, qh, dec_hd, eps);
                    float mx = -1e30f;
                    for (int t = 0; t < T3; ++t) {
                        const float *kh = ck[li].data() + t * dec_h + h * dec_hd;
                        float d = 0.0f; for (int i = 0; i < dec_hd; ++i) d += qh[i] * kh[i];
                        csc[t] = d * d_scale; if (csc[t] > mx) mx = csc[t];
                    }
                    float sm = 0.0f; for (int t = 0; t < T3; ++t) { csc[t] = std::exp(csc[t] - mx); sm += csc[t]; }
                    float inv = 1.0f / std::max(sm, 1e-12f);
                    float *oh = datt.data() + h * dec_hd; std::memset(oh, 0, size_t(dec_hd) * sizeof(float));
                    for (int t = 0; t < T3; ++t) {
                        float p = csc[t] * inv;
                        const float *vh = cv[li].data() + t * dec_h + h * dec_hd;
                        for (int i = 0; i < dec_hd; ++i) oh[i] += p * vh[i];
                    }
                }
                fwht64_rows(datt.data(), dur.data(), 1, dec_h);
                lin_forward(dur.data(), Ly.ca_o, dtmp.data(), 1, lut16, n_threads);
                for (int i = 0; i < dec_h; ++i) dx[i] += dtmp[i];

                // FFN
                rmsnorm_row(dx.data(), Ly.ffn_norm, du.data(), dec_h, eps);
                fwht64_rows(du.data(), dur.data(), 1, dec_h);
                lin_forward(dur.data(), Ly.ffn_gate, dg.data(), 1, lut16, n_threads);
                lin_forward(dur.data(), Ly.ffn_up, dup.data(), 1, lut16, n_threads);
                for (int i = 0; i < dec_inter; ++i) dg[i] = silu_f(dg[i]) * dup[i];
                fwht64_rows(dg.data(), dgr.data(), 1, dec_inter);
                lin_forward(dgr.data(), Ly.ffn_down, dtmp.data(), 1, lut16, n_threads);
                for (int i = 0; i < dec_h; ++i) dx[i] += dtmp[i];
            }
            if (!need_logits) return -1;
            rmsnorm_row(dx.data(), dec_final_norm, du.data(), dec_h, eps);
            if (embed_is_fp16) {
                parallel_for(vocab_size, n_threads, [&](int r0, int r1) {
                    for (int r = r0; r < r1; ++r) {
                        const uint16_t *wr = embed_fp16_ptr + size_t(r) * dec_h;
                        float acc = 0.0f;
                        for (int j = 0; j < dec_h; ++j) acc += du[j] * f16_to_f32(wr[j]);
                        logits[r] = acc;
                    }
                });
            } else {
                fwht64_rows(du.data(), dur.data(), 1, dec_h);
                lin_forward(dur.data(), embed_tokens, logits.data(), 1, lut16, n_threads, false);
            }
            return int(std::max_element(logits.begin(), logits.end()) - logits.begin());
        };

        int nxt = eos_id;
        for (size_t i = 0; i < prompt.size(); ++i) nxt = step(prompt[i], int(i), i + 1 == prompt.size());
        std::vector<int> gen;
        int pos = int(prompt.size());
        int cap = std::min(max_tokens, 2 * T3 + 16);
        while (nxt != eos_id && int(gen.size()) < cap && pos < max_pos - 1) {
            gen.push_back(nxt);
            int loop_trim = 0;
            const int gl = int(gen.size());
            for (int p = 1; p <= 8; ++p) {
                const int need = (p == 1 ? 12 : (p == 2 ? 10 : 6));
                if (gl >= p * need) {
                    bool ok = true;
                    for (int rep = 2; rep <= need && ok; ++rep) {
                        for (int j = 0; j < p; ++j) {
                            if (gen[gl - rep * p + j] != gen[gl - p + j]) {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if (ok) {
                        loop_trim = p * (need - 1);
                        break;
                    }
                }
            }
            if (loop_trim > 0) {
                gen.resize(size_t(gl - loop_trim));
                break;
            }
            nxt = step(nxt, pos++, true);
        }
        auto t2 = std::chrono::steady_clock::now();
        dec_s = std::chrono::duration<double>(t2 - t1).count();
        n_toks = int(gen.size());
        return vocab.decode(gen);
    }
};

static int run_self_test() {
    float v[64], orig[64];
    for (int i = 0; i < 64; ++i) { v[i] = std::sin(0.31f * i); orig[i] = v[i]; }
    fwht64_inplace(v); fwht64_inplace(v);
    float max_e = 0.0f;
    for (int i = 0; i < 64; ++i) max_e = std::max(max_e, std::abs(v[i] - orig[i]));
    std::string bad("ok\xC0\xAF\x00""end", 8);
    bool utf8_ok = (sanitize_utf8(bad) == "ok\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD""end");
    std::printf("[PASS] Cohere CPU C++17 self-test: FWHT64_RT=%.2e | UTF8=%s\n", max_e, utf8_ok ? "OK" : "FAIL");
    return (max_e < 1e-5f && utf8_ok) ? 0 : 1;
}

} // namespace cuckoo_cpu

int main(int argc, char **argv) {
    std::string sph, wav, lang = "en", mode = "clean", out_path, json_path;
    int threads = int(std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
    int max_tokens = 512;
    bool pnc = true;
    auto print_usage = [&](const char *prog) {
        std::fprintf(stderr,
                     "Usage: %s --self-test | -m/--sph <model.sph> -w/--wav/--audio <audio.wav> "
                     "[-l/--lang en|auto|...] [--mode clean|verbatim] [--no-pnc] [--max-tokens N] "
                     "[-t/--threads N] [--out file] [--json file]\n",
                     prog);
    };
    auto parse_pos_int = [](const char *s, int lo, int hi, int &out_v) -> bool {
        if (!s || !*s) return false;
        char *ep = nullptr;
        long v = std::strtol(s, &ep, 10);
        if (ep == s || *ep != '\0' || v < lo || v > hi) return false;
        out_v = int(v);
        return true;
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() { return i + 1 < argc; };
        if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else if (a == "--self-test") return cuckoo_cpu::run_self_test();
        else if ((a == "-m" || a == "--sph") && need()) sph = argv[++i];
        else if ((a == "-w" || a == "--wav" || a == "--audio") && need()) wav = argv[++i];
        else if ((a == "-l" || a == "--lang") && need()) lang = argv[++i];
        else if (a == "--mode" && need()) mode = argv[++i];
        else if (a == "--no-pnc") pnc = false;
        else if (a == "--max-tokens" && need()) {
            if (!parse_pos_int(argv[++i], 1, 4096, max_tokens)) {
                std::fprintf(stderr, "Invalid --max-tokens (expected 1..4096)\n");
                return 1;
            }
        }
        else if ((a == "-t" || a == "--threads") && need()) {
            if (!parse_pos_int(argv[++i], 1, 256, threads)) {
                std::fprintf(stderr, "Invalid --threads (expected 1..256)\n");
                return 1;
            }
        }
        else if (a == "--out" && need()) out_path = argv[++i];
        else if (a == "--json" && need()) json_path = argv[++i];
        else {
            std::fprintf(stderr, "Unknown or incomplete option: %s\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }
    if (sph.empty() || wav.empty() || (mode != "clean" && mode != "verbatim")) {
        print_usage(argv[0]);
        return 1;
    }
    try {
    cuckoo_cpu::CuckooCohereCPU eng;
    std::string err;
    if (!eng.load(sph, err)) { std::fprintf(stderr, "Load error: %s\n", err.c_str()); return 1; }
    if (!lang.empty() && lang != "auto" && lang != "detect" && eng.vocab.languages.find(lang) == eng.vocab.languages.end()) {
        std::fprintf(stderr, "Unsupported language: %s\n", lang.c_str());
        return 1;
    }
    std::vector<float> pcm;
    if (!cuckoo_cpu::load_wav_16k_mono(wav, pcm)) { std::fprintf(stderr, "WAV load error: %s\n", wav.c_str()); return 1; }
    auto spans = cuckoo_cpu::split_audio_energy(pcm.data(), pcm.size());
    std::string full;
    double te = 0.0, td = 0.0;
    int tot_toks = 0;
    for (const auto &sp : spans) {
        double es = 0.0, ds = 0.0;
        int nt = 0;
        std::string t = eng.transcribe_chunk(pcm.data() + sp.first, sp.second - sp.first, lang, mode, pnc, max_tokens, threads, es, ds, nt);
        te += es; td += ds; tot_toks += nt;
        if (!t.empty()) {
            if (!full.empty() && lang != "ja" && lang != "zh") full.push_back(' ');
            full += t;
        }
    }
    double aud = double(pcm.size()) / 16000.0, tot = te + td, rtfx = aud / std::max(tot, 1e-9);
    std::printf("[LOAD %.2fs | ENC %.1fms | DEC %.1fms | %.2fx RT | threads=%d]\n%s\n",
                eng.load_s, te * 1000.0, td * 1000.0, rtfx, threads, full.c_str());
    if (!out_path.empty()) {
        std::ofstream ofs(out_path, std::ios::binary);
        if (!ofs) { std::fprintf(stderr, "Failed to write %s\n", out_path.c_str()); return 1; }
        ofs << full << "\n";
    }
    if (!json_path.empty()) {
        std::string clean = cuckoo_cpu::sanitize_utf8(full);
        std::string esc;
        esc.reserve(clean.size() + 16);
        for (unsigned char c : clean) {
            if (c == '"') esc += "\\\"";
            else if (c == '\\') esc += "\\\\";
            else if (c == '\b') esc += "\\b";
            else if (c == '\f') esc += "\\f";
            else if (c == '\n') esc += "\\n";
            else if (c == '\r') esc += "\\r";
            else if (c == '\t') esc += "\\t";
            else if (c < 0x20) {
                char ubuf[8];
                std::snprintf(ubuf, sizeof(ubuf), "\\u%04x", unsigned(c));
                esc += ubuf;
            } else esc.push_back(char(c));
        }
        std::ofstream ofs(json_path, std::ios::binary);
        if (!ofs) { std::fprintf(stderr, "Failed to write %s\n", json_path.c_str()); return 1; }
        char tail[256];
        std::snprintf(tail, sizeof(tail),
                      ",\"audio_s\":%.4f,\"enc_s\":%.5f,\"dec_s\":%.5f,\"total_s\":%.5f,\"rtfx\":%.2f,\"tokens\":%d,\"chunks\":%zu}\n",
                      aud, te, td, tot, rtfx, tot_toks, spans.size());
        ofs << "{\"text\":\"" << esc << "\"" << tail;
    }
    return 0;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "Runtime error: %s\n", ex.what());
        return 1;
    }
}
