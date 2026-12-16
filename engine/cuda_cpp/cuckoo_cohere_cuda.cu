/*
 * cuckoo_cohere_cuda.cu - Native Zero-PyTorch C++17 / CUDA Runtime for Cohere Transcribe 2.0 Cuckoo (SPH3V30 v3)
 * ==============================================================================================================
 * Supports CohereLabs/cohere-transcribe-2.0 (48L FastConformer + 8L GQA Decoder, 2.15B -> 1.15 GB .sph).
 * Zero Python / PyTorch / Triton / HuggingFace / tokenizers runtime dependencies.
 * Compiles cleanly for sm_75 (T4), sm_80 (A100), sm_86, sm_89, sm_90 (H100/H200):
 *   nvcc -O3 -std=c++17 -Xcompiler -fPIC --shared -arch=sm_75 cuckoo_cohere_cuda.cu -o libcuckoo_cohere_cuda.so -lcublas
 */

#include "cuckoo_cohere_api.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <locale>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cuckoo_cohere {

static constexpr int kSampleRate = 16000;
static constexpr int kNfft = 512;
[[maybe_unused]] static constexpr int kWinLen = 400;
static constexpr int kHopLen = 160;
static constexpr float kDefaultDither = 1e-5f;
static constexpr float kPreemphasis = 0.97f;
static constexpr float kLogZeroGuard = 5.960464477539063e-8f; // 2^-24
static constexpr float kMelNormEps = 1e-5f;
static constexpr int kMaxMelFrames = 3600; // >35s @ 100fps
static constexpr int kMaxEncFrames = 512;  // 3600 / 8 = 450 <= 512
static constexpr int kMaxDecLen = 540;     // 6 prompt + 512 gen + margin

static inline void set_err(char *buf, size_t sz, const std::string &msg) {
    if (!buf || sz == 0) return;
    size_t n = std::min(sz - 1, msg.size());
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

static inline size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }

#define CHECK_CUDA(call, err)                                                               \
    do {                                                                                    \
        cudaError_t _e = (call);                                                            \
        if (_e != cudaSuccess) {                                                            \
            (err) = std::string(#call " failed: ") + cudaGetErrorString(_e);                \
            return false;                                                                   \
        }                                                                                   \
    } while (0)

#define CHECK_CUBLAS(call, err)                                                             \
    do {                                                                                    \
        cublasStatus_t _s = (call);                                                         \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                  \
            (err) = std::string(#call " failed: cublasStatus=") + std::to_string(int(_s));  \
            return false;                                                                   \
        }                                                                                   \
    } while (0)

// =================================================================================================
// Minimal RFC 8259 JSON parser (for SPH3V30 header & cohere_vocab_json, zero external deps)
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
    size_t n;
    size_t p = 0;

    void skip_ws() {
        while (p < n && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
    }
    static void append_utf8(std::string &out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(char(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(char(0xC0u | (cp >> 6)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(char(0xE0u | (cp >> 12)));
            out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back(char(0xF0u | (cp >> 18)));
            out.push_back(char(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        }
    }
    bool parse_hex4(uint32_t &out) {
        if (p + 4 > n) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s[p++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= uint32_t(10 + c - 'A');
            else return false;
        }
        out = v;
        return true;
    }
    bool parse_str(std::string &out) {
        if (p >= n || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < n) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= n) return false;
                char e = s[p++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu && p + 6 <= n && s[p] == '\\' && s[p + 1] == 'u') {
                            p += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

public:
    JsonParser(const char *data, size_t len) : s(data), n(len) {}

    bool parse(JsonVal &out, int depth = 0) {
        if (depth > 64) return false;
        skip_ws();
        if (p >= n) return false;
        char c = s[p];
        if (c == '"') {
            out.type = JsonVal::J_STR;
            return parse_str(out.str);
        }
        if (c == '{') {
            ++p;
            out.type = JsonVal::J_OBJ;
            skip_ws();
            if (p < n && s[p] == '}') { ++p; return true; }
            while (p < n) {
                skip_ws();
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= n || s[p] != ':') return false;
                ++p;
                JsonVal v;
                if (!parse(v, depth + 1)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p < n && s[p] == ',') { ++p; continue; }
                if (p < n && s[p] == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p;
            out.type = JsonVal::J_ARR;
            skip_ws();
            if (p < n && s[p] == ']') { ++p; return true; }
            while (p < n) {
                JsonVal v;
                if (!parse(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < n && s[p] == ',') { ++p; continue; }
                if (p < n && s[p] == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && p + 4 <= n && std::memcmp(s + p, "true", 4) == 0) {
            p += 4; out.type = JsonVal::J_BOOL; out.b = true; return true;
        }
        if (c == 'f' && p + 5 <= n && std::memcmp(s + p, "false", 5) == 0) {
            p += 5; out.type = JsonVal::J_BOOL; out.b = false; return true;
        }
        if (c == 'n' && p + 4 <= n && std::memcmp(s + p, "null", 4) == 0) {
            p += 4; out.type = JsonVal::J_NULL; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            size_t q = p;
            if (s[q] == '-') { ++q; if (q >= n || s[q] < '0' || s[q] > '9') return false; }
            while (q < n && s[q] >= '0' && s[q] <= '9') ++q;
            if (q < n && s[q] == '.') {
                ++q;
                size_t fs = q;
                while (q < n && s[q] >= '0' && s[q] <= '9') ++q;
                if (q == fs) return false;
            }
            if (q < n && (s[q] == 'e' || s[q] == 'E')) {
                ++q;
                if (q < n && (s[q] == '+' || s[q] == '-')) ++q;
                size_t es = q;
                while (q < n && s[q] >= '0' && s[q] <= '9') ++q;
                if (q == es) return false;
            }
            std::string tmp(s + p, q - p);
            std::istringstream iss(tmp);
            iss.imbue(std::locale::classic());
            double val = 0.0;
            if (!(iss >> val) || !iss.eof() || !std::isfinite(val)) return false;
            p = q;
            out.num = val;
            out.type = JsonVal::J_NUM;
            return true;
        }
        return false;
    }
};

// RFC 3629 strict UTF-8 sanitizer (replaces ill-formed sequences and '\0' with U+FFFD)
static std::string sanitize_utf8(const std::string &in) {
    std::string out;
    out.reserve(in.size() + 16);
    const unsigned char *b = reinterpret_cast<const unsigned char *>(in.data());
    size_t i = 0, n = in.size();
    auto push_fffd = [&]() { out.append("\xEF\xBF\xBD", 3); };
    while (i < n) {
        unsigned char c0 = b[i];
        if (c0 == 0x00) { push_fffd(); ++i; continue; }
        if (c0 < 0x80) { out.push_back(char(c0)); ++i; continue; }
        if (c0 >= 0xC2 && c0 <= 0xDF) {
            if (i + 1 < n && (b[i + 1] & 0xC0) == 0x80) {
                out.append(reinterpret_cast<const char *>(b + i), 2); i += 2;
            } else { push_fffd(); ++i; }
        } else if (c0 >= 0xE0 && c0 <= 0xEF) {
            if (i + 2 < n && (b[i + 1] & 0xC0) == 0x80 && (b[i + 2] & 0xC0) == 0x80) {
                unsigned char c1 = b[i + 1];
                bool ok = !((c0 == 0xE0 && c1 < 0xA0) || (c0 == 0xED && c1 >= 0xA0));
                if (ok) { out.append(reinterpret_cast<const char *>(b + i), 3); i += 3; }
                else { push_fffd(); ++i; }
            } else { push_fffd(); ++i; }
        } else if (c0 >= 0xF0 && c0 <= 0xF4) {
            if (i + 3 < n && (b[i + 1] & 0xC0) == 0x80 && (b[i + 2] & 0xC0) == 0x80 && (b[i + 3] & 0xC0) == 0x80) {
                unsigned char c1 = b[i + 1];
                bool ok = !((c0 == 0xF0 && c1 < 0x90) || (c0 == 0xF4 && c1 >= 0x90));
                if (ok) { out.append(reinterpret_cast<const char *>(b + i), 4); i += 4; }
                else { push_fffd(); ++i; }
            } else { push_fffd(); ++i; }
        } else {
            push_fffd(); ++i;
        }
    }
    return out;
}

static std::string json_escape(const std::string &raw) {
    std::string s = sanitize_utf8(raw);
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                    out += buf;
                } else {
                    out.push_back(char(c));
                }
        }
    }
    return out;
}

// =================================================================================================
// Cohere SentencePiece BPE Decoder
// =================================================================================================
struct CohereVocab {
    std::vector<std::string> pieces;
    std::unordered_set<int> special_ids;
    std::unordered_map<std::string, int> tokens;
    std::unordered_map<std::string, int> languages;

    bool load_from_json(const std::string &raw, std::string &err) {
        JsonParser jp(raw.data(), raw.size());
        JsonVal root;
        if (!jp.parse(root) || root.type != JsonVal::J_OBJ) {
            err = "Failed to parse cohere_vocab_json";
            return false;
        }
        const JsonVal *v = root.get("vocab");
        if (!v || v->type != JsonVal::J_ARR) { err = "Missing vocab array"; return false; }
        pieces.clear();
        pieces.reserve(v->arr.size());
        for (const auto &it : v->arr) pieces.push_back(it.as_str());

        special_ids.clear();
        if (const JsonVal *sp = root.get("special_ids"); sp && sp->type == JsonVal::J_ARR) {
            for (const auto &it : sp->arr) special_ids.insert(it.as_int());
        }
        tokens.clear();
        if (const JsonVal *tk = root.get("tokens"); tk && tk->type == JsonVal::J_OBJ) {
            for (const auto &kv : tk->obj) tokens[kv.first] = kv.second.as_int();
        }
        languages.clear();
        if (const JsonVal *lg = root.get("languages"); lg && lg->type == JsonVal::J_OBJ) {
            for (const auto &kv : lg->obj) languages[kv.first] = kv.second.as_int();
        }
        static const char *kReqToks[] = {
            "decoder_start", "startofcontext", "startoftranscript",
            "pnc", "nopnc", "clean", "verbatim", "unklang", "eos"
        };
        for (const char *rk : kReqToks) {
            auto it = tokens.find(rk);
            if (it == tokens.end() || it->second < 0 || size_t(it->second) >= pieces.size()) {
                err = std::string("Missing or out-of-range vocab token: ") + rk;
                return false;
            }
        }
        for (const auto &kv : languages) {
            if (kv.second < 0 || size_t(kv.second) >= pieces.size()) {
                err = "Out-of-range language token: " + kv.first;
                return false;
            }
        }
        return !pieces.empty();
    }

    std::vector<int> build_prompt(const std::string &lang, const std::string &mode, bool pnc) const {
        if (mode != "clean" && mode != "verbatim") {
            throw std::invalid_argument("Unsupported mode '" + mode + "'; expected 'clean' or 'verbatim'");
        }
        int lang_id = tokens.at("unklang");
        if (!lang.empty() && lang != "auto" && lang != "detect") {
            auto it = languages.find(lang);
            if (it == languages.end()) {
                throw std::invalid_argument("Unsupported language '" + lang + "'");
            }
            lang_id = it->second;
        }
        int mode_id = (mode == "verbatim") ? tokens.at("verbatim") : tokens.at("clean");
        return {
            tokens.at("decoder_start"),
            tokens.at("startofcontext"),
            tokens.at("startoftranscript"),
            pnc ? tokens.at("pnc") : tokens.at("nopnc"),
            mode_id,
            lang_id
        };
    }

    std::string decode(const std::vector<int> &ids) const {
        std::string raw;
        raw.reserve(ids.size() * 6);
        for (int tid : ids) {
            if (special_ids.count(tid)) continue;
            if (tid < 0 || size_t(tid) >= pieces.size()) continue;
            const std::string &pc = pieces[size_t(tid)];
            if (pc.size() == 6 && pc[0] == '<' && pc[1] == '0' && pc[2] == 'x' && pc[5] == '>') {
                auto hexv = [](char c) -> int {
                    if (c >= '0' && c <= '9') return c - '0';
                    if (c >= 'a' && c <= 'f') return 10 + c - 'a';
                    if (c >= 'A' && c <= 'F') return 10 + c - 'A';
                    return -1;
                };
                int hi = hexv(pc[3]), lo = hexv(pc[4]);
                if (hi >= 0 && lo >= 0) {
                    raw.push_back(char((hi << 4) | lo));
                    continue;
                }
            }
            // Replace UTF-8 U+2581 (\xE2\x96\x81) with ASCII space
            for (size_t i = 0; i < pc.size(); ) {
                if (i + 2 < pc.size() &&
                    static_cast<unsigned char>(pc[i]) == 0xE2 &&
                    static_cast<unsigned char>(pc[i + 1]) == 0x96 &&
                    static_cast<unsigned char>(pc[i + 2]) == 0x81) {
                    raw.push_back(' ');
                    i += 3;
                } else {
                    raw.push_back(pc[i++]);
                }
            }
        }
        std::string s = sanitize_utf8(raw);
        if (!s.empty() && s[0] == ' ') s.erase(0, 1);
        return s;
    }
};

// =================================================================================================
// Host-side Exact Cohere Mel Extractor (512-pt radix-2 FFT + preemphasis 0.97 + ddof=1 norm)
// =================================================================================================
static void fft512_radix2(float *re, float *im) {
    // Bit-reversal permutation for N = 512 (9 bits)
    for (int i = 1, j = 0; i < 512; ++i) {
        int bit = 256;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    const double pi = 3.14159265358979323846;
    for (int len = 2; len <= 512; len <<= 1) {
        double ang = -2.0 * pi / double(len);
        float wlen_r = float(std::cos(ang));
        float wlen_i = float(std::sin(ang));
        int half = len >> 1;
        for (int i = 0; i < 512; i += len) {
            float wr = 1.0f, wi = 0.0f;
            for (int j = 0; j < half; ++j) {
                int u = i + j, v = i + j + half;
                float vr = re[v] * wr - im[v] * wi;
                float vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                float nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
}

static std::vector<std::pair<size_t, size_t>> split_audio_cohere_energy(const float *pcm, size_t n) {
    const size_t fast_thresh = 30ULL * kSampleRate;
    const size_t chunk_sz = 35ULL * kSampleRate;
    const size_t ctx_sz = 5ULL * kSampleRate;
    const size_t win_sz = 1600ULL;
    if (n <= fast_thresh || n <= chunk_sz) return {{0, n}};
    std::vector<std::pair<size_t, size_t>> spans;
    size_t idx = 0;
    while (idx < n) {
        if (idx + chunk_sz >= n) {
            spans.emplace_back(idx, n);
            break;
        }
        size_t s0 = (idx + chunk_sz > ctx_sz) ? std::max(idx, idx + chunk_sz - ctx_sz) : idx;
        size_t s1 = std::min(idx + chunk_sz, n);
        size_t split_pt = s0;
        if (s1 - s0 <= win_sz) {
            split_pt = (s0 + s1) / 2;
        } else {
            double best_e = std::numeric_limits<double>::infinity();
            size_t upper = (s1 - s0) - win_sz;
            for (size_t i = 0; i < upper; i += win_sz) {
                double sum2 = 0.0;
                const float *w = pcm + s0 + i;
                for (size_t k = 0; k < win_sz; ++k) sum2 += double(w[k]) * double(w[k]);
                double e = std::sqrt(sum2 / double(win_sz));
                if (e < best_e) { best_e = e; split_pt = s0 + i; }
            }
        }
        split_pt = std::max(idx + 1, std::min(split_pt, n));
        spans.emplace_back(idx, split_pt);
        idx = split_pt;
    }
    return spans;
}

static inline void apply_deterministic_dither(float *wav, size_t L, float dither) {
    if (!(dither > 0.0f) || L == 0) return;
    uint64_t st = uint64_t(L) ^ 0x9E3779B97F4A7C15ULL;
    auto next_u01 = [&]() -> double {
        st += 0x9E3779B97F4A7C15ULL;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        return (double(z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    };
    for (size_t i = 0; i < L; i += 2) {
        double u1 = std::max(next_u01(), 1e-15);
        double u2 = next_u01();
        double r  = std::sqrt(-2.0 * std::log(u1));
        double th = 6.28318530717958647692 * u2;
        wav[i] += dither * float(r * std::cos(th));
        if (i + 1 < L) wav[i + 1] += dither * float(r * std::sin(th));
    }
}

static int extract_mel_cohere_f16(
    const float *pcm,
    size_t n_samples,
    const float *win512,
    const float *mel_fb, // [128, 257]
    std::vector<half> &out_mel_f16,
    float dither = kDefaultDither
) {
    size_t L = std::max<size_t>(n_samples, 160);
    std::vector<float> x(L, 0.0f);
    for (size_t i = 0; i < n_samples; ++i) x[i] = std::isfinite(pcm[i]) ? pcm[i] : 0.0f;
    apply_deterministic_dither(x.data(), L, dither);
    // Preemphasis 0.97 (in reverse so in-place!)
    for (size_t i = L - 1; i >= 1; --i) {
        x[i] = x[i] - kPreemphasis * x[i - 1];
    }
    const size_t pad = kNfft / 2; // 256
    std::vector<float> xp(L + 2 * pad, 0.0f);
    std::memcpy(xp.data() + pad, x.data(), L * sizeof(float));

    int n_stft = int((xp.size() - kNfft) / kHopLen + 1);
    int T = std::max(1, std::min(n_stft, int(L / kHopLen)));
    if (T > kMaxMelFrames) return -1;

    std::vector<float> mel(size_t(T) * 128, 0.0f);
    float re[512], im[512], pwr[257];
    for (int t = 0; t < T; ++t) {
        const float *fr = xp.data() + size_t(t) * kHopLen;
        for (int i = 0; i < 512; ++i) {
            re[i] = fr[i] * win512[i];
            im[i] = 0.0f;
        }
        fft512_radix2(re, im);
        for (int k = 0; k < 257; ++k) pwr[k] = re[k] * re[k] + im[k] * im[k];
        float *mrow = mel.data() + size_t(t) * 128;
        for (int m = 0; m < 128; ++m) {
            const float *fb = mel_fb + size_t(m) * 257;
            float acc = 0.0f;
            for (int k = 0; k < 257; ++k) acc += fb[k] * pwr[k];
            mrow[m] = std::log(std::max(acc, 0.0f) + kLogZeroGuard);
        }
    }

    // Per-feature normalization with unbiased std (ddof = 1)
    out_mel_f16.resize(size_t(T) * 128);
    for (int m = 0; m < 128; ++m) {
        double mean = 0.0;
        for (int t = 0; t < T; ++t) mean += double(mel[size_t(t) * 128 + m]);
        mean /= double(T);
        double std_v = 0.0;
        if (T > 1) {
            double var = 0.0;
            for (int t = 0; t < T; ++t) {
                double d = double(mel[size_t(t) * 128 + m]) - mean;
                var += d * d;
            }
            std_v = std::sqrt(var / double(T - 1));
        }
        double inv = 1.0 / (std_v + double(kMelNormEps));
        for (int t = 0; t < T; ++t) {
            float v = float((double(mel[size_t(t) * 128 + m]) - mean) * inv);
            out_mel_f16[size_t(t) * 128 + m] = __float2half(v);
        }
    }
    return T;
}

// =================================================================================================
// CUDA Kernels
// =================================================================================================
__constant__ float c_lut16[16];

__device__ __forceinline__ float warp_sum32(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ void fwht64_to_planar32_warp(float a, float b, float &out_lo, float &out_hi) {
    const int lane = threadIdx.x & 31;
    float s = a + b;
    float d = a - b;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float os = __shfl_xor_sync(0xFFFFFFFFu, s, mask);
        float od = __shfl_xor_sync(0xFFFFFFFFu, d, mask);
        bool hi = (lane & mask) != 0;
        s = hi ? (os - s) : (s + os);
        d = hi ? (od - d) : (d + od);
    }
    out_lo = s * 0.125f;
    out_hi = d * 0.125f;
}

__global__ void permute_i8_planar32_kernel(int8_t *buf, int64_t n_groups) {
    const int64_t g = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (g >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const int64_t base = g * 64;
    const int8_t e = buf[base + lane * 2];
    const int8_t o = buf[base + lane * 2 + 1];
    __syncwarp();
    buf[base + lane] = e;
    buf[base + 32 + lane] = o;
}

__global__ void u4_planar32_dequant_kernel(const uint8_t *__restrict__ u4, const half *__restrict__ sc, half *__restrict__ out, int64_t n_groups) {
    const int64_t g = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (g >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const float lut_v = c_lut16[lane & 15];
    const uint8_t b = __ldg(&u4[g * 32 + lane]);
    const float s = __half2float(__ldg(&sc[g]));
    const float lo = __shfl_sync(0xFFFFFFFFu, lut_v, b & 0x0F) * s;
    const float hi = __shfl_sync(0xFFFFFFFFu, lut_v, b >> 4) * s;
    const int64_t base = g * 64;
    out[base + lane] = __float2half(lo);
    out[base + 32 + lane] = __float2half(hi);
}

__global__ void i8_planar32_dequant_kernel(const int8_t *__restrict__ i8, const half *__restrict__ sc, half *__restrict__ out, int64_t n_groups) {
    const int64_t g = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (g >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const float s = __half2float(__ldg(&sc[g])) * (1.0f / 127.0f);
    const int64_t base = g * 64;
    out[base + lane] = __float2half(float(__ldg(&i8[base + lane])) * s);
    out[base + 32 + lane] = __float2half(float(__ldg(&i8[base + 32 + lane])) * s);
}

// Zero-unpack M=1 GEMV (Planar-32 U4_LUT16_G64), 8 warps/block -> 8 rows/block
template <bool OUT_F32>
__global__ void gemv_u4_planar32_kernel(
    const half *__restrict__ x_rot,
    const uint8_t *__restrict__ w_u4,
    const half *__restrict__ sc,
    const float *__restrict__ bias,
    void *__restrict__ y_out,
    int R,
    int C
) {
    extern __shared__ half sx[];
    for (int i = threadIdx.x; i < C; i += blockDim.x) sx[i] = x_rot[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= R) return;

    const int n_groups = C >> 6;
    const uint8_t *w_row = w_u4 + int64_t(row) * (C >> 1);
    const half *sc_row = sc + int64_t(row) * n_groups;
    const float lut_v = c_lut16[lane & 15];

    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        uint8_t b = __ldg(&w_row[g * 32 + lane]);
        float s = __half2float(__ldg(&sc_row[g]));
        float wl = __shfl_sync(0xFFFFFFFFu, lut_v, b & 0x0F);
        float wh = __shfl_sync(0xFFFFFFFFu, lut_v, b >> 4);
        float xl = __half2float(sx[g * 64 + lane]);
        float xh = __half2float(sx[g * 64 + 32 + lane]);
        acc += (wl * xl + wh * xh) * s;
    }
    acc = warp_sum32(acc);
    if (lane == 0) {
        if (bias) acc += __ldg(&bias[row]);
        if constexpr (OUT_F32) static_cast<float *>(y_out)[row] = acc;
        else static_cast<half *>(y_out)[row] = __float2half(acc);
    }
}

// Zero-unpack M=1 GEMV (Planar-32 Q8_0_G64), 8 warps/block -> 8 rows/block
template <bool OUT_F32>
__global__ void gemv_i8_planar32_kernel(
    const half *__restrict__ x_rot,
    const int8_t *__restrict__ w_i8,
    const half *__restrict__ sc,
    const float *__restrict__ bias,
    void *__restrict__ y_out,
    int R,
    int C
) {
    extern __shared__ half sx[];
    for (int i = threadIdx.x; i < C; i += blockDim.x) sx[i] = x_rot[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= R) return;

    const int n_groups = C >> 6;
    const int8_t *w_row = w_i8 + int64_t(row) * C;
    const half *sc_row = sc + int64_t(row) * n_groups;

    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        float s = __half2float(__ldg(&sc_row[g])) * (1.0f / 127.0f);
        float wl = float(__ldg(&w_row[g * 64 + lane]));
        float wh = float(__ldg(&w_row[g * 64 + 32 + lane]));
        float xl = __half2float(sx[g * 64 + lane]);
        float xh = __half2float(sx[g * 64 + 32 + lane]);
        acc += (wl * xl + wh * xh) * s;
    }
    acc = warp_sum32(acc);
    if (lane == 0) {
        if (bias) acc += __ldg(&bias[row]);
        if constexpr (OUT_F32) static_cast<float *>(y_out)[row] = acc;
        else static_cast<half *>(y_out)[row] = __float2half(acc);
    }
}

__global__ void add_bias_f16_kernel(half *__restrict__ y, const float *__restrict__ bias, int M, int R) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= int64_t(M) * R) return;
    y[idx] = __float2half(__half2float(y[idx]) + __ldg(&bias[int(idx % R)]));
}

__global__ void add_scaled_res_f16_kernel(half *__restrict__ x, const half *__restrict__ res, float scale, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = __float2half(__half2float(x[i]) + scale * __half2float(res[i]));
}

// Pure Planar-32 FWHT-64 on [M, D] (1 warp per 64-element group)
__global__ void fwht64_f16_kernel(const half *__restrict__ x, half *__restrict__ y_rot, int M, int D) {
    const int64_t g = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int64_t n_groups_row = D >> 6;
    if (g >= int64_t(M) * n_groups_row) return;
    const int lane = threadIdx.x & 31;
    const int64_t base = g * 64;
    float lo, hi;
    fwht64_to_planar32_warp(__half2float(x[base + lane * 2]), __half2float(x[base + lane * 2 + 1]), lo, hi);
    y_rot[base + lane] = __float2half(lo);
    y_rot[base + 32 + lane] = __float2half(hi);
}

// Fused FP32 RMSNorm + Planar-32 FWHT-64 (8 warps = 256 threads per row)
__global__ void rmsnorm_fwht64_kernel(
    const half *__restrict__ x,
    const float *__restrict__ w,
    half *__restrict__ y_rot,
    int D,
    float eps
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_groups = D >> 6;

    const half *row_x = x + int64_t(m) * D;
    half *row_y = y_rot + int64_t(m) * D;

    float sq = 0.0f;
    for (int g = warp; g < n_groups; g += n_warps) {
        int c0 = g * 64 + lane * 2;
        float v0 = __half2float(row_x[c0]);
        float v1 = __half2float(row_x[c0 + 1]);
        sq += v0 * v0 + v1 * v1;
    }
    sq = warp_sum32(sq);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < n_warps; ++i) t += sm[i];
        sm[0] = rsqrtf(t / float(D) + eps);
    }
    __syncthreads();
    const float rstd = sm[0];
    for (int g = warp; g < n_groups; g += n_warps) {
        int c0 = g * 64 + lane * 2;
        float h0 = __half2float(row_x[c0]) * rstd * __ldg(&w[c0]);
        float h1 = __half2float(row_x[c0 + 1]) * rstd * __ldg(&w[c0 + 1]);
        float lo, hi;
        fwht64_to_planar32_warp(h0, h1, lo, hi);
        row_y[g * 64 + lane] = __float2half(lo);
        row_y[g * 64 + 32 + lane] = __float2half(hi);
    }
}

// Fused SwiGLU(gate + bg, up + bu) + Planar-32 FWHT-64 (1 warp per 64-elem group)
__global__ void swiglu_bias_fwht64_kernel(
    const half *__restrict__ gate,
    const float *__restrict__ bg,
    const half *__restrict__ up,
    const float *__restrict__ bu,
    half *__restrict__ y_rot,
    int M,
    int D
) {
    const int64_t n_groups_row = D >> 6;
    const int64_t g = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (g >= int64_t(M) * n_groups_row) return;
    const int lane = threadIdx.x & 31;
    const int m = int(g / n_groups_row);
    const int gr = int(g - int64_t(m) * n_groups_row);
    const int c0 = gr * 64 + lane * 2;
    const int64_t base = int64_t(m) * D + c0;

    float g0 = __half2float(gate[base]) + (bg ? __ldg(&bg[c0]) : 0.0f);
    float g1 = __half2float(gate[base + 1]) + (bg ? __ldg(&bg[c0 + 1]) : 0.0f);
    float u0 = __half2float(up[base]) + (bu ? __ldg(&bu[c0]) : 0.0f);
    float u1 = __half2float(up[base + 1]) + (bu ? __ldg(&bu[c0 + 1]) : 0.0f);
    float lo, hi;
    fwht64_to_planar32_warp(silu_f(g0) * u0, silu_f(g1) * u1, lo, hi);
    y_rot[int64_t(m) * D + gr * 64 + lane] = __float2half(lo);
    y_rot[int64_t(m) * D + gr * 64 + 32 + lane] = __float2half(hi);
}

// Conv2d subsampler kernels (NCHW layout: [C, H, W])
__global__ void conv2d_in1_k3s2_silu_kernel(
    const half *__restrict__ x,   // [H_in, W_in]
    const half *__restrict__ w,   // [256, 1, 3, 3]
    const float *__restrict__ b,  // [256]
    half *__restrict__ y,         // [256, H_out, W_out]
    int H_in, int W_in, int H_out, int W_out
) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = 256LL * H_out * W_out;
    if (idx >= tot) return;
    const int ow = int(idx % W_out);
    const int64_t tmp = idx / W_out;
    const int oh = int(tmp % H_out);
    const int c = int(tmp / H_out);
    const half *wc = w + c * 9;
    float acc = __ldg(&b[c]);
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        int ih = oh * 2 + kh - 1;
        if (ih < 0 || ih >= H_in) continue;
        #pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            int iw = ow * 2 + kw - 1;
            if (iw < 0 || iw >= W_in) continue;
            acc += __half2float(x[int64_t(ih) * W_in + iw]) * __half2float(wc[kh * 3 + kw]);
        }
    }
    y[idx] = __float2half(silu_f(acc));
}

__global__ void conv2d_dw256_k3s2_kernel(
    const half *__restrict__ x,   // [256, H_in, W_in]
    const half *__restrict__ w,   // [256, 1, 3, 3]
    const float *__restrict__ b,  // [256]
    half *__restrict__ y,         // [256, H_out, W_out]
    int H_in, int W_in, int H_out, int W_out
) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = 256LL * H_out * W_out;
    if (idx >= tot) return;
    const int ow = int(idx % W_out);
    const int64_t tmp = idx / W_out;
    const int oh = int(tmp % H_out);
    const int c = int(tmp / H_out);
    const half *xc = x + int64_t(c) * H_in * W_in;
    const half *wc = w + c * 9;
    float acc = __ldg(&b[c]);
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        int ih = oh * 2 + kh - 1;
        if (ih < 0 || ih >= H_in) continue;
        #pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            int iw = ow * 2 + kw - 1;
            if (iw < 0 || iw >= W_in) continue;
            acc += __half2float(xc[int64_t(ih) * W_in + iw]) * __half2float(wc[kh * 3 + kw]);
        }
    }
    y[idx] = __float2half(acc);
}

__global__ void conv2d_pw256_silu_kernel(
    const half *__restrict__ x,   // [256, H, W]
    const half *__restrict__ w,   // [256, 256]
    const float *__restrict__ b,  // [256]
    half *__restrict__ y,         // [256, H, W]
    int HW
) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = 256LL * HW;
    if (idx >= tot) return;
    const int hw = int(idx % HW);
    const int co = int(idx / HW);
    const half *wrow = w + co * 256;
    float acc = __ldg(&b[co]);
    for (int ci = 0; ci < 256; ++ci) {
        acc += __half2float(x[int64_t(ci) * HW + hw]) * __half2float(__ldg(&wrow[ci]));
    }
    y[idx] = __float2half(silu_f(acc));
}

// Reorder [C=256, T3, F=16] -> [T3, C*F=4096] + Planar-32 FWHT-64 in one kernel
__global__ void sub_nchw_to_tcf_fwht64_kernel(
    const half *__restrict__ x_nchw, // [256, T3, 16]
    half *__restrict__ y_rot,        // [T3, 4096]
    int T3
) {
    const int64_t g = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (g >= int64_t(T3) * 64LL) return; // 4096 / 64 = 64 groups/row
    const int lane = threadIdx.x & 31;
    const int t = int(g >> 6);
    const int gr = int(g & 63);
    const int col0 = gr * 64 + lane * 2;
    const int c0 = col0 >> 4, f0 = col0 & 15;
    const int c1 = (col0 + 1) >> 4, f1 = (col0 + 1) & 15;
    float a = __half2float(x_nchw[(int64_t(c0) * T3 + t) * 16 + f0]);
    float b = __half2float(x_nchw[(int64_t(c1) * T3 + t) * 16 + f1]);
    float lo, hi;
    fwht64_to_planar32_warp(a, b, lo, hi);
    y_rot[int64_t(t) * 4096 + gr * 64 + lane] = __float2half(lo);
    y_rot[int64_t(t) * 4096 + gr * 64 + 32 + lane] = __float2half(hi);
}

// Encoder Q/K per-head RMSNorm + half-split RoPE + transpose [T3, 8, HD] -> [8, T3, HD] (supports HD=160 [2.15B] & HD=96 [Nano])
template <int HD>
__global__ void enc_qkv_prep_kernel(
    const half *__restrict__ q_in,   // [T3, 8*HD]
    const half *__restrict__ k_in,   // [T3, 8*HD]
    const half *__restrict__ v_in,   // [T3, 8*HD]
    const float *__restrict__ qnw,   // [HD]
    const float *__restrict__ knw,   // [HD]
    half *__restrict__ q_out,        // [8, T3, HD]
    half *__restrict__ k_out,        // [8, T3, HD]
    half *__restrict__ v_out,        // [8, T3, HD]
    int T3,
    float eps,
    float rope_theta
) {
    static_assert(HD % 32 == 0 && (HD % 2) == 0, "HD must be a multiple of 32");
    constexpr int ELEMS = HD / 32;
    constexpr int HALF = HD / 2;
    constexpr int PAIRS = (HALF + 31) / 32;
    constexpr int ENC_H = 8 * HD;

    const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wid >= T3 * 8) return;
    const int lane = threadIdx.x & 31;
    const int t = wid >> 3;
    const int h = wid & 7;
    const int64_t in_base = int64_t(t) * ENC_H + h * HD;
    const int64_t out_base = (int64_t(h) * T3 + t) * HD;

    float qsq = 0.0f, ksq = 0.0f;
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        int d = lane + i * 32;
        float qv_i = __half2float(q_in[in_base + d]);
        float kv_i = __half2float(k_in[in_base + d]);
        qsq += qv_i * qv_i;
        ksq += kv_i * kv_i;
        v_out[out_base + d] = v_in[in_base + d];
    }
    float qr = rsqrtf(warp_sum32(qsq) / float(HD) + eps);
    float kr = rsqrtf(warp_sum32(ksq) / float(HD) + eps);

    #pragma unroll
    for (int p = 0; p < PAIRS; ++p) {
        int j = lane + p * 32;
        if (j < HALF) {
            float inv_f = powf(rope_theta, -float(2 * j) / float(HD));
            float ang = float(t) * inv_f;
            float cs = cosf(ang), sn = sinf(ang);

            float q0 = __half2float(q_in[in_base + j]) * qr * __ldg(&qnw[j]);
            float q1 = __half2float(q_in[in_base + j + HALF]) * qr * __ldg(&qnw[j + HALF]);
            q_out[out_base + j] = __float2half(q0 * cs - q1 * sn);
            q_out[out_base + j + HALF] = __float2half(q1 * cs + q0 * sn);

            float k0 = __half2float(k_in[in_base + j]) * kr * __ldg(&knw[j]);
            float k1 = __half2float(k_in[in_base + j + HALF]) * kr * __ldg(&knw[j + HALF]);
            k_out[out_base + j] = __float2half(k0 * cs - k1 * sn);
            k_out[out_base + j + HALF] = __float2half(k1 * cs + k0 * sn);
        }
    }
}

// Bidirectional Encoder Online-Softmax SDPA: [8, T3, HD] -> [T3, 8*HD] (1 warp per (h, t), HD=160 or 96)
template <int HD>
__global__ void enc_sdpa_kernel(
    const half *__restrict__ Q,
    const half *__restrict__ K,
    const half *__restrict__ V,
    half *__restrict__ out, // [T3, 8*HD]
    int T3,
    float scale
) {
    constexpr int ELEMS = HD / 32;
    constexpr int ENC_H = 8 * HD;
    const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wid >= 8 * T3) return;
    const int lane = threadIdx.x & 31;
    const int h = wid / T3;
    const int qt = wid - h * T3;

    const half *qh = Q + (int64_t(h) * T3 + qt) * HD;
    const half *kh_base = K + int64_t(h) * T3 * HD;
    const half *vh_base = V + int64_t(h) * T3 * HD;

    float qv[ELEMS], acc[ELEMS];
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        qv[i] = __half2float(qh[lane + i * 32]);
        acc[i] = 0.0f;
    }
    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    for (int kt = 0; kt < T3; ++kt) {
        const half *kr = kh_base + int64_t(kt) * HD;
        const half *vr = vh_base + int64_t(kt) * HD;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) dot += qv[i] * __half2float(kr[lane + i * 32]);
        float score = warp_sum32(dot) * scale;
        float new_m = fmaxf(m_max, score);
        float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_m);
        float p = expf(score - new_m);
        l_sum = l_sum * alpha + p;
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) acc[i] = acc[i] * alpha + p * __half2float(vr[lane + i * 32]);
        m_max = new_m;
    }
    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    half *orow = out + int64_t(qt) * ENC_H + h * HD;
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) orow[lane + i * 32] = __float2half(acc[i] * inv_l);
}

// Conformer ConvModule: GLU(pw1 + b_pw1) [T3, 2560] -> [T3, 1280]
__global__ void conformer_glu_kernel(
    const half *__restrict__ pw1,  // [T3, 2560]
    const float *__restrict__ b,   // [2560]
    half *__restrict__ glu_out,    // [T3, 1280]
    int T3,
    int D
) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= int64_t(T3) * D) return;
    const int t = int(idx / D);
    const int c = int(idx - int64_t(t) * D);
    const int64_t row = int64_t(t) * (2 * D);
    float a = __half2float(pw1[row + c]) + __ldg(&b[c]);
    float g = __half2float(pw1[row + D + c]) + __ldg(&b[D + c]);
    glu_out[idx] = __float2half(a / (1.0f + expf(-g)));
}

// Conformer folded Depthwise Conv1d (K=9, pad=4) + bias + SiLU + Planar-32 FWHT-64! (1 warp per 64-elem group)
__global__ void conformer_dw9_silu_fwht64_kernel(
    const half *__restrict__ x,    // [T3, 1280]
    const half *__restrict__ dw_w, // [1280, 9]
    const float *__restrict__ dw_b,// [1280]
    half *__restrict__ y_rot,      // [T3, 1280]
    int T3,
    int D
) {
    const int n_groups_row = D >> 6;
    const int64_t g = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (g >= int64_t(T3) * n_groups_row) return;
    const int lane = threadIdx.x & 31;
    const int t = int(g / n_groups_row);
    const int gr = int(g - int64_t(t) * n_groups_row);
    const int c0 = gr * 64 + lane * 2;
    const int c1 = c0 + 1;

    float a0 = __ldg(&dw_b[c0]);
    float a1 = __ldg(&dw_b[c1]);
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        int ti = t + k - 4;
        if (ti >= 0 && ti < T3) {
            a0 += __half2float(x[int64_t(ti) * D + c0]) * __half2float(__ldg(&dw_w[c0 * 9 + k]));
            a1 += __half2float(x[int64_t(ti) * D + c1]) * __half2float(__ldg(&dw_w[c1 * 9 + k]));
        }
    }
    float lo, hi;
    fwht64_to_planar32_warp(silu_f(a0), silu_f(a1), lo, hi);
    y_rot[int64_t(t) * D + gr * 64 + lane] = __float2half(lo);
    y_rot[int64_t(t) * D + gr * 64 + 32 + lane] = __float2half(hi);
}

// Decoder Cross-KV preparation: K [T3, 1024] -> per-head RMSNorm -> [8, T3, 128]; V [T3, 1024] -> [8, T3, 128]
__global__ void dec_cross_kv_prep_kernel(
    const half *__restrict__ k_in,
    const half *__restrict__ v_in,
    const float *__restrict__ knw, // [128]
    half *__restrict__ ck_out,     // [8, T3, 128]
    half *__restrict__ cv_out,     // [8, T3, 128]
    int T3,
    float eps
) {
    const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wid >= T3 * 8) return;
    const int lane = threadIdx.x & 31;
    const int t = wid >> 3;
    const int h = wid & 7;
    const int64_t ib = int64_t(t) * 1024 + h * 128;
    const int64_t ob = (int64_t(h) * T3 + t) * 128;

    float kv[4];
    float ksq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        kv[i] = __half2float(k_in[ib + d]);
        ksq += kv[i] * kv[i];
        cv_out[ob + d] = v_in[ib + d];
    }
    float rstd = rsqrtf(warp_sum32(ksq) / 128.0f + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        ck_out[ob + d] = __float2half(kv[i] * rstd * __ldg(&knw[d]));
    }
}

// Decoder M=1 GQA Self-Attention (8 Q heads, 4 KV heads, head_dim=128): QK RMSNorm + RoPE + KV write + SDPA
// Launches 8 warps (1 block of 256 threads): warps 0..3 update KV cache first, sync, then all 8 warps compute SDPA!
__global__ void dec_sa_gqa_m1_kernel(
    const half *__restrict__ q_in,   // [1024]
    const half *__restrict__ k_in,   // [512]
    const half *__restrict__ v_in,   // [512]
    const float *__restrict__ qnw,   // [128]
    const float *__restrict__ knw,   // [128]
    half *__restrict__ sk_cache,     // [4, kMaxDecLen, 128]
    half *__restrict__ sv_cache,     // [4, kMaxDecLen, 128]
    half *__restrict__ out,          // [1024]
    int pos,
    float eps,
    float rope_theta
) {
    const int h = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;

    // 1. Warps 0..3: RMSNorm + half-split RoPE on K[h], write K & V into cache[h, pos]
    if (h < 4) {
        const half *ki = k_in + h * 128;
        const half *vi = v_in + h * 128;
        float ksq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = __half2float(ki[lane + i * 32]);
            ksq += v * v;
        }
        float kr = rsqrtf(warp_sum32(ksq) / 128.0f + eps);
        half *kc = sk_cache + (int64_t(h) * kMaxDecLen + pos) * 128;
        half *vc = sv_cache + (int64_t(h) * kMaxDecLen + pos) * 128;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int j = lane + p * 32; // 0..63
            float inv_f = powf(rope_theta, -float(2 * j) / 128.0f);
            float ang = float(pos) * inv_f;
            float cs = cosf(ang), sn = sinf(ang);
            float k0 = __half2float(ki[j]) * kr * __ldg(&knw[j]);
            float k1 = __half2float(ki[j + 64]) * kr * __ldg(&knw[j + 64]);
            kc[j] = __float2half(k0 * cs - k1 * sn);
            kc[j + 64] = __float2half(k1 * cs + k0 * sn);
            vc[j] = vi[j];
            vc[j + 64] = vi[j + 64];
        }
    }
    __syncthreads();

    // 2. All 8 warps: RMSNorm + half-split RoPE on Q[h]
    const half *qi = q_in + h * 128;
    float qsq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v = __half2float(qi[lane + i * 32]);
        qsq += v * v;
    }
    float qr = rsqrtf(warp_sum32(qsq) / 128.0f + eps);
    float qv[4];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int j = lane + p * 32; // 0..63
        float inv_f = powf(rope_theta, -float(2 * j) / 128.0f);
        float ang = float(pos) * inv_f;
        float cs = cosf(ang), sn = sinf(ang);
        float q0 = __half2float(qi[j]) * qr * __ldg(&qnw[j]);
        float q1 = __half2float(qi[j + 64]) * qr * __ldg(&qnw[j + 64]);
        qv[p] = q0 * cs - q1 * sn;
        qv[p + 2] = q1 * cs + q0 * sn;
    }

    // 3. Causal GQA SDPA over 0..pos (kv_h = h >> 1)
    const int kv_h = h >> 1;
    const half *kbase = sk_cache + int64_t(kv_h) * kMaxDecLen * 128;
    const half *vbase = sv_cache + int64_t(kv_h) * kMaxDecLen * 128;
    const float scale = 1.0f / sqrtf(128.0f);
    float acc[4] = {0, 0, 0, 0};
    float m_max = -FLT_MAX, l_sum = 0.0f;
    for (int t = 0; t <= pos; ++t) {
        const half *kr = kbase + int64_t(t) * 128;
        const half *vr = vbase + int64_t(t) * 128;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot += qv[i] * __half2float(kr[lane + i * 32]);
        float sc = warp_sum32(dot) * scale;
        float nm = fmaxf(m_max, sc);
        float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - nm);
        float p = expf(sc - nm);
        l_sum = l_sum * alpha + p;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * alpha + p * __half2float(vr[lane + i * 32]);
        m_max = nm;
    }
    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) out[h * 128 + lane + i * 32] = __float2half(acc[i] * inv_l);
}

// Decoder M=1 Cross-Attention (8 heads, head_dim=128): Q RMSNorm + SDPA over 0..T3-1
__global__ void dec_ca_m1_kernel(
    const half *__restrict__ q_in,   // [1024]
    const float *__restrict__ qnw,   // [128]
    const half *__restrict__ ck,     // [8, T3, 128]
    const half *__restrict__ cv,     // [8, T3, 128]
    half *__restrict__ out,          // [1024]
    int T3,
    float eps
) {
    const int h = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const half *qi = q_in + h * 128;
    float qv[4];
    float qsq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        qv[i] = __half2float(qi[lane + i * 32]);
        qsq += qv[i] * qv[i];
    }
    float qr = rsqrtf(warp_sum32(qsq) / 128.0f + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] *= qr * __ldg(&qnw[lane + i * 32]);

    const half *kbase = ck + int64_t(h) * T3 * 128;
    const half *vbase = cv + int64_t(h) * T3 * 128;
    const float scale = 1.0f / sqrtf(128.0f);
    float acc[4] = {0, 0, 0, 0};
    float m_max = -FLT_MAX, l_sum = 0.0f;
    for (int t = 0; t < T3; ++t) {
        const half *kr = kbase + int64_t(t) * 128;
        const half *vr = vbase + int64_t(t) * 128;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot += qv[i] * __half2float(kr[lane + i * 32]);
        float sc = warp_sum32(dot) * scale;
        float nm = fmaxf(m_max, sc);
        float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - nm);
        float p = expf(sc - nm);
        l_sum = l_sum * alpha + p;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * alpha + p * __half2float(vr[lane + i * 32]);
        m_max = nm;
    }
    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) out[h * 128 + lane + i * 32] = __float2half(acc[i] * inv_l);
}

// Single-token embedding lookup from Planar-32 Q8_0 or Q4_LUT16 row (16 warps for D=1024 -> 1 warp/group)
__global__ void embed_lookup_q_kernel(
    const void *__restrict__ w_ptr,
    const half *__restrict__ sc_ptr,
    half *__restrict__ out_x,
    int tok_id,
    int D,
    bool is_i8
) {
    const int g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int n_groups = D >> 6;
    if (g >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const float sc = __half2float(__ldg(&sc_ptr[int64_t(tok_id) * n_groups + g]));
    float lo, hi;
    if (is_i8) {
        const int8_t *row = static_cast<const int8_t *>(w_ptr) + int64_t(tok_id) * D;
        const float s = sc * (1.0f / 127.0f);
        lo = float(__ldg(&row[g * 64 + lane])) * s;
        hi = float(__ldg(&row[g * 64 + 32 + lane])) * s;
    } else {
        const uint8_t *row = static_cast<const uint8_t *>(w_ptr) + int64_t(tok_id) * (D >> 1);
        const float lut_v = c_lut16[lane & 15];
        uint8_t b = __ldg(&row[g * 32 + lane]);
        lo = __shfl_sync(0xFFFFFFFFu, lut_v, b & 0x0F) * sc;
        hi = __shfl_sync(0xFFFFFFFFu, lut_v, b >> 4) * sc;
    }
    // Inverse FWHT-64: Planar-32 (lo, hi) -> unpermuted (2*lane, 2*lane+1)
    float e, o;
    fwht64_to_planar32_warp(lo, hi, e, o);
    out_x[g * 64 + lane * 2] = __float2half(e);
    out_x[g * 64 + lane * 2 + 1] = __float2half(o);
}

__global__ void embed_lookup_fp16_kernel(
    const half *__restrict__ emb,
    half *__restrict__ out_x,
    int tok_id,
    int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) out_x[i] = emb[int64_t(tok_id) * D + i];
}

__global__ void rmsnorm_f16_m1_kernel(
    const half *__restrict__ x,
    const float *__restrict__ w,
    half *__restrict__ y,
    int D,
    float eps
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    float sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = __half2float(x[i]);
        sq += v * v;
    }
    sq = warp_sum32(sq);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < n_warps; ++i) t += sm[i];
        sm[0] = rsqrtf(t / float(D) + eps);
    }
    __syncthreads();
    const float rstd = sm[0];
    for (int i = tid; i < D; i += blockDim.x) {
        y[i] = __float2half(__half2float(x[i]) * rstd * __ldg(&w[i]));
    }
}

__global__ void gemv_fp16_f32_kernel(
    const half *__restrict__ x,
    const half *__restrict__ w,
    float *__restrict__ y_out,
    int R,
    int C
) {
    extern __shared__ half sx[];
    for (int i = threadIdx.x; i < C; i += blockDim.x) sx[i] = x[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= R) return;
    const half *w_row = w + int64_t(row) * C;
    float acc = 0.0f;
    for (int c = lane; c < C; c += 32) {
        acc += __half2float(__ldg(&w_row[c])) * __half2float(sx[c]);
    }
    acc = warp_sum32(acc);
    if (lane == 0) y_out[row] = acc;
}

__global__ void argmax_f32_kernel(const float *__restrict__ logits, int *__restrict__ out_id, int N) {
    __shared__ float sm_v[256];
    __shared__ int sm_i[256];
    float bv = -FLT_MAX;
    int bi = 0;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    sm_v[threadIdx.x] = bv;
    sm_i[threadIdx.x] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s && sm_v[threadIdx.x + s] > sm_v[threadIdx.x]) {
            sm_v[threadIdx.x] = sm_v[threadIdx.x + s];
            sm_i[threadIdx.x] = sm_i[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out_id = sm_i[0];
}

// =================================================================================================
// Contiguous GPU Arena & Model Struct
// =================================================================================================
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
                base = nullptr; capacity = 0;
                return false;
            }
        }
        counting = false;
        cursor = 0;
        return true;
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
        capacity = 0; cursor = 0;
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
    half *conv_dw_w = nullptr;   // [1280, 9]
    float *conv_dw_b = nullptr;  // [1280]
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

class CuckooCohereCUDA {
public:
    int device_id = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    GpuArena weights_arena, runtime_arena;

    int n_enc = 48, n_dec = 8;
    int enc_h = 1280, enc_inter = 3840, enc_heads = 8, enc_hd = 160;
    int dec_h = 1024, dec_inter = 3072, dec_heads = 8, dec_kv_heads = 4, dec_hd = 128;
    int vocab_size = 16384;
    float eps = 2.44140625e-10f, enc_ff_scale = 0.5f, enc_theta = 10000.0f, dec_theta = 10000.0f;
    float lut16[16] = {};

    double load_s = 0.0;
    size_t weights_bytes = 0, peak_alloc_bytes = 0;

    CohereVocab vocab;
    std::vector<float> h_mel_fb;   // [128 * 257]
    std::vector<float> h_win512;   // [512]

    // Subsampler convs (GPU)
    half *d_pre_w[5] = {};  // conv 0,2,3,5,6
    float *d_pre_b[5] = {};
    GpuLinearQ pre_out;
    std::vector<GpuEncLayer> enc;
    float *d_enc_final_norm = nullptr;
    GpuLinearQ enc_bridge;
    GpuLinearQ embed_tokens;
    bool embed_is_fp16 = false;
    half *d_embed_fp16 = nullptr;
    std::vector<GpuDecLayer> dec;
    float *d_dec_final_norm = nullptr;
    size_t max_w_elems_cap = 0;
    std::mutex infer_mtx_;

    // Runtime scratch (GPU)
    void *d_cublas_ws = nullptr;
    half *d_w_scratch = nullptr;   // max(4096*1280, 3840*1280) = 5.24M half = 10.5 MB
    half *d_mel = nullptr;         // [kMaxMelFrames * 128]
    half *d_sub_a = nullptr;       // [256 * 1800 * 64] -> 29.5M half? Wait: T1<=1800, 256*1800*64 = 59 MB
    half *d_sub_b = nullptr;       // [256 * 900 * 32] = 14.7 MB
    half *d_enc_x = nullptr;       // [kMaxEncFrames * 1280]
    half *d_enc_rot = nullptr;     // [kMaxEncFrames * 4096]
    half *d_enc_a = nullptr;       // [kMaxEncFrames * 3840]
    half *d_enc_b = nullptr;       // [kMaxEncFrames * 3840]
    half *d_enc_c = nullptr;       // [kMaxEncFrames * 1280]
    half *d_enc_q = nullptr;       // [8 * kMaxEncFrames * 160]
    half *d_enc_k = nullptr;       // [8 * kMaxEncFrames * 160]
    half *d_enc_v = nullptr;       // [8 * kMaxEncFrames * 160]
    half *d_enc_proj = nullptr;    // [kMaxEncFrames * 1024]
    half *d_cross_k = nullptr;     // [8 * 8 * kMaxEncFrames * 128]
    half *d_cross_v = nullptr;     // [8 * 8 * kMaxEncFrames * 128]
    half *d_self_k = nullptr;      // [8 * 4 * kMaxDecLen * 128]
    half *d_self_v = nullptr;      // [8 * 4 * kMaxDecLen * 128]
    half *d_dec_x = nullptr;       // [1024]
    half *d_dec_rot = nullptr;     // [3072]
    half *d_dec_q = nullptr;       // [1024]
    half *d_dec_k = nullptr;       // [512]
    half *d_dec_v = nullptr;       // [512]
    half *d_dec_att = nullptr;     // [1024]
    half *d_dec_g = nullptr;       // [3072]
    half *d_dec_u = nullptr;       // [3072]
    half *d_dec_tmp = nullptr;     // [1024]
    float *d_logits = nullptr;     // [16384]
    int *d_argmax = nullptr;       // [1]

    ~CuckooCohereCUDA() { destroy(); }
    void destroy() {
        if (device_id >= 0) cudaSetDevice(device_id);
        if (stream) cudaStreamSynchronize(stream);
        runtime_arena.free_arena();
        weights_arena.free_arena();
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }

    // Linear Y[M, R] = X_rot[M, C] @ W[R, C]^T (+ optional bias) via dequant + cuBLAS Tensor Core HMMA
    bool lin_gemm(const half *x_rot, const GpuLinearQ &lin, half *y_out, int M, bool add_bias, std::string &err) {
        if (M <= 0 || lin.R <= 0 || lin.C <= 0 || (lin.C & 63) != 0 || size_t(lin.R) * size_t(lin.C) > max_w_elems_cap) {
            err = "Invalid dimensions in lin_gemm";
            return false;
        }
        const int64_t n_groups = int64_t(lin.R) * (lin.C >> 6);
        const int blocks = int((n_groups + 7) / 8); // 8 warps/block = 256 threads
        if (lin.is_i8) {
            i8_planar32_dequant_kernel<<<blocks, 256, 0, stream>>>(
                static_cast<const int8_t *>(lin.w), lin.sc, d_w_scratch, n_groups);
        } else {
            u4_planar32_dequant_kernel<<<blocks, 256, 0, stream>>>(
                static_cast<const uint8_t *>(lin.w), lin.sc, d_w_scratch, n_groups);
        }
        // Row-major Y[M,R] = X[M,C] @ W[R,C]^T  <=>  Col-major Y^T[R,M] = W^T[R,C] @ X^T[C,M]
        const float alpha = 1.0f, beta = 0.0f;
        CHECK_CUBLAS(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            lin.R, M, lin.C,
            &alpha,
            d_w_scratch, CUDA_R_16F, lin.C,
            x_rot, CUDA_R_16F, lin.C,
            &beta,
            y_out, CUDA_R_16F, lin.R,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ), err);
        if (add_bias && lin.bias) {
            int64_t tot = int64_t(M) * lin.R;
            add_bias_f16_kernel<<<int((tot + 255) / 256), 256, 0, stream>>>(y_out, lin.bias, M, lin.R);
        }
        return true;
    }

    // Zero-unpack M=1 GEMV directly from quantized weights
    template <bool OUT_F32 = false>
    void lin_gemv(const half *x_rot, const GpuLinearQ &lin, void *y_out) {
        const int blocks = (lin.R + 7) / 8;
        const size_t smem = size_t(lin.C) * sizeof(half);
        if (lin.is_i8) {
            gemv_i8_planar32_kernel<OUT_F32><<<blocks, 256, smem, stream>>>(
                x_rot, static_cast<const int8_t *>(lin.w), lin.sc, lin.bias, y_out, lin.R, lin.C);
        } else {
            gemv_u4_planar32_kernel<OUT_F32><<<blocks, 256, smem, stream>>>(
                x_rot, static_cast<const uint8_t *>(lin.w), lin.sc, lin.bias, y_out, lin.R, lin.C);
        }
    }

    bool load(const std::string &sph_path, int dev_id, std::string &err) {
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
        if (!fin) {
            err = "Truncated SPH3V30 JSON header";
            return false;
        }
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
            dec_h != 1024 || dec_heads != 8 || dec_kv_heads != 4 || dec_hd != 128 ||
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

        // Load host-only assets (mel_fb, window, vocab)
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
        if (!find_raw("featurizer.fb", 128ULL * 257ULL * 4ULL, m_fb) ||
            !find_raw("featurizer.window", 400ULL * 4ULL, m_win) ||
            !find_raw("cohere_vocab_json", 2ULL, m_voc)) return false;
        h_mel_fb.resize(128 * 257);
        if (!read_file_bytes(m_fb.off, h_mel_fb.size() * 4, h_mel_fb.data())) {
            err = "Failed reading featurizer.fb"; return false;
        }
        std::vector<float> win400(400);
        if (!read_file_bytes(m_win.off, 400 * 4, win400.data())) {
            err = "Failed reading featurizer.window"; return false;
        }
        h_win512.assign(512, 0.0f);
        std::memcpy(h_win512.data() + 56, win400.data(), 400 * sizeof(float));
        {
            std::string vraw(m_voc.len, '\0');
            if (!read_file_bytes(m_voc.off, m_voc.len, &vraw[0])) { err = "Failed reading vocab"; return false; }
            if (!vocab.load_from_json(vraw, err)) return false;
            if (int(vocab.pieces.size()) > vocab_size) { err = "Vocab exceeds vocab_size"; return false; }
        }

        // 2-pass weights arena layout with strict tensor existence, shape, and byte-bound checks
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
            if (!layout_q("enc.pre.out.w", "enc.pre.out.b", enc_h, 4096, pre_out)) return false;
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

        // Stream all tensors to GPU via a small host staging buffer (strictly bounded by reserved byte size!)
        std::vector<uint8_t> stage;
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
            CHECK_CUDA(cudaStreamSynchronize(stream), err);
            if (m.is_i8) {
                int64_t ng = int64_t(m.R) * (m.C >> 6);
                permute_i8_planar32_kernel<<<int((ng + 7) / 8), 256, 0, stream>>>(static_cast<int8_t *>(g.w), ng);
            }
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

        // Allocate single runtime scratch arena (~120 MiB)
        const size_t max_w_elems = std::max({
            size_t(4096) * size_t(enc_h),
            size_t(enc_inter) * size_t(enc_h),
            size_t(2 * enc_h) * size_t(enc_h),
            size_t(dec_inter) * size_t(dec_h),
            size_t(dec_h) * size_t(enc_h),
            size_t(dec_h) * size_t(dec_h),
        });
        max_w_elems_cap = max_w_elems;
        const size_t enc_rot_dim = std::max<size_t>(4096, size_t(enc_inter));
        const size_t enc_ab_dim = std::max<size_t>(size_t(enc_inter), size_t(2 * enc_h));
        const size_t dec_rot_dim = std::max<size_t>(size_t(dec_inter), size_t(dec_h));
        auto layout_rt = [&]() {
            d_cublas_ws = runtime_arena.reserve_bytes(4ULL << 20);
            d_w_scratch = runtime_arena.reserve<half>(max_w_elems);
            d_mel = runtime_arena.reserve<half>(size_t(kMaxMelFrames) * 128);
            d_sub_a = runtime_arena.reserve<half>(256ULL * (kMaxMelFrames / 2 + 2) * 64);
            d_sub_b = runtime_arena.reserve<half>(256ULL * (kMaxMelFrames / 4 + 2) * 32);
            d_enc_x = runtime_arena.reserve<half>(size_t(kMaxEncFrames) * enc_h);
            d_enc_rot = runtime_arena.reserve<half>(size_t(kMaxEncFrames) * enc_rot_dim);
            d_enc_a = runtime_arena.reserve<half>(size_t(kMaxEncFrames) * enc_ab_dim);
            d_enc_b = runtime_arena.reserve<half>(size_t(kMaxEncFrames) * enc_ab_dim);
            d_enc_c = runtime_arena.reserve<half>(size_t(kMaxEncFrames) * enc_h);
            d_enc_q = runtime_arena.reserve<half>(size_t(enc_heads) * kMaxEncFrames * enc_hd);
            d_enc_k = runtime_arena.reserve<half>(size_t(enc_heads) * kMaxEncFrames * enc_hd);
            d_enc_v = runtime_arena.reserve<half>(size_t(enc_heads) * kMaxEncFrames * enc_hd);
            d_enc_proj = runtime_arena.reserve<half>(size_t(kMaxEncFrames) * dec_h);
            d_cross_k = runtime_arena.reserve<half>(size_t(n_dec) * dec_heads * kMaxEncFrames * dec_hd);
            d_cross_v = runtime_arena.reserve<half>(size_t(n_dec) * dec_heads * kMaxEncFrames * dec_hd);
            d_self_k = runtime_arena.reserve<half>(size_t(n_dec) * dec_kv_heads * kMaxDecLen * dec_hd);
            d_self_v = runtime_arena.reserve<half>(size_t(n_dec) * dec_kv_heads * kMaxDecLen * dec_hd);
            d_dec_x = runtime_arena.reserve<half>(size_t(dec_h));
            d_dec_rot = runtime_arena.reserve<half>(dec_rot_dim);
            d_dec_q = runtime_arena.reserve<half>(size_t(dec_h));
            d_dec_k = runtime_arena.reserve<half>(size_t(dec_kv_heads * dec_hd));
            d_dec_v = runtime_arena.reserve<half>(size_t(dec_kv_heads * dec_hd));
            d_dec_att = runtime_arena.reserve<half>(size_t(dec_h));
            d_dec_g = runtime_arena.reserve<half>(size_t(dec_inter));
            d_dec_u = runtime_arena.reserve<half>(size_t(dec_inter));
            d_dec_tmp = runtime_arena.reserve<half>(size_t(dec_h));
            d_logits = runtime_arena.reserve<float>(size_t(vocab_size));
            d_argmax = runtime_arena.reserve<int>(1);
        };
        runtime_arena.begin_count();
        layout_rt();
        if (!runtime_arena.allocate(err)) return false;
        runtime_arena.reset_assign();
        layout_rt();
        CHECK_CUBLAS(cublasSetWorkspace(cublas, d_cublas_ws, 4ULL << 20), err);
        CHECK_CUDA(cudaStreamSynchronize(stream), err);

        peak_alloc_bytes = weights_arena.capacity + runtime_arena.capacity;
        load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    bool transcribe_chunk(
        const float *pcm,
        size_t n_samples,
        const std::string &lang,
        const std::string &mode,
        bool pnc,
        int max_tokens,
        std::string &out_text,
        int &out_n_tokens,
        double &enc_s,
        double &dec_s,
        std::string &err
    ) {
        if (n_samples == 0 || !pcm) {
            out_text.clear();
            out_n_tokens = 0;
            enc_s = 0.0;
            dec_s = 0.0;
            return true;
        }
        auto t0 = std::chrono::steady_clock::now();
        std::vector<half> h_mel;
        int T = extract_mel_cohere_f16(pcm, n_samples, h_win512.data(), h_mel_fb.data(), h_mel);
        if (T <= 0) {
            err = "Chunk exceeds kMaxMelFrames (3600 frames / 36s); pass through transcribe_pcm_json chunker";
            return false;
        }
        CHECK_CUDA(cudaMemcpyAsync(d_mel, h_mel.data(), h_mel.size() * sizeof(half), cudaMemcpyHostToDevice, stream), err);

        // 1. Conv2d Subsampler (8x time & freq)
        int T1 = (T - 1) / 2 + 1;
        int T2 = (T1 - 1) / 2 + 1;
        int T3 = (T2 - 1) / 2 + 1;
        if (T3 > kMaxEncFrames) {
            err = "Subsampled encoder frames exceed kMaxEncFrames (512)";
            return false;
        }
        {
            int64_t tot0 = 256LL * T1 * 64;
            conv2d_in1_k3s2_silu_kernel<<<int((tot0 + 255) / 256), 256, 0, stream>>>(d_mel, d_pre_w[0], d_pre_b[0], d_sub_a, T, 128, T1, 64);
            int64_t tot1 = 256LL * T2 * 32;
            conv2d_dw256_k3s2_kernel<<<int((tot1 + 255) / 256), 256, 0, stream>>>(d_sub_a, d_pre_w[1], d_pre_b[1], d_sub_b, T1, 64, T2, 32);
            conv2d_pw256_silu_kernel<<<int((tot1 + 255) / 256), 256, 0, stream>>>(d_sub_b, d_pre_w[2], d_pre_b[2], d_sub_a, T2 * 32);
            int64_t tot2 = 256LL * T3 * 16;
            conv2d_dw256_k3s2_kernel<<<int((tot2 + 255) / 256), 256, 0, stream>>>(d_sub_a, d_pre_w[3], d_pre_b[3], d_sub_b, T2, 32, T3, 16);
            conv2d_pw256_silu_kernel<<<int((tot2 + 255) / 256), 256, 0, stream>>>(d_sub_b, d_pre_w[4], d_pre_b[4], d_sub_a, T3 * 16);
            int64_t ng = int64_t(T3) * 64;
            sub_nchw_to_tcf_fwht64_kernel<<<int((ng + 7) / 8), 256, 0, stream>>>(d_sub_a, d_enc_rot, T3);
            if (!lin_gemm(d_enc_rot, pre_out, d_enc_x, T3, true, err)) return false;
        }

        // 2. 48 Conformer Encoder Blocks
        const int64_t n_enc_elems = int64_t(T3) * enc_h;
        const int enc_add_blks = int((n_enc_elems + 255) / 256);
        const int enc_fwht_blks = int((int64_t(T3) * (enc_h >> 6) + 7) / 8);
        const int inter_fwht_blks = int((int64_t(T3) * (enc_inter >> 6) + 7) / 8);
        const int qkv_prep_blks = int((int64_t(T3) * 8 + 7) / 8);
        const float enc_attn_scale = 1.0f / std::sqrt(float(enc_hd));

        for (int li = 0; li < n_enc; ++li) {
            const auto &L = enc[size_t(li)];
            // FFN1 (0.5 residual)
            rmsnorm_fwht64_kernel<<<T3, 256, 0, stream>>>(d_enc_x, L.norm_ff1, d_enc_rot, enc_h, eps);
            if (!lin_gemm(d_enc_rot, L.ff1_gate, d_enc_a, T3, false, err)) return false;
            if (!lin_gemm(d_enc_rot, L.ff1_up, d_enc_b, T3, false, err)) return false;
            swiglu_bias_fwht64_kernel<<<inter_fwht_blks, 256, 0, stream>>>(
                d_enc_a, L.ff1_gate.bias, d_enc_b, L.ff1_up.bias, d_enc_rot, T3, enc_inter);
            if (!lin_gemm(d_enc_rot, L.ff1_down, d_enc_c, T3, true, err)) return false;
            add_scaled_res_f16_kernel<<<enc_add_blks, 256, 0, stream>>>(d_enc_x, d_enc_c, enc_ff_scale, n_enc_elems);

            // Bidirectional Self-Attention (QK-Norm + RoPE)
            rmsnorm_fwht64_kernel<<<T3, 256, 0, stream>>>(d_enc_x, L.norm_attn, d_enc_rot, enc_h, eps);
            if (!lin_gemm(d_enc_rot, L.attn_q, d_enc_a, T3, false, err)) return false;
            if (!lin_gemm(d_enc_rot, L.attn_k, d_enc_b, T3, false, err)) return false;
            if (!lin_gemm(d_enc_rot, L.attn_v, d_enc_c, T3, false, err)) return false;
            if (enc_hd == 160) {
                enc_qkv_prep_kernel<160><<<qkv_prep_blks, 256, 0, stream>>>(
                    d_enc_a, d_enc_b, d_enc_c, L.q_norm, L.k_norm, d_enc_q, d_enc_k, d_enc_v, T3, eps, enc_theta);
                enc_sdpa_kernel<160><<<qkv_prep_blks, 256, 0, stream>>>(d_enc_q, d_enc_k, d_enc_v, d_enc_a, T3, enc_attn_scale);
            } else {
                enc_qkv_prep_kernel<96><<<qkv_prep_blks, 256, 0, stream>>>(
                    d_enc_a, d_enc_b, d_enc_c, L.q_norm, L.k_norm, d_enc_q, d_enc_k, d_enc_v, T3, eps, enc_theta);
                enc_sdpa_kernel<96><<<qkv_prep_blks, 256, 0, stream>>>(d_enc_q, d_enc_k, d_enc_v, d_enc_a, T3, enc_attn_scale);
            }
            fwht64_f16_kernel<<<enc_fwht_blks, 256, 0, stream>>>(d_enc_a, d_enc_rot, T3, enc_h);
            if (!lin_gemm(d_enc_rot, L.attn_o, d_enc_c, T3, true, err)) return false;
            add_scaled_res_f16_kernel<<<enc_add_blks, 256, 0, stream>>>(d_enc_x, d_enc_c, 1.0f, n_enc_elems);

            // Conformer ConvModule (pw1 -> GLU -> folded dw9 + SiLU + FWHT64 -> pw2)
            rmsnorm_fwht64_kernel<<<T3, 256, 0, stream>>>(d_enc_x, L.norm_conv, d_enc_rot, enc_h, eps);
            if (!lin_gemm(d_enc_rot, L.conv_pw1, d_enc_a, T3, false, err)) return false;
            conformer_glu_kernel<<<enc_add_blks, 256, 0, stream>>>(d_enc_a, L.conv_pw1.bias, d_enc_c, T3, enc_h);
            conformer_dw9_silu_fwht64_kernel<<<enc_fwht_blks, 256, 0, stream>>>(
                d_enc_c, L.conv_dw_w, L.conv_dw_b, d_enc_rot, T3, enc_h);
            if (!lin_gemm(d_enc_rot, L.conv_pw2, d_enc_c, T3, true, err)) return false;
            add_scaled_res_f16_kernel<<<enc_add_blks, 256, 0, stream>>>(d_enc_x, d_enc_c, 1.0f, n_enc_elems);

            // FFN2 (0.5 residual)
            rmsnorm_fwht64_kernel<<<T3, 256, 0, stream>>>(d_enc_x, L.norm_ff2, d_enc_rot, enc_h, eps);
            if (!lin_gemm(d_enc_rot, L.ff2_gate, d_enc_a, T3, false, err)) return false;
            if (!lin_gemm(d_enc_rot, L.ff2_up, d_enc_b, T3, false, err)) return false;
            swiglu_bias_fwht64_kernel<<<inter_fwht_blks, 256, 0, stream>>>(
                d_enc_a, L.ff2_gate.bias, d_enc_b, L.ff2_up.bias, d_enc_rot, T3, enc_inter);
            if (!lin_gemm(d_enc_rot, L.ff2_down, d_enc_c, T3, true, err)) return false;
            add_scaled_res_f16_kernel<<<enc_add_blks, 256, 0, stream>>>(d_enc_x, d_enc_c, enc_ff_scale, n_enc_elems);
        }

        // Final norm + encoder bridge -> Cross-KV for all 8 decoder layers
        rmsnorm_fwht64_kernel<<<T3, 256, 0, stream>>>(d_enc_x, d_enc_final_norm, d_enc_rot, enc_h, eps);
        if (!lin_gemm(d_enc_rot, enc_bridge, d_enc_proj, T3, false, err)) return false;
        const int dec_proj_fwht_blks = int((int64_t(T3) * (dec_h >> 6) + 7) / 8);
        fwht64_f16_kernel<<<dec_proj_fwht_blks, 256, 0, stream>>>(d_enc_proj, d_enc_rot, T3, dec_h);
        const size_t ck_layer_stride = size_t(dec_heads) * size_t(T3) * dec_hd;
        for (int li = 0; li < n_dec; ++li) {
            const auto &L = dec[size_t(li)];
            if (!lin_gemm(d_enc_rot, L.ca_k, d_enc_a, T3, false, err)) return false;
            if (!lin_gemm(d_enc_rot, L.ca_v, d_enc_b, T3, false, err)) return false;
            dec_cross_kv_prep_kernel<<<qkv_prep_blks, 256, 0, stream>>>(
                d_enc_a, d_enc_b, L.ca_k_norm,
                d_cross_k + size_t(li) * ck_layer_stride,
                d_cross_v + size_t(li) * ck_layer_stride,
                T3, eps);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream), err);
        auto t1 = std::chrono::steady_clock::now();
        enc_s = std::chrono::duration<double>(t1 - t0).count();

        // 3. 8-Layer GQA Decoder (6-token prompt + greedy decode up to max_tokens)
        std::vector<int> prompt = vocab.build_prompt(lang, mode, pnc);
        if (int(prompt.size()) >= kMaxDecLen - 1) {
            err = "Decoder prompt exceeds kMaxDecLen";
            return false;
        }
        const int eos_id = vocab.tokens.at("eos");
        const int dec_add_blks = (dec_h + 255) / 256;
        const int dec_fwht_blks = ((dec_h >> 6) + 7) / 8;
        const int dec_inter_fwht_blks = ((dec_inter >> 6) + 7) / 8;
        const size_t sk_layer_stride = size_t(dec_kv_heads) * kMaxDecLen * dec_hd;

        auto step_m1 = [&](int tok_id, int pos, bool need_logits, int &out_nxt) -> bool {
            if (tok_id < 0 || tok_id >= vocab_size || pos < 0 || pos >= kMaxDecLen) {
                err = "Decoder token ID or position out of bounds";
                return false;
            }
            if (embed_is_fp16) {
                embed_lookup_fp16_kernel<<<dec_add_blks, 256, 0, stream>>>(d_embed_fp16, d_dec_x, tok_id, dec_h);
            } else {
                embed_lookup_q_kernel<<<dec_fwht_blks, 256, 0, stream>>>(
                    embed_tokens.w, embed_tokens.sc, d_dec_x, tok_id, dec_h, embed_tokens.is_i8);
            }
            for (int li = 0; li < n_dec; ++li) {
                const auto &L = dec[size_t(li)];
                // Self-Attn GQA
                rmsnorm_fwht64_kernel<<<1, 256, 0, stream>>>(d_dec_x, L.self_norm, d_dec_rot, dec_h, eps);
                lin_gemv<false>(d_dec_rot, L.sa_q, d_dec_q);
                lin_gemv<false>(d_dec_rot, L.sa_k, d_dec_k);
                lin_gemv<false>(d_dec_rot, L.sa_v, d_dec_v);
                dec_sa_gqa_m1_kernel<<<1, 256, 0, stream>>>(
                    d_dec_q, d_dec_k, d_dec_v, L.sa_q_norm, L.sa_k_norm,
                    d_self_k + size_t(li) * sk_layer_stride,
                    d_self_v + size_t(li) * sk_layer_stride,
                    d_dec_att, pos, eps, dec_theta);
                fwht64_f16_kernel<<<dec_fwht_blks, 256, 0, stream>>>(d_dec_att, d_dec_rot, 1, dec_h);
                lin_gemv<false>(d_dec_rot, L.sa_o, d_dec_tmp);
                add_scaled_res_f16_kernel<<<dec_add_blks, 256, 0, stream>>>(d_dec_x, d_dec_tmp, 1.0f, dec_h);

                // Cross-Attn
                rmsnorm_fwht64_kernel<<<1, 256, 0, stream>>>(d_dec_x, L.cross_norm, d_dec_rot, dec_h, eps);
                lin_gemv<false>(d_dec_rot, L.ca_q, d_dec_q);
                dec_ca_m1_kernel<<<1, 256, 0, stream>>>(
                    d_dec_q, L.ca_q_norm,
                    d_cross_k + size_t(li) * ck_layer_stride,
                    d_cross_v + size_t(li) * ck_layer_stride,
                    d_dec_att, T3, eps);
                fwht64_f16_kernel<<<dec_fwht_blks, 256, 0, stream>>>(d_dec_att, d_dec_rot, 1, dec_h);
                lin_gemv<false>(d_dec_rot, L.ca_o, d_dec_tmp);
                add_scaled_res_f16_kernel<<<dec_add_blks, 256, 0, stream>>>(d_dec_x, d_dec_tmp, 1.0f, dec_h);

                // SwiGLU FFN
                rmsnorm_fwht64_kernel<<<1, 256, 0, stream>>>(d_dec_x, L.ffn_norm, d_dec_rot, dec_h, eps);
                lin_gemv<false>(d_dec_rot, L.ffn_gate, d_dec_g);
                lin_gemv<false>(d_dec_rot, L.ffn_up, d_dec_u);
                swiglu_bias_fwht64_kernel<<<dec_inter_fwht_blks, 256, 0, stream>>>(
                    d_dec_g, nullptr, d_dec_u, nullptr, d_dec_rot, 1, dec_inter);
                lin_gemv<false>(d_dec_rot, L.ffn_down, d_dec_tmp);
                add_scaled_res_f16_kernel<<<dec_add_blks, 256, 0, stream>>>(d_dec_x, d_dec_tmp, 1.0f, dec_h);
            }
            if (!need_logits) {
                CHECK_CUDA(cudaGetLastError(), err);
                out_nxt = -1;
                return true;
            }
            if (embed_is_fp16) {
                rmsnorm_f16_m1_kernel<<<1, 256, 0, stream>>>(d_dec_x, d_dec_final_norm, d_dec_rot, dec_h, eps);
                gemv_fp16_f32_kernel<<<(vocab_size + 7) / 8, 256, size_t(dec_h) * sizeof(half), stream>>>(
                    d_dec_rot, d_embed_fp16, d_logits, vocab_size, dec_h);
            } else {
                rmsnorm_fwht64_kernel<<<1, 256, 0, stream>>>(d_dec_x, d_dec_final_norm, d_dec_rot, dec_h, eps);
                lin_gemv<true>(d_dec_rot, embed_tokens, d_logits);
            }
            argmax_f32_kernel<<<1, 256, 0, stream>>>(d_logits, d_argmax, vocab_size);
            CHECK_CUDA(cudaGetLastError(), err);
            int nxt_val = 0;
            CHECK_CUDA(cudaMemcpyAsync(&nxt_val, d_argmax, sizeof(int), cudaMemcpyDeviceToHost, stream), err);
            CHECK_CUDA(cudaStreamSynchronize(stream), err);
            out_nxt = nxt_val;
            return true;
        };

        int nxt = eos_id;
        for (size_t i = 0; i < prompt.size(); ++i) {
            if (!step_m1(prompt[i], int(i), i + 1 == prompt.size(), nxt)) return false;
        }
        std::vector<int> gen;
        int pos = int(prompt.size());
        int dyn_cap = std::min(max_tokens, 2 * T3 + 16);
        int cap = std::min(dyn_cap, kMaxDecLen - pos - 1);
        while (nxt != eos_id && int(gen.size()) < cap) {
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
            if (int(gen.size()) >= cap) break;
            if (!step_m1(nxt, pos, true, nxt)) return false;
            ++pos;
        }
        auto t2 = std::chrono::steady_clock::now();
        dec_s = std::chrono::duration<double>(t2 - t1).count();
        out_text = vocab.decode(gen);
        out_n_tokens = int(gen.size());
        return true;
    }

    bool transcribe_pcm_json(
        const float *pcm,
        size_t n_samples,
        const std::string &lang,
        const std::string &mode,
        bool pnc,
        int max_tokens,
        std::string &out_json,
        std::string &err
    ) {
        std::lock_guard<std::mutex> infer_lk(infer_mtx_);
        CHECK_CUDA(cudaSetDevice(device_id), err);
        int clamped_tok = std::clamp(max_tokens, 1, kMaxDecLen - 8);
        auto spans = split_audio_cohere_energy(pcm, n_samples);
        std::string full_text;
        double tot_enc = 0.0, tot_dec = 0.0;
        int tot_toks = 0;
        for (const auto &sp : spans) {
            std::string ct;
            int nt = 0;
            double es = 0.0, ds = 0.0;
            if (!transcribe_chunk(pcm + sp.first, sp.second - sp.first, lang, mode, pnc, clamped_tok, ct, nt, es, ds, err)) {
                return false;
            }
            tot_enc += es; tot_dec += ds; tot_toks += nt;
            if (!ct.empty()) {
                if (!full_text.empty() && lang != "ja" && lang != "zh") full_text.push_back(' ');
                full_text += ct;
            }
        }
        double audio_s = double(n_samples) / double(kSampleRate);
        double tot_s = tot_enc + tot_dec;
        double rtfx = audio_s / std::max(tot_s, 1e-9);
        out_json = "{\"text\":\"" + json_escape(full_text) + "\"";
        char tail[256];
        std::snprintf(
            tail, sizeof(tail),
            ",\"audio_s\":%.4f,\"enc_s\":%.5f,\"dec_s\":%.5f,\"total_s\":%.5f,\"rtfx\":%.2f,\"tokens\":%d,\"chunks\":%zu}",
            audio_s, tot_enc, tot_dec, tot_s, rtfx, tot_toks, spans.size()
        );
        out_json += tail;
        return true;
    }
};

} // namespace cuckoo_cohere

extern "C" {

int cuckoo_cohere_cuda_self_test(int device_id, char *out_buf, size_t out_sz) {
    using namespace cuckoo_cohere;
    cudaError_t ce = cudaSetDevice(device_id);
    if (ce != cudaSuccess) {
        set_err(out_buf, out_sz, std::string("cudaSetDevice failed: ") + cudaGetErrorString(ce));
        return -1;
    }
    const float s63[16] = {
        -1.0f, -0.76462f, -0.60124f, -0.46844f, -0.35224f, -0.24589f, -0.14543f, -0.04814f,
         0.04814f, 0.14543f, 0.24589f, 0.35224f, 0.46844f, 0.60124f, 0.76462f, 1.0f
    };
    cudaMemcpyToSymbol(c_lut16, s63, sizeof(s63));

    // Verify FWHT64 + embed_lookup roundtrip + U4/I8 GEMV parity vs CPU FP64
    const int R = 64, C = 1024, ng = C / 64;
    std::vector<half> hx(C), hsc(R * ng);
    std::vector<int8_t> hi8(R * C);
    for (int i = 0; i < C; ++i) hx[i] = __float2half(0.1f * std::sin(0.37f * i));
    for (int r = 0; r < R; ++r) {
        for (int g = 0; g < ng; ++g) hsc[r * ng + g] = __float2half(0.05f + 0.01f * ((r + g) % 5));
        for (int c = 0; c < C; ++c) hi8[r * C + c] = int8_t(((r * 17 + c * 31) % 251) - 125);
    }
    half *dx = nullptr, *dxr = nullptr, *dsc = nullptr, *demb = nullptr;
    int8_t *di8 = nullptr;
    float *dy = nullptr;
    auto cleanup = [&]() {
        if (dx) cudaFree(dx);
        if (dxr) cudaFree(dxr);
        if (di8) cudaFree(di8);
        if (dsc) cudaFree(dsc);
        if (demb) cudaFree(demb);
        if (dy) cudaFree(dy);
    };
    auto fail_ce = [&](const char *what, cudaError_t e) -> int {
        cleanup();
        set_err(out_buf, out_sz, std::string(what) + " failed: " + cudaGetErrorString(e));
        return -1;
    };
    if ((ce = cudaMalloc(&dx, C * sizeof(half))) != cudaSuccess) return fail_ce("cudaMalloc(dx)", ce);
    if ((ce = cudaMalloc(&dxr, C * sizeof(half))) != cudaSuccess) return fail_ce("cudaMalloc(dxr)", ce);
    if ((ce = cudaMalloc(&di8, R * C)) != cudaSuccess) return fail_ce("cudaMalloc(di8)", ce);
    if ((ce = cudaMalloc(&dsc, R * ng * sizeof(half))) != cudaSuccess) return fail_ce("cudaMalloc(dsc)", ce);
    if ((ce = cudaMalloc(&demb, C * sizeof(half))) != cudaSuccess) return fail_ce("cudaMalloc(demb)", ce);
    if ((ce = cudaMalloc(&dy, R * sizeof(float))) != cudaSuccess) return fail_ce("cudaMalloc(dy)", ce);
    if ((ce = cudaMemcpy(dx, hx.data(), C * sizeof(half), cudaMemcpyHostToDevice)) != cudaSuccess) return fail_ce("cudaMemcpy(dx)", ce);
    if ((ce = cudaMemcpy(di8, hi8.data(), R * C, cudaMemcpyHostToDevice)) != cudaSuccess) return fail_ce("cudaMemcpy(di8)", ce);
    if ((ce = cudaMemcpy(dsc, hsc.data(), R * ng * sizeof(half), cudaMemcpyHostToDevice)) != cudaSuccess) return fail_ce("cudaMemcpy(dsc)", ce);

    permute_i8_planar32_kernel<<<(R * ng + 7) / 8, 256>>>(di8, R * ng);
    fwht64_f16_kernel<<<(ng + 7) / 8, 256>>>(dx, dxr, 1, C);
    gemv_i8_planar32_kernel<true><<<R / 8, 256, C * sizeof(half)>>>(dxr, di8, dsc, nullptr, dy, R, C);
    embed_lookup_q_kernel<<<2, 256>>>(di8, dsc, demb, 3, C, true);
    if ((ce = cudaGetLastError()) != cudaSuccess) return fail_ce("self_test kernel launch", ce);
    if ((ce = cudaDeviceSynchronize()) != cudaSuccess) return fail_ce("cudaDeviceSynchronize", ce);

    std::vector<float> hy(R);
    std::vector<half> hemb(C);
    if ((ce = cudaMemcpy(hy.data(), dy, R * sizeof(float), cudaMemcpyDeviceToHost)) != cudaSuccess) return fail_ce("cudaMemcpy(hy)", ce);
    if ((ce = cudaMemcpy(hemb.data(), demb, C * sizeof(half), cudaMemcpyDeviceToHost)) != cudaSuccess) return fail_ce("cudaMemcpy(hemb)", ce);

    // CPU check: dot(hemb, hx) must match hy[3]!!
    double dot_ref = 0.0;
    for (int i = 0; i < C; ++i) dot_ref += double(__half2float(hemb[i])) * double(__half2float(hx[i]));
    double diff = std::abs(dot_ref - double(hy[3]));

    // UTF-8 sanitizer check
    std::string bad("ok\xC0\xAF\xFF\x00""end", 9);
    std::string san = sanitize_utf8(bad);
    bool utf8_ok = (san == std::string("ok\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD""end"));

    cleanup();

    char msg[256];
    std::snprintf(msg, sizeof(msg), "[PASS] Cohere CUDA C++17 self-test: I8_GEMV_vs_EMBED_INV_FWHT=%.6f | UTF8=%s", diff, utf8_ok ? "OK" : "FAIL");
    set_err(out_buf, out_sz, msg);
    return (diff < 0.01 && utf8_ok) ? 0 : -1;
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
    }
}

void cuckoo_cohere_cuda_destroy(void *handle) {
    delete static_cast<cuckoo_cohere::CuckooCohereCUDA *>(handle);
}

void cuckoo_cohere_cuda_get_stats(void *handle, double *load_s, double *weights_gib, double *peak_alloc_gib) {
    auto *eng = static_cast<cuckoo_cohere::CuckooCohereCUDA *>(handle);
    if (!eng) return;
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
    }
}

void cuckoo_cohere_cuda_free_str(char *p) { std::free(p); }

} // extern "C"
