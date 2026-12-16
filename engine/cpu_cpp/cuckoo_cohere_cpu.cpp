/*
 * cuckoo_cohere_cpu.cpp - High-Throughput Zero-GPU C++17 SIMD Runtime for Cohere Transcribe 2.0 Cuckoo (SPH3V30 v3)
 * =================================================================================================================
 * Runs CohereLabs/cohere-transcribe-2.0 (2.15B) and cohere-transcribe-2.0-nano (456M) from a single .sph file
 * on pure CPU (x86_64 AVX2+FMA+F16C or ARM64 NEON+SDOT), zero Python / PyTorch / ONNX / external libraries required.
 *
 * Key architecture:
 *   - Hybrid spin-barrier ThreadPool (zero OpenMP dependency, microsecond barrier wakeup)
 *   - 1-cycle register LUT16 unpack (AVX2 vpshufb / ARM64 vqtbl1q_s8) + INT8xINT8 SIMD MAC
 *     (AVX2 vpmaddubsw 32 MAC/cycle, ARM64 vdotq_s32 SDOT) with L1-resident KB=32 (2048-col) 4x4 register tiling
 *   - Shared activation Q8 quantization across sibling projections (gate+up, Q+K+V, multi-layer cross-K/V)
 *   - Vectorized <1 ULP polynomial expf (simd_exp256_f32 / simd_exp128_f32) across SwiGLU, GLU, SiLU, and Softmax
 *   - Full SIMD Q@K^T & probs@V attention kernels + fused parallel RMSNorm+FWHT64 & planar DepthwiseConv9+SiLU+FWHT64
 *
 * Build:
 *   macOS ARM64: clang++ -O3 -std=c++17 -mcpu=apple-m1 cuckoo_cohere_cpu.cpp -o cuckoo_cohere -pthread
 *   Linux x86:   g++ -O3 -std=c++17 -mavx2 -mfma -mf16c cuckoo_cohere_cpu.cpp -o cuckoo_cohere -pthread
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
#include <exception>
#include <fstream>
#include <functional>
#include <clocale>
#include <limits>
#include <locale>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#define CUCKOO_SIMD_AVX2 1
#elif defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define CUCKOO_SIMD_NEON 1
#endif

namespace cuckoo_cpu {

static constexpr int kSampleRate = 16000;
static constexpr float kDefaultDither = 1e-5f;
static constexpr float kPreemphasis = 0.97f;
static constexpr float kLogZeroGuard = 5.960464477539063e-8f;
static constexpr float kMelNormEps = 1e-5f;
static constexpr float kInv127 = 1.0f / 127.0f;
static constexpr float kInv127Sq = (1.0f / 127.0f) * (1.0f / 127.0f);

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
            p = q; out.num = val; out.type = JsonVal::J_NUM; return true;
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
        pieces.clear();
        special_ids.clear();
        tokens.clear();
        languages.clear();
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
// FP16 conversion + Low-Latency Spin-Barrier ThreadPool + <1 ULP SIMD Math
// =================================================================================================
static inline float f16_to_f32(uint16_t h) {
#if defined(CUCKOO_SIMD_AVX2) && (defined(__F16C__) || defined(_MSC_VER))
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(h))));
#elif defined(__aarch64__) && (defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC) || defined(__APPLE__) || defined(__ARM_FP16_FORMAT_IEEE))
    __fp16 hv;
    std::memcpy(&hv, &h, sizeof(hv));
    return float(hv);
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

static inline void cpu_relax_hint() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif (defined(__aarch64__) || defined(__arm64__)) && (defined(__GNUC__) || defined(__clang__))
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

[[maybe_unused]] static inline void prefetch_l1(const void *p) {
#if defined(CUCKOO_SIMD_AVX2)
    _mm_prefetch(reinterpret_cast<const char *>(p), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void)p;
#endif
}

// Low-latency hybrid spin-barrier thread pool (avoids thousands of futex syscalls per utterance)
class HybridThreadPool {
    std::vector<std::thread> workers_;
    std::mutex call_mtx_;
    std::mutex mu_;
    std::mutex exc_mtx_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> pending_{0};
    std::atomic<int> sleeping_{0};
    const std::function<void(int, int)> *cur_fn_ = nullptr;
    std::exception_ptr worker_exc_ = nullptr;
    int cur_total_ = 0;
    int cur_active_ = 1;

    void ensure(int n_workers) {
        if (int(workers_.size()) >= n_workers) return;
        const uint64_t init_gen = gen_.load(std::memory_order_acquire);
        int start_id = int(workers_.size()) + 1;
        for (int tid = start_id; tid <= n_workers; ++tid) {
            workers_.emplace_back([this, tid, init_gen]() {
                uint64_t seen = init_gen;
                for (;;) {
                    uint64_t g = gen_.load(std::memory_order_acquire);
                    if (g == seen) {
                        int sp = 0;
                        while ((g = gen_.load(std::memory_order_acquire)) == seen && sp < 65536) {
                            cpu_relax_hint();
                            ++sp;
                        }
                        if (g == seen) {
                            sleeping_.fetch_add(1, std::memory_order_seq_cst);
                            std::unique_lock<std::mutex> lk(mu_);
                            cv_.wait(lk, [&]() {
                                return stop_.load(std::memory_order_acquire) ||
                                       gen_.load(std::memory_order_seq_cst) != seen;
                            });
                            lk.unlock();
                            sleeping_.fetch_sub(1, std::memory_order_acq_rel);
                            g = gen_.load(std::memory_order_acquire);
                        }
                    }
                    if (stop_.load(std::memory_order_acquire)) return;
                    seen = g;
                    int act = cur_active_;
                    int tot = cur_total_;
                    const auto *fn = cur_fn_;
                    if (tid < act && fn) {
                        int c0 = int((int64_t(tot) * tid) / act);
                        int c1 = int((int64_t(tot) * (tid + 1)) / act);
                        if (c0 < c1) {
                            try {
                                (*fn)(c0, c1);
                            } catch (...) {
                                std::lock_guard<std::mutex> elk(exc_mtx_);
                                if (!worker_exc_) worker_exc_ = std::current_exception();
                            }
                        }
                    }
                    pending_.fetch_sub(1, std::memory_order_release);
                }
            });
        }
    }

public:
    ~HybridThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            gen_.fetch_add(1, std::memory_order_seq_cst);
        }
        cv_.notify_all();
        for (auto &th : workers_) if (th.joinable()) th.join();
    }

    void run(int total, int n_threads, const std::function<void(int, int)> &fn) {
        if (n_threads <= 1 || total <= 1) { fn(0, total); return; }
        std::lock_guard<std::mutex> clk(call_mtx_);
        int active = std::min(std::clamp(n_threads, 1, 256), total);
        if (active <= 1) { fn(0, total); return; }
        ensure(active - 1);
        const int n_all = int(workers_.size());
        cur_fn_ = &fn;
        cur_total_ = total;
        cur_active_ = active;
        worker_exc_ = nullptr;
        pending_.store(n_all, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        std::exception_ptr main_exc = nullptr;
        int c1 = int(int64_t(total) / active);
        if (0 < c1) {
            try {
                fn(0, c1);
            } catch (...) {
                main_exc = std::current_exception();
            }
        }
        int spins = 0;
        while (pending_.load(std::memory_order_acquire) > 0) {
            if (++spins < 8192) cpu_relax_hint();
            else std::this_thread::yield();
        }
        cur_fn_ = nullptr;
        if (main_exc) std::rethrow_exception(main_exc);
        if (worker_exc_) {
            std::exception_ptr ep = worker_exc_;
            worker_exc_ = nullptr;
            std::rethrow_exception(ep);
        }
    }
};

static HybridThreadPool &global_pool() {
    static HybridThreadPool pool;
    return pool;
}

static inline void parallel_for(int n, int n_threads, const std::function<void(int, int)> &fn) {
    if (n_threads <= 1 || n <= 1) { fn(0, n); return; }
    global_pool().run(n, n_threads, fn);
}

// Deterministic <1 ULP polynomial expf + SIMD AVX2 / NEON variants
static inline float fast_exp_f32(float x) {
    if (std::isnan(x)) return x;
    x = std::max(-88.0f, std::min(88.0f, x));
    float fx = std::rint(x * 1.44269504088896341f);
    float r = std::fmaf(-fx, 0.693145751953125f, x);
    r = std::fmaf(-fx, 1.428606765330187045e-6f, r);
    float p = 1.9875691500E-4f;
    p = std::fmaf(p, r, 1.3981999507E-3f);
    p = std::fmaf(p, r, 8.3334519073E-3f);
    p = std::fmaf(p, r, 4.1665795894E-2f);
    p = std::fmaf(p, r, 1.6666665459E-1f);
    p = std::fmaf(p, r, 5.0000001201E-1f);
    p = std::fmaf(p, r * r, r) + 1.0f;
    int32_t exp_i = std::clamp<int32_t>(int32_t(fx) + 0x7f, 0, 254);
    uint32_t bits = uint32_t(exp_i) << 23;
    float pow2n;
    std::memcpy(&pow2n, &bits, 4);
    return p * pow2n;
}

static inline float silu_f(float x) { return x / (1.0f + fast_exp_f32(-x)); }

#if defined(CUCKOO_SIMD_AVX2)
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, shuf);
    __m128 s1 = _mm_add_ss(s2, _mm_movehl_ps(shuf, s2));
    return _mm_cvtss_f32(s1);
}

static inline __m128i hadd4_epi32_avx2(__m256i p0, __m256i p1, __m256i p2, __m256i p3) {
    __m256i h01 = _mm256_hadd_epi32(p0, p1);
    __m256i h23 = _mm256_hadd_epi32(p2, p3);
    __m256i h0123 = _mm256_hadd_epi32(h01, h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
}

static inline __m256 simd_exp256_f32(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-88.0f)), _mm256_set1_ps(88.0f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693145751953125f), x);
    r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(1.428606765330187045e-6f), r);
    __m256 p = _mm256_set1_ps(1.9875691500E-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507E-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073E-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894E-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459E-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201E-1f));
    p = _mm256_add_ps(_mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r), _mm256_set1_ps(1.0f));
    __m256i emm0 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(0x7f)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(emm0));
}

static inline __m256 simd_silu256_f32(__m256 x) {
    __m256 denom = _mm256_add_ps(_mm256_set1_ps(1.0f), simd_exp256_f32(_mm256_sub_ps(_mm256_setzero_ps(), x)));
    return _mm256_div_ps(x, denom);
}
#elif defined(CUCKOO_SIMD_NEON)
static inline float32x4_t simd_exp128_f32(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-88.0f)), vdupq_n_f32(88.0f));
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
    float32x4_t r = vfmsq_f32(x, fx, vdupq_n_f32(0.693145751953125f));
    r = vfmsq_f32(r, fx, vdupq_n_f32(1.428606765330187045e-6f));
    float32x4_t p = vdupq_n_f32(1.9875691500E-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507E-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073E-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894E-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459E-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201E-1f), p, r);
    p = vaddq_f32(vfmaq_f32(r, p, vmulq_f32(r, r)), vdupq_n_f32(1.0f));
    int32x4_t emm0 = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(0x7f)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(emm0));
}

static inline float32x4_t simd_silu128_f32(float32x4_t x) {
    float32x4_t denom = vaddq_f32(vdupq_n_f32(1.0f), simd_exp128_f32(vnegq_f32(x)));
    return vdivq_f32(x, denom);
}

static inline int32x4_t neon_dot_s8(int32x4_t acc, int8x16_t a, int8x16_t b) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(acc, a, b);
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    int16x8_t p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    return vpadalq_s16(vpadalq_s16(acc, p0), p1);
#endif
}
#endif

// =================================================================================================
// SIMD Vector Primitives (FWHT-64, RMSNorm, Attention Dot/AXPY/Softmax)
// =================================================================================================
static inline void fwht64_inplace(float *v) {
    for (int i = 0; i < 64; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    for (int i = 0; i < 64; i += 4) {
        float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 1] = a1 + b1; v[i + 2] = a0 - b0; v[i + 3] = a1 - b1;
    }
#if defined(CUCKOO_SIMD_NEON)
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
#elif defined(CUCKOO_SIMD_AVX2)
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
                v[i + j] = a + b; v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i) v[i] *= 0.125f;
#endif
}

static inline void fwht64_rows(const float *x, float *y, int M, int D, int n_threads = 1) {
    const int ng_row = D >> 6;
    if (n_threads > 1 && M >= 16) {
        parallel_for(M, n_threads, [&](int m0, int m1) {
            std::memcpy(y + size_t(m0) * D, x + size_t(m0) * D, size_t(m1 - m0) * D * sizeof(float));
            for (int m = m0; m < m1; ++m) {
                float *ym = y + size_t(m) * D;
                for (int g = 0; g < ng_row; ++g) fwht64_inplace(ym + g * 64);
            }
        });
    } else {
        std::memcpy(y, x, size_t(M) * D * sizeof(float));
        int ng = M * ng_row;
        for (int g = 0; g < ng; ++g) fwht64_inplace(y + size_t(g) * 64);
    }
}

static inline void rmsnorm_row(const float *x, const float *w, float *y, int D, float eps) {
    if (D <= 0) return;
#if defined(CUCKOO_SIMD_AVX2)
    int i = 0;
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (; i + 16 <= D; i += 16) {
        __m256 v0 = _mm256_loadu_ps(x + i), v1 = _mm256_loadu_ps(x + i + 8);
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        s1 = _mm256_fmadd_ps(v1, v1, s1);
    }
    float sq = hsum256_ps(_mm256_add_ps(s0, s1));
    for (; i < D; ++i) sq += x[i] * x[i];
    float rstd = 1.0f / std::sqrt(sq / float(D) + eps);
    __m256 vr = _mm256_set1_ps(rstd);
    int j = 0;
    for (; j + 8 <= D; j += 8) {
        _mm256_storeu_ps(y + j, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + j), vr), _mm256_loadu_ps(w + j)));
    }
    for (; j < D; ++j) y[j] = x[j] * rstd * w[j];
#elif defined(CUCKOO_SIMD_NEON)
    int i = 0;
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= D; i += 8) {
        float32x4_t v0 = vld1q_f32(x + i), v1 = vld1q_f32(x + i + 4);
        s0 = vfmaq_f32(s0, v0, v0);
        s1 = vfmaq_f32(s1, v1, v1);
    }
    float sq = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < D; ++i) sq += x[i] * x[i];
    float rstd = 1.0f / std::sqrt(sq / float(D) + eps);
    float32x4_t vr = vdupq_n_f32(rstd);
    int j = 0;
    for (; j + 4 <= D; j += 4) {
        vst1q_f32(y + j, vmulq_f32(vmulq_f32(vld1q_f32(x + j), vr), vld1q_f32(w + j)));
    }
    for (; j < D; ++j) y[j] = x[j] * rstd * w[j];
#else
    double dsq = 0.0;
    for (int k = 0; k < D; ++k) dsq += double(x[k]) * double(x[k]);
    float rstd = 1.0f / std::sqrt(float(dsq / double(D)) + eps);
    for (int k = 0; k < D; ++k) y[k] = x[k] * rstd * w[k];
#endif
}

// Fused parallel RMSNorm + FWHT-64 (reads x once, writes rotated ur directly in L1 cache!)
static inline void rmsnorm_fwht64_rows(const float *x, const float *w, float *ur, int M, int D, float eps, int n_threads) {
    const int ng = D >> 6;
    parallel_for(M, (M >= 16) ? n_threads : 1, [&](int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            float *dst = ur + size_t(m) * D;
            rmsnorm_row(x + size_t(m) * D, w, dst, D, eps);
            for (int g = 0; g < ng; ++g) fwht64_inplace(dst + g * 64);
        }
    });
}

// Fast 4-accumulator SIMD FP32 dot product & AXPY for Attention Q@K^T, probs@V, and Mel filterbank
static inline float dot_f32_simd(const float *a, const float *b, int D) {
    int i = 0;
#if defined(CUCKOO_SIMD_AVX2)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (; i + 32 <= D; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  0), _mm256_loadu_ps(b + i +  0), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  8), _mm256_loadu_ps(b + i +  8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= D; i += 8) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    }
    float acc = hsum256_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < D; ++i) acc += a[i] * b[i];
    return acc;
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    for (; i + 16 <= D; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i +  0), vld1q_f32(b + i +  0));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i +  4), vld1q_f32(b + i +  4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i +  8), vld1q_f32(b + i +  8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= D; i += 4) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float acc = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < D; ++i) acc += a[i] * b[i];
    return acc;
#else
    float acc = 0.0f;
    for (; i < D; ++i) acc += a[i] * b[i];
    return acc;
#endif
}

static inline void axpy_f32_simd(float *dst, float alpha, const float *src, int D) {
    int i = 0;
#if defined(CUCKOO_SIMD_AVX2)
    __m256 va = _mm256_set1_ps(alpha);
    for (; i + 16 <= D; i += 16) {
        _mm256_storeu_ps(dst + i + 0, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i + 0), _mm256_loadu_ps(dst + i + 0)));
        _mm256_storeu_ps(dst + i + 8, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i + 8), _mm256_loadu_ps(dst + i + 8)));
    }
    for (; i + 8 <= D; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
    }
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t va = vdupq_n_f32(alpha);
    for (; i + 8 <= D; i += 8) {
        vst1q_f32(dst + i + 0, vfmaq_f32(vld1q_f32(dst + i + 0), va, vld1q_f32(src + i + 0)));
        vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), va, vld1q_f32(src + i + 4)));
    }
    for (; i + 4 <= D; i += 4) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), va, vld1q_f32(src + i)));
    }
#endif
    for (; i < D; ++i) dst[i] += alpha * src[i];
}

static inline float softmax_exp_sum_simd(float *sc, int len, float mx) {
    int i = 0;
    float sm = 0.0f;
#if defined(CUCKOO_SIMD_AVX2)
    __m256 vmx = _mm256_set1_ps(mx);
    __m256 vs = _mm256_setzero_ps();
    for (; i + 8 <= len; i += 8) {
        __m256 e = simd_exp256_f32(_mm256_sub_ps(_mm256_loadu_ps(sc + i), vmx));
        _mm256_storeu_ps(sc + i, e);
        vs = _mm256_add_ps(vs, e);
    }
    sm = hsum256_ps(vs);
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t vmx = vdupq_n_f32(mx);
    float32x4_t vs = vdupq_n_f32(0.0f);
    for (; i + 4 <= len; i += 4) {
        float32x4_t e = simd_exp128_f32(vsubq_f32(vld1q_f32(sc + i), vmx));
        vst1q_f32(sc + i, e);
        vs = vaddq_f32(vs, e);
    }
    sm = vaddvq_f32(vs);
#endif
    for (; i < len; ++i) {
        float e = fast_exp_f32(sc[i] - mx);
        sc[i] = e;
        sm += e;
    }
    return sm;
}

// =================================================================================================
// Compact Q8 Activation Quantizers + L1-Blocked Q4xQ8 / Q8xQ8 Integer SIMD Kernels (AVX2 & NEON)
// =================================================================================================
struct QuantTables {
    alignas(64) float  lut16[16] = {};
    alignas(64) int8_t lut16_i8[16] = {};

    void init(const float *l16) {
        std::memcpy(lut16, l16, sizeof(lut16));
        for (int i = 0; i < 16; ++i) {
            int v = int(std::lrintf(lut16[i] * 127.0f));
            lut16_i8[i] = int8_t(std::clamp(v, -127, 127));
        }
    }
};

// 68 bytes per 64-element block (2x smaller than storing duplicate abs buffers -> fits L2!)
struct ActQ8EO64 {
    alignas(32) int8_t even[32]; // x[0], x[2], ..., x[62]
    alignas(32) int8_t odd[32];  // x[1], x[3], ..., x[63]
    float scale;                 // amax / (127 * 127)
};

struct ActQ8Lin64 {
    alignas(32) int8_t q[64];
    float scale;                 // amax / (127 * 127)
};

static inline void quantize_act_q8_eo_range(const float *X, int m0, int m1, int C, ActQ8EO64 *dst) {
    const int nb = C >> 6;
#if defined(CUCKOO_SIMD_AVX2)
    alignas(32) static const int8_t SHUF_EV[32] = {
        0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1
    };
    alignas(32) static const int8_t SHUF_OD[32] = {
        1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1,
        1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1
    };
    __m256i mask_ev = _mm256_load_si256(reinterpret_cast<const __m256i *>(SHUF_EV));
    __m256i mask_od = _mm256_load_si256(reinterpret_cast<const __m256i *>(SHUF_OD));
    __m256 sign_clear = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256i vmin127 = _mm256_set1_epi8(-127);
    for (int m = m0; m < m1; ++m) {
        const float *xm = X + size_t(m) * C;
        ActQ8EO64 *dm = dst + size_t(m) * nb;
        for (int b = 0; b < nb; ++b) {
            const float *xb = xm + b * 64;
            __m256 v0 = _mm256_loadu_ps(xb +  0), v1 = _mm256_loadu_ps(xb +  8);
            __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
            __m256 v4 = _mm256_loadu_ps(xb + 32), v5 = _mm256_loadu_ps(xb + 40);
            __m256 v6 = _mm256_loadu_ps(xb + 48), v7 = _mm256_loadu_ps(xb + 56);
            __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, sign_clear), _mm256_and_ps(v1, sign_clear));
            __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, sign_clear), _mm256_and_ps(v3, sign_clear));
            __m256 m45 = _mm256_max_ps(_mm256_and_ps(v4, sign_clear), _mm256_and_ps(v5, sign_clear));
            __m256 m67 = _mm256_max_ps(_mm256_and_ps(v6, sign_clear), _mm256_and_ps(v7, sign_clear));
            __m256 m_all = _mm256_max_ps(_mm256_max_ps(m01, m23), _mm256_max_ps(m45, m67));
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m_all), _mm256_extractf128_ps(m_all, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
            float amax = _mm_cvtss_f32(m128);
            if (!(amax > 1e-8f) || !std::isfinite(amax)) {
                dm[b].scale = 0.0f;
                std::memset(dm[b].even, 0, 32);
                std::memset(dm[b].odd, 0, 32);
                continue;
            }
            dm[b].scale = amax * kInv127Sq;
            __m256 vinv = _mm256_set1_ps(127.0f / amax);
            auto pack32 = [&](__m256 a, __m256 bb, __m256 c, __m256 d) -> __m256i {
                __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(a, vinv));
                __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(bb, vinv));
                __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(c, vinv));
                __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(d, vinv));
                __m256i s01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                __m256i s23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
                return _mm256_max_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi16(s01, s23), 0xD8), vmin127);
            };
            __m256i q0 = pack32(v0, v1, v2, v3);
            __m256i q1 = pack32(v4, v5, v6, v7);
            __m256i ev = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(_mm256_shuffle_epi8(q0, mask_ev), _mm256_shuffle_epi8(q1, mask_ev)), 0xD8);
            __m256i od = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(_mm256_shuffle_epi8(q0, mask_od), _mm256_shuffle_epi8(q1, mask_od)), 0xD8);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dm[b].even), ev);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dm[b].odd),  od);
        }
    }
#elif defined(CUCKOO_SIMD_NEON)
    int8x16_t vmin127 = vdupq_n_s8(-127);
    for (int m = m0; m < m1; ++m) {
        const float *xm = X + size_t(m) * C;
        ActQ8EO64 *dm = dst + size_t(m) * nb;
        for (int b = 0; b < nb; ++b) {
            const float *xb = xm + b * 64;
            float32x4_t mx0 = vdupq_n_f32(0.0f), mx1 = vdupq_n_f32(0.0f);
            float32x4_t mx2 = vdupq_n_f32(0.0f), mx3 = vdupq_n_f32(0.0f);
            for (int i = 0; i < 64; i += 16) {
                mx0 = vmaxq_f32(mx0, vabsq_f32(vld1q_f32(xb + i +  0)));
                mx1 = vmaxq_f32(mx1, vabsq_f32(vld1q_f32(xb + i +  4)));
                mx2 = vmaxq_f32(mx2, vabsq_f32(vld1q_f32(xb + i +  8)));
                mx3 = vmaxq_f32(mx3, vabsq_f32(vld1q_f32(xb + i + 12)));
            }
            float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(mx0, mx1), vmaxq_f32(mx2, mx3)));
            if (!(amax > 1e-8f) || !std::isfinite(amax)) {
                dm[b].scale = 0.0f;
                std::memset(dm[b].even, 0, 32);
                std::memset(dm[b].odd, 0, 32);
                continue;
            }
            dm[b].scale = amax * kInv127Sq;
            float32x4_t vinv = vdupq_n_f32(127.0f / amax);
            auto pack16 = [&](const float *p) -> int8x16_t {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p +  0), vinv));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p +  4), vinv));
                int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p +  8), vinv));
                int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p + 12), vinv));
                int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                return vmaxq_s8(vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)), vmin127);
            };
            int8x16_t b0 = pack16(xb +  0), b1 = pack16(xb + 16);
            int8x16_t b2 = pack16(xb + 32), b3 = pack16(xb + 48);
            vst1q_s8(dm[b].even +  0, vuzp1q_s8(b0, b1));
            vst1q_s8(dm[b].odd  +  0, vuzp2q_s8(b0, b1));
            vst1q_s8(dm[b].even + 16, vuzp1q_s8(b2, b3));
            vst1q_s8(dm[b].odd  + 16, vuzp2q_s8(b2, b3));
        }
    }
#else
    for (int m = m0; m < m1; ++m) {
        const float *xm = X + size_t(m) * C;
        ActQ8EO64 *dm = dst + size_t(m) * nb;
        for (int b = 0; b < nb; ++b) {
            const float *xb = xm + b * 64;
            float amax = 0.0f;
            for (int i = 0; i < 64; ++i) {
                float av = std::fabs(xb[i]);
                if (std::isfinite(av) && av > amax) amax = av;
            }
            if (!(amax > 1e-8f)) {
                dm[b].scale = 0.0f;
                std::memset(dm[b].even, 0, 32);
                std::memset(dm[b].odd, 0, 32);
                continue;
            }
            float inv = 127.0f / amax;
            dm[b].scale = amax * kInv127Sq;
            for (int k = 0; k < 32; ++k) {
                float ve = std::isfinite(xb[2 * k]) ? xb[2 * k] : 0.0f;
                float vo = std::isfinite(xb[2 * k + 1]) ? xb[2 * k + 1] : 0.0f;
                dm[b].even[k] = int8_t(std::clamp(int(std::lrintf(ve * inv)), -127, 127));
                dm[b].odd[k]  = int8_t(std::clamp(int(std::lrintf(vo * inv)), -127, 127));
            }
        }
    }
#endif
}

static inline void quantize_act_q8_lin_range(const float *X, int m0, int m1, int C, ActQ8Lin64 *dst) {
    const int nb = C >> 6;
#if defined(CUCKOO_SIMD_AVX2)
    __m256 sign_clear = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256i vmin127 = _mm256_set1_epi8(-127);
    for (int m = m0; m < m1; ++m) {
        const float *xm = X + size_t(m) * C;
        ActQ8Lin64 *dm = dst + size_t(m) * nb;
        for (int b = 0; b < nb; ++b) {
            const float *xb = xm + b * 64;
            __m256 v0 = _mm256_loadu_ps(xb +  0), v1 = _mm256_loadu_ps(xb +  8);
            __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
            __m256 v4 = _mm256_loadu_ps(xb + 32), v5 = _mm256_loadu_ps(xb + 40);
            __m256 v6 = _mm256_loadu_ps(xb + 48), v7 = _mm256_loadu_ps(xb + 56);
            __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, sign_clear), _mm256_and_ps(v1, sign_clear));
            __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, sign_clear), _mm256_and_ps(v3, sign_clear));
            __m256 m45 = _mm256_max_ps(_mm256_and_ps(v4, sign_clear), _mm256_and_ps(v5, sign_clear));
            __m256 m67 = _mm256_max_ps(_mm256_and_ps(v6, sign_clear), _mm256_and_ps(v7, sign_clear));
            __m256 m_all = _mm256_max_ps(_mm256_max_ps(m01, m23), _mm256_max_ps(m45, m67));
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m_all), _mm256_extractf128_ps(m_all, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
            float amax = _mm_cvtss_f32(m128);
            if (!(amax > 1e-8f) || !std::isfinite(amax)) {
                dm[b].scale = 0.0f;
                std::memset(dm[b].q, 0, 64);
                continue;
            }
            dm[b].scale = amax * kInv127Sq;
            __m256 vinv = _mm256_set1_ps(127.0f / amax);
            auto pack32 = [&](__m256 a, __m256 bb, __m256 c, __m256 d) -> __m256i {
                __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(a, vinv));
                __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(bb, vinv));
                __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(c, vinv));
                __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(d, vinv));
                __m256i s01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                __m256i s23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
                return _mm256_max_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi16(s01, s23), 0xD8), vmin127);
            };
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dm[b].q +  0), pack32(v0, v1, v2, v3));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dm[b].q + 32), pack32(v4, v5, v6, v7));
        }
    }
#elif defined(CUCKOO_SIMD_NEON)
    int8x16_t vmin127 = vdupq_n_s8(-127);
    for (int m = m0; m < m1; ++m) {
        const float *xm = X + size_t(m) * C;
        ActQ8Lin64 *dm = dst + size_t(m) * nb;
        for (int b = 0; b < nb; ++b) {
            const float *xb = xm + b * 64;
            float32x4_t mx0 = vdupq_n_f32(0.0f), mx1 = vdupq_n_f32(0.0f);
            float32x4_t mx2 = vdupq_n_f32(0.0f), mx3 = vdupq_n_f32(0.0f);
            for (int i = 0; i < 64; i += 16) {
                mx0 = vmaxq_f32(mx0, vabsq_f32(vld1q_f32(xb + i +  0)));
                mx1 = vmaxq_f32(mx1, vabsq_f32(vld1q_f32(xb + i +  4)));
                mx2 = vmaxq_f32(mx2, vabsq_f32(vld1q_f32(xb + i +  8)));
                mx3 = vmaxq_f32(mx3, vabsq_f32(vld1q_f32(xb + i + 12)));
            }
            float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(mx0, mx1), vmaxq_f32(mx2, mx3)));
            if (!(amax > 1e-8f) || !std::isfinite(amax)) {
                dm[b].scale = 0.0f;
                std::memset(dm[b].q, 0, 64);
                continue;
            }
            dm[b].scale = amax * kInv127Sq;
            float32x4_t vinv = vdupq_n_f32(127.0f / amax);
            for (int i = 0; i < 64; i += 16) {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  0), vinv));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  4), vinv));
                int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  8), vinv));
                int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 12), vinv));
                int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                vst1q_s8(dm[b].q + i, vmaxq_s8(vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)), vmin127));
            }
        }
    }
#else
    for (int m = m0; m < m1; ++m) {
        const float *xm = X + size_t(m) * C;
        ActQ8Lin64 *dm = dst + size_t(m) * nb;
        for (int b = 0; b < nb; ++b) {
            const float *xb = xm + b * 64;
            float amax = 0.0f;
            for (int i = 0; i < 64; ++i) {
                float av = std::fabs(xb[i]);
                if (std::isfinite(av) && av > amax) amax = av;
            }
            if (!(amax > 1e-8f)) {
                dm[b].scale = 0.0f;
                std::memset(dm[b].q, 0, 64);
                continue;
            }
            float inv = 127.0f / amax;
            dm[b].scale = amax * kInv127Sq;
            for (int i = 0; i < 64; ++i) {
                float vx = std::isfinite(xb[i]) ? xb[i] : 0.0f;
                dm[b].q[i] = int8_t(std::clamp(int(std::lrintf(vx * inv)), -127, 127));
            }
        }
    }
#endif
}

// Reusable quantized activation workspace (lazily quantizes X once across sibling matrices!)
struct ActWorkspace {
    const float *x_ptr = nullptr;
    int M = 0, C = 0;
    bool has_eo = false, has_lin = false;
    std::vector<ActQ8EO64> eo;
    std::vector<ActQ8Lin64> lin;

    void bind(const float *x, int m, int c) {
        x_ptr = x; M = m; C = c;
        has_eo = false; has_lin = false;
    }
    const ActQ8EO64 *get_eo(int n_threads) {
        if (!has_eo) {
            const int nb = C >> 6;
            eo.resize(size_t(M) * nb);
            parallel_for(M, (M >= 16) ? n_threads : 1, [&](int m0, int m1) {
                quantize_act_q8_eo_range(x_ptr, m0, m1, C, eo.data());
            });
            has_eo = true;
        }
        return eo.data();
    }
    const ActQ8Lin64 *get_lin(int n_threads) {
        if (!has_lin) {
            const int nb = C >> 6;
            lin.resize(size_t(M) * nb);
            parallel_for(M, (M >= 16) ? n_threads : 1, [&](int m0, int m1) {
                quantize_act_q8_lin_range(x_ptr, m0, m1, C, lin.data());
            });
            has_lin = true;
        }
        return lin.data();
    }
};

struct CpuLinearQ {
    bool is_i8 = false;
    int R = 0, C = 0;
    const uint8_t *w = nullptr;
    const uint16_t *sc = nullptr;
    const float *bias = nullptr;
};

// 1-row scalar/SIMD Q4xQ8 and Q8xQ8 helpers (used for M==1 tails and R%4 tails)
static inline float dot_u4_q8_1row(const uint8_t *w, const uint16_t *sc, const ActQ8EO64 *xq, int nb, const QuantTables &qt) {
#if defined(CUCKOO_SIMD_AVX2)
    __m256i v_lut = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i *>(qt.lut16_i8)));
    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256i ones16 = _mm256_set1_epi16(1);
    __m256 vacc = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + size_t(b) * 32));
        __m256i we = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(raw, mask0f));
        __m256i wo = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f));
        __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].even));
        __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].odd));
        __m256i p32 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(xe), _mm256_sign_epi8(we, xe)), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(xo), _mm256_sign_epi8(wo, xo)), ones16));
        vacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(f16_to_f32(sc[b]) * xq[b].scale), vacc);
    }
    return hsum256_ps(vacc);
#elif defined(CUCKOO_SIMD_NEON)
    int8x16_t tbl = vld1q_s8(qt.lut16_i8);
    uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = w + size_t(b) * 32;
        uint8x16_t r0 = vld1q_u8(bp + 0), r1 = vld1q_u8(bp + 16);
        int32x4_t s32 = vdupq_n_s32(0);
        s32 = neon_dot_s8(s32, vqtbl1q_s8(tbl, vandq_u8(r0, mask0f)), vld1q_s8(xq[b].even + 0));
        s32 = neon_dot_s8(s32, vqtbl1q_s8(tbl, vandq_u8(r1, mask0f)), vld1q_s8(xq[b].even + 16));
        s32 = neon_dot_s8(s32, vqtbl1q_s8(tbl, vshrq_n_u8(r0, 4)),   vld1q_s8(xq[b].odd + 0));
        s32 = neon_dot_s8(s32, vqtbl1q_s8(tbl, vshrq_n_u8(r1, 4)),   vld1q_s8(xq[b].odd + 16));
        acc += float(vaddvq_s32(s32)) * (f16_to_f32(sc[b]) * xq[b].scale);
    }
    return acc;
#else
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *bp = w + size_t(b) * 32;
        int32_t isum = 0;
        for (int k = 0; k < 32; ++k) {
            uint8_t byte = bp[k];
            isum += int32_t(qt.lut16_i8[byte & 0x0F]) * int32_t(xq[b].even[k]);
            isum += int32_t(qt.lut16_i8[byte >> 4])   * int32_t(xq[b].odd[k]);
        }
        acc += float(isum) * (f16_to_f32(sc[b]) * xq[b].scale);
    }
    return acc;
#endif
}

static inline float dot_i8_q8_1row(const int8_t *w, const uint16_t *sc, const ActQ8Lin64 *xq, int nb) {
#if defined(CUCKOO_SIMD_AVX2)
    __m256i ones16 = _mm256_set1_epi16(1);
    __m256i vmin127 = _mm256_set1_epi8(-127);
    __m256 vacc = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        __m256i w0 = _mm256_max_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + size_t(b) * 64 +  0)), vmin127);
        __m256i w1 = _mm256_max_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(w + size_t(b) * 64 + 32)), vmin127);
        __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].q +  0));
        __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].q + 32));
        __m256i p32 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(x0), _mm256_sign_epi8(w0, x0)), ones16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(x1), _mm256_sign_epi8(w1, x1)), ones16));
        vacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(f16_to_f32(sc[b]) * xq[b].scale), vacc);
    }
    return hsum256_ps(vacc);
#elif defined(CUCKOO_SIMD_NEON)
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const int8_t *wp = w + size_t(b) * 64;
        int32x4_t s32 = vdupq_n_s32(0);
        s32 = neon_dot_s8(s32, vld1q_s8(wp +  0), vld1q_s8(xq[b].q +  0));
        s32 = neon_dot_s8(s32, vld1q_s8(wp + 16), vld1q_s8(xq[b].q + 16));
        s32 = neon_dot_s8(s32, vld1q_s8(wp + 32), vld1q_s8(xq[b].q + 32));
        s32 = neon_dot_s8(s32, vld1q_s8(wp + 48), vld1q_s8(xq[b].q + 48));
        acc += float(vaddvq_s32(s32)) * (f16_to_f32(sc[b]) * xq[b].scale);
    }
    return acc;
#else
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const int8_t *wp = w + size_t(b) * 64;
        int32_t isum = 0;
        for (int i = 0; i < 64; ++i) isum += int32_t(wp[i]) * int32_t(xq[b].q[i]);
        acc += float(isum) * (f16_to_f32(sc[b]) * xq[b].scale);
    }
    return acc;
#endif
}

// Fast 4-row simultaneous M==1 GEMV kernels (AVX2 + NEON): loads Xq ONCE per 4 output rows!
static inline void dot_u4_q8_4rows_m1(
    const uint8_t *w0, const uint16_t *s0,
    const uint8_t *w1, const uint16_t *s1,
    const uint8_t *w2, const uint16_t *s2,
    const uint8_t *w3, const uint16_t *s3,
    const ActQ8EO64 *xq, int nb, const QuantTables &qt, float out[4]
) {
#if defined(CUCKOO_SIMD_AVX2)
    __m256i v_lut = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i *>(qt.lut16_i8)));
    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].even));
        __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].odd));
        __m256i axe = _mm256_abs_epi8(xe);
        __m256i axo = _mm256_abs_epi8(xo);
        float xsc = xq[b].scale;
        const size_t boff = size_t(b) * 32;
        if (b + 2 < nb) {
            prefetch_l1(w0 + boff + 64); prefetch_l1(w1 + boff + 64);
            prefetch_l1(w2 + boff + 64); prefetch_l1(w3 + boff + 64);
        }
        auto step = [&](const uint8_t *wp, uint16_t sc_h, __m256 &acc) {
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wp));
            __m256i swe = _mm256_sign_epi8(_mm256_shuffle_epi8(v_lut, _mm256_and_si256(raw, mask0f)), xe);
            __m256i swo = _mm256_sign_epi8(_mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f)), xo);
            __m256i p32 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(axe, swe), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(axo, swo), ones16));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(f16_to_f32(sc_h) * xsc), acc);
        };
        step(w0 + boff, s0[b], acc0);
        step(w1 + boff, s1[b], acc1);
        step(w2 + boff, s2[b], acc2);
        step(w3 + boff, s3[b], acc3);
    }
    out[0] = hsum256_ps(acc0); out[1] = hsum256_ps(acc1);
    out[2] = hsum256_ps(acc2); out[3] = hsum256_ps(acc3);
#elif defined(CUCKOO_SIMD_NEON)
    int8x16_t tbl = vld1q_s8(qt.lut16_i8);
    uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        int8x16_t xe0 = vld1q_s8(xq[b].even + 0), xe1 = vld1q_s8(xq[b].even + 16);
        int8x16_t xo0 = vld1q_s8(xq[b].odd  + 0), xo1 = vld1q_s8(xq[b].odd  + 16);
        const size_t boff = size_t(b) * 32;
        auto row_s32 = [&](const uint8_t *wp) -> int32x4_t {
            uint8x16_t r0 = vld1q_u8(wp + 0), r1 = vld1q_u8(wp + 16);
            int32x4_t t = vdupq_n_s32(0);
            t = neon_dot_s8(t, vqtbl1q_s8(tbl, vandq_u8(r0, mask0f)), xe0);
            t = neon_dot_s8(t, vqtbl1q_s8(tbl, vandq_u8(r1, mask0f)), xe1);
            t = neon_dot_s8(t, vqtbl1q_s8(tbl, vshrq_n_u8(r0, 4)),   xo0);
            t = neon_dot_s8(t, vqtbl1q_s8(tbl, vshrq_n_u8(r1, 4)),   xo1);
            return t;
        };
        int32x4_t t0 = row_s32(w0 + boff), t1 = row_s32(w1 + boff);
        int32x4_t t2 = row_s32(w2 + boff), t3 = row_s32(w3 + boff);
        int32x4_t sums4 = vpaddq_s32(vpaddq_s32(t0, t1), vpaddq_s32(t2, t3));
        float32x4_t wsc4 = {f16_to_f32(s0[b]), f16_to_f32(s1[b]), f16_to_f32(s2[b]), f16_to_f32(s3[b])};
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sums4), vmulq_n_f32(wsc4, xq[b].scale));
    }
    vst1q_f32(out, acc);
#else
    out[0] = dot_u4_q8_1row(w0, s0, xq, nb, qt);
    out[1] = dot_u4_q8_1row(w1, s1, xq, nb, qt);
    out[2] = dot_u4_q8_1row(w2, s2, xq, nb, qt);
    out[3] = dot_u4_q8_1row(w3, s3, xq, nb, qt);
#endif
}

static inline void dot_i8_q8_4rows_m1(
    const int8_t *w0, const uint16_t *s0,
    const int8_t *w1, const uint16_t *s1,
    const int8_t *w2, const uint16_t *s2,
    const int8_t *w3, const uint16_t *s3,
    const ActQ8Lin64 *xq, int nb, float out[4]
) {
#if defined(CUCKOO_SIMD_AVX2)
    __m256i ones16 = _mm256_set1_epi16(1);
    __m256i vmin127 = _mm256_set1_epi8(-127);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].q +  0));
        __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].q + 32));
        __m256i ax0 = _mm256_abs_epi8(x0);
        __m256i ax1 = _mm256_abs_epi8(x1);
        float xsc = xq[b].scale;
        const size_t boff = size_t(b) * 64;
        if (b + 2 < nb) {
            prefetch_l1(w0 + boff + 128); prefetch_l1(w1 + boff + 128);
            prefetch_l1(w2 + boff + 128); prefetch_l1(w3 + boff + 128);
        }
        auto step = [&](const int8_t *wp, uint16_t sc_h, __m256 &acc) {
            __m256i r0 = _mm256_max_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wp +  0)), vmin127);
            __m256i r1 = _mm256_max_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wp + 32)), vmin127);
            __m256i p32 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(r0, x0)), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(r1, x1)), ones16));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(f16_to_f32(sc_h) * xsc), acc);
        };
        step(w0 + boff, s0[b], acc0);
        step(w1 + boff, s1[b], acc1);
        step(w2 + boff, s2[b], acc2);
        step(w3 + boff, s3[b], acc3);
    }
    out[0] = hsum256_ps(acc0); out[1] = hsum256_ps(acc1);
    out[2] = hsum256_ps(acc2); out[3] = hsum256_ps(acc3);
#elif defined(CUCKOO_SIMD_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        int8x16_t x0 = vld1q_s8(xq[b].q +  0), x1 = vld1q_s8(xq[b].q + 16);
        int8x16_t x2 = vld1q_s8(xq[b].q + 32), x3 = vld1q_s8(xq[b].q + 48);
        const size_t boff = size_t(b) * 64;
        auto row_s32 = [&](const int8_t *wp) -> int32x4_t {
            int32x4_t t = vdupq_n_s32(0);
            t = neon_dot_s8(t, vld1q_s8(wp +  0), x0);
            t = neon_dot_s8(t, vld1q_s8(wp + 16), x1);
            t = neon_dot_s8(t, vld1q_s8(wp + 32), x2);
            t = neon_dot_s8(t, vld1q_s8(wp + 48), x3);
            return t;
        };
        int32x4_t t0 = row_s32(w0 + boff), t1 = row_s32(w1 + boff);
        int32x4_t t2 = row_s32(w2 + boff), t3 = row_s32(w3 + boff);
        int32x4_t sums4 = vpaddq_s32(vpaddq_s32(t0, t1), vpaddq_s32(t2, t3));
        float32x4_t wsc4 = {f16_to_f32(s0[b]), f16_to_f32(s1[b]), f16_to_f32(s2[b]), f16_to_f32(s3[b])};
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sums4), vmulq_n_f32(wsc4, xq[b].scale));
    }
    vst1q_f32(out, acc);
#else
    out[0] = dot_i8_q8_1row(w0, s0, xq, nb);
    out[1] = dot_i8_q8_1row(w1, s1, xq, nb);
    out[2] = dot_i8_q8_1row(w2, s2, xq, nb);
    out[3] = dot_i8_q8_1row(w3, s3, xq, nb);
#endif
}

// L1-blocked (KB = 32 blocks = 2048 cols -> 8 KiB unpacked W in 32 KiB L1d!) 4x4 integer SIMD GEMM for M > 1
static void gemm_u4_q8_slice(
    const CpuLinearQ &lin, const ActQ8EO64 *Xq, float *Y, int M, int r0, int r1, const QuantTables &qt, bool add_bias
) {
    const int R = lin.R, C = lin.C, nb = C >> 6;
    const size_t w_stride = size_t(C >> 1);
    int r = r0;
#if defined(CUCKOO_SIMD_AVX2) || defined(CUCKOO_SIMD_NEON)
    constexpr int KB = 32; // 32 * 256B = 8 KiB weight panel -> 100% L1d resident even at C=5120!
    alignas(64) int8_t w_unp[KB * 256];
    alignas(64) float  w_sc[KB * 4];
#endif
#if defined(CUCKOO_SIMD_AVX2)
    __m256i v_lut = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i *>(qt.lut16_i8)));
    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256i ones16 = _mm256_set1_epi16(1);
    for (; r + 4 <= r1; r += 4) {
        const uint8_t *rp[4] = {
            lin.w + size_t(r + 0) * w_stride, lin.w + size_t(r + 1) * w_stride,
            lin.w + size_t(r + 2) * w_stride, lin.w + size_t(r + 3) * w_stride
        };
        const uint16_t *sp[4] = {
            lin.sc + size_t(r + 0) * nb, lin.sc + size_t(r + 1) * nb,
            lin.sc + size_t(r + 2) * nb, lin.sc + size_t(r + 3) * nb
        };
        __m128 b4 = (add_bias && lin.bias) ? _mm_loadu_ps(lin.bias + r) : _mm_setzero_ps();

        for (int b0 = 0; b0 < nb; b0 += KB) {
            const int bn = std::min(KB, nb - b0);
            for (int bi = 0; bi < bn; ++bi) {
                const int b = b0 + bi;
                int8_t *dst_b = w_unp + bi * 256;
                float *sc_b = w_sc + bi * 4;
                for (int q = 0; q < 4; ++q) {
                    sc_b[q] = f16_to_f32(sp[q][b]);
                    __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(rp[q] + size_t(b) * 32));
                    __m256i we = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(raw, mask0f));
                    __m256i wo = _mm256_shuffle_epi8(v_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f));
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst_b + q * 64 +  0), we);
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst_b + q * 64 + 32), wo);
                }
            }
            const bool first_k = (b0 == 0);
            int m = 0;
            for (; m + 4 <= M; m += 4) {
                __m128 acc0 = first_k ? b4 : _mm_loadu_ps(Y + size_t(m + 0) * R + r);
                __m128 acc1 = first_k ? b4 : _mm_loadu_ps(Y + size_t(m + 1) * R + r);
                __m128 acc2 = first_k ? b4 : _mm_loadu_ps(Y + size_t(m + 2) * R + r);
                __m128 acc3 = first_k ? b4 : _mm_loadu_ps(Y + size_t(m + 3) * R + r);
                for (int bi = 0; bi < bn; ++bi) {
                    const int b = b0 + bi;
                    const int8_t *wb = w_unp + bi * 256;
                    __m128 wsc4 = _mm_load_ps(w_sc + bi * 4);
                    auto step_k = [&](int k, __m128 &acc) {
                        const ActQ8EO64 &xb = Xq[size_t(m + k) * nb + b];
                        __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.even));
                        __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.odd));
                        __m256i axe = _mm256_abs_epi8(xe);
                        __m256i axo = _mm256_abs_epi8(xo);
                        __m256i p0 = _mm256_add_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(axe, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb +   0)), xe)), ones16),
                            _mm256_madd_epi16(_mm256_maddubs_epi16(axo, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb +  32)), xo)), ones16));
                        __m256i p1 = _mm256_add_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(axe, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb +  64)), xe)), ones16),
                            _mm256_madd_epi16(_mm256_maddubs_epi16(axo, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb +  96)), xo)), ones16));
                        __m256i p2 = _mm256_add_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(axe, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb + 128)), xe)), ones16),
                            _mm256_madd_epi16(_mm256_maddubs_epi16(axo, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb + 160)), xo)), ones16));
                        __m256i p3 = _mm256_add_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(axe, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb + 192)), xe)), ones16),
                            _mm256_madd_epi16(_mm256_maddubs_epi16(axo, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb + 224)), xo)), ones16));
                        __m128i s4 = hadd4_epi32_avx2(p0, p1, p2, p3);
                        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(wsc4, _mm_set1_ps(xb.scale)), acc);
                    };
                    step_k(0, acc0); step_k(1, acc1); step_k(2, acc2); step_k(3, acc3);
                }
                _mm_storeu_ps(Y + size_t(m + 0) * R + r, acc0);
                _mm_storeu_ps(Y + size_t(m + 1) * R + r, acc1);
                _mm_storeu_ps(Y + size_t(m + 2) * R + r, acc2);
                _mm_storeu_ps(Y + size_t(m + 3) * R + r, acc3);
            }
            for (; m < M; ++m) {
                __m128 acc = first_k ? b4 : _mm_loadu_ps(Y + size_t(m) * R + r);
                for (int bi = 0; bi < bn; ++bi) {
                    const int b = b0 + bi;
                    const int8_t *wb = w_unp + bi * 256;
                    __m128 wsc4 = _mm_load_ps(w_sc + bi * 4);
                    const ActQ8EO64 &xb = Xq[size_t(m) * nb + b];
                    __m256i xe = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.even));
                    __m256i xo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.odd));
                    __m256i axe = _mm256_abs_epi8(xe);
                    __m256i axo = _mm256_abs_epi8(xo);
                    __m256i p0 = _mm256_add_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(axe, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb +   0)), xe)), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(axo, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb +  32)), xo)), ones16));
                    __m256i p1 = _mm256_add_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(axe, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb +  64)), xe)), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(axo, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb +  96)), xo)), ones16));
                    __m256i p2 = _mm256_add_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(axe, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb + 128)), xe)), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(axo, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb + 160)), xo)), ones16));
                    __m256i p3 = _mm256_add_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(axe, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb + 192)), xe)), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(axo, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb + 224)), xo)), ones16));
                    __m128i s4 = hadd4_epi32_avx2(p0, p1, p2, p3);
                    acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(wsc4, _mm_set1_ps(xb.scale)), acc);
                }
                _mm_storeu_ps(Y + size_t(m) * R + r, acc);
            }
        }
    }
#elif defined(CUCKOO_SIMD_NEON)
    int8x16_t tbl = vld1q_s8(qt.lut16_i8);
    uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    for (; r + 4 <= r1; r += 4) {
        const uint8_t *rp[4] = {
            lin.w + size_t(r + 0) * w_stride, lin.w + size_t(r + 1) * w_stride,
            lin.w + size_t(r + 2) * w_stride, lin.w + size_t(r + 3) * w_stride
        };
        const uint16_t *sp[4] = {
            lin.sc + size_t(r + 0) * nb, lin.sc + size_t(r + 1) * nb,
            lin.sc + size_t(r + 2) * nb, lin.sc + size_t(r + 3) * nb
        };
        float32x4_t b4 = (add_bias && lin.bias) ? vld1q_f32(lin.bias + r) : vdupq_n_f32(0.0f);

        for (int b0 = 0; b0 < nb; b0 += KB) {
            const int bn = std::min(KB, nb - b0);
            for (int bi = 0; bi < bn; ++bi) {
                const int b = b0 + bi;
                int8_t *dst_b = w_unp + bi * 256;
                float *sc_b = w_sc + bi * 4;
                for (int q = 0; q < 4; ++q) {
                    sc_b[q] = f16_to_f32(sp[q][b]);
                    const uint8_t *bp = rp[q] + size_t(b) * 32;
                    uint8x16_t r0v = vld1q_u8(bp + 0), r1v = vld1q_u8(bp + 16);
                    vst1q_s8(dst_b + q * 64 +  0, vqtbl1q_s8(tbl, vandq_u8(r0v, mask0f)));
                    vst1q_s8(dst_b + q * 64 + 16, vqtbl1q_s8(tbl, vandq_u8(r1v, mask0f)));
                    vst1q_s8(dst_b + q * 64 + 32, vqtbl1q_s8(tbl, vshrq_n_u8(r0v, 4)));
                    vst1q_s8(dst_b + q * 64 + 48, vqtbl1q_s8(tbl, vshrq_n_u8(r1v, 4)));
                }
            }
            const bool first_k = (b0 == 0);
            int m = 0;
            for (; m + 4 <= M; m += 4) {
                float32x4_t acc0 = first_k ? b4 : vld1q_f32(Y + size_t(m + 0) * R + r);
                float32x4_t acc1 = first_k ? b4 : vld1q_f32(Y + size_t(m + 1) * R + r);
                float32x4_t acc2 = first_k ? b4 : vld1q_f32(Y + size_t(m + 2) * R + r);
                float32x4_t acc3 = first_k ? b4 : vld1q_f32(Y + size_t(m + 3) * R + r);
                for (int bi = 0; bi < bn; ++bi) {
                    const int b = b0 + bi;
                    const int8_t *wb = w_unp + bi * 256;
                    float32x4_t wsc4 = vld1q_f32(w_sc + bi * 4);
                    int8x16_t we00 = vld1q_s8(wb +   0), we01 = vld1q_s8(wb +  16), wo00 = vld1q_s8(wb +  32), wo01 = vld1q_s8(wb +  48);
                    int8x16_t we10 = vld1q_s8(wb +  64), we11 = vld1q_s8(wb +  80), wo10 = vld1q_s8(wb +  96), wo11 = vld1q_s8(wb + 112);
                    int8x16_t we20 = vld1q_s8(wb + 128), we21 = vld1q_s8(wb + 144), wo20 = vld1q_s8(wb + 160), wo21 = vld1q_s8(wb + 176);
                    int8x16_t we30 = vld1q_s8(wb + 192), we31 = vld1q_s8(wb + 208), wo30 = vld1q_s8(wb + 224), wo31 = vld1q_s8(wb + 240);
                    auto step_k = [&](int k, float32x4_t &acc) {
                        const ActQ8EO64 &xb = Xq[size_t(m + k) * nb + b];
                        int8x16_t xe0 = vld1q_s8(xb.even + 0), xe1 = vld1q_s8(xb.even + 16);
                        int8x16_t xo0 = vld1q_s8(xb.odd  + 0), xo1 = vld1q_s8(xb.odd  + 16);
                        int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0), t2 = vdupq_n_s32(0), t3 = vdupq_n_s32(0);
                        t0 = neon_dot_s8(t0, we00, xe0); t1 = neon_dot_s8(t1, we10, xe0);
                        t2 = neon_dot_s8(t2, we20, xe0); t3 = neon_dot_s8(t3, we30, xe0);
                        t0 = neon_dot_s8(t0, we01, xe1); t1 = neon_dot_s8(t1, we11, xe1);
                        t2 = neon_dot_s8(t2, we21, xe1); t3 = neon_dot_s8(t3, we31, xe1);
                        t0 = neon_dot_s8(t0, wo00, xo0); t1 = neon_dot_s8(t1, wo10, xo0);
                        t2 = neon_dot_s8(t2, wo20, xo0); t3 = neon_dot_s8(t3, wo30, xo0);
                        t0 = neon_dot_s8(t0, wo01, xo1); t1 = neon_dot_s8(t1, wo11, xo1);
                        t2 = neon_dot_s8(t2, wo21, xo1); t3 = neon_dot_s8(t3, wo31, xo1);
                        int32x4_t sums4 = vpaddq_s32(vpaddq_s32(t0, t1), vpaddq_s32(t2, t3));
                        acc = vfmaq_f32(acc, vcvtq_f32_s32(sums4), vmulq_n_f32(wsc4, xb.scale));
                    };
                    step_k(0, acc0); step_k(1, acc1); step_k(2, acc2); step_k(3, acc3);
                }
                vst1q_f32(Y + size_t(m + 0) * R + r, acc0);
                vst1q_f32(Y + size_t(m + 1) * R + r, acc1);
                vst1q_f32(Y + size_t(m + 2) * R + r, acc2);
                vst1q_f32(Y + size_t(m + 3) * R + r, acc3);
            }
            for (; m < M; ++m) {
                float32x4_t acc = first_k ? b4 : vld1q_f32(Y + size_t(m) * R + r);
                for (int bi = 0; bi < bn; ++bi) {
                    const int b = b0 + bi;
                    const int8_t *wb = w_unp + bi * 256;
                    float32x4_t wsc4 = vld1q_f32(w_sc + bi * 4);
                    const ActQ8EO64 &xb = Xq[size_t(m) * nb + b];
                    int8x16_t xe0 = vld1q_s8(xb.even + 0), xe1 = vld1q_s8(xb.even + 16);
                    int8x16_t xo0 = vld1q_s8(xb.odd  + 0), xo1 = vld1q_s8(xb.odd  + 16);
                    int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0), t2 = vdupq_n_s32(0), t3 = vdupq_n_s32(0);
                    t0 = neon_dot_s8(t0, vld1q_s8(wb +   0), xe0); t0 = neon_dot_s8(t0, vld1q_s8(wb +  16), xe1);
                    t0 = neon_dot_s8(t0, vld1q_s8(wb +  32), xo0); t0 = neon_dot_s8(t0, vld1q_s8(wb +  48), xo1);
                    t1 = neon_dot_s8(t1, vld1q_s8(wb +  64), xe0); t1 = neon_dot_s8(t1, vld1q_s8(wb +  80), xe1);
                    t1 = neon_dot_s8(t1, vld1q_s8(wb +  96), xo0); t1 = neon_dot_s8(t1, vld1q_s8(wb + 112), xo1);
                    t2 = neon_dot_s8(t2, vld1q_s8(wb + 128), xe0); t2 = neon_dot_s8(t2, vld1q_s8(wb + 144), xe1);
                    t2 = neon_dot_s8(t2, vld1q_s8(wb + 160), xo0); t2 = neon_dot_s8(t2, vld1q_s8(wb + 176), xo1);
                    t3 = neon_dot_s8(t3, vld1q_s8(wb + 192), xe0); t3 = neon_dot_s8(t3, vld1q_s8(wb + 208), xe1);
                    t3 = neon_dot_s8(t3, vld1q_s8(wb + 224), xo0); t3 = neon_dot_s8(t3, vld1q_s8(wb + 240), xo1);
                    int32x4_t sums4 = vpaddq_s32(vpaddq_s32(t0, t1), vpaddq_s32(t2, t3));
                    acc = vfmaq_f32(acc, vcvtq_f32_s32(sums4), vmulq_n_f32(wsc4, xb.scale));
                }
                vst1q_f32(Y + size_t(m) * R + r, acc);
            }
        }
    }
#endif
    for (; r < r1; ++r) {
        const uint8_t *wr = lin.w + size_t(r) * w_stride;
        const uint16_t *sr = lin.sc + size_t(r) * nb;
        float br = (add_bias && lin.bias) ? lin.bias[r] : 0.0f;
        for (int m = 0; m < M; ++m) {
            Y[size_t(m) * R + r] = br + dot_u4_q8_1row(wr, sr, Xq + size_t(m) * nb, nb, qt);
        }
    }
}

static void gemm_i8_q8_slice(
    const CpuLinearQ &lin, const ActQ8Lin64 *Xq, float *Y, int M, int r0, int r1, bool add_bias
) {
    const int R = lin.R, C = lin.C, nb = C >> 6;
    const int8_t *wb_all = reinterpret_cast<const int8_t *>(lin.w);
    int r = r0;
#if defined(CUCKOO_SIMD_AVX2) || defined(CUCKOO_SIMD_NEON)
    constexpr int KB = 32;
    alignas(64) int8_t w_unp[KB * 256];
    alignas(64) float  w_sc[KB * 4];
#endif
#if defined(CUCKOO_SIMD_AVX2)
    __m256i ones16 = _mm256_set1_epi16(1);
    __m256i vmin127 = _mm256_set1_epi8(-127);
    for (; r + 4 <= r1; r += 4) {
        const int8_t *rp[4] = {
            wb_all + size_t(r + 0) * C, wb_all + size_t(r + 1) * C,
            wb_all + size_t(r + 2) * C, wb_all + size_t(r + 3) * C
        };
        const uint16_t *sp[4] = {
            lin.sc + size_t(r + 0) * nb, lin.sc + size_t(r + 1) * nb,
            lin.sc + size_t(r + 2) * nb, lin.sc + size_t(r + 3) * nb
        };
        __m128 b4 = (add_bias && lin.bias) ? _mm_loadu_ps(lin.bias + r) : _mm_setzero_ps();

        for (int b0 = 0; b0 < nb; b0 += KB) {
            const int bn = std::min(KB, nb - b0);
            for (int bi = 0; bi < bn; ++bi) {
                const int b = b0 + bi;
                int8_t *dst_b = w_unp + bi * 256;
                float *sc_b = w_sc + bi * 4;
                for (int q = 0; q < 4; ++q) {
                    sc_b[q] = f16_to_f32(sp[q][b]);
                    __m256i v0 = _mm256_max_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(rp[q] + size_t(b) * 64 +  0)), vmin127);
                    __m256i v1 = _mm256_max_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(rp[q] + size_t(b) * 64 + 32)), vmin127);
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst_b + q * 64 +  0), v0);
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst_b + q * 64 + 32), v1);
                }
            }
            const bool first_k = (b0 == 0);
            int m = 0;
            for (; m + 4 <= M; m += 4) {
                __m128 acc0 = first_k ? b4 : _mm_loadu_ps(Y + size_t(m + 0) * R + r);
                __m128 acc1 = first_k ? b4 : _mm_loadu_ps(Y + size_t(m + 1) * R + r);
                __m128 acc2 = first_k ? b4 : _mm_loadu_ps(Y + size_t(m + 2) * R + r);
                __m128 acc3 = first_k ? b4 : _mm_loadu_ps(Y + size_t(m + 3) * R + r);
                for (int bi = 0; bi < bn; ++bi) {
                    const int b = b0 + bi;
                    const int8_t *wb = w_unp + bi * 256;
                    __m128 wsc4 = _mm_load_ps(w_sc + bi * 4);
                    auto step_k = [&](int k, __m128 &acc) {
                        const ActQ8Lin64 &xb = Xq[size_t(m + k) * nb + b];
                        __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q +  0));
                        __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 32));
                        __m256i ax0 = _mm256_abs_epi8(x0);
                        __m256i ax1 = _mm256_abs_epi8(x1);
                        __m256i p0 = _mm256_add_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb +   0)), x0)), ones16),
                            _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb +  32)), x1)), ones16));
                        __m256i p1 = _mm256_add_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb +  64)), x0)), ones16),
                            _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb +  96)), x1)), ones16));
                        __m256i p2 = _mm256_add_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb + 128)), x0)), ones16),
                            _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb + 160)), x1)), ones16));
                        __m256i p3 = _mm256_add_epi32(
                            _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb + 192)), x0)), ones16),
                            _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb + 224)), x1)), ones16));
                        __m128i s4 = hadd4_epi32_avx2(p0, p1, p2, p3);
                        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(wsc4, _mm_set1_ps(xb.scale)), acc);
                    };
                    step_k(0, acc0); step_k(1, acc1); step_k(2, acc2); step_k(3, acc3);
                }
                _mm_storeu_ps(Y + size_t(m + 0) * R + r, acc0);
                _mm_storeu_ps(Y + size_t(m + 1) * R + r, acc1);
                _mm_storeu_ps(Y + size_t(m + 2) * R + r, acc2);
                _mm_storeu_ps(Y + size_t(m + 3) * R + r, acc3);
            }
            for (; m < M; ++m) {
                __m128 acc = first_k ? b4 : _mm_loadu_ps(Y + size_t(m) * R + r);
                for (int bi = 0; bi < bn; ++bi) {
                    const int b = b0 + bi;
                    const int8_t *wb = w_unp + bi * 256;
                    __m128 wsc4 = _mm_load_ps(w_sc + bi * 4);
                    const ActQ8Lin64 &xb = Xq[size_t(m) * nb + b];
                    __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q +  0));
                    __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.q + 32));
                    __m256i ax0 = _mm256_abs_epi8(x0);
                    __m256i ax1 = _mm256_abs_epi8(x1);
                    __m256i p0 = _mm256_add_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb +   0)), x0)), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb +  32)), x1)), ones16));
                    __m256i p1 = _mm256_add_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb +  64)), x0)), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb +  96)), x1)), ones16));
                    __m256i p2 = _mm256_add_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb + 128)), x0)), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb + 160)), x1)), ones16));
                    __m256i p3 = _mm256_add_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb + 192)), x0)), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i *>(wb + 224)), x1)), ones16));
                    __m128i s4 = hadd4_epi32_avx2(p0, p1, p2, p3);
                    acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), _mm_mul_ps(wsc4, _mm_set1_ps(xb.scale)), acc);
                }
                _mm_storeu_ps(Y + size_t(m) * R + r, acc);
            }
        }
    }
#elif defined(CUCKOO_SIMD_NEON)
    for (; r + 4 <= r1; r += 4) {
        const int8_t *rp[4] = {
            wb_all + size_t(r + 0) * C, wb_all + size_t(r + 1) * C,
            wb_all + size_t(r + 2) * C, wb_all + size_t(r + 3) * C
        };
        const uint16_t *sp[4] = {
            lin.sc + size_t(r + 0) * nb, lin.sc + size_t(r + 1) * nb,
            lin.sc + size_t(r + 2) * nb, lin.sc + size_t(r + 3) * nb
        };
        float32x4_t b4 = (add_bias && lin.bias) ? vld1q_f32(lin.bias + r) : vdupq_n_f32(0.0f);

        for (int b0 = 0; b0 < nb; b0 += KB) {
            const int bn = std::min(KB, nb - b0);
            for (int bi = 0; bi < bn; ++bi) {
                const int b = b0 + bi;
                int8_t *dst_b = w_unp + bi * 256;
                float *sc_b = w_sc + bi * 4;
                for (int q = 0; q < 4; ++q) {
                    sc_b[q] = f16_to_f32(sp[q][b]);
                    std::memcpy(dst_b + q * 64, rp[q] + size_t(b) * 64, 64);
                }
            }
            const bool first_k = (b0 == 0);
            int m = 0;
            for (; m + 4 <= M; m += 4) {
                float32x4_t acc0 = first_k ? b4 : vld1q_f32(Y + size_t(m + 0) * R + r);
                float32x4_t acc1 = first_k ? b4 : vld1q_f32(Y + size_t(m + 1) * R + r);
                float32x4_t acc2 = first_k ? b4 : vld1q_f32(Y + size_t(m + 2) * R + r);
                float32x4_t acc3 = first_k ? b4 : vld1q_f32(Y + size_t(m + 3) * R + r);
                for (int bi = 0; bi < bn; ++bi) {
                    const int b = b0 + bi;
                    const int8_t *wb = w_unp + bi * 256;
                    float32x4_t wsc4 = vld1q_f32(w_sc + bi * 4);
                    int8x16_t w00 = vld1q_s8(wb +   0), w01 = vld1q_s8(wb +  16), w02 = vld1q_s8(wb +  32), w03 = vld1q_s8(wb +  48);
                    int8x16_t w10 = vld1q_s8(wb +  64), w11 = vld1q_s8(wb +  80), w12 = vld1q_s8(wb +  96), w13 = vld1q_s8(wb + 112);
                    int8x16_t w20 = vld1q_s8(wb + 128), w21 = vld1q_s8(wb + 144), w22 = vld1q_s8(wb + 160), w23 = vld1q_s8(wb + 176);
                    int8x16_t w30 = vld1q_s8(wb + 192), w31 = vld1q_s8(wb + 208), w32 = vld1q_s8(wb + 224), w33 = vld1q_s8(wb + 240);
                    auto step_k = [&](int k, float32x4_t &acc) {
                        const ActQ8Lin64 &xb = Xq[size_t(m + k) * nb + b];
                        int8x16_t x0 = vld1q_s8(xb.q +  0), x1 = vld1q_s8(xb.q + 16);
                        int8x16_t x2 = vld1q_s8(xb.q + 32), x3 = vld1q_s8(xb.q + 48);
                        int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0), t2 = vdupq_n_s32(0), t3 = vdupq_n_s32(0);
                        t0 = neon_dot_s8(t0, w00, x0); t1 = neon_dot_s8(t1, w10, x0);
                        t2 = neon_dot_s8(t2, w20, x0); t3 = neon_dot_s8(t3, w30, x0);
                        t0 = neon_dot_s8(t0, w01, x1); t1 = neon_dot_s8(t1, w11, x1);
                        t2 = neon_dot_s8(t2, w21, x1); t3 = neon_dot_s8(t3, w31, x1);
                        t0 = neon_dot_s8(t0, w02, x2); t1 = neon_dot_s8(t1, w12, x2);
                        t2 = neon_dot_s8(t2, w22, x2); t3 = neon_dot_s8(t3, w32, x2);
                        t0 = neon_dot_s8(t0, w03, x3); t1 = neon_dot_s8(t1, w13, x3);
                        t2 = neon_dot_s8(t2, w23, x3); t3 = neon_dot_s8(t3, w33, x3);
                        int32x4_t sums4 = vpaddq_s32(vpaddq_s32(t0, t1), vpaddq_s32(t2, t3));
                        acc = vfmaq_f32(acc, vcvtq_f32_s32(sums4), vmulq_n_f32(wsc4, xb.scale));
                    };
                    step_k(0, acc0); step_k(1, acc1); step_k(2, acc2); step_k(3, acc3);
                }
                vst1q_f32(Y + size_t(m + 0) * R + r, acc0);
                vst1q_f32(Y + size_t(m + 1) * R + r, acc1);
                vst1q_f32(Y + size_t(m + 2) * R + r, acc2);
                vst1q_f32(Y + size_t(m + 3) * R + r, acc3);
            }
            for (; m < M; ++m) {
                float32x4_t acc = first_k ? b4 : vld1q_f32(Y + size_t(m) * R + r);
                for (int bi = 0; bi < bn; ++bi) {
                    const int b = b0 + bi;
                    const int8_t *wb = w_unp + bi * 256;
                    float32x4_t wsc4 = vld1q_f32(w_sc + bi * 4);
                    const ActQ8Lin64 &xb = Xq[size_t(m) * nb + b];
                    int8x16_t x0 = vld1q_s8(xb.q +  0), x1 = vld1q_s8(xb.q + 16);
                    int8x16_t x2 = vld1q_s8(xb.q + 32), x3 = vld1q_s8(xb.q + 48);
                    int32x4_t t0 = vdupq_n_s32(0), t1 = vdupq_n_s32(0), t2 = vdupq_n_s32(0), t3 = vdupq_n_s32(0);
                    t0 = neon_dot_s8(t0, vld1q_s8(wb +   0), x0); t0 = neon_dot_s8(t0, vld1q_s8(wb +  16), x1);
                    t0 = neon_dot_s8(t0, vld1q_s8(wb +  32), x2); t0 = neon_dot_s8(t0, vld1q_s8(wb +  48), x3);
                    t1 = neon_dot_s8(t1, vld1q_s8(wb +  64), x0); t1 = neon_dot_s8(t1, vld1q_s8(wb +  80), x1);
                    t1 = neon_dot_s8(t1, vld1q_s8(wb +  96), x2); t1 = neon_dot_s8(t1, vld1q_s8(wb + 112), x3);
                    t2 = neon_dot_s8(t2, vld1q_s8(wb + 128), x0); t2 = neon_dot_s8(t2, vld1q_s8(wb + 144), x1);
                    t2 = neon_dot_s8(t2, vld1q_s8(wb + 160), x2); t2 = neon_dot_s8(t2, vld1q_s8(wb + 176), x3);
                    t3 = neon_dot_s8(t3, vld1q_s8(wb + 192), x0); t3 = neon_dot_s8(t3, vld1q_s8(wb + 208), x1);
                    t3 = neon_dot_s8(t3, vld1q_s8(wb + 224), x2); t3 = neon_dot_s8(t3, vld1q_s8(wb + 240), x3);
                    int32x4_t sums4 = vpaddq_s32(vpaddq_s32(t0, t1), vpaddq_s32(t2, t3));
                    acc = vfmaq_f32(acc, vcvtq_f32_s32(sums4), vmulq_n_f32(wsc4, xb.scale));
                }
                vst1q_f32(Y + size_t(m) * R + r, acc);
            }
        }
    }
#endif
    for (; r < r1; ++r) {
        const int8_t *wr = wb_all + size_t(r) * C;
        const uint16_t *sr = lin.sc + size_t(r) * nb;
        float br = (add_bias && lin.bias) ? lin.bias[r] : 0.0f;
        for (int m = 0; m < M; ++m) {
            Y[size_t(m) * R + r] = br + dot_i8_q8_1row(wr, sr, Xq + size_t(m) * nb, nb);
        }
    }
}

static void lin_forward_ws(
    ActWorkspace &ws, const CpuLinearQ &lin, float *y, const QuantTables &qt, int n_threads, bool add_bias = true
) {
    const int M = ws.M, R = lin.R, C = lin.C, nb = C >> 6;
    if (M <= 0 || R <= 0 || C <= 0 || (C & 63) != 0) return;
    const size_t w_stride = size_t(lin.is_i8 ? C : (C >> 1));

    if (M == 1) {
        const size_t ops = size_t(R) * size_t(C);
        const int eff_threads = (ops < 250000ULL) ? 1 : n_threads;
        if (lin.is_i8) {
            const ActQ8Lin64 *xq = ws.get_lin(1);
            const int8_t *wb = reinterpret_cast<const int8_t *>(lin.w);
            parallel_for(R, eff_threads, [&](int r0, int r1) {
                int r = r0;
                for (; r + 4 <= r1; r += 4) {
                    float v[4];
                    dot_i8_q8_4rows_m1(
                        wb + size_t(r + 0) * w_stride, lin.sc + size_t(r + 0) * nb,
                        wb + size_t(r + 1) * w_stride, lin.sc + size_t(r + 1) * nb,
                        wb + size_t(r + 2) * w_stride, lin.sc + size_t(r + 2) * nb,
                        wb + size_t(r + 3) * w_stride, lin.sc + size_t(r + 3) * nb,
                        xq, nb, v
                    );
                    if (add_bias && lin.bias) {
                        for (int j = 0; j < 4; ++j) v[j] += lin.bias[r + j];
                    }
                    y[r] = v[0]; y[r + 1] = v[1]; y[r + 2] = v[2]; y[r + 3] = v[3];
                }
                for (; r < r1; ++r) {
                    float v = dot_i8_q8_1row(wb + size_t(r) * w_stride, lin.sc + size_t(r) * nb, xq, nb);
                    if (add_bias && lin.bias) v += lin.bias[r];
                    y[r] = v;
                }
            });
        } else {
            const ActQ8EO64 *xq = ws.get_eo(1);
            parallel_for(R, eff_threads, [&](int r0, int r1) {
                int r = r0;
                for (; r + 4 <= r1; r += 4) {
                    float v[4];
                    dot_u4_q8_4rows_m1(
                        lin.w + size_t(r + 0) * w_stride, lin.sc + size_t(r + 0) * nb,
                        lin.w + size_t(r + 1) * w_stride, lin.sc + size_t(r + 1) * nb,
                        lin.w + size_t(r + 2) * w_stride, lin.sc + size_t(r + 2) * nb,
                        lin.w + size_t(r + 3) * w_stride, lin.sc + size_t(r + 3) * nb,
                        xq, nb, qt, v
                    );
                    if (add_bias && lin.bias) {
                        for (int j = 0; j < 4; ++j) v[j] += lin.bias[r + j];
                    }
                    y[r] = v[0]; y[r + 1] = v[1]; y[r + 2] = v[2]; y[r + 3] = v[3];
                }
                for (; r < r1; ++r) {
                    float v = dot_u4_q8_1row(lin.w + size_t(r) * w_stride, lin.sc + size_t(r) * nb, xq, nb, qt);
                    if (add_bias && lin.bias) v += lin.bias[r];
                    y[r] = v;
                }
            });
        }
    } else {
        // Align per-thread row chunks to multiples of 4 so every worker hits the 4x4 SIMD micro-kernel!
        const int r_blocks = (R + 3) >> 2;
        if (lin.is_i8) {
            const ActQ8Lin64 *xq = ws.get_lin(n_threads);
            parallel_for(r_blocks, n_threads, [&](int b0, int b1) {
                int r0 = b0 * 4, r1 = std::min(R, b1 * 4);
                if (r0 < r1) gemm_i8_q8_slice(lin, xq, y, M, r0, r1, add_bias);
            });
        } else {
            const ActQ8EO64 *xq = ws.get_eo(n_threads);
            parallel_for(r_blocks, n_threads, [&](int b0, int b1) {
                int r0 = b0 * 4, r1 = std::min(R, b1 * 4);
                if (r0 < r1) gemm_u4_q8_slice(lin, xq, y, M, r0, r1, qt, add_bias);
            });
        }
    }
}

static inline void lin_forward(
    const float *x_rot, const CpuLinearQ &lin, float *y, int M, const QuantTables &qt, int n_threads, bool add_bias = true
) {
    thread_local ActWorkspace tls_ws;
    tls_ws.bind(x_rot, M, lin.C);
    lin_forward_ws(tls_ws, lin, y, qt, n_threads, add_bias);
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
    if (!data_ptr || ch == 0 || ch > 64 || sr < 1000 || sr > 768000 || (fmt != 1 && fmt != 3)) return false;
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
                uint32_t u = uint32_t(s[0]) | (uint32_t(s[1]) << 8) | (uint32_t(s[2]) << 16);
                if (u & 0x800000u) u |= 0xFF000000u;
                acc += double(int32_t(u)) / 8388608.0;
            } else if (fmt == 1 && bits == 32) { acc += double(int32_t(rd_u32_le(s))) / 2147483648.0; }
            else if (fmt == 1 && bits == 8) { acc += (double(s[0]) - 128.0) / 128.0; }
            else return false;
        }
        float mv = float(acc / double(ch));
        mono[i] = std::isfinite(mv) ? mv : 0.0f;
    }
    if (sr == 16000) { out = std::move(mono); return true; }
    double est_n = double(frames) * 16000.0 / double(sr);
    if (!(est_n >= 0.0) || est_n > double(1ULL << 29)) return false;
    size_t out_n = std::max<size_t>(1, size_t(std::llround(est_n)));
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
    std::vector<float> conv_dw_w_planar; // [9][enc_h] planar layout for contiguous SIMD depthwise conv!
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
    QuantTables qt;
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
        embed_is_fp16 = false;
        embed_fp16_ptr = nullptr;
        mel_fb = nullptr;
        enc_final_norm = nullptr;
        dec_final_norm = nullptr;
        for (int i = 0; i < 5; ++i) { pre_w[i].clear(); pre_b[i] = nullptr; }
        enc.clear();
        dec.clear();

        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { err = "Cannot open " + path; return false; }
        std::streamoff pos_end = f.tellg();
        if (pos_end < 16) { err = "Invalid or empty SPH3 file: " + path; return false; }
        size_t fsz = size_t(pos_end);
        f.seekg(0);
        uint8_t pre[16];
        f.read(reinterpret_cast<char *>(pre), 16);
        if (!f || f.gcount() != 16 || std::memcmp(pre, "SPH3V30\0", 8) != 0) { err = "Bad SPH3V30 header"; return false; }
        uint32_t ver = 0, hlen = 0;
        std::memcpy(&ver, pre + 8, 4);
        std::memcpy(&hlen, pre + 12, 4);
        if (ver != 3) { err = "Unsupported SPH3 version"; return false; }
        if (hlen == 0 || hlen > (64U << 20) || size_t(hlen) > fsz - 16ULL) { err = "Truncated or oversized SPH3 header"; return false; }
        std::string hdr_raw(size_t(hlen), '\0');
        f.read(hdr_raw.data(), std::streamsize(hlen));
        if (!f || size_t(f.gcount()) != size_t(hlen)) { err = "Truncated SPH3 header bytes"; return false; }

        const size_t data_sz = fsz - (16ULL + size_t(hlen));
        blob.resize(data_sz + 64ULL);
        uintptr_t raw_addr = reinterpret_cast<uintptr_t>(blob.data());
        uint8_t *aligned_base = reinterpret_cast<uint8_t *>((raw_addr + 63ULL) & ~uintptr_t(63));
        if (data_sz > 0) {
            f.read(reinterpret_cast<char *>(aligned_base), std::streamsize(data_sz));
            if (!f || size_t(f.gcount()) != data_sz) { err = "Truncated SPH3 payload"; return false; }
        }
        const uint8_t *base = aligned_base;

        JsonParser jp(hdr_raw.data(), hdr_raw.size());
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
        if (n_enc < 1 || n_enc > 256 || n_dec < 1 || n_dec > 128 || vocab_size < 1 || vocab_size > (1 << 20) ||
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
        float tmp_lut[16];
        for (int i = 0; i < 16; ++i) {
            tmp_lut[i] = float(la->arr[size_t(i)].as_double());
            if (!std::isfinite(tmp_lut[i])) { err = "Non-finite LUT16 entry"; return false; }
        }
        qt.init(tmp_lut);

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
                if ((size_t(osc) & 1ULL) != 0) {
                    err = "Misaligned scale offset in SPH3: " + nm;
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
            if ((reinterpret_cast<uintptr_t>(it->second.first) & 3ULL) != 0) {
                err = "Misaligned float32 tensor in SPH3: " + k;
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
            const uint8_t *hp = it->second.first;
            out_v.resize(it->second.second / 2);
            for (size_t i = 0; i < out_v.size(); ++i) {
                uint16_t hv = 0;
                std::memcpy(&hv, hp + i * 2, sizeof(hv));
                out_v[i] = f16_to_f32(hv);
            }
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
        std::vector<float> dw_tmp;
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
                !get_f16_vec(p + "conv.dw.w", size_t(enc_h) * 9ULL, dw_tmp)) return false;
            L.conv_dw_w_planar.resize(9ULL * size_t(enc_h));
            for (int c = 0; c < enc_h; ++c) {
                for (int kk = 0; kk < 9; ++kk) L.conv_dw_w_planar[size_t(kk) * enc_h + c] = dw_tmp[size_t(c) * 9 + kk];
            }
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
            if ((reinterpret_cast<uintptr_t>(eit->second.first) & 1ULL) != 0) {
                err = "Misaligned float16 dec.embed_tokens in SPH3";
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
            int j = 0;
#if defined(CUCKOO_SIMD_AVX2) && (defined(__F16C__) || defined(_MSC_VER))
            for (; j + 8 <= dec_h; j += 8) {
                _mm256_storeu_ps(out + j, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(row + j))));
            }
#endif
            for (; j < dec_h; ++j) out[j] = f16_to_f32(row[j]);
            return;
        }
        const int ng = dec_h >> 6;
        const uint16_t *sr = embed_tokens.sc + size_t(tok_id) * ng;
        if (embed_tokens.is_i8) {
            const int8_t *wr = reinterpret_cast<const int8_t *>(embed_tokens.w) + size_t(tok_id) * dec_h;
            for (int g = 0; g < ng; ++g) {
                float s = f16_to_f32(sr[g]) * kInv127;
                for (int j = 0; j < 64; ++j) out[g * 64 + j] = float(wr[g * 64 + j]) * s;
                fwht64_inplace(out + g * 64);
            }
        } else {
            const uint8_t *wr = embed_tokens.w + size_t(tok_id) * (dec_h >> 1);
            for (int g = 0; g < ng; ++g) {
                float s = f16_to_f32(sr[g]);
                for (int k = 0; k < 32; ++k) {
                    uint8_t b = wr[g * 32 + k];
                    out[g * 64 + k * 2] = qt.lut16[b & 0x0F] * s;
                    out[g * 64 + k * 2 + 1] = qt.lut16[b >> 4] * s;
                }
                fwht64_inplace(out + g * 64);
            }
        }
    }

    static inline void fused_swiglu_fwht64(const float *gate, const float *up, float *out_rot, int M, int D, int n_threads) {
        const int ng = D >> 6;
        parallel_for(M, (M >= 8) ? n_threads : 1, [&](int m0, int m1) {
            for (int m = m0; m < m1; ++m) {
                const float *gm = gate + size_t(m) * D;
                const float *um = up   + size_t(m) * D;
                float *om = out_rot + size_t(m) * D;
                for (int g = 0; g < ng; ++g) {
                    const float *gb = gm + g * 64, *ub = um + g * 64;
                    float *ob = om + g * 64;
#if defined(CUCKOO_SIMD_AVX2)
                    for (int j = 0; j < 64; j += 8) {
                        _mm256_storeu_ps(ob + j, _mm256_mul_ps(simd_silu256_f32(_mm256_loadu_ps(gb + j)), _mm256_loadu_ps(ub + j)));
                    }
#elif defined(CUCKOO_SIMD_NEON)
                    for (int j = 0; j < 64; j += 4) {
                        vst1q_f32(ob + j, vmulq_f32(simd_silu128_f32(vld1q_f32(gb + j)), vld1q_f32(ub + j)));
                    }
#else
                    for (int j = 0; j < 64; ++j) ob[j] = silu_f(gb[j]) * ub[j];
#endif
                    fwht64_inplace(ob);
                }
            }
        });
    }

    static inline void vec_add_scaled(float *dst, const float *src, float scale, size_t n) {
        size_t i = 0;
#if defined(CUCKOO_SIMD_AVX2)
        __m256 vs = _mm256_set1_ps(scale);
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vs, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
        }
#elif defined(CUCKOO_SIMD_NEON)
        float32x4_t vs = vdupq_n_f32(scale);
        for (; i + 4 <= n; i += 4) {
            vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vs, vld1q_f32(src + i)));
        }
#endif
        for (; i < n; ++i) dst[i] += scale * src[i];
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

    std::string transcribe_chunk(const float *pcm, size_t n_samples, const std::string &lang, const std::string &mode, bool pnc, int max_tokens, int n_threads, double &enc_s, double &dec_s, int &n_toks, float dither = kDefaultDither, bool anti_loop = true) const {
        if (n_samples == 0 || !pcm) {
            enc_s = 0.0; dec_s = 0.0; n_toks = 0;
            return "";
        }
        auto t0 = std::chrono::steady_clock::now();
        // 1. Parallel SIMD Mel Spectrogram (official dither=1e-5 before preemphasis 0.97)
        size_t L = std::max<size_t>(n_samples, 160);
        std::vector<float> wav(L, 0.0f);
        for (size_t i = 0; i < n_samples; ++i) wav[i] = std::isfinite(pcm[i]) ? pcm[i] : 0.0f;
        apply_deterministic_dither(wav.data(), L, dither);
        for (size_t i = L - 1; i >= 1; --i) wav[i] -= kPreemphasis * wav[i - 1];
        std::vector<float> xp(L + 512, 0.0f);
        std::memcpy(xp.data() + 256, wav.data(), L * sizeof(float));
        int T = std::max(1, std::min(int((xp.size() - 512) / 160 + 1), int(L / 160)));
        std::vector<float> mel(size_t(T) * 128, 0.0f);
        parallel_for(T, (T >= 32) ? n_threads : 1, [&](int t_beg, int t_end) {
            float re[512], im[512], pwr[257];
            for (int t = t_beg; t < t_end; ++t) {
                const float *fr = xp.data() + size_t(t) * 160;
                for (int i = 0; i < 512; ++i) { re[i] = fr[i] * win512[i]; im[i] = 0.0f; }
                fft512_radix2(re, im);
                for (int k = 0; k < 257; ++k) pwr[k] = re[k] * re[k] + im[k] * im[k];
                float *mt = mel.data() + size_t(t) * 128;
                for (int m = 0; m < 128; ++m) {
                    float acc = dot_f32_simd(mel_fb + m * 257, pwr, 257);
                    mt[m] = std::log(std::max(acc, 0.0f) + kLogZeroGuard);
                }
            }
        });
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
            std::vector<float> tmp_dw(size_t(256) * Hout * Wout, 0.0f), out(size_t(256) * Hout * Wout, 0.0f);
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
                        tmp_dw[(size_t(c) * Hout + oh) * Wout + ow] = acc;
                    }
                }
            });
            int HW = Hout * Wout;
            std::vector<float> tmp_t(size_t(HW) * 256);
            for (int ci = 0; ci < 256; ++ci) {
                const float *src = tmp_dw.data() + size_t(ci) * HW;
                for (int hw = 0; hw < HW; ++hw) tmp_t[size_t(hw) * 256 + ci] = src[hw];
            }
            parallel_for(256, n_threads, [&](int c0, int c1) {
                for (int co = c0; co < c1; ++co) {
                    const float *wr = pre_w[pw_i].data() + co * 256; float bc = pre_b[pw_i][co];
                    float *oc = out.data() + size_t(co) * HW;
                    for (int hw = 0; hw < HW; ++hw) {
                        oc[hw] = silu_f(bc + dot_f32_simd(tmp_t.data() + size_t(hw) * 256, wr, 256));
                    }
                }
            });
            return out;
        };
        auto b2 = run_dw_pw(a, T1, 64, T2, 32, 1, 2);
        auto b3 = run_dw_pw(b2, T2, 32, T3, 16, 3, 4);
        std::vector<float> flat_rot(size_t(T3) * 4096), x(size_t(T3) * enc_h);
        parallel_for(T3, (T3 >= 16) ? n_threads : 1, [&](int t_beg, int t_end) {
            for (int t = t_beg; t < t_end; ++t) {
                float *dst = flat_rot.data() + size_t(t) * 4096;
                for (int c = 0; c < 256; ++c) {
                    const float *src = b3.data() + (size_t(c) * T3 + t) * 16;
                    std::memcpy(dst + c * 16, src, 16 * sizeof(float));
                }
                for (int g = 0; g < 64; ++g) fwht64_inplace(dst + g * 64);
            }
        });
        ActWorkspace ws;
        ws.bind(flat_rot.data(), T3, 4096);
        lin_forward_ws(ws, pre_out, x.data(), qt, n_threads);

        // 3. Conformer Encoder Blocks
        std::vector<float> u(size_t(T3) * enc_h), ur(size_t(T3) * enc_h);
        std::vector<float> g1(size_t(T3) * enc_inter), u1(size_t(T3) * enc_inter), gr(size_t(T3) * enc_inter), tmp(size_t(T3) * enc_h);
        std::vector<float> q(size_t(T3) * enc_h), k(size_t(T3) * enc_h), v(size_t(T3) * enc_h), pw1(size_t(T3) * 2 * enc_h);
        const float attn_scale = 1.0f / std::sqrt(float(enc_hd));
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
            int j = 0;
#if defined(CUCKOO_SIMD_AVX2)
            for (; j + 8 <= half; j += 8) {
                __m256 cs = _mm256_loadu_ps(cs_row + j), sn = _mm256_loadu_ps(sn_row + j);
                __m256 v0 = _mm256_loadu_ps(vec + j), v1 = _mm256_loadu_ps(vec + j + half);
                _mm256_storeu_ps(vec + j,        _mm256_fnmadd_ps(v1, sn, _mm256_mul_ps(v0, cs)));
                _mm256_storeu_ps(vec + j + half, _mm256_fmadd_ps(v0, sn, _mm256_mul_ps(v1, cs)));
            }
#elif defined(CUCKOO_SIMD_NEON)
            for (; j + 4 <= half; j += 4) {
                float32x4_t cs = vld1q_f32(cs_row + j), sn = vld1q_f32(sn_row + j);
                float32x4_t v0 = vld1q_f32(vec + j), v1 = vld1q_f32(vec + j + half);
                vst1q_f32(vec + j,        vfmsq_f32(vmulq_f32(v0, cs), v1, sn));
                vst1q_f32(vec + j + half, vfmaq_f32(vmulq_f32(v1, cs), v0, sn));
            }
#endif
            for (; j < half; ++j) {
                float cs = cs_row[j], sn = sn_row[j];
                float v0 = vec[j], v1 = vec[j + half];
                vec[j] = v0 * cs - v1 * sn;
                vec[j + half] = v1 * cs + v0 * sn;
            }
        };

        for (int li = 0; li < n_enc; ++li) {
            const auto &Ly = enc[size_t(li)];
            // FFN1 (shared quantized ur across gate & up + fused SwiGLU + FWHT64)
            rmsnorm_fwht64_rows(x.data(), Ly.norm_ff1, ur.data(), T3, enc_h, eps, n_threads);
            ws.bind(ur.data(), T3, enc_h);
            lin_forward_ws(ws, Ly.ff1_gate, g1.data(), qt, n_threads);
            lin_forward_ws(ws, Ly.ff1_up,   u1.data(), qt, n_threads);
            fused_swiglu_fwht64(g1.data(), u1.data(), gr.data(), T3, enc_inter, n_threads);
            ws.bind(gr.data(), T3, enc_inter);
            lin_forward_ws(ws, Ly.ff1_down, tmp.data(), qt, n_threads);
            vec_add_scaled(x.data(), tmp.data(), enc_ff_scale, x.size());

            // Self-Attn (shared quantized ur across Q, K, V + full SIMD Q@K^T, Softmax, probs@V)
            rmsnorm_fwht64_rows(x.data(), Ly.norm_attn, ur.data(), T3, enc_h, eps, n_threads);
            ws.bind(ur.data(), T3, enc_h);
            lin_forward_ws(ws, Ly.attn_q, q.data(), qt, n_threads);
            lin_forward_ws(ws, Ly.attn_k, k.data(), qt, n_threads);
            lin_forward_ws(ws, Ly.attn_v, v.data(), qt, n_threads);
            parallel_for(T3, (T3 >= 16) ? n_threads : 1, [&](int t_beg, int t_end) {
                for (int t = t_beg; t < t_end; ++t) {
                    const float *cs_r = enc_cos.data() + size_t(t) * enc_half;
                    const float *sn_r = enc_sin.data() + size_t(t) * enc_half;
                    for (int h = 0; h < enc_heads; ++h) {
                        float *qh = q.data() + size_t(t) * enc_h + h * enc_hd;
                        float *kh = k.data() + size_t(t) * enc_h + h * enc_hd;
                        rmsnorm_row(qh, Ly.q_norm, qh, enc_hd, eps); apply_rope_tab(qh, cs_r, sn_r, enc_half);
                        rmsnorm_row(kh, Ly.k_norm, kh, enc_hd, eps); apply_rope_tab(kh, cs_r, sn_r, enc_half);
                    }
                }
            });
            const int total_hq = enc_heads * T3;
            parallel_for(total_hq, n_threads, [&](int idx0, int idx1) {
                std::vector<float> sc((size_t)T3);
                for (int idx = idx0; idx < idx1; ++idx) {
                    const int h = idx / T3;
                    const int qt_i = idx - h * T3;
                    const float *qh = q.data() + size_t(qt_i) * enc_h + h * enc_hd;
                    float mx = 0.0f;
                    for (int kt = 0; kt < T3; ++kt) {
                        const float *kh = k.data() + size_t(kt) * enc_h + h * enc_hd;
                        float s = dot_f32_simd(qh, kh, enc_hd) * attn_scale;
                        sc[size_t(kt)] = s;
                        if (kt == 0 || s > mx) mx = s;
                    }
                    float sm = softmax_exp_sum_simd(sc.data(), T3, mx);
                    float inv = 1.0f / std::max(sm, 1e-12f);
                    float *oh = u.data() + size_t(qt_i) * enc_h + h * enc_hd;
                    std::memset(oh, 0, size_t(enc_hd) * sizeof(float));
                    for (int kt = 0; kt < T3; ++kt) {
                        axpy_f32_simd(oh, sc[size_t(kt)] * inv, v.data() + size_t(kt) * enc_h + h * enc_hd, enc_hd);
                    }
                }
            });
            fwht64_rows(u.data(), ur.data(), T3, enc_h, n_threads);
            ws.bind(ur.data(), T3, enc_h);
            lin_forward_ws(ws, Ly.attn_o, tmp.data(), qt, n_threads);
            vec_add_scaled(x.data(), tmp.data(), 1.0f, x.size());

            // ConvModule (vectorized GLU + planar SIMD DepthwiseConv9 + SiLU + FWHT64)
            rmsnorm_fwht64_rows(x.data(), Ly.norm_conv, ur.data(), T3, enc_h, eps, n_threads);
            ws.bind(ur.data(), T3, enc_h);
            lin_forward_ws(ws, Ly.conv_pw1, pw1.data(), qt, n_threads);
            parallel_for(T3, (T3 >= 16) ? n_threads : 1, [&](int t_beg, int t_end) {
                for (int t = t_beg; t < t_end; ++t) {
                    const float *pa = pw1.data() + size_t(t) * 2 * enc_h;
                    const float *pb = pa + enc_h;
                    float *tm = tmp.data() + size_t(t) * enc_h;
                    int c = 0;
#if defined(CUCKOO_SIMD_AVX2)
                    __m256 vone = _mm256_set1_ps(1.0f);
                    for (; c + 8 <= enc_h; c += 8) {
                        __m256 va = _mm256_loadu_ps(pa + c), vb = _mm256_loadu_ps(pb + c);
                        __m256 sig = _mm256_div_ps(vone, _mm256_add_ps(vone, simd_exp256_f32(_mm256_sub_ps(_mm256_setzero_ps(), vb))));
                        _mm256_storeu_ps(tm + c, _mm256_mul_ps(va, sig));
                    }
#elif defined(CUCKOO_SIMD_NEON)
                    float32x4_t vone = vdupq_n_f32(1.0f);
                    for (; c + 4 <= enc_h; c += 4) {
                        float32x4_t va = vld1q_f32(pa + c), vb = vld1q_f32(pb + c);
                        float32x4_t sig = vdivq_f32(vone, vaddq_f32(vone, simd_exp128_f32(vnegq_f32(vb))));
                        vst1q_f32(tm + c, vmulq_f32(va, sig));
                    }
#endif
                    for (; c < enc_h; ++c) tm[c] = pa[c] / (1.0f + fast_exp_f32(-pb[c]));
                }
            });
            const int ng_enc = enc_h >> 6;
            parallel_for(T3, (T3 >= 16) ? n_threads : 1, [&](int t_beg, int t_end) {
                for (int t = t_beg; t < t_end; ++t) {
                    float *urt = ur.data() + size_t(t) * enc_h;
                    int c = 0;
#if defined(CUCKOO_SIMD_AVX2)
                    for (; c + 8 <= enc_h; c += 8) {
                        __m256 acc = _mm256_loadu_ps(Ly.conv_dw_b + c);
                        for (int kk = 0; kk < 9; ++kk) {
                            int ti = t + kk - 4;
                            if (ti >= 0 && ti < T3) {
                                acc = _mm256_fmadd_ps(
                                    _mm256_loadu_ps(tmp.data() + size_t(ti) * enc_h + c),
                                    _mm256_loadu_ps(Ly.conv_dw_w_planar.data() + size_t(kk) * enc_h + c),
                                    acc);
                            }
                        }
                        _mm256_storeu_ps(urt + c, simd_silu256_f32(acc));
                    }
#elif defined(CUCKOO_SIMD_NEON)
                    for (; c + 4 <= enc_h; c += 4) {
                        float32x4_t acc = vld1q_f32(Ly.conv_dw_b + c);
                        for (int kk = 0; kk < 9; ++kk) {
                            int ti = t + kk - 4;
                            if (ti >= 0 && ti < T3) {
                                acc = vfmaq_f32(
                                    acc,
                                    vld1q_f32(tmp.data() + size_t(ti) * enc_h + c),
                                    vld1q_f32(Ly.conv_dw_w_planar.data() + size_t(kk) * enc_h + c));
                            }
                        }
                        vst1q_f32(urt + c, simd_silu128_f32(acc));
                    }
#endif
                    for (; c < enc_h; ++c) {
                        float acc = Ly.conv_dw_b[c];
                        for (int kk = 0; kk < 9; ++kk) {
                            int ti = t + kk - 4;
                            if (ti >= 0 && ti < T3) acc += tmp[size_t(ti) * enc_h + c] * Ly.conv_dw_w_planar[size_t(kk) * enc_h + c];
                        }
                        urt[c] = silu_f(acc);
                    }
                    for (int g = 0; g < ng_enc; ++g) fwht64_inplace(urt + g * 64);
                }
            });
            ws.bind(ur.data(), T3, enc_h);
            lin_forward_ws(ws, Ly.conv_pw2, tmp.data(), qt, n_threads);
            vec_add_scaled(x.data(), tmp.data(), 1.0f, x.size());

            // FFN2
            rmsnorm_fwht64_rows(x.data(), Ly.norm_ff2, ur.data(), T3, enc_h, eps, n_threads);
            ws.bind(ur.data(), T3, enc_h);
            lin_forward_ws(ws, Ly.ff2_gate, g1.data(), qt, n_threads);
            lin_forward_ws(ws, Ly.ff2_up,   u1.data(), qt, n_threads);
            fused_swiglu_fwht64(g1.data(), u1.data(), gr.data(), T3, enc_inter, n_threads);
            ws.bind(gr.data(), T3, enc_inter);
            lin_forward_ws(ws, Ly.ff2_down, tmp.data(), qt, n_threads);
            vec_add_scaled(x.data(), tmp.data(), enc_ff_scale, x.size());
        }

        rmsnorm_fwht64_rows(x.data(), enc_final_norm, ur.data(), T3, enc_h, eps, n_threads);
        std::vector<float> enc_proj(size_t(T3) * dec_h), er(size_t(T3) * dec_h);
        ws.bind(ur.data(), T3, enc_h);
        lin_forward_ws(ws, enc_bridge, enc_proj.data(), qt, n_threads);
        fwht64_rows(enc_proj.data(), er.data(), T3, dec_h, n_threads);

        // Precompute Cross-Attention K & V across all n_dec layers sharing ONE quantized er!
        ws.bind(er.data(), T3, dec_h);
        std::vector<std::vector<float>> ck((size_t)n_dec), cv((size_t)n_dec);
        for (int li = 0; li < n_dec; ++li) {
            ck[li].resize(size_t(T3) * dec_h); cv[li].resize(size_t(T3) * dec_h);
            lin_forward_ws(ws, dec[li].ca_k, ck[li].data(), qt, n_threads);
            lin_forward_ws(ws, dec[li].ca_v, cv[li].data(), qt, n_threads);
            parallel_for(T3, (T3 >= 16) ? n_threads : 1, [&](int t_beg, int t_end) {
                for (int t = t_beg; t < t_end; ++t) {
                    for (int h = 0; h < dec_heads; ++h) {
                        float *p = ck[li].data() + size_t(t) * dec_h + h * dec_hd;
                        rmsnorm_row(p, dec[li].ca_k_norm, p, dec_hd, eps);
                    }
                }
            });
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
        std::vector<float> sc_buf((size_t)max_pos), csc_buf((size_t)T3);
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

        ActWorkspace dws;
        auto step = [&](int tok_id, int pos, bool need_logits) -> int {
            embed_lookup(tok_id, dx.data());
            const float *dcs_r = dec_cos.data() + size_t(pos) * dec_half;
            const float *dsn_r = dec_sin.data() + size_t(pos) * dec_half;
            for (int li = 0; li < n_dec; ++li) {
                const auto &Ly = dec[size_t(li)];
                // SA
                rmsnorm_row(dx.data(), Ly.self_norm, dur.data(), dec_h, eps);
                for (int g = 0; g < (dec_h >> 6); ++g) fwht64_inplace(dur.data() + g * 64);
                dws.bind(dur.data(), 1, dec_h);
                lin_forward_ws(dws, Ly.sa_q, dq.data(), qt, n_threads);
                lin_forward_ws(dws, Ly.sa_k, dk.data(), qt, n_threads);
                lin_forward_ws(dws, Ly.sa_v, dv.data(), qt, n_threads);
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
                const int slen = pos + 1;
                for (int h = 0; h < dec_heads; ++h) {
                    int kvh = h / gqa_ratio;
                    const float *qh = dq.data() + h * dec_hd;
                    float mx = 0.0f;
                    for (int t = 0; t < slen; ++t) {
                        const float *kh = sk[li].data() + (size_t(t) * dec_kv_heads + kvh) * dec_hd;
                        float s = dot_f32_simd(qh, kh, dec_hd) * d_scale;
                        sc_buf[size_t(t)] = s;
                        if (t == 0 || s > mx) mx = s;
                    }
                    float sm = softmax_exp_sum_simd(sc_buf.data(), slen, mx);
                    float inv = 1.0f / std::max(sm, 1e-12f);
                    float *oh = datt.data() + h * dec_hd;
                    std::memset(oh, 0, size_t(dec_hd) * sizeof(float));
                    for (int t = 0; t < slen; ++t) {
                        axpy_f32_simd(oh, sc_buf[size_t(t)] * inv, sv[li].data() + (size_t(t) * dec_kv_heads + kvh) * dec_hd, dec_hd);
                    }
                }
                fwht64_rows(datt.data(), dur.data(), 1, dec_h);
                dws.bind(dur.data(), 1, dec_h);
                lin_forward_ws(dws, Ly.sa_o, dtmp.data(), qt, n_threads);
                vec_add_scaled(dx.data(), dtmp.data(), 1.0f, size_t(dec_h));

                // CA
                rmsnorm_row(dx.data(), Ly.cross_norm, dur.data(), dec_h, eps);
                for (int g = 0; g < (dec_h >> 6); ++g) fwht64_inplace(dur.data() + g * 64);
                dws.bind(dur.data(), 1, dec_h);
                lin_forward_ws(dws, Ly.ca_q, dq.data(), qt, n_threads);
                for (int h = 0; h < dec_heads; ++h) {
                    float *qh = dq.data() + h * dec_hd;
                    rmsnorm_row(qh, Ly.ca_q_norm, qh, dec_hd, eps);
                    float mx = 0.0f;
                    for (int t = 0; t < T3; ++t) {
                        const float *kh = ck[li].data() + size_t(t) * dec_h + h * dec_hd;
                        float s = dot_f32_simd(qh, kh, dec_hd) * d_scale;
                        csc_buf[size_t(t)] = s;
                        if (t == 0 || s > mx) mx = s;
                    }
                    float sm = softmax_exp_sum_simd(csc_buf.data(), T3, mx);
                    float inv = 1.0f / std::max(sm, 1e-12f);
                    float *oh = datt.data() + h * dec_hd;
                    std::memset(oh, 0, size_t(dec_hd) * sizeof(float));
                    for (int t = 0; t < T3; ++t) {
                        axpy_f32_simd(oh, csc_buf[size_t(t)] * inv, cv[li].data() + size_t(t) * dec_h + h * dec_hd, dec_hd);
                    }
                }
                fwht64_rows(datt.data(), dur.data(), 1, dec_h);
                dws.bind(dur.data(), 1, dec_h);
                lin_forward_ws(dws, Ly.ca_o, dtmp.data(), qt, n_threads);
                vec_add_scaled(dx.data(), dtmp.data(), 1.0f, size_t(dec_h));

                // FFN
                rmsnorm_row(dx.data(), Ly.ffn_norm, dur.data(), dec_h, eps);
                for (int g = 0; g < (dec_h >> 6); ++g) fwht64_inplace(dur.data() + g * 64);
                dws.bind(dur.data(), 1, dec_h);
                lin_forward_ws(dws, Ly.ffn_gate, dg.data(),  qt, n_threads);
                lin_forward_ws(dws, Ly.ffn_up,   dup.data(), qt, n_threads);
                fused_swiglu_fwht64(dg.data(), dup.data(), dgr.data(), 1, dec_inter, 1);
                dws.bind(dgr.data(), 1, dec_inter);
                lin_forward_ws(dws, Ly.ffn_down, dtmp.data(), qt, n_threads);
                vec_add_scaled(dx.data(), dtmp.data(), 1.0f, size_t(dec_h));
            }
            if (!need_logits) return -1;
            rmsnorm_row(dx.data(), dec_final_norm, du.data(), dec_h, eps);
            if (embed_is_fp16) {
                parallel_for(vocab_size, n_threads, [&](int r0, int r1) {
                    for (int r = r0; r < r1; ++r) {
                        const uint16_t *wr = embed_fp16_ptr + size_t(r) * dec_h;
                        int j = 0;
                        float acc = 0.0f;
#if defined(CUCKOO_SIMD_AVX2) && (defined(__F16C__) || defined(_MSC_VER))
                        __m256 vacc0 = _mm256_setzero_ps(), vacc1 = _mm256_setzero_ps();
                        for (; j + 16 <= dec_h; j += 16) {
                            __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wr + j)));
                            __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wr + j + 8)));
                            vacc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(du.data() + j), vacc0);
                            vacc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(du.data() + j + 8), vacc1);
                        }
                        acc = hsum256_ps(_mm256_add_ps(vacc0, vacc1));
#endif
                        for (; j < dec_h; ++j) acc += du[size_t(j)] * f16_to_f32(wr[j]);
                        logits[size_t(r)] = acc;
                    }
                });
            } else {
                fwht64_rows(du.data(), dur.data(), 1, dec_h);
                dws.bind(dur.data(), 1, dec_h);
                lin_forward_ws(dws, embed_tokens, logits.data(), qt, n_threads, false);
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
            if (anti_loop) {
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
            }
            if (int(gen.size()) >= cap || pos >= max_pos - 1) break;
            nxt = step(nxt, pos++, true);
        }
        auto t2 = std::chrono::steady_clock::now();
        dec_s = std::chrono::duration<double>(t2 - t1).count();
        n_toks = int(gen.size());
        return vocab.decode(gen);
    }
};

static int run_self_test() {
    // 1. FWHT-64 roundtrip
    float v[64], orig[64];
    for (int i = 0; i < 64; ++i) { v[i] = std::sin(0.31f * i); orig[i] = v[i]; }
    fwht64_inplace(v); fwht64_inplace(v);
    float max_e = 0.0f;
    for (int i = 0; i < 64; ++i) max_e = std::max(max_e, std::abs(v[i] - orig[i]));

    // 2. UTF-8 RFC 3629 sanitizer
    std::string bad("ok\xC0\xAF\x00""end", 8);
    bool utf8_ok = (sanitize_utf8(bad) == "ok\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD""end");

    // 2b. Locale-independent JSON float parsing (comma LC_NUMERIC immunity)
    const char *prev_loc = std::setlocale(LC_NUMERIC, nullptr);
    std::string saved_loc = prev_loc ? prev_loc : "C";
    if (!std::setlocale(LC_NUMERIC, "de_DE.UTF-8")) std::setlocale(LC_NUMERIC, "ru_RU.UTF-8");
    const std::string loc_js = "{\"lut\":[-0.04814,1.5e-5,1.0]}";
    JsonParser ljp(loc_js.data(), loc_js.size());
    JsonVal ljv;
    bool loc_ok = ljp.parse(ljv) && ljv.get("lut") && ljv.get("lut")->arr.size() == 3 &&
                  std::abs(ljv.get("lut")->arr[0].num - (-0.04814)) < 1e-12 &&
                  std::abs(ljv.get("lut")->arr[1].num - 1.5e-5) < 1e-15;
    std::setlocale(LC_NUMERIC, saved_loc.c_str());

    // 3. Weight-free Q4xQ8 & Q8xQ8 GEMV (M=1) + GEMM (M=19, R=11, C=256) accuracy verification
    static const float kLut16[16] = {
        -1.0f, -0.76462f, -0.60124f, -0.46844f, -0.35224f, -0.24589f, -0.14543f, -0.04814f,
         0.04814f, 0.14543f, 0.24589f, 0.35224f, 0.46844f, 0.60124f, 0.76462f, 1.0f
    };
    QuantTables qt;
    qt.init(kLut16);
    constexpr int M = 19, R = 11, C = 256, nb = C >> 6;
    std::vector<float> X(size_t(M) * C), bias(R);
    for (size_t i = 0; i < X.size(); ++i) X[i] = 0.75f * std::cos(0.17f * float(i)) + 0.25f * std::sin(0.07f * float(i));
    for (int r = 0; r < R; ++r) bias[r] = 0.05f * float(r - 5);

    // 1.0f in IEEE-754 binary16 = 0x3C00
    std::vector<uint16_t> sc(size_t(R) * nb, 0x3C00u);
    std::vector<uint8_t> wu4(size_t(R) * (C >> 1));
    std::vector<int8_t>  wi8(size_t(R) * C);
    for (int r = 0; r < R; ++r) {
        for (int k = 0; k < (C >> 1); ++k) {
            int i0 = (r * 7 + k * 3) & 15;
            int i1 = (r * 11 + k * 5 + 3) & 15;
            wu4[size_t(r) * (C >> 1) + k] = uint8_t(i0 | (i1 << 4));
            wi8[size_t(r) * C + 2 * k]     = qt.lut16_i8[i0];
            wi8[size_t(r) * C + 2 * k + 1] = qt.lut16_i8[i1];
        }
    }
    CpuLinearQ q4_lin{false, R, C, wu4.data(), sc.data(), bias.data()};
    CpuLinearQ q8_lin{true,  R, C, reinterpret_cast<const uint8_t *>(wi8.data()), sc.data(), bias.data()};

    std::vector<float> y4(size_t(M) * R), y8(size_t(M) * R), y4_m1(R), y8_m1(R);
    lin_forward(X.data(), q4_lin, y4.data(), M, qt, 4);
    lin_forward(X.data(), q8_lin, y8.data(), M, qt, 2);
    lin_forward(X.data(), q4_lin, y4_m1.data(), 1, qt, 4);
    lin_forward(X.data(), q8_lin, y8_m1.data(), 1, qt, 2);

    double err_sq4 = 0.0, err_sq8 = 0.0, ref_sq = 0.0;
    float m1_diff = 0.0f, exact_q_diff = 0.0f;
    for (int r = 0; r < R; ++r) {
        m1_diff = std::max(m1_diff, std::abs(y4[r] - y4_m1[r]));
        m1_diff = std::max(m1_diff, std::abs(y8[r] - y8_m1[r]));
    }
    for (int m = 0; m < M; ++m) {
        int8_t xq_ref[C];
        float xsc_ref[nb];
        for (int b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(X[size_t(m) * C + b * 64 + i]));
            xsc_ref[b] = amax * kInv127Sq;
            float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            for (int i = 0; i < 64; ++i) {
                xq_ref[b * 64 + i] = int8_t(std::clamp(int(std::lrintf(X[size_t(m) * C + b * 64 + i] * inv)), -127, 127));
            }
        }
        for (int r = 0; r < R; ++r) {
            float ref = bias[r], qref = bias[r];
            for (int b = 0; b < nb; ++b) {
                int32_t isum = 0;
                for (int k = 0; k < 32; ++k) {
                    int col = b * 64 + 2 * k;
                    uint8_t byte = wu4[size_t(r) * (C >> 1) + b * 32 + k];
                    ref += kLut16[byte & 0x0F] * X[size_t(m) * C + col];
                    ref += kLut16[byte >> 4]   * X[size_t(m) * C + col + 1];
                    isum += int32_t(qt.lut16_i8[byte & 0x0F]) * int32_t(xq_ref[col]);
                    isum += int32_t(qt.lut16_i8[byte >> 4])   * int32_t(xq_ref[col + 1]);
                }
                qref += float(isum) * xsc_ref[b];
            }
            exact_q_diff = std::max(exact_q_diff, std::abs(y4[size_t(m) * R + r] - qref));
            exact_q_diff = std::max(exact_q_diff, std::abs(y8[size_t(m) * R + r] - qref));
            double d4 = double(y4[size_t(m) * R + r]) - double(ref);
            double d8 = double(y8[size_t(m) * R + r]) - double(ref);
            err_sq4 += d4 * d4;
            err_sq8 += d8 * d8;
            ref_sq  += double(ref) * double(ref);
        }
    }
    double rel4 = std::sqrt(err_sq4 / std::max(ref_sq, 1e-12));
    double rel8 = std::sqrt(err_sq8 / std::max(ref_sq, 1e-12));
    bool q_ok = (exact_q_diff < 1e-4f && rel4 < 0.030 && rel8 < 0.030 && m1_diff < 1e-4f);
    bool all_ok = (max_e < 1e-5f && utf8_ok && loc_ok && q_ok);

    std::printf("[%s] Cohere CPU C++17 self-test: FWHT64_RT=%.2e | Q_EXACT=%.2e | Q4_REL=%.4f | Q8_REL=%.4f | M1_DIFF=%.2e | UTF8=%s | LOCALE=%s\n",
                all_ok ? "PASS" : "FAIL", max_e, exact_q_diff, rel4, rel8, m1_diff, utf8_ok ? "OK" : "FAIL", loc_ok ? "OK" : "FAIL");
    return all_ok ? 0 : 1;
}

} // namespace cuckoo_cpu

int main(int argc, char **argv) {
    std::string sph, wav, lang = "en", mode = "verbatim", out_path, json_path;
    int threads = int(std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
    int max_tokens = 512;
    bool pnc = true;
    bool anti_loop = true;
    float dither = cuckoo_cpu::kDefaultDither;
    auto print_usage = [&](const char *prog) {
        std::fprintf(stderr,
                     "Usage: %s --self-test | -m/--sph <model.sph> -w/--wav/--audio <audio.wav> "
                     "[-l/--lang en|auto|...] [--mode clean|verbatim] [--no-pnc] [--no-anti-loop] "
                     "[--dither 1e-5] [--max-tokens N] [-t/--threads N] [--out file] [--json file]\n",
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
        else if (a == "--no-anti-loop") anti_loop = false;
        else if (a == "--dither" && need()) {
            std::istringstream iss(argv[++i]);
            iss.imbue(std::locale::classic());
            double dv = 0.0;
            if (!(iss >> dv) || !iss.eof() || !std::isfinite(dv) || dv < 0.0 || dv > 1e-2) {
                std::fprintf(stderr, "Invalid --dither (expected 0..1e-2)\n");
                return 1;
            }
            dither = float(dv);
        }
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
        std::string t = eng.transcribe_chunk(pcm.data() + sp.first, sp.second - sp.first, lang, mode, pnc, max_tokens, threads, es, ds, nt, dither, anti_loop);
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
