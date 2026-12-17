/*
 * main_cohere_cuda.cpp - Zero-Python C++17 / CUDA CLI for Cohere Transcribe 2.0 Cuckoo (SPH3V30 v3)
 * =================================================================================================
 * Usage:
 *   cuckoo_cohere_cuda --self-test [--device N]
 *   cuckoo_cohere_cuda -m <model.sph> -w <16k_mono.wav> [-l auto|en|de|...]
 *                      [--mode clean|verbatim] [--no-pnc] [--max-tokens N]
 *                      [--out text.txt] [--json out.json]
 */

#include "cuckoo_cohere_api.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static void print_usage(const char *prog) {
    std::fprintf(stderr,
                 "Usage: %s --self-test [--device N] | -m/--sph <model.sph> -w/--audio <16k_mono.wav> [-w <wav2> ...] "
                 "[-l/--lang auto|ar|de|el|en|es|fr|it|ja|ko|nl|pl|pt|vi|zh] "
                 "[--mode clean|verbatim] [--no-pnc] [--max-tokens N] [--device N] "
                 "[--enc-batch N] [--dec-batch N] [--strict-gemv] [--no-anti-loop] "
                 "[--out file] [--json file]\n",
                 prog);
}

static uint16_t rd_u16(const uint8_t *p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
static uint32_t rd_u32(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

static bool load_wav_16k_mono(const std::string &path, std::vector<float> &out, std::string &err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) { err = "Cannot open WAV: " + path; return false; }
    std::streamoff pos_end = ifs.tellg();
    if (pos_end < 44 || pos_end > std::streamoff(1ULL << 31)) { err = "WAV file too small or invalid: " + path; return false; }
    size_t sz = size_t(pos_end);
    std::vector<uint8_t> buf(sz);
    ifs.seekg(0);
    ifs.read(reinterpret_cast<char *>(buf.data()), std::streamsize(sz));
    if (!ifs || size_t(ifs.gcount()) != sz) { err = "Failed reading WAV: " + path; return false; }
    if (std::memcmp(buf.data(), "RIFF", 4) != 0 || std::memcmp(buf.data() + 8, "WAVE", 4) != 0) {
        err = "Not a RIFF/WAVE file (convert mp3/m4a/flac via ffmpeg or use run_cohere.py): " + path;
        return false;
    }
    uint16_t fmt = 0, ch = 0, bits = 0;
    uint32_t sr = 0;
    const uint8_t *data_ptr = nullptr;
    uint32_t data_sz = 0;
    size_t pos = 12;
    while (pos + 8 <= sz) {
        uint32_t csz = rd_u32(buf.data() + pos + 4);
        if (size_t(csz) > sz - (pos + 8)) break;
        if (std::memcmp(buf.data() + pos, "fmt ", 4) == 0 && csz >= 16) {
            fmt = rd_u16(buf.data() + pos + 8);
            ch = rd_u16(buf.data() + pos + 10);
            sr = rd_u32(buf.data() + pos + 12);
            bits = rd_u16(buf.data() + pos + 22);
            if (fmt == 0xFFFE && csz >= 26) fmt = rd_u16(buf.data() + pos + 8 + 24);
        } else if (std::memcmp(buf.data() + pos, "data", 4) == 0) {
            data_ptr = buf.data() + pos + 8;
            data_sz = csz;
        }
        size_t adv = 8ULL + size_t(csz) + size_t(csz & 1U);
        if (adv > sz - pos) break;
        pos += adv;
    }
    if (!data_ptr || ch == 0 || ch > 64 || sr < 1000 || sr > 768000 || (fmt != 1 && fmt != 3)) {
        err = "Unsupported WAV format (expected PCM8/16/24/32 or IEEE float32/64, 1..768 kHz)";
        return false;
    }
    size_t bps = bits / 8;
    if (bps == 0) { err = "Invalid WAV bit depth"; return false; }
    size_t frames = data_sz / (bps * ch);
    if (frames == 0) { out.clear(); return true; }
    std::vector<float> mono(frames, 0.0f);
    for (size_t i = 0; i < frames; ++i) {
        double acc = 0.0;
        for (uint16_t c = 0; c < ch; ++c) {
            const uint8_t *s = data_ptr + (i * ch + c) * bps;
            if (fmt == 3 && bits == 32) {
                float v = 0.0f;
                std::memcpy(&v, s, 4);
                acc += std::isfinite(v) ? double(v) : 0.0;
            } else if (fmt == 3 && bits == 64) {
                double v = 0.0;
                std::memcpy(&v, s, 8);
                acc += std::isfinite(v) ? v : 0.0;
            } else if (fmt == 1 && bits == 16) {
                int16_t v = int16_t(rd_u16(s));
                acc += double(v) / 32768.0;
            } else if (fmt == 1 && bits == 24) {
                uint32_t u = uint32_t(s[0]) | (uint32_t(s[1]) << 8) | (uint32_t(s[2]) << 16);
                if (u & 0x800000u) u |= 0xFF000000u;
                acc += double(int32_t(u)) / 8388608.0;
            } else if (fmt == 1 && bits == 32) {
                int32_t v = int32_t(rd_u32(s));
                acc += double(v) / 2147483648.0;
            } else if (fmt == 1 && bits == 8) {
                acc += (double(s[0]) - 128.0) / 128.0;
            } else {
                err = "Unsupported WAV bit depth";
                return false;
            }
        }
        float mv = float(acc / double(ch));
        mono[i] = std::isfinite(mv) ? mv : 0.0f;
    }
    if (sr == 16000) {
        out = std::move(mono);
        return true;
    }
    double est_n = double(frames) * 16000.0 / double(sr);
    if (!(est_n >= 0.0) || est_n > double(1ULL << 29)) {
        err = "Resampled WAV length out of bounds";
        return false;
    }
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

static bool write_file(const std::string &path, const std::string &data, std::string &err) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) { err = "Failed to open output file: " + path; return false; }
    ofs.write(data.data(), std::streamsize(data.size()));
    if (!ofs) { err = "Failed writing output file: " + path; return false; }
    return true;
}

int main(int argc, char **argv) {
    std::string sph_path, lang = "auto", mode = "verbatim";
    std::vector<std::string> wav_paths;
    std::string out_path, json_path;
    int device_id = 0;
    int max_tokens = 512;
    int enc_batch = 0;
    int dec_batch = 0;
    bool strict_gemv = false;
    bool anti_loop = true;
    bool force_batch = false;
    bool pnc = true;
    bool do_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](int k = 1) { return i + k < argc; };
        if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else if (a == "--self-test") do_test = true;
        else if ((a == "-m" || a == "--sph") && need()) sph_path = argv[++i];
        else if ((a == "-w" || a == "--wav" || a == "--audio") && need()) wav_paths.emplace_back(argv[++i]);
        else if ((a == "-l" || a == "--lang") && need()) lang = argv[++i];
        else if (a == "--mode" && need()) mode = argv[++i];
        else if (a == "--no-pnc") pnc = false;
        else if (a == "--strict-gemv") { strict_gemv = true; force_batch = true; }
        else if (a == "--no-anti-loop") { anti_loop = false; force_batch = true; }
        else if (a == "--enc-batch" && need()) {
            char *ep = nullptr;
            long v = std::strtol(argv[++i], &ep, 10);
            if (ep == argv[i] || *ep != '\0' || v < 0 || v > 2048) {
                std::fprintf(stderr, "[ERROR] Invalid --enc-batch (expected 0..2048)\n");
                return 1;
            }
            enc_batch = int(v);
            force_batch = true;
        } else if (a == "--dec-batch" && need()) {
            char *ep = nullptr;
            long v = std::strtol(argv[++i], &ep, 10);
            if (ep == argv[i] || *ep != '\0' || v < 0 || v > 4096) {
                std::fprintf(stderr, "[ERROR] Invalid --dec-batch (expected 0..4096)\n");
                return 1;
            }
            dec_batch = int(v);
            force_batch = true;
        } else if ((a == "-d" || a == "--device") && need()) {
            std::string dv = argv[++i];
            if (dv.rfind("cuda:", 0) == 0) dv = dv.substr(5);
            if (dv != "cuda" && dv != "auto") {
                char *ep = nullptr;
                long v = std::strtol(dv.c_str(), &ep, 10);
                if (!*dv.c_str() || ep == dv.c_str() || *ep != '\0' || v < 0 || v > 63) {
                    std::fprintf(stderr, "[ERROR] Invalid --device (expected 0..63)\n");
                    return 1;
                }
                device_id = int(v);
            }
        } else if (a == "--max-tokens" && need()) {
            char *ep = nullptr;
            long v = std::strtol(argv[++i], &ep, 10);
            if (ep == argv[i] || *ep != '\0' || v < 1 || v > 4096) {
                std::fprintf(stderr, "[ERROR] Invalid --max-tokens (expected 1..4096)\n");
                return 1;
            }
            max_tokens = int(v);
        }
        else if (a == "--out" && need()) out_path = argv[++i];
        else if (a == "--json" && need()) json_path = argv[++i];
        else {
            std::fprintf(stderr, "[ERROR] Unknown or incomplete option: %s\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (do_test) {
        char rep[1024] = {};
        int rc = cuckoo_cohere_cuda_self_test(device_id, rep, sizeof(rep));
        std::printf("%s\n", rep);
        return rc;
    }

    if (max_tokens < 1 || (mode != "clean" && mode != "verbatim") || sph_path.empty() || wav_paths.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    void *handle = nullptr;
    char err_buf[1024] = {};
    if (cuckoo_cohere_cuda_create(sph_path.c_str(), device_id, &handle, err_buf, sizeof(err_buf)) != 0) {
        std::fprintf(stderr, "[ERROR] %s\n", err_buf);
        return 1;
    }

    double load_s = 0.0, weights_gib = 0.0, peak_gib = 0.0;

    if (wav_paths.size() > 1 || force_batch) {
        std::vector<float> pcm_concat;
        std::vector<size_t> offsets;
        offsets.reserve(wav_paths.size() + 1);
        offsets.push_back(0);
        for (const std::string &wp : wav_paths) {
            std::vector<float> w;
            std::string werr;
            if (!load_wav_16k_mono(wp, w, werr)) {
                std::fprintf(stderr, "[ERROR] %s\n", werr.c_str());
                cuckoo_cohere_cuda_destroy(handle);
                return 1;
            }
            pcm_concat.insert(pcm_concat.end(), w.begin(), w.end());
            offsets.push_back(pcm_concat.size());
        }
        char *json_ptr = nullptr;
        int rc = cuckoo_cohere_cuda_transcribe_pcm_batch_json(
            handle, pcm_concat.empty() ? nullptr : pcm_concat.data(), offsets.data(), wav_paths.size(),
            lang.c_str(), mode.c_str(), int(pnc), max_tokens, enc_batch, dec_batch, int(strict_gemv), int(anti_loop),
            &json_ptr, err_buf, sizeof(err_buf));
        cuckoo_cohere_cuda_get_stats(handle, &load_s, &weights_gib, &peak_gib);
        if (rc != 0 || !json_ptr) {
            std::fprintf(stderr, "[ERROR] %s\n", err_buf);
            cuckoo_cohere_cuda_destroy(handle);
            return 1;
        }
        std::string js(json_ptr);
        cuckoo_cohere_cuda_free_str(json_ptr);
        cuckoo_cohere_cuda_destroy(handle);
        std::fprintf(stderr, "[CUDA-BATCH n=%zu] load=%.2fs | weights=%.3f GiB | peak_alloc=%.3f GiB\n",
                     wav_paths.size(), load_s, weights_gib, peak_gib);
        std::printf("%s\n", js.c_str());
        if (!json_path.empty()) {
            std::string ferr;
            if (!write_file(json_path, js + "\n", ferr)) {
                std::fprintf(stderr, "[ERROR] %s\n", ferr.c_str());
                return 1;
            }
        }
        return 0;
    }

    std::vector<float> pcm;
    std::string werr;
    if (!load_wav_16k_mono(wav_paths[0], pcm, werr)) {
        std::fprintf(stderr, "[ERROR] %s\n", werr.c_str());
        cuckoo_cohere_cuda_destroy(handle);
        return 1;
    }

    char *json_ptr = nullptr;
    int rc = cuckoo_cohere_cuda_transcribe_pcm_json(
        handle, pcm.data(), pcm.size(),
        lang.c_str(), mode.c_str(), int(pnc), max_tokens,
        &json_ptr, err_buf, sizeof(err_buf));
    cuckoo_cohere_cuda_get_stats(handle, &load_s, &weights_gib, &peak_gib);
    if (rc != 0 || !json_ptr) {
        std::fprintf(stderr, "[ERROR] %s\n", err_buf);
        cuckoo_cohere_cuda_destroy(handle);
        return 1;
    }

    std::string js(json_ptr);
    cuckoo_cohere_cuda_free_str(json_ptr);
    cuckoo_cohere_cuda_destroy(handle);

    std::fprintf(stderr, "[CUDA] load=%.2fs | weights=%.3f GiB | peak_alloc=%.3f GiB\n",
                 load_s, weights_gib, peak_gib);
    std::printf("%s\n", js.c_str());

    if (!json_path.empty()) {
        std::string ferr;
        if (!write_file(json_path, js + "\n", ferr)) {
            std::fprintf(stderr, "[ERROR] %s\n", ferr.c_str());
            return 1;
        }
    }
    if (!out_path.empty()) {
        // Extract JSON "text" value cleanly
        std::string text;
        size_t kpos = js.find("\"text\":\"");
        if (kpos != std::string::npos) {
            size_t p = kpos + 8;
            while (p < js.size() && js[p] != '"') {
                if (js[p] == '\\' && p + 1 < js.size()) {
                    char c = js[++p];
                    if (c == 'n') text.push_back('\n');
                    else if (c == 'r') text.push_back('\r');
                    else if (c == 't') text.push_back('\t');
                    else if (c == 'b') text.push_back('\b');
                    else if (c == 'f') text.push_back('\f');
                    else if (c == 'u' && p + 4 < js.size()) {
                        unsigned cp = 0;
                        bool ok_hex = true;
                        for (int h = 1; h <= 4; ++h) {
                            char hc = js[p + size_t(h)];
                            cp <<= 4;
                            if (hc >= '0' && hc <= '9') cp |= unsigned(hc - '0');
                            else if (hc >= 'a' && hc <= 'f') cp |= unsigned(10 + hc - 'a');
                            else if (hc >= 'A' && hc <= 'F') cp |= unsigned(10 + hc - 'A');
                            else { ok_hex = false; break; }
                        }
                        if (ok_hex) {
                            if (cp <= 0x7Fu) text.push_back(char(cp));
                            else if (cp <= 0x7FFu) {
                                text.push_back(char(0xC0u | (cp >> 6)));
                                text.push_back(char(0x80u | (cp & 0x3Fu)));
                            } else {
                                text.push_back(char(0xE0u | (cp >> 12)));
                                text.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
                                text.push_back(char(0x80u | (cp & 0x3Fu)));
                            }
                            p += 4;
                        } else {
                            text.push_back(c);
                        }
                    } else text.push_back(c);
                } else {
                    text.push_back(js[p]);
                }
                ++p;
            }
        }
        std::string ferr;
        if (!write_file(out_path, text + "\n", ferr)) {
            std::fprintf(stderr, "[ERROR] %s\n", ferr.c_str());
            return 1;
        }
    }
    return 0;
}
