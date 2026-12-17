/*
 * cohere_utf.hpp - RFC 3629 UTF-8 sanitization, JSON escaping, locale-invariant formatting, and CJK join rules
 * ============================================================================================================
 * Replaces locale-dependent `snprintf("%.4f")` with classic-locale/to_chars formatting so JSON output
 * never emits commas under LC_NUMERIC=de_DE.UTF-8 or similar locales.
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>

namespace cuckoo_cohere {

// RFC 3629 strict UTF-8 sanitizer (replaces ill-formed sequences and '\0' with U+FFFD)
inline std::string sanitize_utf8(const std::string &in) {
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

inline std::string json_escape(const std::string &raw) {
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
                    static const char kHex[] = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4) & 0xF]);
                    out.push_back(kHex[c & 0xF]);
                } else {
                    out.push_back(char(c));
                }
        }
    }
    return out;
}

/** True if UTF-8 string contains Japanese Kana or CJK Ideographs (no ASCII space between chunks). */
inline bool contains_ja_zh_script(const std::string &utf8) {
    const unsigned char *b = reinterpret_cast<const unsigned char *>(utf8.data());
    const size_t n = utf8.size();
    for (size_t i = 0; i < n; ) {
        unsigned char c0 = b[i];
        uint32_t cp = 0;
        if (c0 < 0x80) {
            cp = c0;
            i += 1;
        } else if ((c0 & 0xE0) == 0xC0 && i + 1 < n) {
            cp = ((uint32_t(c0 & 0x1F) << 6) | uint32_t(b[i + 1] & 0x3F));
            i += 2;
        } else if ((c0 & 0xF0) == 0xE0 && i + 2 < n) {
            cp = ((uint32_t(c0 & 0x0F) << 12) | (uint32_t(b[i + 1] & 0x3F) << 6) | uint32_t(b[i + 2] & 0x3F));
            i += 3;
        } else if ((c0 & 0xF8) == 0xF0 && i + 3 < n) {
            cp = ((uint32_t(c0 & 0x07) << 18) | (uint32_t(b[i + 1] & 0x3F) << 12) |
                  (uint32_t(b[i + 2] & 0x3F) << 6) | uint32_t(b[i + 3] & 0x3F));
            i += 4;
        } else {
            i += 1;
            continue;
        }
        // Hiragana (3040-309F), Katakana (30A0-30FF), Halfwidth Katakana (FF65-FF9F),
        // CJK Unified/Compatibility Ideographs (3400-4DBF, 4E00-9FFF, F900-FAFF, 20000-2A6DF).
        // Note: Korean Hangul (AC00-D7AF) uses spaces and is intentionally excluded.
        if ((cp >= 0x3040u && cp <= 0x30FFu) ||
            (cp >= 0x3400u && cp <= 0x4DBFu) ||
            (cp >= 0x4E00u && cp <= 0x9FFFu) ||
            (cp >= 0xF900u && cp <= 0xFAFFu) ||
            (cp >= 0xFF65u && cp <= 0xFF9Fu) ||
            (cp >= 0x20000u && cp <= 0x2A6DFu)) {
            return true;
        }
    }
    return false;
}

inline bool should_omit_chunk_space(const std::string &lang, const std::string &prev_text, const std::string &next_chunk) {
    if (lang == "ja" || lang == "zh") return true;
    if (lang.empty() || lang == "auto" || lang == "detect") {
        return contains_ja_zh_script(prev_text) || contains_ja_zh_script(next_chunk);
    }
    return false;
}

/** Thread-safe, strictly locale-independent (classic "." decimal separator) Cohere JSON result formatter. */
inline std::string format_cohere_result_json(
    const std::string &text,
    double audio_s,
    double enc_s,
    double dec_s,
    double tot_s,
    double rtfx,
    int tokens,
    size_t chunks
) {
    auto safe_d = [](double v) -> double { return std::isfinite(v) ? v : 0.0; };
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "{\"text\":\"" << json_escape(text) << "\""
        << std::fixed
        << ",\"audio_s\":" << std::setprecision(4) << safe_d(audio_s)
        << ",\"enc_s\":" << std::setprecision(5) << safe_d(enc_s)
        << ",\"dec_s\":" << std::setprecision(5) << safe_d(dec_s)
        << ",\"total_s\":" << std::setprecision(5) << safe_d(tot_s)
        << ",\"rtfx\":" << std::setprecision(2) << safe_d(rtfx)
        << ",\"tokens\":" << tokens
        << ",\"chunks\":" << chunks
        << "}";
    return oss.str();
}

} // namespace cuckoo_cohere
