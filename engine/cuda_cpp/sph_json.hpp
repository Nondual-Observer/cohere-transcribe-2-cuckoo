/*
 * sph_json.hpp - Minimal RFC 8259 JSON parser for SPH3V30 headers & Cohere vocab (zero deps)
 * ==========================================================================================
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <locale>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace cuckoo_cohere {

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

} // namespace cuckoo_cohere
