/*
 * cohere_vocab.hpp - Cohere SentencePiece BPE decoder and prompt builder
 * ======================================================================
 */
#pragma once

#include "cohere_utf.hpp"
#include "sph_json.hpp"

#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cuckoo_cohere {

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

} // namespace cuckoo_cohere
