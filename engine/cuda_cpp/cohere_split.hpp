/*
 * cohere_split.hpp - Byte-identical Cohere >35s energy-valley audio chunker (shared by CUDA & CPU)
 * =================================================================================================
 */
#pragma once

#include "cohere_arch.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace cuckoo_cohere {

inline std::vector<std::pair<size_t, size_t>> split_audio_cohere_energy(const float *pcm, size_t n) {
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

} // namespace cuckoo_cohere
