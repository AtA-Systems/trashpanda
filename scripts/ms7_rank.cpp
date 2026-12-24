// Sparse FTS5 BM25 scorer. All buffers are owned by ms7_rank.py.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <new>
#include <numeric>
#include <utility>
#include <vector>

using Index = std::uint32_t;
using Hit = std::pair<double, Index>;

// Best first, so the heap root is the worst retained hit.
static bool better(Hit a, Hit b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
}

extern "C" int score(Index n, Index terms, Index queries,
                     const Index* lengths, const Index* starts,
                     const Index* docs, const Index* frequencies,
                     const Index* offsets, const Index* tokens,
                     const std::int32_t* positives, std::int32_t* ids,
                     double* scores) try {
    const double avg = std::accumulate(lengths, lengths + n, 0.0) / n;
    std::vector<double> weights(starts[terms]), sums(n);
    for (Index t = 0; t < terms; ++t) {
        const Index df = starts[t + 1] - starts[t];
        double idf = std::log((n - df + 0.5) / (df + 0.5));
        if (idf <= 0) idf = 1e-6;
        for (Index p = starts[t]; p < starts[t + 1]; ++p) {
            const double f = frequencies[p];
            const double norm = 1.2 * (0.25 + 0.75 * lengths[docs[p]] / avg);
            weights[p] = idf * ((f * 2.2) / (f + norm));
        }
    }
    for (Index q = 0; q < queries; ++q) {
        // Preserve phrase order, including distinct words folded to the same term.
        for (Index j = offsets[q]; j < offsets[q + 1]; ++j) {
            const Index t = tokens[j];
            for (Index p = starts[t]; p < starts[t + 1]; ++p)
                sums[docs[p]] += weights[p];
        }
        std::array<Hit, 20> heap;
        auto end = heap.begin();
        const auto positive = positives[q];
        const double support = positive < 0 ? 0 : sums[positive];
        // Scanning in rowid order means later ties never displace earlier hits.
        double cutoff = 0;
        for (Index d = 0; d < n; ++d) {
            const double value = sums[d];
            sums[d] = 0;
            if (value <= cutoff) continue;
            if (end == heap.end()) {
                std::pop_heap(heap.begin(), end, better);
                --end;
            }
            *end++ = {value, d};
            std::push_heap(heap.begin(), end, better);
            if (end == heap.end()) cutoff = heap.front().first;
        }
        std::sort_heap(heap.begin(), end, better);
        bool append = positive >= 0;
        for (auto it = heap.begin(); it != end; ++it) {
            if (it->second == static_cast<Index>(positive)) append = false;
            *ids++ = it->second;
            *scores++ = it->first;
        }
        if (append) {
            *ids++ = positive;
            *scores++ = support;
        }
        *ids++ = -1;
        ++scores;
    }
    return 0;
} catch (const std::bad_alloc&) {
    return -1;
}
