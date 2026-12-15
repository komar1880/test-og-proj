// ============================================================================
//  dynamic_programming.cpp  -  0/1 Knapsack by dynamic programming
//
//  A. Top-down (recursion + memoization)
//     State      : F(i, c) = best value obtainable with items i..n-1 and a
//                  remaining capacity c            (0 <= i <= n, 0 <= c <= W)
//     Base case  : F(n, c) = 0                     (no item left)
//     Recurrence : F(i, c) = F(i+1, c)                              if w_i > c
//                  F(i, c) = max( F(i+1, c), v_i + F(i+1, c - w_i) ) otherwise
//     Answer     : F(0, W)
//
//  B. Bottom-up (iterative tabulation)
//     State      : T[i][c] = best value obtainable with the first i items
//                  (items 0..i-1) and capacity c   (0 <= i <= n, 0 <= c <= W)
//     Base case  : T[0][c] = 0 for every c
//     Recurrence : T[i][c] = T[i-1][c]                                  if w_{i-1} > c
//                  T[i][c] = max( T[i-1][c], v_{i-1} + T[i-1][c - w_{i-1}] ) otherwise
//     Answer     : T[n][W]
//
//  Both keep the whole table so that the selected items can be rebuilt.
//  Values fit in 32 bits (n * max v <= 10 000 * 1 000 = 10^7).
// ============================================================================
#include "knapsack.hpp"

#include <algorithm>
#include <cstdint>
#include <new>
#include <vector>

// ---------------------------------------------------------------------------
//  A. Top-down with memoization
// ---------------------------------------------------------------------------
namespace {
struct TopDown {
    int n, W;
    const int* w;
    const int* p;
    std::int32_t* memo;               // memo[i*(W+1) + c] = F(i,c), -1 = not computed yet
    Deadline deadline;
    std::uint64_t states = 0;         // number of distinct states actually computed
    bool aborted = false;
    std::uintptr_t stack_base = 0, stack_peak = 0;

    TopDown(const Instance& I, const Limits& L, std::int32_t* m)
        : n(I.n), W(I.capacity), w(I.weight.data()), p(I.profit.data()), memo(m),
          deadline(L.time_limit_s) {}

    std::int32_t& cell(int i, int c) { return memo[(std::size_t)i * (W + 1) + c]; }

    int F(int i, int c) {
        if (i == n) {                                   // base case
            char marker;
            std::uintptr_t here = reinterpret_cast<std::uintptr_t>(&marker);
            std::uintptr_t used = stack_base > here ? stack_base - here : here - stack_base;
            if (used > stack_peak) stack_peak = used;
            return 0;
        }
        std::int32_t& m = cell(i, c);
        if (m >= 0) return m;                           // already computed: reuse it
        if (aborted) return 0;
        if ((++states & 0xFFFF) == 0 && deadline.expired()) { aborted = true; return 0; }

        int best = F(i + 1, c);                                       // item i not taken
        if (w[i] <= c) best = std::max(best, p[i] + F(i + 1, c - w[i])); // item i taken
        if (!aborted) m = best;
        return best;
    }
};
}  // namespace

Result01 dp_top_down(const Instance& in, const Limits& lim) {
    Result01 r;
    const int n = in.n, W = in.capacity;
    const std::uint64_t cells = (std::uint64_t)n * (std::uint64_t)(W + 1);
    const std::uint64_t table_bytes = cells * sizeof(std::int32_t);
    r.peak_container = cells;
    if (table_bytes > lim.memory_limit_bytes) {          // would not fit in the memory budget
        r.status = Status::MEMORY_LIMIT; r.peak_memory = table_bytes; return r;
    }
    std::vector<std::int32_t> memo;
    try { memo.assign(cells, -1); }
    catch (const std::bad_alloc&) { r.status = Status::MEMORY_LIMIT; r.peak_memory = table_bytes; return r; }

    TopDown s(in, lim, memo.data());
    char base_marker;
    s.stack_base = reinterpret_cast<std::uintptr_t>(&base_marker);
    int best = s.F(0, W);

    r.work = s.states;
    r.peak_memory = table_bytes + s.stack_peak;
    if (s.aborted) { r.status = Status::TIMEOUT; return r; }
    r.value = best;

    // Rebuild the solution: item i was taken iff F(i,c) != F(i+1,c).
    // Every state read here was computed during the recursion.
    auto F = [&](int i, int c) -> int { return i == n ? 0 : s.cell(i, c); };
    int c = W;
    for (int i = 0; i < n; ++i) {
        if (in.weight[i] <= c && F(i, c) != F(i + 1, c)) {
            r.selected.push_back(i);
            c -= in.weight[i];
        }
    }
    return r;
}

// ---------------------------------------------------------------------------
//  B. Bottom-up with tabulation
// ---------------------------------------------------------------------------
Result01 dp_bottom_up(const Instance& in, const Limits& lim) {
    Result01 r;
    const int n = in.n, W = in.capacity;
    const std::size_t stride = (std::size_t)W + 1;
    const std::uint64_t cells = (std::uint64_t)(n + 1) * stride;
    const std::uint64_t table_bytes = cells * sizeof(std::int32_t);
    r.peak_container = cells;
    if (table_bytes > lim.memory_limit_bytes) {
        r.status = Status::MEMORY_LIMIT; r.peak_memory = table_bytes; return r;
    }
    std::vector<std::int32_t> T;
    try { T.resize(cells); }
    catch (const std::bad_alloc&) { r.status = Status::MEMORY_LIMIT; r.peak_memory = table_bytes; return r; }
    r.peak_memory = table_bytes;

    Deadline deadline(lim.time_limit_s);
    std::fill(T.begin(), T.begin() + stride, 0);                 // base case: row 0 = 0
    for (int i = 1; i <= n; ++i) {
        if (deadline.expired()) { r.status = Status::TIMEOUT; r.work = (std::uint64_t)(i - 1) * stride; return r; }
        const int wi = in.weight[i - 1], vi = in.profit[i - 1];
        const std::int32_t* prev = &T[(std::size_t)(i - 1) * stride];
        std::int32_t* row = &T[(std::size_t)i * stride];
        const int lim_c = std::min(wi, W + 1);
        for (int c = 0; c < lim_c; ++c) row[c] = prev[c];             // item does not fit
        for (int c = wi; c <= W; ++c)                                // item fits: best of both
            row[c] = std::max(prev[c], prev[c - wi] + vi);
    }
    r.work = (std::uint64_t)n * stride;                              // every cell is computed
    r.value = T[(std::size_t)n * stride + W];

    // Rebuild the solution backwards: item i-1 was taken iff T[i][c] != T[i-1][c].
    int c = W;
    for (int i = n; i >= 1; --i) {
        if (T[(std::size_t)i * stride + c] != T[(std::size_t)(i - 1) * stride + c]) {
            r.selected.push_back(i - 1);
            c -= in.weight[i - 1];
        }
    }
    std::reverse(r.selected.begin(), r.selected.end());
    return r;
}
