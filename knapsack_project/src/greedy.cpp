// ============================================================================
//  greedy.cpp  -  Fractional Knapsack: three greedy selection strategies
//
//  All strategies share the same scheme:
//    1. sort the items according to the strategy's priority      O(n log n)
//    2. scan them in that order: take each item completely while it fits,
//       then take the fraction (remaining capacity / w_i) of the first item
//       that does not fit, and stop (the knapsack is full)         O(n)
//
//  Ties are broken deterministically (documented in the report):
//    Strategy 1 (highest value first) : higher v, then lower w, then lower index
//    Strategy 2 (lowest weight first) : lower w, then higher v, then lower index
//    Strategy 3 (best ratio v/w first): higher v/w, then lower index
//  Ratios are compared exactly with 64-bit integers: v_a/w_a > v_b/w_b  <=>
//  v_a*w_b > v_b*w_a  (no floating-point rounding in the ordering).
// ============================================================================
#include "knapsack.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

template <class Less>
static ResultFrac greedy_fill(const Instance& in, Less before) {
    const int n = in.n;
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), before);               // step 1: priority order

    ResultFrac r;
    long long remaining = in.capacity;
    double value = 0.0;
    for (int i : order) {                                         // step 2: fill
        if (remaining == 0) break;
        if (in.weight[i] <= remaining) {                          // whole item
            remaining -= in.weight[i];
            value += in.profit[i];
            r.selected.push_back(i);
            r.fraction.push_back(1.0);
        } else {                                                  // fraction of the item
            double f = (double)remaining / (double)in.weight[i];
            value += f * in.profit[i];
            r.selected.push_back(i);
            r.fraction.push_back(f);
            remaining = 0;
        }
    }
    r.value = value;
    r.peak_memory = (std::uint64_t)n * sizeof(int)
                  + r.selected.capacity() * sizeof(int) + r.fraction.capacity() * sizeof(double);
    return r;
}

// Strategy 1: highest value first
ResultFrac greedy_highest_value(const Instance& in) {
    const int* w = in.weight.data();
    const int* v = in.profit.data();
    return greedy_fill(in, [w, v](int a, int b) {
        if (v[a] != v[b]) return v[a] > v[b];
        if (w[a] != w[b]) return w[a] < w[b];
        return a < b;
    });
}

// Strategy 2: lowest weight first
ResultFrac greedy_lowest_weight(const Instance& in) {
    const int* w = in.weight.data();
    const int* v = in.profit.data();
    return greedy_fill(in, [w, v](int a, int b) {
        if (w[a] != w[b]) return w[a] < w[b];
        if (v[a] != v[b]) return v[a] > v[b];
        return a < b;
    });
}

// Strategy 3: highest value-to-weight ratio first
ResultFrac greedy_best_ratio(const Instance& in) {
    const int* w = in.weight.data();
    const int* v = in.profit.data();
    return greedy_fill(in, [w, v](int a, int b) {
        const long long lhs = (long long)v[a] * w[b];
        const long long rhs = (long long)v[b] * w[a];
        if (lhs != rhs) return lhs > rhs;
        return a < b;
    });
}
