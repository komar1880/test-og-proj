// ============================================================================
//  validate.cpp  -  Independent check of every returned solution
// ============================================================================
#include "knapsack.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

bool validate_01(const Instance& in, const Result01& r, std::string* why) {
    if (r.status != Status::OK) return true;              // nothing to check
    std::vector<char> seen(in.n, 0);
    long long W = 0, V = 0;
    for (int i : r.selected) {
        if (i < 0 || i >= in.n) { if (why) *why = "index out of range"; return false; }
        if (seen[i]) { if (why) *why = "item selected twice"; return false; }
        seen[i] = 1;
        W += in.weight[i];
        V += in.profit[i];
    }
    if (W > in.capacity) { if (why) *why = "capacity exceeded"; return false; }
    if (V != r.value) { if (why) *why = "value of the item set != reported value"; return false; }
    return true;
}

bool validate_frac(const Instance& in, const ResultFrac& r, std::string* why) {
    if (r.selected.size() != r.fraction.size()) { if (why) *why = "size mismatch"; return false; }
    std::vector<char> seen(in.n, 0);
    double W = 0, V = 0;
    for (size_t k = 0; k < r.selected.size(); ++k) {
        int i = r.selected[k];
        double f = r.fraction[k];
        if (i < 0 || i >= in.n) { if (why) *why = "index out of range"; return false; }
        if (seen[i]) { if (why) *why = "item selected twice"; return false; }
        if (!(f > 0.0 && f <= 1.0)) { if (why) *why = "fraction outside (0,1]"; return false; }
        seen[i] = 1;
        W += f * in.weight[i];
        V += f * in.profit[i];
    }
    if (W > in.capacity + 1e-6) { if (why) *why = "capacity exceeded"; return false; }
    if (std::fabs(V - r.value) > 1e-6 * std::max(1.0, std::fabs(V))) {
        if (why) *why = "value mismatch";
        return false;
    }
    return true;
}
