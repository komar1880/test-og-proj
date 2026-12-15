// ============================================================================
//  knapsack.hpp  -  Common types for the Knapsack project
//  USTHB - Advanced Algorithms and Complexity - 2026/2027
// ============================================================================
#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
//  Problem data
// ---------------------------------------------------------------------------
struct Instance {
    std::string id;        // e.g. "KB000001"
    std::string family;    // e.g. "uncorrelated"
    int n = 0;             // number of items
    int replicate = 0;     // replicate number inside the family (1..100)
    int capacity = 0;      // knapsack capacity W
    std::vector<int> weight;  // weight[i] = w_i   (i = 0..n-1)
    std::vector<int> profit;  // profit[i] = v_i   (i = 0..n-1)
};

// ---------------------------------------------------------------------------
//  Run status (a run that does not finish is REPORTED, never estimated)
// ---------------------------------------------------------------------------
enum class Status { OK, TIMEOUT, MEMORY_LIMIT };

inline const char* status_name(Status s) {
    switch (s) {
        case Status::OK:           return "OK";
        case Status::TIMEOUT:      return "TIMEOUT";
        case Status::MEMORY_LIMIT: return "MEMORY_LIMIT";
    }
    return "?";
}

// ---------------------------------------------------------------------------
//  Resource limits given to every algorithm
// ---------------------------------------------------------------------------
struct Limits {
    double time_limit_s = 10.0;                       // wall-clock limit per run
    std::uint64_t memory_limit_bytes = 2ULL << 30;    // 2 GiB of working memory
};

// ---------------------------------------------------------------------------
//  Result of a 0/1 algorithm
// ---------------------------------------------------------------------------
struct Result01 {
    Status status = Status::OK;
    long long value = 0;               // optimal total value
    std::vector<int> selected;         // 0-based indices of the selected items
    std::uint64_t work = 0;            // nodes explored (exhaustive) or states computed (DP)
    std::uint64_t peak_memory = 0;     // peak bytes of the algorithm's working data structures
    std::uint64_t peak_container = 0;  // peak size of the main container (stack/queue/table)
};

// ---------------------------------------------------------------------------
//  Result of a fractional (greedy) algorithm
// ---------------------------------------------------------------------------
struct ResultFrac {
    double value = 0.0;                // total value obtained
    std::vector<int> selected;         // 0-based indices of the items taken (in selection order)
    std::vector<double> fraction;      // fraction taken of each selected item (0 < f <= 1)
    std::uint64_t peak_memory = 0;
};

// ---------------------------------------------------------------------------
//  Small deadline helper (checked periodically inside the algorithms)
// ---------------------------------------------------------------------------
class Deadline {
public:
    explicit Deadline(double seconds)
        : end_(std::chrono::steady_clock::now() +
               std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                   std::chrono::duration<double>(seconds))) {}
    bool expired() const { return std::chrono::steady_clock::now() >= end_; }
private:
    std::chrono::steady_clock::time_point end_;
};

// ---------------------------------------------------------------------------
//  Part I - 0/1 Knapsack: exhaustive search   (exhaustive.cpp)
// ---------------------------------------------------------------------------
Result01 dfs_recursive(const Instance& in, const Limits& lim);
Result01 dfs_iterative(const Instance& in, const Limits& lim);
Result01 bfs_iterative(const Instance& in, const Limits& lim);

// ---------------------------------------------------------------------------
//  Part I - 0/1 Knapsack: dynamic programming   (dynamic_programming.cpp)
// ---------------------------------------------------------------------------
Result01 dp_top_down(const Instance& in, const Limits& lim);
Result01 dp_bottom_up(const Instance& in, const Limits& lim);

// ---------------------------------------------------------------------------
//  Part II - Fractional Knapsack: greedy strategies   (greedy.cpp)
// ---------------------------------------------------------------------------
ResultFrac greedy_highest_value(const Instance& in);   // Strategy 1
ResultFrac greedy_lowest_weight(const Instance& in);   // Strategy 2
ResultFrac greedy_best_ratio(const Instance& in);      // Strategy 3

// ---------------------------------------------------------------------------
//  Solution checking   (validate.cpp)
// ---------------------------------------------------------------------------
// Re-computes weight and value of a returned solution from scratch.
// Returns true if the solution is feasible and its value equals the reported value.
bool validate_01(const Instance& in, const Result01& r, std::string* why = nullptr);
bool validate_frac(const Instance& in, const ResultFrac& r, std::string* why = nullptr);

// ---------------------------------------------------------------------------
//  Dataset loading   (instance_io.cpp)
// ---------------------------------------------------------------------------
// Loads every instance of size n from <data_dir>/knapsack_nXXXX/.
// Items may be stored in one file (items_nXXXX.csv) or in several parts
// (items_nXXXX_part01.csv, items_nXXXX_part02.csv, ...): all parts are read.
std::vector<Instance> load_instances(const std::string& data_dir, int n);
