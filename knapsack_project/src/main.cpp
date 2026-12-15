// ============================================================================
//  main.cpp  -  Command-line program
//
//  1) Solve one instance and print the solutions (demonstration / defense):
//       knapsack solve --data <dataset_dir> --n 20 --id KB001001 [--algos all]
//
//  2) Benchmark a whole size (writes CSV files used for the report):
//       knapsack bench --data <dataset_dir> --n 20 --algos exhaustive,dp
//                      [--replicates K] [--min-replicate K] [--reps 5] [--timeout 10] [--memcap 2048]
//                      --out results_n0020.csv [--solutions solutions_n0020.csv]
//
//  Algorithm names : dfs_rec dfs_iter bfs dp_td dp_bu
//                    greedy_value greedy_weight greedy_ratio
//  Groups          : exhaustive  dp  greedy  all
// ============================================================================
#include "knapsack.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

// ---------------------------------------------------------------------------
struct Algo {
    std::string name;
    bool fractional;
    std::function<Result01(const Instance&, const Limits&)> run01;
    std::function<ResultFrac(const Instance&)> runFrac;
};

static const std::vector<Algo>& all_algorithms() {
    static const std::vector<Algo> A = {
        {"dfs_rec",       false, dfs_recursive, nullptr},
        {"dfs_iter",      false, dfs_iterative, nullptr},
        {"bfs",           false, bfs_iterative, nullptr},
        {"dp_td",         false, dp_top_down,   nullptr},
        {"dp_bu",         false, dp_bottom_up,  nullptr},
        {"greedy_value",  true,  nullptr, greedy_highest_value},
        {"greedy_weight", true,  nullptr, greedy_lowest_weight},
        {"greedy_ratio",  true,  nullptr, greedy_best_ratio},
    };
    return A;
}

static std::vector<Algo> parse_algos(const std::string& spec) {
    std::set<std::string> want;
    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok == "all") { for (auto& a : all_algorithms()) want.insert(a.name); }
        else if (tok == "exhaustive") { want.insert("dfs_rec"); want.insert("dfs_iter"); want.insert("bfs"); }
        else if (tok == "dp") { want.insert("dp_td"); want.insert("dp_bu"); }
        else if (tok == "greedy") { want.insert("greedy_value"); want.insert("greedy_weight"); want.insert("greedy_ratio"); }
        else want.insert(tok);
    }
    std::vector<Algo> out;
    for (auto& a : all_algorithms()) if (want.count(a.name)) { out.push_back(a); want.erase(a.name); }
    if (!want.empty()) throw std::runtime_error("unknown algorithm: " + *want.begin());
    return out;
}

// ---------------------------------------------------------------------------
struct Args {
    std::map<std::string, std::string> kv;
    std::string get(const std::string& k, const std::string& def = "") const {
        auto it = kv.find(k); return it == kv.end() ? def : it->second;
    }
    bool has(const std::string& k) const { return kv.count(k) > 0; }
};

static Args parse_args(int argc, char** argv, int start) {
    Args a;
    for (int i = start; i < argc; ++i) {
        std::string k = argv[i];
        if (k.rfind("--", 0) != 0) throw std::runtime_error("unexpected argument: " + k);
        k = k.substr(2);
        if (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0) a.kv[k] = argv[++i];
        else a.kv[k] = "1";
    }
    return a;
}

static Limits limits_from(const Args& a) {
    Limits L;
    L.time_limit_s = std::stod(a.get("timeout", "10"));
    L.memory_limit_bytes = (std::uint64_t)(std::stod(a.get("memcap", "2048")) * 1024.0 * 1024.0);
    return L;
}

// ---------------------------------------------------------------------------
//  Timed execution with repetitions
// ---------------------------------------------------------------------------
struct Measured {
    Result01 r01;
    ResultFrac rf;
    Status status = Status::OK;
    std::vector<double> times_ms;
    bool valid = true;
    std::string why;
};

static Measured measure(const Algo& A, const Instance& I, const Limits& L, int reps, int long_reps,
                        double long_run_ms) {
    Measured M;
    int target = reps;
    for (int k = 0; k < target; ++k) {
        auto t0 = Clock::now();
        Result01 r01; ResultFrac rf;
        if (A.fractional) rf = A.runFrac(I); else r01 = A.run01(I, L);
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        Status st = A.fractional ? Status::OK : r01.status;
        if (k == 0) {
            M.status = st; M.r01 = r01; M.rf = rf;
            if (st != Status::OK) { M.times_ms.push_back(ms); return M; }   // reported, not repeated
            if (A.fractional) M.valid = validate_frac(I, rf, &M.why);
            else              M.valid = validate_01(I, r01, &M.why);
            if (ms >= long_run_ms) target = std::min(target, long_reps);    // long runs: fewer repetitions
        } else if (st != Status::OK) {
            break;   // a repetition exceeded the limit: keep the successful runs only
        } else if (!A.fractional && r01.value != M.r01.value) {
            M.valid = false; M.why = "non-deterministic value";
        }
        M.times_ms.push_back(ms);
    }
    return M;
}

static void stats(const std::vector<double>& t, double& mean, double& mn, double& mx, double& sd) {
    mean = 0; mn = 1e300; mx = 0;
    for (double x : t) { mean += x; mn = std::min(mn, x); mx = std::max(mx, x); }
    mean /= (double)t.size();
    sd = 0;
    for (double x : t) sd += (x - mean) * (x - mean);
    sd = t.size() > 1 ? std::sqrt(sd / (double)(t.size() - 1)) : 0.0;
}

static std::string items_string(const Measured& M, bool fractional) {
    std::string s;
    char buf[48];
    if (fractional) {
        for (size_t k = 0; k < M.rf.selected.size(); ++k) {
            if (!s.empty()) s += ' ';
            if (M.rf.fraction[k] >= 1.0) std::snprintf(buf, sizeof buf, "%d", M.rf.selected[k] + 1);
            else std::snprintf(buf, sizeof buf, "%d:%.6f", M.rf.selected[k] + 1, M.rf.fraction[k]);
            s += buf;
        }
    } else {
        for (int i : M.r01.selected) {
            if (!s.empty()) s += ' ';
            s += std::to_string(i + 1);       // item_index as in the dataset (1-based)
        }
    }
    return s;
}

// ---------------------------------------------------------------------------
//  solve: one instance, human-readable output
// ---------------------------------------------------------------------------
static int cmd_solve(const Args& a) {
    const std::string data = a.get("data", ".");
    const int n = std::stoi(a.get("n"));
    const std::string id = a.get("id");
    auto algos = parse_algos(a.get("algos", "all"));
    Limits L = limits_from(a);

    auto all = load_instances(data, n);
    const Instance* I = nullptr;
    for (auto& x : all) if (x.id == id) I = &x;
    if (!I) throw std::runtime_error("instance " + id + " not found for n=" + std::to_string(n));

    std::printf("Instance %s  family=%s  n=%d  W=%d\n", I->id.c_str(), I->family.c_str(), I->n, I->capacity);
    if (I->n <= 30) {
        std::printf("  item : ");
        for (int i = 0; i < I->n; ++i) std::printf("%5d", i + 1);
        std::printf("\n  w    : ");
        for (int i = 0; i < I->n; ++i) std::printf("%5d", I->weight[i]);
        std::printf("\n  v    : ");
        for (int i = 0; i < I->n; ++i) std::printf("%5d", I->profit[i]);
        std::printf("\n");
    }
    for (auto& A : algos) {
        Measured M = measure(A, *I, L, 1, 1, 0);
        std::printf("\n[%s]  status=%s  time=%.3f ms", A.name.c_str(), status_name(M.status), M.times_ms[0]);
        if (M.status != Status::OK) { std::printf("\n"); continue; }
        if (A.fractional) {
            double wsum = 0;
            for (size_t k = 0; k < M.rf.selected.size(); ++k) wsum += M.rf.fraction[k] * I->weight[M.rf.selected[k]];
            std::printf("  value=%.4f  weight=%.4f/%d  valid=%s\n", M.rf.value, wsum, I->capacity, M.valid ? "yes" : "NO");
            std::printf("  items (item:fraction when < 1): %s\n", items_string(M, true).c_str());
        } else {
            long long wsum = 0;
            for (int i : M.r01.selected) wsum += I->weight[i];
            std::printf("  value=%lld  weight=%lld/%d  valid=%s  work=%llu  memory=%llu bytes\n",
                        M.r01.value, wsum, I->capacity, M.valid ? "yes" : "NO",
                        (unsigned long long)M.r01.work, (unsigned long long)M.r01.peak_memory);
            std::printf("  selected items: %s\n", items_string(M, false).c_str());
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
//  bench: many instances, CSV output
// ---------------------------------------------------------------------------
static int cmd_bench(const Args& a) {
    const std::string data = a.get("data", ".");
    const int n = std::stoi(a.get("n"));
    auto algos = parse_algos(a.get("algos", "all"));
    Limits L = limits_from(a);
    const int replicates = std::stoi(a.get("replicates", "0"));    // 0 = all 100 replicates
    const int min_replicate = std::stoi(a.get("min-replicate", "1")); // first replicate to run
    const int reps = std::stoi(a.get("reps", "5"));
    const int long_reps = std::stoi(a.get("long-reps", "3"));
    const double long_run_ms = std::stod(a.get("long-run-ms", "1000"));
    const std::string out_path = a.get("out");
    const std::string sol_path = a.get("solutions", "");
    const bool quiet = a.has("quiet");
    std::set<std::string> families;                                  // empty = all families
    {
        std::stringstream ss(a.get("families", ""));
        std::string f;
        while (std::getline(ss, f, ',')) if (!f.empty()) families.insert(f);
    }

    auto t_load = Clock::now();
    auto inst = load_instances(data, n);
    double load_s = std::chrono::duration<double>(Clock::now() - t_load).count();
    if (!quiet) std::fprintf(stderr, "n=%d: %zu instances loaded in %.1f s\n", n, inst.size(), load_s);

    FILE* out = std::fopen(out_path.c_str(), "w");
    if (!out) throw std::runtime_error("cannot write " + out_path);
    std::fprintf(out, "instance_id,family,n,replicate,capacity,algorithm,status,value,n_selected,"
                      "time_ms_mean,time_ms_min,time_ms_max,time_ms_std,runs,work,peak_container,"
                      "peak_memory_bytes,valid\n");
    FILE* sol = nullptr;
    if (!sol_path.empty()) {
        sol = std::fopen(sol_path.c_str(), "w");
        if (!sol) throw std::runtime_error("cannot write " + sol_path);
        std::fprintf(sol, "instance_id,algorithm,value,items\n");
    }

    int done = 0, invalid = 0;
    for (auto& I : inst) {
        if (replicates > 0 && I.replicate > replicates) continue;
        if (I.replicate < min_replicate) continue;
        if (!families.empty() && !families.count(I.family)) continue;
        for (auto& A : algos) {
            Measured M = measure(A, I, L, reps, long_reps, long_run_ms);
            double mean, mn, mx, sd;
            stats(M.times_ms, mean, mn, mx, sd);
            const bool ok = M.status == Status::OK;
            if (!M.valid) {
                ++invalid;
                std::fprintf(stderr, "INVALID solution: %s %s (%s)\n", I.id.c_str(), A.name.c_str(), M.why.c_str());
            }
            char value[64] = "";
            int nsel = 0;
            std::uint64_t work = 0, pc = 0, pm = 0;
            if (A.fractional) {
                std::snprintf(value, sizeof value, "%.6f", M.rf.value);
                nsel = (int)M.rf.selected.size(); pm = M.rf.peak_memory; pc = (std::uint64_t)I.n;
            } else {
                if (ok) std::snprintf(value, sizeof value, "%lld", M.r01.value);
                nsel = ok ? (int)M.r01.selected.size() : 0;
                work = M.r01.work; pc = M.r01.peak_container; pm = M.r01.peak_memory;
            }
            std::fprintf(out, "%s,%s,%d,%d,%d,%s,%s,%s,%d,%.6f,%.6f,%.6f,%.6f,%zu,%llu,%llu,%llu,%d\n",
                         I.id.c_str(), I.family.c_str(), I.n, I.replicate, I.capacity, A.name.c_str(),
                         status_name(M.status), value, nsel,
                         ok ? mean : M.times_ms[0], ok ? mn : M.times_ms[0], ok ? mx : M.times_ms[0], ok ? sd : 0.0,
                         ok ? M.times_ms.size() : (size_t)0,
                         (unsigned long long)work, (unsigned long long)pc, (unsigned long long)pm, M.valid ? 1 : 0);
            if (sol && ok)
                std::fprintf(sol, "%s,%s,%s,%s\n", I.id.c_str(), A.name.c_str(), value,
                             items_string(M, A.fractional).c_str());
        }
        std::fflush(out);
        ++done;
        if (!quiet && done % 50 == 0) std::fprintf(stderr, "  n=%d: %d instances done\n", n, done);
    }
    std::fclose(out);
    if (sol) std::fclose(sol);
    if (!quiet) std::fprintf(stderr, "n=%d finished: %d instances, %d invalid solutions\n", n, done, invalid);
    return invalid == 0 ? 0 : 2;
}

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::fprintf(stderr,
                "usage:\n"
                "  knapsack solve --data DIR --n N --id INSTANCE_ID [--algos all] [--timeout S] [--memcap MiB]\n"
                "  knapsack bench --data DIR --n N --out FILE.csv [--solutions FILE.csv] [--algos all]\n"
                "                 [--replicates K] [--min-replicate K] [--reps 5] [--long-reps 3] [--long-run-ms 1000]\n"
                "                 [--families f1,f2,...] [--timeout S] [--memcap MiB] [--quiet]\n"
                "algorithms: dfs_rec dfs_iter bfs dp_td dp_bu greedy_value greedy_weight greedy_ratio\n"
                "groups    : exhaustive dp greedy all\n");
            return 1;
        }
        std::string cmd = argv[1];
        Args a = parse_args(argc, argv, 2);
        if (cmd == "solve") return cmd_solve(a);
        if (cmd == "bench") return cmd_bench(a);
        throw std::runtime_error("unknown command " + cmd);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
