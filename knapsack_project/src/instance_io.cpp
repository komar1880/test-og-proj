// ============================================================================
//  instance_io.cpp  -  Loading the benchmark datasets (CSV)
//
//  instances_nXXXX.csv : instance_id,family,n,replicate,capacity
//  items_nXXXX*.csv    : instance_id,item_index,weight,profit   (item_index 1..n)
// ============================================================================
#include "knapsack.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace fs = std::filesystem;

static std::string read_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Splits one CSV line into fields (the dataset has no quoted fields).
static void split_line(const std::string& s, size_t b, size_t e, std::vector<std::string_view>& out) {
    out.clear();
    size_t start = b;
    for (size_t k = b; k <= e; ++k) {
        if (k == e || s[k] == ',') {
            size_t end = k;
            while (end > start && (s[end - 1] == '\r' || s[end - 1] == ' ')) --end;
            out.emplace_back(s.data() + start, end - start);
            start = k + 1;
        }
    }
}

static long long to_ll(std::string_view v) {
    long long x = 0; bool neg = false; size_t i = 0;
    if (!v.empty() && v[0] == '-') { neg = true; i = 1; }
    if (i >= v.size()) throw std::runtime_error("bad integer field");
    for (; i < v.size(); ++i) {
        if (v[i] < '0' || v[i] > '9') throw std::runtime_error("bad integer: " + std::string(v));
        x = x * 10 + (v[i] - '0');
    }
    return neg ? -x : x;
}

// Calls fn(fields) for every data line (header skipped).
template <class Fn>
static void for_each_row(const std::string& text, Fn fn) {
    std::vector<std::string_view> fields;
    size_t pos = 0, len = text.size();
    bool header = true;
    while (pos < len) {
        size_t e = text.find('\n', pos);
        if (e == std::string::npos) e = len;
        size_t b = pos;
        pos = e + 1;
        if (e == b || (e == b + 1 && text[b] == '\r')) continue;   // empty line
        if (header) { header = false; continue; }
        split_line(text, b, e, fields);
        fn(fields);
    }
}

std::vector<Instance> load_instances(const std::string& data_dir, int n) {
    char folder[64];
    std::snprintf(folder, sizeof folder, "knapsack_n%04d", n);
    fs::path dir = fs::path(data_dir) / folder;
    if (!fs::is_directory(dir)) throw std::runtime_error("folder not found: " + dir.string());

    // ---- instances file ----
    char inst_name[64];
    std::snprintf(inst_name, sizeof inst_name, "instances_n%04d.csv", n);
    std::vector<Instance> inst;
    std::unordered_map<std::string, int> pos_of;
    for_each_row(read_file(dir / inst_name), [&](const std::vector<std::string_view>& f) {
        if (f.size() < 5) throw std::runtime_error("bad line in instances file");
        Instance I;
        I.id = std::string(f[0]);
        I.family = std::string(f[1]);
        I.n = (int)to_ll(f[2]);
        I.replicate = (int)to_ll(f[3]);
        I.capacity = (int)to_ll(f[4]);
        I.weight.assign(I.n, -1);
        I.profit.assign(I.n, -1);
        pos_of[I.id] = (int)inst.size();
        inst.push_back(std::move(I));
    });

    // ---- items: the complete file if it is present, otherwise its parts ----
    // The folder may hold the original items_nXXXX.csv, the split parts
    // items_nXXXX_partYY.csv, or both (same rows). Reading both would load every
    // item twice, so the complete file is preferred and the parts are only a fallback.
    char items_name[64], part_prefix[64];
    std::snprintf(items_name, sizeof items_name, "items_n%04d.csv", n);
    std::snprintf(part_prefix, sizeof part_prefix, "items_n%04d_part", n);
    std::vector<fs::path> parts;
    if (fs::is_regular_file(dir / items_name)) {
        parts.push_back(dir / items_name);
    } else {
        for (auto& e : fs::directory_iterator(dir)) {
            std::string name = e.path().filename().string();
            if (name.rfind(part_prefix, 0) == 0 && e.path().extension() == ".csv") parts.push_back(e.path());
        }
        std::sort(parts.begin(), parts.end());
    }
    if (parts.empty()) throw std::runtime_error("no items file in " + dir.string());

    long long rows = 0;
    for (auto& p : parts) {
        for_each_row(read_file(p), [&](const std::vector<std::string_view>& f) {
            if (f.size() < 4) throw std::runtime_error("bad line in " + p.string());
            auto it = pos_of.find(std::string(f[0]));
            if (it == pos_of.end()) throw std::runtime_error("unknown instance " + std::string(f[0]));
            Instance& I = inst[it->second];
            int k = (int)to_ll(f[1]) - 1;   // item_index is 1-based in the files
            if (k < 0 || k >= I.n) throw std::runtime_error("bad item_index in " + I.id);
            I.weight[k] = (int)to_ll(f[2]);
            I.profit[k] = (int)to_ll(f[3]);
            ++rows;
        });
    }

    // ---- completeness check: every item of every instance must be present ----
    for (auto& I : inst)
        for (int k = 0; k < I.n; ++k)
            if (I.weight[k] <= 0 || I.profit[k] < 0)
                throw std::runtime_error("missing/invalid item " + std::to_string(k + 1) + " in " + I.id +
                                         " (is an items part file missing?)");
    if (rows != (long long)inst.size() * n)
        throw std::runtime_error("unexpected number of item rows for n=" + std::to_string(n));
    return inst;
}
