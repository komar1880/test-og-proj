// ============================================================================
//  exhaustive.cpp  -  0/1 Knapsack by exhaustive search of the decision tree
//
//  Decision tree (identical for the three algorithms):
//    * a node at level i (0 <= i <= n) is a partial solution in which the
//      decisions for items 0..i-1 are fixed; it stores (level, weight, value);
//    * the root is (0, 0, 0); a node at level n is a leaf = a complete solution;
//    * every internal node has an EXCLUDE child (item i not taken) and, only if
//      the item still fits (weight + w_i <= W), an INCLUDE child.
//  The feasibility test only removes sub-trees that contain no feasible
//  solution, so the search stays exhaustive: every feasible subset of items is
//  enumerated exactly once (worst case 2^n leaves, 2^(n+1)-1 nodes).
//
//  The three algorithms visit exactly the same nodes (same "work" counter) and
//  meet the leaves in the same order (exclude before include), so with the same
//  tie-breaking rule (strictly better value replaces the incumbent) they also
//  return the same item set.
// ============================================================================
#include "knapsack.hpp"

#include <cstdint>
#include <deque>
#include <vector>

static const std::uint64_t CHECK_MASK = (1u << 16) - 1;   // time check every 65 536 nodes

// ---------------------------------------------------------------------------
//  A. Recursive DFS
// ---------------------------------------------------------------------------
namespace {
struct RecursiveDFS {
    const Instance& in;
    Deadline deadline;
    int n, W;
    const int* w;
    const int* p;
    std::vector<char> cur, best;      // current path / best solution (1 = item taken)
    long long best_value = -1;
    std::uint64_t nodes = 0;
    bool aborted = false;
    std::uintptr_t stack_base = 0;     // address of a local variable at depth 0
    std::uintptr_t stack_peak = 0;     // largest stack growth observed (bytes)

    RecursiveDFS(const Instance& I, const Limits& L)
        : in(I), deadline(L.time_limit_s), n(I.n), W(I.capacity),
          w(I.weight.data()), p(I.profit.data()), cur(I.n, 0), best(I.n, 0) {}

    void explore(int i, int weight, int value) {
        if (aborted) return;
        ++nodes;
        if ((nodes & CHECK_MASK) == 0 && deadline.expired()) { aborted = true; return; }

        if (i == n) {                                   // leaf: complete solution
            char marker;                                // measure real stack usage
            std::uintptr_t here = reinterpret_cast<std::uintptr_t>(&marker);
            std::uintptr_t used = stack_base > here ? stack_base - here : here - stack_base;
            if (used > stack_peak) stack_peak = used;
            if (value > best_value) { best_value = value; best = cur; }
            return;
        }
        // branch 1: exclude item i
        cur[i] = 0;
        explore(i + 1, weight, value);
        // branch 2: include item i (only if it fits)
        if (weight + w[i] <= W) {
            cur[i] = 1;
            explore(i + 1, weight + w[i], value + p[i]);
            cur[i] = 0;
        }
    }
};
}  // namespace

Result01 dfs_recursive(const Instance& in, const Limits& lim) {
    RecursiveDFS s(in, lim);
    char base_marker;
    s.stack_base = reinterpret_cast<std::uintptr_t>(&base_marker);
    s.explore(0, 0, 0);

    Result01 r;
    r.work = s.nodes;
    r.peak_container = (std::uint64_t)in.n + 1;               // max recursion depth
    r.peak_memory = s.stack_peak + 2ULL * in.n;               // call stack + cur/best arrays
    if (s.aborted) { r.status = Status::TIMEOUT; return r; }
    r.value = s.best_value;
    for (int i = 0; i < in.n; ++i) if (s.best[i]) r.selected.push_back(i);
    return r;
}

// ---------------------------------------------------------------------------
//  B. Iterative DFS  (explicit LIFO stack simulating the recursion)
// ---------------------------------------------------------------------------
namespace {
struct DFSFrame {
    int level;          // number of decided items
    int weight;         // total weight of the partial solution
    int value;          // total value of the partial solution
    signed char took;   // decision made for item level-1 (1 = taken, 0 = not, -1 = root)
};
}  // namespace

Result01 dfs_iterative(const Instance& in, const Limits& lim) {
    const int n = in.n, W = in.capacity;
    const int* w = in.weight.data();
    const int* p = in.profit.data();
    Deadline deadline(lim.time_limit_s);

    // The stack never holds more than n+1 frames (at most one pending sibling per
    // level, plus the node being expanded), so a fixed array is enough.
    std::vector<DFSFrame> stack((size_t)n + 2);
    std::size_t top = 0;                       // number of frames in the stack
    std::vector<char> cur(n, 0), best(n, 0);
    long long best_value = -1;
    std::uint64_t nodes = 0, peak = 1;

    stack[top++] = {0, 0, 0, -1};              // push(root)
    while (top > 0) {
        const DFSFrame f = stack[--top];       // pop
        ++nodes;
        if ((nodes & CHECK_MASK) == 0 && deadline.expired()) {
            Result01 r; r.status = Status::TIMEOUT; r.work = nodes;
            r.peak_container = peak; r.peak_memory = peak * sizeof(DFSFrame) + 2ULL * n;
            return r;
        }
        // LIFO order guarantees that the last node popped at level f.level-1 is the
        // parent of f, so cur[0..level-1] always describes the path to f.
        if (f.level > 0) cur[f.level - 1] = f.took;

        if (f.level == n) {                                       // leaf
            if (f.value > best_value) { best_value = f.value; best = cur; }
            continue;
        }
        const int i = f.level;
        // push INCLUDE first so that EXCLUDE is explored first (same order as recursion)
        if (f.weight + w[i] <= W) stack[top++] = {i + 1, f.weight + w[i], f.value + p[i], 1};
        stack[top++] = {i + 1, f.weight, f.value, 0};
        if (top > peak) peak = top;
    }

    Result01 r;
    r.work = nodes;
    r.peak_container = peak;
    r.peak_memory = peak * sizeof(DFSFrame) + 2ULL * n;
    r.value = best_value;
    for (int i = 0; i < n; ++i) if (best[i]) r.selected.push_back(i);
    return r;
}

// ---------------------------------------------------------------------------
//  C. Iterative BFS  (FIFO queue, the tree is explored level by level)
//
//  The queue is an array of nodes with a "head" index: enqueue = append at
//  the tail, dequeue = advance the head.  Dequeued nodes are kept because each
//  node stores the index of its parent; following the parent links from the
//  best leaf rebuilds the selected items (the FIFO order mixes the branches,
//  so the single "current path" trick used by DFS is impossible here).
// ---------------------------------------------------------------------------
namespace {
struct BFSNode {
    int weight;          // total weight of the partial solution
    int value;           // total value of the partial solution
    int parent;          // index of the parent node in the array (-1 for the root)
    short level;         // number of decided items (n <= 32 767)
    signed char took;    // 1 if item level-1 was taken to create this node
};
static_assert(sizeof(BFSNode) == 16, "BFSNode should be 16 bytes");
}  // namespace

Result01 bfs_iterative(const Instance& in, const Limits& lim) {
    const int n = in.n, W = in.capacity;
    const int* w = in.weight.data();
    const int* p = in.profit.data();
    Deadline deadline(lim.time_limit_s);
    const std::uint64_t max_nodes = lim.memory_limit_bytes / sizeof(BFSNode);

    std::deque<BFSNode> nodes;            // all created nodes; [head, size) = the queue
    auto make = [](int wt, int val, int parent, int level, int took) {
        return BFSNode{wt, val, parent, (short)level, (signed char)took};
    };
    nodes.push_back(make(0, 0, -1, 0, -1));
    std::uint64_t head = 0, peak_queue = 1;
    long long best_value = -1;
    long long best_leaf = -1;
    Status status = Status::OK;

    while (head < nodes.size()) {
        const std::uint64_t qlen = nodes.size() - head;
        if (qlen > peak_queue) peak_queue = qlen;
        const BFSNode cur = nodes[head];
        const int idx = (int)head;
        ++head;
        if ((head & CHECK_MASK) == 0 && deadline.expired()) { status = Status::TIMEOUT; break; }

        const int level = cur.level;
        if (level == n) {                                          // leaf
            if (cur.value > best_value) { best_value = cur.value; best_leaf = idx; }
            continue;
        }
        if (nodes.size() + 2 > max_nodes || nodes.size() + 2 > 0x7fffffffULL) {
            status = Status::MEMORY_LIMIT; break;
        }
        // enqueue EXCLUDE then INCLUDE: leaves come out in the same order as in DFS
        nodes.push_back(make(cur.weight, cur.value, idx, level + 1, 0));
        if (cur.weight + w[level] <= W)
            nodes.push_back(make(cur.weight + w[level], cur.value + p[level], idx, level + 1, 1));
    }

    Result01 r;
    r.work = head;                                            // nodes dequeued (explored)
    r.peak_container = peak_queue;
    r.peak_memory = (std::uint64_t)nodes.size() * sizeof(BFSNode);
    r.status = status;
    if (status != Status::OK) return r;
    r.value = best_value;
    for (long long k = best_leaf; k > 0; k = nodes[k].parent)   // follow parent links
        if (nodes[k].took == 1) r.selected.push_back(nodes[k].level - 1);
    std::vector<int> sorted(r.selected.rbegin(), r.selected.rend());
    r.selected.swap(sorted);
    return r;
}
