#pragma once
// ============================================================================
// AE Arch Engine (AE::mind_v1.1_Stable)
// Module 4: Thought Graph Topology (Kruskal DSU + BINUP LCA + Dynamic Reroot)
// Author: Andrey Firstov (IU5 BMSTU)
// ADR: docs/adr/0005-thought-graph-mst-lca.md
// ============================================================================

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace ae::mind {
// ADR-0005: docs/adr/0005-thought-graph-mst-lca.md
struct ThoughtGraphTopology {
    struct Edge {
        int u, v, weight, id;
        std::uint8_t tag;
        // ADR-0005: docs/adr/0005-thought-graph-mst-lca.md
        // Сортировка по убыванию веса — основа максимумного остовного дерева.
        bool operator<(const Edge& other) const noexcept {
            return weight > other.weight;
        }
    };

    struct DSU {
        std::vector<int> parent;
        explicit DSU(int n) : parent(n) {
            std::iota(parent.begin(), parent.end(), 0);
        }
        // ADR-0005: docs/adr/0005-thought-graph-mst-lca.md
        // DSU с path compression; на 64 узлах union by rank не нужен.
        int find(int i) noexcept {
            if (parent[i] == i) return i;
            return parent[i] = find(parent[i]);
        }
        // ADR-0005: docs/adr/0005-thought-graph-mst-lca.md
        bool unite(int i, int j) noexcept {
            int root_i = find(i);
            int root_j = find(j);
            if (root_i != root_j) {
                parent[root_i] = root_j;
                return true;
            }
            return false;
        }
    };

    int n = 0;
    int log_n = 1;
    int current_root = 0;
    std::vector<Edge> all_edges;
    std::vector<std::vector<std::pair<int, int>>> adj_mst;
    std::vector<std::vector<std::pair<int, int>>> adj_horiz;
    std::vector<std::vector<int>> up;
    std::vector<std::vector<int>> max_edge;
    std::vector<std::vector<int>> min_edge;
    std::vector<int> depth;

    static constexpr int kInfWeight = 1'000'000;

    // ADR-0005: docs/adr/0005-thought-graph-mst-lca.md
    // ADR-0010: docs/adr/0010-unified-pipeline.md
    // Краскал по убыванию веса: MST в adj_mst, хорды в adj_horiz; затем BINUP.
    void init_from_subgraph(int num_nodes, const std::vector<Edge>& edges) {
        n = num_nodes;
        log_n = 1;
        while ((1 << log_n) <= n) ++log_n;
        log_n = std::max(log_n, 8);

        all_edges = edges;
        adj_mst.assign(n, {});
        adj_horiz.assign(n, {});
        up.assign(n, std::vector<int>(log_n, 0));
        max_edge.assign(n, std::vector<int>(log_n, 0));
        min_edge.assign(n, std::vector<int>(log_n, kInfWeight));
        depth.assign(n, 0);

        std::vector<Edge> sorted_edges = edges;
        std::sort(sorted_edges.begin(), sorted_edges.end());
        DSU dsu(n);

        for (const auto& e : sorted_edges) {
            if (dsu.unite(e.u, e.v)) {
                adj_mst[e.u].push_back({e.v, e.weight});
                adj_mst[e.v].push_back({e.u, e.weight});
            } else {
                adj_horiz[e.u].push_back({e.v, e.weight});
                adj_horiz[e.v].push_back({e.u, e.weight});
            }
        }

        for (int i = 1; i < n; ++i) {
            if (dsu.unite(0, i)) {
                adj_mst[0].push_back({i, 1});
                adj_mst[i].push_back({0, 1});
            }
        }

        current_root = 0;
        dfs_lca(current_root, current_root, 0, 0);
    }

    // ADR-0005: docs/adr/0005-thought-graph-mst-lca.md
    // Итеративное заполнение up/max_edge/min_edge по слоям (BINUP).
    void dfs_lca(int u, int p, int w, int d) noexcept {
        depth[u] = d;
        up[u][0] = p;
        max_edge[u][0] = w;
        min_edge[u][0] = (u == p) ? kInfWeight : w;

        for (int i = 1; i < log_n; ++i) {
            int mid = up[u][i - 1];
            up[u][i] = up[mid][i - 1];
            max_edge[u][i] = std::max(max_edge[u][i - 1], max_edge[mid][i - 1]);
            min_edge[u][i] = std::min(min_edge[u][i - 1], min_edge[mid][i - 1]);
        }

        for (const auto& [v, weight] : adj_mst[u]) {
            if (v != p) {
                dfs_lca(v, u, weight, d + 1);
            }
        }
    }

    // ADR-0005: docs/adr/0005-thought-graph-mst-lca.md
    // Возвращает LCA и МАКСИМАЛЬНЫЙ вес на пути (верхняя оценка для AST).
    std::pair<int, int> query_path_binup(int u, int v) const noexcept {
        int res = 0;
        if (depth[u] < depth[v]) std::swap(u, v);

        for (int i = log_n - 1; i >= 0; --i) {
            if (depth[u] - (1 << i) >= depth[v]) {
                res = std::max(res, max_edge[u][i]);
                u = up[u][i];
            }
        }
        if (u == v) return {u, res};

        for (int i = log_n - 1; i >= 0; --i) {
            if (up[u][i] != up[v][i]) {
                res = std::max(res, max_edge[u][i]);
                res = std::max(res, max_edge[v][i]);
                u = up[u][i];
                v = up[v][i];
            }
        }
        res = std::max(res, max_edge[u][0]);
        res = std::max(res, max_edge[v][0]);
        return {up[u][0], res};
    }

    void append_context_edge(int parent, int child, int weight, std::uint8_t tag) {
        if (parent < 0 || child < 0 || parent >= n || child >= n || parent == child) return;
        all_edges.push_back({parent, child, weight,
                             static_cast<int>(all_edges.size()), tag});
        init_from_subgraph(n, all_edges);
    }

    // ADR-0005: docs/adr/0005-thought-graph-mst-lca.md
    // Смена корня без пересборки рёбер: полный пересчёт BINUP от new_root.
    void reroot(int new_root) noexcept {
        if (new_root < 0 || new_root >= n || new_root == current_root) return;
        current_root = new_root;
        dfs_lca(current_root, current_root, 0, 0);
    }

    // ADR-0005: docs/adr/0005-thought-graph-mst-lca.md
    // Минимальный вес ребра на пути u..v (настоящий bottleneck, в отличие от
    // query_path_binup, который возвращает максимум).
    std::pair<int, int> query_path_min_binup(int u, int v) const noexcept {
        int res = kInfWeight;
        if (depth[u] < depth[v]) std::swap(u, v);

        for (int i = log_n - 1; i >= 0; --i) {
            if (depth[u] - (1 << i) >= depth[v]) {
                res = std::min(res, min_edge[u][i]);
                u = up[u][i];
            }
        }
        if (u == v) return {u, res};

        for (int i = log_n - 1; i >= 0; --i) {
            if (up[u][i] != up[v][i]) {
                res = std::min(res, min_edge[u][i]);
                res = std::min(res, min_edge[v][i]);
                u = up[u][i];
                v = up[v][i];
            }
        }
        res = std::min(res, min_edge[u][0]);
        res = std::min(res, min_edge[v][0]);
        return {up[u][0], res};
    }

    // ADR-0005: docs/adr/0005-thought-graph-mst-lca.md
    // ADR-0010: docs/adr/0010-unified-pipeline.md
    // Последовательность вершин единственного пути в остовном дереве: от u до v.
    std::vector<int> path_between(int u, int v) const {
        std::vector<int> left;
        std::vector<int> right;
        int a = u;
        int b = v;
        while (depth[a] > depth[b]) {
            left.push_back(a);
            a = up[a][0];
        }
        while (depth[b] > depth[a]) {
            right.push_back(b);
            b = up[b][0];
        }
        while (a != b) {
            left.push_back(a);
            right.push_back(b);
            a = up[a][0];
            b = up[b][0];
        }
        left.push_back(a);
        left.insert(left.end(), right.rbegin(), right.rend());
        return left;
    }
};

} // namespace ae::mind
