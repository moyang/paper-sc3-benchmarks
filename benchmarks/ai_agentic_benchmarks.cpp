// ============================================================================
// AgentLoop-9: Sub-50 us AI & Agentic Inner-Loop Benchmark Suite
// ============================================================================
// Nine self-contained C++17 RV64GC kernels modeling the 0.2-50 us irregular
// serving control-plane and memory-plane inner loops of 2027+ AI superchips:
//
//   Pillar A — Dynamic LLM Decode & MoE Control Plane:
//     1. moe      : Skewed Zipfian MoE routing & CPU-offloaded INT8 sparse experts
//     2. spattn   : Dynamic block-sparse attention & PagedAttention KV scoring
//     3. spectree : Speculative decoding Tree-of-Drafts verification DAG (DagNode)
//
//   Pillar B — Constrained Decoding & Sandboxed Agentic Microservices:
//     4. xgram    : Batched PDA CFG token masking over shared grammar FSM (XGrammar)
//     5. inferlet : Sandboxed agentic micro-VM with bounded linear memory (Pie)
//     6. rpcdag   : Multi-stage on-package tool-router & guardrail RPC DAG (AccelFlow)
//
//   Pillar C — Mutable Agentic Memory & Hybrid RAG Inner Loops:
//     7. hnsw     : Metadata-filtered HNSW quantized vector search (skewed selectivity)
//     8. leann    : Compressed-graph walk + on-the-fly micro-MLP embedding recompute
//     9. graphrag : Mutable GraphRAG multi-hop PPR walk + concurrent delta-log updates
//
// Every benchmark:
//   - Pre-allocates all memory BEFORE ROI (zero malloc inside ROI)
//   - Registers immutable/read-mostly AI serving tables as Epoch-0 persistent
//     regions via hcc_ws::register_persist_region() for Sluice (WS_MODE=6)
//   - Produces a 100% deterministic, bit-exact 64-bit checksum across all 7
//     runtime modes (serial, mesi, chlev_zacas, hw_vdts, hcc, dts, edts)
// ============================================================================

#include "../runtime/ws_runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace hcc_ws;

namespace {

static inline uint32_t det_hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static inline uint64_t fnv1a_step(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

// ============================================================================
// 1. moe: Skewed Zipfian MoE Routing & CPU-Offloaded INT8 Sparse Experts
// ============================================================================
// Provenance: DeepSeek-V3 EP routing skew + KTransformers CPU-offloaded experts
struct MoeBenchmark {
    static constexpr int NUM_EXPERTS = 256;
    static constexpr int D_MODEL = 32;
    static constexpr int D_HID = 32;
    // Persistent Epoch-0 (Pool 0 HBM4E): 256 experts x 32 x 32 INT8 weights = 256 KB
    alignas(64) int8_t weights[NUM_EXPERTS * D_MODEL * D_HID];
    alignas(64) int8_t router_w[NUM_EXPERTS * D_MODEL];

    int num_tokens = 1024;
    int grain = 4;
    std::vector<int8_t> token_x;       // num_tokens * D_MODEL (read-only)
    std::vector<int32_t> bucket_off;   // NUM_EXPERTS + 1
    std::vector<int32_t> bucket_tok;   // num_tokens * 2 (top-2 routing)
    std::vector<int32_t> out_y;        // num_tokens * D_MODEL (word-aligned, zero false sharing)

    void init(int n, int g) {
        num_tokens = n > 0 ? n : 1024;
        grain = g > 0 ? g : 4;
        for (int i = 0; i < NUM_EXPERTS * D_MODEL * D_HID; ++i) {
            weights[i] = static_cast<int8_t>((det_hash32(i * 31u + 7u) & 15u) - 8);
        }
        for (int i = 0; i < NUM_EXPERTS * D_MODEL; ++i) {
            router_w[i] = static_cast<int8_t>((det_hash32(i * 17u + 3u) & 7u) - 4);
        }
        token_x.resize(static_cast<size_t>(num_tokens) * D_MODEL);
        for (size_t i = 0; i < token_x.size(); ++i) {
            token_x[i] = static_cast<int8_t>((det_hash32(static_cast<uint32_t>(i + 99)) & 15u) - 8);
        }

        // Pre-route with strong Zipfian skew (top 8 hot experts receive ~55% of tokens)
        std::vector<std::vector<int32_t>> buckets(NUM_EXPERTS);
        for (int t = 0; t < num_tokens; ++t) {
            uint32_t h1 = det_hash32(static_cast<uint32_t>(t * 13 + 1));
            uint32_t h2 = det_hash32(static_cast<uint32_t>(t * 29 + 5));
            int e1 = ((h1 % 100u) < 55u) ? static_cast<int>(h1 % 8u)
                                         : static_cast<int>(8u + (h1 % (NUM_EXPERTS - 8u)));
            int e2 = ((h2 % 100u) < 35u) ? static_cast<int>(h2 % 16u)
                                         : static_cast<int>(h2 % NUM_EXPERTS);
            if (e2 == e1) e2 = (e1 + 1) % NUM_EXPERTS;
            buckets[e1].push_back(t * 2);
            buckets[e2].push_back(t * 2 + 1);
        }
        bucket_off.resize(NUM_EXPERTS + 1, 0);
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            bucket_off[e + 1] = bucket_off[e] + static_cast<int32_t>(buckets[e].size());
        }
        bucket_tok.resize(static_cast<size_t>(bucket_off[NUM_EXPERTS]));
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            int off = bucket_off[e];
            for (size_t k = 0; k < buckets[e].size(); ++k) {
                bucket_tok[off + static_cast<int>(k)] = buckets[e][k];
            }
        }
        out_y.assign(static_cast<size_t>(num_tokens) * 2 * D_HID, 0);

        clear_persist_regions();
        register_persist_region(0, weights, sizeof(weights));
        register_persist_region(1, router_w, sizeof(router_w));
        register_persist_region(2, token_x.data(), token_x.size());
        register_persist_region(3, bucket_tok.data(), bucket_tok.size() * sizeof(int32_t));
        register_persist_region(4, bucket_off.data(), bucket_off.size() * sizeof(int32_t));
    }

    void exec_expert_chunk(int e, int lo, int hi) {
        const int8_t *w = &weights[e * D_MODEL * D_HID];
        const int8_t *rw = &router_w[e * D_MODEL];
        for (int idx = lo; idx < hi; ++idx) {
            int packed = bucket_tok[idx];
            int tok = packed >> 1;
            const int8_t *x = &token_x[static_cast<size_t>(tok) * D_MODEL];
            int32_t gate = 0;
            for (int d = 0; d < D_MODEL; ++d) gate += static_cast<int32_t>(x[d]) * rw[d];
            int32_t scale = (gate >= 0) ? 1 : -1;
            int32_t *dst = &out_y[static_cast<size_t>(packed) * D_HID];
            for (int h = 0; h < D_HID; ++h) {
                int32_t acc = 0;
                const int8_t *wh = w + h * D_MODEL;
                for (int d = 0; d < D_MODEL; ++d) {
                    acc += static_cast<int32_t>(x[d]) * wh[d];
                }
                // ReLU + gate scale
                dst[h] = (acc > 0 ? acc : 0) * scale;
            }
        }
    }

    void run_roi() {
        // Dynamic nested parallel_for: hot experts with 200+ tokens split finely;
        // cold experts with 2-4 tokens finish in a single leaf task!
        parallel_for(0, NUM_EXPERTS, 1, [&](int64_t e) {
            int lo = bucket_off[e];
            int hi = bucket_off[e + 1];
            if (hi > lo) {
                parallel_for(lo, hi, grain, [&](int64_t idx) {
                    exec_expert_chunk(static_cast<int>(e), static_cast<int>(idx),
                                      static_cast<int>(idx + 1));
                });
            }
        });
    }

    uint64_t checksum() const {
        uint64_t h = 1469598103934665603ULL;
        for (int32_t v : out_y) h = fnv1a_step(h, static_cast<uint32_t>(v));
        return h;
    }
};

// ============================================================================
// 2. spattn: Dynamic Block-Sparse Attention & PagedAttention KV Scoring
// ============================================================================
// Provenance: BLASST dynamic block-sparse pruning + vLLM PagedAttention
struct SparseAttnBenchmark {
    static constexpr int HEAD_DIM = 32;
    static constexpr int BLOCK_TOKS = 4;
    static constexpr int NUM_KV_BLOCKS = 1024; // 1024 * 4 * 32 * 2B = 256 KB persistent HBM4E KV pool

    alignas(64) int8_t kv_keys[NUM_KV_BLOCKS * BLOCK_TOKS * HEAD_DIM];
    alignas(64) int8_t kv_vals[NUM_KV_BLOCKS * BLOCK_TOKS * HEAD_DIM];
    alignas(64) int8_t centroids[NUM_KV_BLOCKS * HEAD_DIM];

    int num_heads = 128;
    int blocks_per_head = 48;
    int grain = 4;
    std::vector<int8_t> queries;          // num_heads * HEAD_DIM
    std::vector<int32_t> page_table;      // num_heads * blocks_per_head
    std::vector<int32_t> thresh;          // per-head skewed pruning threshold
    std::vector<int32_t> block_out;       // num_heads * blocks_per_head * HEAD_DIM (or reduced)
    std::vector<int32_t> head_out;        // num_heads * HEAD_DIM

    void init(int n, int g) {
        num_heads = n > 0 ? n : 128;
        grain = g > 0 ? g : 4;
        for (int i = 0; i < NUM_KV_BLOCKS * BLOCK_TOKS * HEAD_DIM; ++i) {
            kv_keys[i] = static_cast<int8_t>((det_hash32(i * 19u + 11u) & 15u) - 8);
            kv_vals[i] = static_cast<int8_t>((det_hash32(i * 23u + 13u) & 15u) - 8);
        }
        for (int b = 0; b < NUM_KV_BLOCKS; ++b) {
            for (int d = 0; d < HEAD_DIM; ++d) {
                int s = 0;
                for (int t = 0; t < BLOCK_TOKS; ++t) {
                    s += kv_keys[(b * BLOCK_TOKS + t) * HEAD_DIM + d];
                }
                centroids[b * HEAD_DIM + d] = static_cast<int8_t>(s / BLOCK_TOKS);
            }
        }
        queries.resize(static_cast<size_t>(num_heads) * HEAD_DIM);
        page_table.resize(static_cast<size_t>(num_heads) * blocks_per_head);
        thresh.resize(static_cast<size_t>(num_heads));
        for (int h = 0; h < num_heads; ++h) {
            for (int d = 0; d < HEAD_DIM; ++d) {
                queries[h * HEAD_DIM + d] = static_cast<int8_t>((det_hash32(h * 97u + d) & 15u) - 8);
            }
            for (int b = 0; b < blocks_per_head; ++b) {
                page_table[h * blocks_per_head + b] =
                    static_cast<int32_t>(det_hash32(h * 131u + b * 7u) % NUM_KV_BLOCKS);
            }
            // Skewed dynamic sparsity: ~20% of heads keep 60% of blocks; ~80% prune >85%
            thresh[h] = ((h % 5) == 0) ? -25 : 35;
        }
        block_out.assign(static_cast<size_t>(num_heads) * blocks_per_head * 2, 0);
        head_out.assign(static_cast<size_t>(num_heads) * HEAD_DIM, 0);

        clear_persist_regions();
        register_persist_region(0, kv_keys, sizeof(kv_keys));
        register_persist_region(1, kv_vals, sizeof(kv_vals));
        register_persist_region(2, centroids, sizeof(centroids));
        register_persist_region(3, page_table.data(), page_table.size() * sizeof(int32_t));
        register_persist_region(4, queries.data(), queries.size());
    }

    void run_roi() {
        parallel_for(0, num_heads, 1, [&](int64_t h) {
            const int8_t *q = &queries[h * HEAD_DIM];
            const int32_t *pt = &page_table[h * blocks_per_head];
            int32_t th = thresh[h];

            // Phase 1+2 fused dynamic block scoring: pruned blocks exit in ~0.2 us,
            // surviving blocks perform full K*Q + weighted V accumulation
            parallel_for(0, blocks_per_head, grain, [&](int64_t b) {
                int32_t pid = pt[b];
                const int8_t *c = &centroids[pid * HEAD_DIM];
                int32_t cscore = 0;
                for (int d = 0; d < HEAD_DIM; ++d) cscore += static_cast<int32_t>(q[d]) * c[d];
                int32_t *bo = &block_out[(h * blocks_per_head + b) * 2];
                if (cscore < th) {
                    bo[0] = 0;
                    bo[1] = 0;
                    return;
                }
                int32_t wsum = 0;
                int32_t vhash = 0;
                for (int t = 0; t < BLOCK_TOKS; ++t) {
                    const int8_t *k = &kv_keys[(pid * BLOCK_TOKS + t) * HEAD_DIM];
                    const int8_t *v = &kv_vals[(pid * BLOCK_TOKS + t) * HEAD_DIM];
                    int32_t dot = 0;
                    for (int d = 0; d < HEAD_DIM; ++d) dot += static_cast<int32_t>(q[d]) * k[d];
                    int32_t wt = (dot > 0 ? dot : 1);
                    wsum += wt;
                    int32_t vacc = 0;
                    for (int d = 0; d < HEAD_DIM; ++d) vacc += wt * static_cast<int32_t>(v[d]);
                    vhash ^= (vacc + t * 31);
                }
                bo[0] = wsum;
                bo[1] = vhash;
            });

            // Reduce surviving blocks into head_out[h]
            int32_t tot_w = 1;
            int32_t tot_v = 0;
            for (int b = 0; b < blocks_per_head; ++b) {
                tot_w += block_out[(h * blocks_per_head + b) * 2];
                tot_v ^= block_out[(h * blocks_per_head + b) * 2 + 1];
            }
            for (int d = 0; d < HEAD_DIM; ++d) {
                head_out[h * HEAD_DIM + d] = (tot_v + d * 17) / (tot_w > 0 ? (tot_w & 63) + 1 : 1);
            }
        });
    }

    uint64_t checksum() const {
        uint64_t h = 1469598103934665603ULL;
        for (int32_t v : head_out) h = fnv1a_step(h, static_cast<uint32_t>(v));
        return h;
    }
};

// ============================================================================
// 3. spectree: Speculative Decoding Tree-of-Drafts Verification DAG (DagNode)
// ============================================================================
// Provenance: EAGLE-2 / Sequoia irregular speculative draft-tree verification
struct SpecTreeBenchmark {
    static constexpr int VOCAB_SLICE = 64;
    static constexpr int HID = 32;
    // Persistent Epoch-0 (Pool 0 HBM4E): shared lm_head projection + prefix KV summary (128 KB)
    alignas(64) int8_t lm_head[VOCAB_SLICE * HID * 16];
    alignas(64) int8_t prefix_kv[3072 * 32];

    int num_reqs = 96;
    std::vector<DagNode> nodes;
    std::vector<int32_t> node_req;
    std::vector<int32_t> node_depth;
    std::vector<int32_t> node_tok;
    std::vector<int32_t> node_parent;
    std::vector<int32_t> node_score; // 1 word per node (word-DRF safe)
    int total_nodes = 0;

    static void exec_node(int32_t nid, void *arg) {
        auto *self = static_cast<SpecTreeBenchmark *>(arg);
        int req = self->node_req[nid];
        int depth = self->node_depth[nid];
        int tok = self->node_tok[nid];
        int par = self->node_parent[nid];
        // True producer-consumer DAG edge: read parent's committed verification score
        int32_t parent_score = (par >= 0) ? self->node_score[par] : 0;
        // Read prefix KV + lm_head slice to score speculative draft token
        const int8_t *kv = &self->prefix_kv[((req * 7 + depth * 3 + (parent_score & 3)) % 3072) * 32];
        int32_t best = -1000000;
        int32_t best_id = 0;
        int slice_base = (tok & 15) * VOCAB_SLICE * HID;
        int reps = (depth >= 3) ? 4 : 2; // deeper branches check more context
        for (int r = 0; r < reps; ++r) {
            for (int v = 0; v < VOCAB_SLICE; ++v) {
                const int8_t *w = &self->lm_head[slice_base + v * HID];
                int32_t dot = 0;
                for (int d = 0; d < HID; ++d) dot += static_cast<int32_t>(kv[d]) * w[d];
                if (dot > best) { best = dot; best_id = v; }
            }
        }
        // Rejection-sampling deterministic acceptance score (chained with parent score)
        self->node_score[nid] = (best ^ (best_id << 8) ^ (req * 13 + depth) ^ ((parent_score >> 1) & 0xFFFF));
    }

    void init(int n, int /*g*/) {
        num_reqs = n > 0 ? n : 96;
        for (size_t i = 0; i < sizeof(lm_head); ++i) {
            lm_head[i] = static_cast<int8_t>((det_hash32(static_cast<uint32_t>(i * 11 + 5)) & 15u) - 8);
        }
        for (size_t i = 0; i < sizeof(prefix_kv); ++i) {
            prefix_kv[i] = static_cast<int8_t>((det_hash32(static_cast<uint32_t>(i * 17 + 9)) & 15u) - 8);
        }

        // Build skewed draft trees per request (depth 2..5, branching 1..3) as DagNodes
        nodes.clear();
        node_req.clear();
        node_depth.clear();
        node_tok.clear();
        node_parent.clear();

        struct PendingEdge { int parent; int child; };
        std::vector<PendingEdge> edges;

        for (int r = 0; r < num_reqs; ++r) {
            int max_depth = ((r % 6) == 0) ? 4 : (((r % 3) == 0) ? 3 : 2);
            int root = static_cast<int>(nodes.size());
            nodes.emplace_back();
            node_req.push_back(r);
            node_depth.push_back(0);
            node_tok.push_back(static_cast<int>(det_hash32(r * 37u) & 255u));
            node_parent.push_back(-1);

            std::vector<int> frontier = {root};
            for (int d = 1; d <= max_depth; ++d) {
                std::vector<int> next_f;
                for (int p : frontier) {
                    int fan = (d == 1) ? 2 : (((det_hash32(p * 19u + d) % 3u) == 0u) ? 2 : 1);
                    for (int c = 0; c < fan && static_cast<int>(next_f.size()) < 8; ++c) {
                        int cid = static_cast<int>(nodes.size());
                        nodes.emplace_back();
                        node_req.push_back(r);
                        node_depth.push_back(d);
                        node_tok.push_back(static_cast<int>(det_hash32(cid * 53u + r) & 255u));
                        node_parent.push_back(p);
                        edges.push_back({p, cid});
                        next_f.push_back(cid);
                    }
                }
                frontier = std::move(next_f);
            }
        }
        total_nodes = static_cast<int>(nodes.size());
        node_score.assign(static_cast<size_t>(total_nodes), 0);

        for (int i = 0; i < total_nodes; ++i) {
            nodes[i].node_id = i;
            nodes[i].pred_cnt = 0;
            nodes[i].escaped_edge = 0;
            nodes[i].num_succs = 0;
            nodes[i].fn = &SpecTreeBenchmark::exec_node;
            nodes[i].ctx = this;
        }
        for (const auto &e : edges) {
            DagNode &p = nodes[e.parent];
            if (p.num_succs < 4) {
                p.succs[p.num_succs++] = &nodes[e.child];
                nodes[e.child].pred_cnt++;
            }
        }

        clear_persist_regions();
        register_persist_region(0, lm_head, sizeof(lm_head));
        register_persist_region(1, prefix_kv, sizeof(prefix_kv));
        register_persist_region(2, node_req.data(), node_req.size() * sizeof(int32_t));
        register_persist_region(3, node_depth.data(), node_depth.size() * sizeof(int32_t));
        register_persist_region(4, node_tok.data(), node_tok.size() * sizeof(int32_t));
        register_persist_region(5, node_parent.data(), node_parent.size() * sizeof(int32_t));
    }

    void run_roi() {
        run_dag(nodes.data(), total_nodes);
    }

    uint64_t checksum() const {
        uint64_t h = 1469598103934665603ULL;
        for (int32_t v : node_score) h = fnv1a_step(h, static_cast<uint32_t>(v));
        return h;
    }
};

// ============================================================================
// 4. xgram: Batched Pushdown-Automaton (PDA) CFG Token Masking (XGrammar)
// ============================================================================
// Signature Bimodal Benchmark: 32 KB hot persistent compiled grammar FSM table
// (stays L1D-resident under Sluice Epoch-0; thrashed under whole-L1 flush!)
struct XGrammarBenchmark {
    static constexpr int NUM_STATES = 512;
    static constexpr int VOCAB_WORDS = 16; // 512 vocab classes per state
    // Persistent Epoch-0 (Pool 0):
    //   fsm_mask[512][16] * 4B = 32 KB
    //   fsm_next[512][16] * 2B = 16 KB
    //   fsm_push[512][16] * 2B = 16 KB
    // Total hot persistent grammar FSM = 64 KB!
    alignas(64) uint32_t fsm_mask[NUM_STATES * VOCAB_WORDS];
    alignas(64) uint16_t fsm_next[NUM_STATES * VOCAB_WORDS];
    alignas(64) uint16_t fsm_push[NUM_STATES * VOCAB_WORDS];

    int num_reqs = 512;
    int grain = 1;
    std::vector<int32_t> req_init_state;
    std::vector<int32_t> req_steps; // skewed: fast-path 8 steps vs deep backtrack 120 steps
    std::vector<uint32_t> out_masks; // num_reqs * VOCAB_WORDS

    void init(int n, int g) {
        num_reqs = n > 0 ? n : 512;
        grain = g > 0 ? g : 1;
        for (int s = 0; s < NUM_STATES; ++s) {
            for (int w = 0; w < VOCAB_WORDS; ++w) {
                uint32_t h = det_hash32(static_cast<uint32_t>(s * 31 + w * 97 + 13));
                fsm_mask[s * VOCAB_WORDS + w] = h | 0x01010101u;
                fsm_next[s * VOCAB_WORDS + w] = static_cast<uint16_t>((h >> 8) & (NUM_STATES - 1));
                fsm_push[s * VOCAB_WORDS + w] = static_cast<uint16_t>((h >> 16) & 0x03FFu);
            }
        }
        req_init_state.resize(num_reqs);
        req_steps.resize(num_reqs);
        for (int r = 0; r < num_reqs; ++r) {
            uint32_t h = det_hash32(static_cast<uint32_t>(r * 59 + 3));
            req_init_state[r] = static_cast<int32_t>(h & (NUM_STATES - 1));
            // Skewed CFG complexity: 15% deep nested JSON/SQL backtracking, 85% fast path
            req_steps[r] = ((h % 100u) < 15u) ? (64 + static_cast<int>(h % 64u))
                                              : (8 + static_cast<int>(h % 16u));
        }
        out_masks.assign(static_cast<size_t>(num_reqs) * VOCAB_WORDS, 0);

        clear_persist_regions();
        register_persist_region(0, fsm_mask, sizeof(fsm_mask));
        register_persist_region(1, fsm_next, sizeof(fsm_next));
        register_persist_region(2, fsm_push, sizeof(fsm_push));
        register_persist_region(3, req_steps.data(), req_steps.size() * sizeof(int32_t));
        register_persist_region(4, req_init_state.data(), req_init_state.size() * sizeof(int32_t));
    }

    void run_roi() {
        parallel_for(0, num_reqs, grain, [&](int64_t r) {
            // Non-escaping PDA stack & accumulator in Core-Private Epoch-1 scratchpad
            uint32_t *scr = worker_scratch();
            uint16_t *pda_stack = reinterpret_cast<uint16_t *>(scr);
            uint32_t *acc_mask = scr + 16;
            int sp = 0;
            for (int w = 0; w < VOCAB_WORDS; ++w) acc_mask[w] = 0;

            int st = req_init_state[r];
            int steps = req_steps[r];
            uint32_t tok_rng = det_hash32(static_cast<uint32_t>(r + 17));
            for (int k = 0; k < steps; ++k) {
                int w = static_cast<int>(tok_rng & (VOCAB_WORDS - 1));
                uint32_t m = fsm_mask[st * VOCAB_WORDS + w];
                uint16_t rule = fsm_push[st * VOCAB_WORDS + w];
                uint16_t nxt = fsm_next[st * VOCAB_WORDS + w];
                acc_mask[w] |= m;
                acc_mask[(w + 1) & (VOCAB_WORDS - 1)] ^= (m >> 3);
                if ((rule & 3u) == 1u && sp < 31) {
                    pda_stack[sp++] = static_cast<uint16_t>(st);
                    st = nxt;
                } else if ((rule & 3u) == 2u && sp > 0) {
                    st = pda_stack[--sp] ^ (nxt & 15);
                } else {
                    st = nxt;
                }
                tok_rng = tok_rng * 1664525u + 1013904223u;
            }
            uint32_t *dst = &out_masks[static_cast<size_t>(r) * VOCAB_WORDS];
            for (int w = 0; w < VOCAB_WORDS; ++w) dst[w] = acc_mask[w];
        });
    }

    uint64_t checksum() const {
        uint64_t h = 1469598103934665603ULL;
        for (uint32_t v : out_masks) h = fnv1a_step(h, v);
        return h;
    }
};

// ============================================================================
// 5. inferlet: Sandboxed Agentic Micro-VM (Pie Wasm Inferlets)
// ============================================================================
// Provenance: Pie programmable serving Wasm inferlets (isolated per-request
// linear-memory sandboxes executing policy/parser/logit-bias bytecode)
struct WasmInferletBenchmark {
    static constexpr int ROM_INSNS = 8192;  // 32 KB shared bytecode ROM
    static constexpr int LUT_WORDS = 8192;  // 32 KB shared policy/tokenizer LUT
    static constexpr int SANDBOX_WORDS = 64; // 256 B bounded per-request linear memory

    alignas(64) uint32_t prog_rom[ROM_INSNS];
    alignas(64) uint32_t policy_lut[LUT_WORDS];

    int num_inferlets = 512;
    int grain = 1;
    std::vector<int32_t> entry_pc;
    std::vector<int32_t> insn_budget;
    std::vector<uint32_t> sandbox_out; // num_inferlets * 4 words

    void init(int n, int g) {
        num_inferlets = n > 0 ? n : 512;
        grain = g > 0 ? g : 1;
        for (int i = 0; i < ROM_INSNS; ++i) {
            prog_rom[i] = det_hash32(static_cast<uint32_t>(i * 43 + 7));
        }
        for (int i = 0; i < LUT_WORDS; ++i) {
            policy_lut[i] = det_hash32(static_cast<uint32_t>(i * 71 + 19));
        }
        entry_pc.resize(num_inferlets);
        insn_budget.resize(num_inferlets);
        for (int i = 0; i < num_inferlets; ++i) {
            uint32_t h = det_hash32(static_cast<uint32_t>(i * 89 + 11));
            entry_pc[i] = static_cast<int32_t>(h & (ROM_INSNS - 1));
            // Skewed inferlet lengths: 20% complex JSON/guardrail passes, 80% short logit biases
            insn_budget[i] = ((h % 100u) < 20u) ? (120 + static_cast<int>(h % 100u))
                                                : (24 + static_cast<int>(h % 24u));
        }
        sandbox_out.assign(static_cast<size_t>(num_inferlets) * 4, 0);

        clear_persist_regions();
        register_persist_region(0, prog_rom, sizeof(prog_rom));
        register_persist_region(1, policy_lut, sizeof(policy_lut));
        register_persist_region(2, entry_pc.data(), entry_pc.size() * sizeof(int32_t));
        register_persist_region(3, insn_budget.data(), insn_budget.size() * sizeof(int32_t));
    }

    void run_roi() {
        parallel_for(0, num_inferlets, grain, [&](int64_t id) {
            // Bounded non-escaping Wasm linear memory lives in Core-Private Epoch-1 scratch
            uint32_t *lin_mem = worker_scratch();
            uint32_t seed = static_cast<uint32_t>(id * 2654435761u + 1u);
            for (int k = 0; k < SANDBOX_WORDS; ++k) {
                lin_mem[k] = seed ^ static_cast<uint32_t>(k * 131);
            }
            uint32_t r0 = seed, r1 = seed ^ 0x5A5A5A5Au, r2 = 0x12345678u, r3 = 0;
            int pc = entry_pc[id];
            int budget = insn_budget[id];
            for (int step = 0; step < budget; ++step) {
                uint32_t op = prog_rom[(pc + step) & (ROM_INSNS - 1)];
                uint32_t kind = op & 7u;
                uint32_t addr = (op >> 3) & (SANDBOX_WORDS - 1);
                uint32_t lut_i = (op >> 9) & (LUT_WORDS - 1);
                uint32_t imm = (op >> 21);
                switch (kind) {
                    case 0: r0 = lin_mem[addr] ^ policy_lut[lut_i]; break;
                    case 1: lin_mem[addr] = r0 + r1 + imm; break;
                    case 2: r1 = (r1 << 3) ^ (r0 >> 2) ^ policy_lut[lut_i]; break;
                    case 3: r2 += lin_mem[addr] * ((imm & 15u) + 1u); break;
                    case 4: r3 ^= (r0 + r2); lin_mem[addr] = r3; break;
                    case 5: r0 += policy_lut[(r1 + lut_i) & (LUT_WORDS - 1)]; break;
                    case 6: if ((r0 & 3u) == 0u) r2 ^= r1; else r1 += r3; break;
                    default: lin_mem[(addr + 1) & (SANDBOX_WORDS - 1)] ^= r2; break;
                }
            }
            uint32_t *dst = &sandbox_out[static_cast<size_t>(id) * 4];
            dst[0] = r0;
            dst[1] = r1;
            dst[2] = r2;
            dst[3] = r3 ^ lin_mem[r0 & (SANDBOX_WORDS - 1)];
        });
    }

    uint64_t checksum() const {
        uint64_t h = 1469598103934665603ULL;
        for (uint32_t v : sandbox_out) h = fnv1a_step(h, v);
        return h;
    }
};

// ============================================================================
// 6. rpcdag: Multi-Stage Agentic Tool-Router & Guardrail Micro-RPC DAG
// ============================================================================
// Provenance: AccelFlow / HyperRPCBench 4-stage on-package RPC chains
//   Stage 0 (Decode) -> Fan-out Stage 1a (Safety/Aho-Corasick) & 1b (Auth/Policy)
//                    -> Fan-in Stage 2 (Route & Re-encode)
struct RpcRouterDagBenchmark {
    static constexpr int AC_STATES = 1024;
    static constexpr int AC_ALPHA = 16;    // 1024 * 16 * 2B = 32 KB Aho-Corasick DFA
    static constexpr int ROUTE_ENT = 8192; // 32 KB capability routing table
    static constexpr int PAYLOAD_LEN = 32;

    alignas(64) uint16_t ac_dfa[AC_STATES * AC_ALPHA];
    alignas(64) uint32_t route_tbl[ROUTE_ENT];

    int num_rpcs = 256;
    std::vector<uint8_t> raw_payloads; // num_rpcs * PAYLOAD_LEN
    std::vector<uint32_t> stage_buf;   // num_rpcs * 4 (word-aligned intermediate slots)
    std::vector<uint32_t> final_out;   // num_rpcs * 16 (64 B C2C/HBM4E accelerator descriptor per RPC!)
    std::vector<DagNode> nodes;        // num_rpcs * 4 DAG nodes

    static void exec_stage(int32_t nid, void *arg) {
        auto *self = static_cast<RpcRouterDagBenchmark *>(arg);
        int rpc = nid >> 2;
        int stg = nid & 3;
        const uint8_t *p = &self->raw_payloads[static_cast<size_t>(rpc) * PAYLOAD_LEN];
        uint32_t *sb = &self->stage_buf[static_cast<size_t>(rpc) * 4];
        int heavy = ((rpc % 7) == 0) ? 4 : 1; // bursty heavy tool payloads

        if (stg == 0) {
            // Stage 0: Varint decode + header checksum
            uint32_t acc = 0x811c9dc5u;
            for (int r = 0; r < heavy; ++r) {
                for (int i = 0; i < PAYLOAD_LEN; ++i) {
                    acc = (acc ^ p[i]) * 16777619u;
                }
            }
            sb[0] = acc;
        } else if (stg == 1) {
            // Stage 1a: Aho-Corasick guardrail scan against shared DFA
            uint32_t state = sb[0] & (AC_STATES - 1);
            uint32_t hits = 0;
            for (int r = 0; r < heavy * 2; ++r) {
                for (int i = 0; i < PAYLOAD_LEN; ++i) {
                    uint32_t sym = (p[i] + r) & (AC_ALPHA - 1);
                    state = self->ac_dfa[state * AC_ALPHA + sym] & (AC_STATES - 1);
                    if ((state & 15u) == 0u) hits++;
                }
            }
            sb[1] = (state << 8) ^ hits;
        } else if (stg == 2) {
            // Stage 1b: Parallel auth & capability-table validation
            uint32_t key = sb[0];
            uint32_t cap = 0;
            for (int r = 0; r < heavy * 4; ++r) {
                uint32_t idx = (key + r * 37u) & (ROUTE_ENT - 1);
                cap ^= self->route_tbl[idx];
                key = det_hash32(key ^ cap);
            }
            sb[2] = cap;
        } else {
            // Stage 2 (Fan-in): Route lookup + emit full 64 B C2C/HBM4E accelerator ring descriptor
            uint32_t combined = sb[0] ^ sb[1] ^ sb[2];
            uint32_t dest = self->route_tbl[combined & (ROUTE_ENT - 1)];
            uint32_t *desc = &self->final_out[static_cast<size_t>(rpc) * 16];
            uint32_t acc = combined ^ dest;
            for (int w = 0; w < 16; ++w) {
                acc = (acc * 1664525u + 1013904223u) ^ static_cast<uint32_t>(w * 37);
                desc[w] = acc;
            }
        }
    }

    void init(int n, int /*g*/) {
        num_rpcs = n > 0 ? n : 256;
        for (int i = 0; i < AC_STATES * AC_ALPHA; ++i) {
            ac_dfa[i] = static_cast<uint16_t>(det_hash32(i * 29u + 3u) & (AC_STATES - 1));
        }
        for (int i = 0; i < ROUTE_ENT; ++i) {
            route_tbl[i] = det_hash32(i * 61u + 17u);
        }
        raw_payloads.resize(static_cast<size_t>(num_rpcs) * PAYLOAD_LEN);
        for (size_t i = 0; i < raw_payloads.size(); ++i) {
            raw_payloads[i] = static_cast<uint8_t>(det_hash32(static_cast<uint32_t>(i + 41)) & 255u);
        }
        stage_buf.assign(static_cast<size_t>(num_rpcs) * 4, 0);
        final_out.assign(static_cast<size_t>(num_rpcs) * 16, 0);

        nodes.resize(static_cast<size_t>(num_rpcs) * 4);
        for (int r = 0; r < num_rpcs; ++r) {
            int b = r * 4;
            for (int s = 0; s < 4; ++s) {
                nodes[b + s].node_id = b + s;
                nodes[b + s].escaped_edge = 0;
                nodes[b + s].num_succs = 0;
                nodes[b + s].fn = &RpcRouterDagBenchmark::exec_stage;
                nodes[b + s].ctx = this;
            }
            // Diamond DAG: 0 -> {1, 2} -> 3
            nodes[b + 0].pred_cnt = 0;
            nodes[b + 0].succs[0] = &nodes[b + 1];
            nodes[b + 0].succs[1] = &nodes[b + 2];
            nodes[b + 0].num_succs = 2;

            nodes[b + 1].pred_cnt = 1;
            nodes[b + 1].succs[0] = &nodes[b + 3];
            nodes[b + 1].num_succs = 1;

            nodes[b + 2].pred_cnt = 1;
            nodes[b + 2].succs[0] = &nodes[b + 3];
            nodes[b + 2].num_succs = 1;

            nodes[b + 3].pred_cnt = 2;
            nodes[b + 3].num_succs = 0;
        }

        clear_persist_regions();
        register_persist_region(0, ac_dfa, sizeof(ac_dfa));
        register_persist_region(1, route_tbl, sizeof(route_tbl));
        register_persist_region(2, raw_payloads.data(), raw_payloads.size());
    }

    void run_roi() {
        run_dag(nodes.data(), num_rpcs * 4);
    }

    uint64_t checksum() const {
        uint64_t h = 1469598103934665603ULL;
        for (uint32_t v : final_out) h = fnv1a_step(h, v);
        return h;
    }
};

// ============================================================================
// 7. hnsw: Metadata-Filtered HNSW Quantized Vector Search (Agentic RAG)
// ============================================================================
// Provenance: Filtered HNSW / DiskANN agentic episodic memory retrieval
struct HnswRagBenchmark {
    static constexpr int NUM_VECS = 2048;
    static constexpr int DIM = 32;     // 2048 * 32B = 64 KB INT8 embeddings
    static constexpr int DEG = 16;     // 2048 * 16 * 2B = 64 KB CSR neighbor graph
    // Persistent Epoch-0 (Pool 0 HBM4E): embeddings + CSR + metadata tags (~136 KB total)
    alignas(64) int8_t vecs[NUM_VECS * DIM];
    alignas(64) uint16_t nbrs[NUM_VECS * DEG];
    alignas(64) uint32_t meta_tags[NUM_VECS];

    int num_queries = 256;
    int grain = 1;
    std::vector<int8_t> queries;
    std::vector<uint32_t> filter_mask;
    std::vector<int32_t> query_hops;
    std::vector<int32_t> topk_out; // num_queries * 4 (best_id, best_dist, 2nd_id, 2nd_dist)

    void init(int n, int g) {
        num_queries = n > 0 ? n : 256;
        grain = g > 0 ? g : 1;
        for (int v = 0; v < NUM_VECS; ++v) {
            for (int d = 0; d < DIM; ++d) {
                vecs[v * DIM + d] = static_cast<int8_t>((det_hash32(v * 37u + d * 13u) & 31u) - 16);
            }
            for (int k = 0; k < DEG; ++k) {
                // First 4 neighbors bias toward hot hub upper-layer nodes [0..127]
                uint32_t h = det_hash32(v * 53u + k * 19u + 7u);
                nbrs[v * DEG + k] = (k < 4) ? static_cast<uint16_t>(h & 127u)
                                            : static_cast<uint16_t>(h & (NUM_VECS - 1));
            }
            meta_tags[v] = det_hash32(v * 73u + 5u);
        }
        queries.resize(static_cast<size_t>(num_queries) * DIM);
        filter_mask.resize(num_queries);
        query_hops.resize(num_queries);
        for (int q = 0; q < num_queries; ++q) {
            for (int d = 0; d < DIM; ++d) {
                queries[q * DIM + d] = static_cast<int8_t>((det_hash32(q * 101u + d) & 31u) - 16);
            }
            uint32_t h = det_hash32(q * 41u + 9u);
            // Skewed filter selectivity: 20% strict filters require deep beam walks (24 hops)
            bool strict = ((h % 100u) < 20u);
            filter_mask[q] = strict ? 0x07u : 0x01u;
            query_hops[q] = strict ? 24 : 5;
        }
        topk_out.assign(static_cast<size_t>(num_queries) * 4, 0);

        clear_persist_regions();
        register_persist_region(0, vecs, sizeof(vecs));
        register_persist_region(1, nbrs, sizeof(nbrs));
        register_persist_region(2, meta_tags, sizeof(meta_tags));
        register_persist_region(3, queries.data(), queries.size());
        register_persist_region(4, filter_mask.data(), filter_mask.size() * sizeof(uint32_t));
        register_persist_region(5, query_hops.data(), query_hops.size() * sizeof(int32_t));
    }

    int32_t l2_dist(const int8_t *q, int vid) const {
        const int8_t *v = &vecs[vid * DIM];
        int32_t s = 0;
        for (int d = 0; d < DIM; ++d) {
            int32_t diff = static_cast<int32_t>(q[d]) - static_cast<int32_t>(v[d]);
            s += diff * diff;
        }
        return s;
    }

    void run_roi() {
        parallel_for(0, num_queries, grain, [&](int64_t q) {
            const int8_t *qv = &queries[q * DIM];
            uint32_t fmask = filter_mask[q];
            int hops = query_hops[q];
            // Non-escaping visited bitmap in Core-Private Epoch-1 scratchpad
            uint64_t *visited = reinterpret_cast<uint64_t *>(worker_scratch());
            for (int i = 0; i < NUM_VECS / 64; ++i) visited[i] = 0;

            int cur = static_cast<int>(q & 127);
            int best1_id = cur, best1_d = 1000000000;
            int best2_id = cur, best2_d = 1000000000;

            for (int step = 0; step < hops; ++step) {
                int next_cur = cur;
                int next_best = 1000000000;
                const uint16_t *adj = &nbrs[cur * DEG];
                for (int k = 0; k < DEG; ++k) {
                    int nb = adj[k];
                    uint64_t bit = 1ULL << (nb & 63);
                    if (visited[nb >> 6] & bit) continue;
                    visited[nb >> 6] |= bit;
                    int32_t d = l2_dist(qv, nb);
                    if (d < next_best) { next_best = d; next_cur = nb; }
                    // Metadata filter predicate check
                    if ((meta_tags[nb] & fmask) == 0u) {
                        if (d < best1_d) {
                            best2_d = best1_d; best2_id = best1_id;
                            best1_d = d; best1_id = nb;
                        } else if (d < best2_d) {
                            best2_d = d; best2_id = nb;
                        }
                    }
                }
                cur = (next_cur == cur) ? ((cur + step * 17 + 1) & (NUM_VECS - 1)) : next_cur;
            }
            int32_t *dst = &topk_out[static_cast<size_t>(q) * 4];
            dst[0] = best1_id;
            dst[1] = best1_d;
            dst[2] = best2_id;
            dst[3] = best2_d;
        });
    }

    uint64_t checksum() const {
        uint64_t h = 1469598103934665603ULL;
        for (int32_t v : topk_out) h = fnv1a_step(h, static_cast<uint32_t>(v));
        return h;
    }
};

// ============================================================================
// 8. leann: Compressed-Graph Walk + On-the-Fly Micro-MLP Embedding Recompute
// ============================================================================
// Provenance: LEANN (MLSys 2026 Best Paper) — pruned graph nodes recompute
// embeddings on the fly using shared quantized projection weights!
struct LeannRecompBenchmark {
    static constexpr int NUM_NODES = 2048;
    static constexpr int DEG = 8;
    static constexpr int CODE_DIM = 16;
    static constexpr int EMB_DIM = 32;
    // Persistent Epoch-0 (Pool 0 HBM4E):
    //   proj_w1 + proj_w2 (32 banks = 48 KB hot MLP weights)
    //   node_codes[2048 x 16] = 32 KB + graph_adj = 32 KB + is_pruned = 2 KB (~114 KB total)
    alignas(64) int8_t proj_w1[32 * EMB_DIM * CODE_DIM];
    alignas(64) int8_t proj_w2[32 * EMB_DIM * EMB_DIM];
    alignas(64) int8_t node_codes[NUM_NODES * CODE_DIM];
    alignas(64) uint16_t graph_adj[NUM_NODES * DEG];
    alignas(64) uint8_t is_pruned[NUM_NODES];

    int num_queries = 128;
    int grain = 2;
    std::vector<int8_t> queries;
    std::vector<int32_t> out_scores; // num_queries * 2

    void init(int n, int g) {
        num_queries = n > 0 ? n : 128;
        grain = g > 0 ? g : 2;
        for (size_t i = 0; i < sizeof(proj_w1); ++i)
            proj_w1[i] = static_cast<int8_t>((det_hash32(static_cast<uint32_t>(i * 13 + 3)) & 7u) - 4);
        for (size_t i = 0; i < sizeof(proj_w2); ++i)
            proj_w2[i] = static_cast<int8_t>((det_hash32(static_cast<uint32_t>(i * 17 + 7)) & 7u) - 4);
        for (int v = 0; v < NUM_NODES; ++v) {
            for (int c = 0; c < CODE_DIM; ++c)
                node_codes[v * CODE_DIM + c] = static_cast<int8_t>((det_hash32(v * 29u + c) & 15u) - 8);
            for (int k = 0; k < DEG; ++k)
                graph_adj[v * DEG + k] = static_cast<uint16_t>(det_hash32(v * 47u + k * 11u) & (NUM_NODES - 1));
            // 30% of nodes are pruned and require bursty on-the-fly 2-layer MLP recomputation
            is_pruned[v] = ((det_hash32(v * 67u + 1u) % 100u) < 30u) ? 1 : 0;
        }
        queries.resize(static_cast<size_t>(num_queries) * EMB_DIM);
        for (size_t i = 0; i < queries.size(); ++i)
            queries[i] = static_cast<int8_t>((det_hash32(static_cast<uint32_t>(i * 31 + 5)) & 15u) - 8);
        out_scores.assign(static_cast<size_t>(num_queries) * 2, 0);

        clear_persist_regions();
        register_persist_region(0, proj_w1, sizeof(proj_w1));
        register_persist_region(1, proj_w2, sizeof(proj_w2));
        register_persist_region(2, node_codes, sizeof(node_codes));
        register_persist_region(3, graph_adj, sizeof(graph_adj));
        register_persist_region(4, is_pruned, sizeof(is_pruned));
        register_persist_region(5, queries.data(), queries.size());
    }

    int32_t score_neighbor(const int8_t *q, int nb) const {
        const int8_t *code = &node_codes[nb * CODE_DIM];
        if (!is_pruned[nb]) {
            // Fast path (~0.2 us): direct compressed code inner product
            int32_t s = 0;
            for (int c = 0; c < CODE_DIM; ++c) s += static_cast<int32_t>(q[c]) * code[c];
            return s;
        }
        // Bursty compute path: on-the-fly 2-layer INT8 micro-MLP embedding recomputation
        int bank = nb & 31;
        const int8_t *w1 = &proj_w1[bank * EMB_DIM * CODE_DIM];
        const int8_t *w2 = &proj_w2[bank * EMB_DIM * EMB_DIM];
        int32_t *h1 = reinterpret_cast<int32_t *>(worker_scratch());
        for (int i = 0; i < EMB_DIM; ++i) {
            int32_t acc = 0;
            const int8_t *row = w1 + i * CODE_DIM;
            for (int c = 0; c < CODE_DIM; ++c) acc += static_cast<int32_t>(code[c]) * row[c];
            h1[i] = (acc > 0) ? (acc >> 3) : 0;
        }
        int32_t dot = 0;
        for (int i = 0; i < EMB_DIM; ++i) {
            int32_t acc = 0;
            const int8_t *row = w2 + i * EMB_DIM;
            for (int j = 0; j < EMB_DIM; ++j) acc += h1[j] * static_cast<int32_t>(row[j]);
            dot += static_cast<int32_t>(q[i]) * (acc >> 5);
        }
        return dot;
    }

    void run_roi() {
        parallel_for(0, num_queries, 1, [&](int64_t q) {
            const int8_t *qv = &queries[q * EMB_DIM];
            int start = static_cast<int>(det_hash32(static_cast<uint32_t>(q * 19 + 3)) & (NUM_NODES - 1));
            int32_t cand_scores[DEG * 2];
            int cand_ids[DEG * 2];
            for (int k = 0; k < DEG; ++k) {
                int nb1 = graph_adj[start * DEG + k];
                cand_ids[k] = nb1;
                cand_ids[DEG + k] = graph_adj[nb1 * DEG + (k & 3)];
            }
            // Spawn parallel neighbor recomputations when query hits pruned frontier
            parallel_for(0, DEG * 2, grain, [&](int64_t k) {
                cand_scores[k] = score_neighbor(qv, cand_ids[k]);
            });
            int best_id = cand_ids[0], best_sc = cand_scores[0];
            for (int k = 1; k < DEG * 2; ++k) {
                if (cand_scores[k] > best_sc) {
                    best_sc = cand_scores[k];
                    best_id = cand_ids[k];
                }
            }
            out_scores[q * 2] = best_id;
            out_scores[q * 2 + 1] = best_sc;
        });
    }

    uint64_t checksum() const {
        uint64_t h = 1469598103934665603ULL;
        for (int32_t v : out_scores) h = fnv1a_step(h, static_cast<uint32_t>(v));
        return h;
    }
};

// ============================================================================
// 9. graphrag: Mutable Agentic GraphRAG Walk + Concurrent Delta-Log Updates
// ============================================================================
// Provenance: HedraRAG (SOSP'25) / LEGO-GraphRAG — degree-skewed CSR base graph
// (persistent Epoch-0) + mutable epoch-versioned delta-log mutations!
struct GraphRagMutBenchmark {
    static constexpr int NUM_ENT = 4096;
    // Persistent Epoch-0 (Pool 0 HBM4E): power-law CSR base entity-relation graph (~160 KB)
    std::vector<int32_t> csr_off;
    std::vector<int32_t> csr_dst;

    // Mutable concurrent delta-log (mutated in Phase 1, dynamically promoted to Epoch-0 in Phase 2!)
    std::vector<int32_t> delta_ver;
    std::vector<int32_t> delta_edge;

    int num_ops = 512;
    int grain = 2;
    std::vector<int32_t> op_seed;
    std::vector<int32_t> op_is_mut;
    std::vector<int32_t> walk_out;

    void init(int n, int g) {
        num_ops = n > 0 ? n : 512;
        grain = g > 0 ? g : 2;

        // Power-law degree-skewed entity graph (hubs have deg 32..64, tail deg 4..8)
        csr_off.resize(NUM_ENT + 1, 0);
        std::vector<int32_t> degs(NUM_ENT);
        for (int v = 0; v < NUM_ENT; ++v) {
            uint32_t h = det_hash32(v * 23u + 11u);
            degs[v] = (v < 64) ? (32 + static_cast<int>(h % 32u))
                               : (4 + static_cast<int>(h % 6u));
            csr_off[v + 1] = csr_off[v] + degs[v];
        }
        csr_dst.resize(static_cast<size_t>(csr_off[NUM_ENT]));
        for (int v = 0; v < NUM_ENT; ++v) {
            for (int k = 0; k < degs[v]; ++k) {
                uint32_t h = det_hash32(v * 41u + k * 17u + 3u);
                csr_dst[csr_off[v] + k] = ((h % 100u) < 35u) ? static_cast<int32_t>(h & 63u)
                                                             : static_cast<int32_t>(h & (NUM_ENT - 1));
            }
        }
        delta_ver.assign(NUM_ENT, 0);
        delta_edge.assign(NUM_ENT, -1);

        op_seed.resize(num_ops);
        op_is_mut.resize(num_ops);
        for (int i = 0; i < num_ops; ++i) {
            uint32_t h = det_hash32(static_cast<uint32_t>(i * 97 + 13));
            op_seed[i] = static_cast<int32_t>(h & (NUM_ENT - 1));
            op_is_mut[i] = ((h % 100u) < 20u) ? 1 : 0; // 20% concurrent memory mutations
        }
        walk_out.assign(num_ops, 0);

        clear_persist_regions();
        register_persist_region(0, csr_off.data(), csr_off.size() * sizeof(int32_t));
        register_persist_region(1, csr_dst.data(), csr_dst.size() * sizeof(int32_t));
        register_persist_region(2, op_seed.data(), op_seed.size() * sizeof(int32_t));
        register_persist_region(3, op_is_mut.data(), op_is_mut.size() * sizeof(int32_t));
    }

    void run_roi() {
        // Phase 1: Concurrent batched episodic memory delta-log mutations
        // (atomic version increment + deterministic target edge via CAS write-min)
        parallel_for(0, num_ops, grain, [&](int64_t i) {
            if (!op_is_mut[i]) return;
            int u = op_seed[i];
            int new_dst = static_cast<int>((u * 37 + 19) & (NUM_ENT - 1));
            amo_add_w(&delta_ver[u], 1);
            // Deterministic target write regardless of thread interleaving
            amo_or_w(&delta_edge[u], new_dst);
        });

        // Sluice v2 Dynamic Multi-Phase Epoch Promotion:
        // Promote committed delta_ver & delta_edge (32 KB) into Epoch-0 RO slots 4-5
        // via synchronous table-rebuild barrier before Phase-2 read-only walks!
        register_persist_region(4, delta_ver.data(), delta_ver.size() * sizeof(int32_t));
        register_persist_region(5, delta_edge.data(), delta_edge.size() * sizeof(int32_t));
        hcc_phase_sync();

        // Phase 2: Multi-hop Personalized PageRank / entity-relation subgraph walks
        // reading immutable CSR base + promoted delta-log snapshot (both Epoch-0!)
        parallel_for(0, num_ops, grain, [&](int64_t i) {
            int root = op_seed[i];
            int32_t score = 0;
            int lo1 = csr_off[root], hi1 = csr_off[root + 1];
            int d1 = hi1 - lo1;
            // Expand hub neighbors in parallel when root is a high-degree hub
            if (d1 >= 24) {
                int32_t partials[64];
                parallel_for(0, d1, 8, [&](int64_t k) {
                    int v = csr_dst[lo1 + k];
                    int lo2 = csr_off[v], hi2 = csr_off[v + 1];
                    int32_t local_s = delta_ver[v] * 7 + (delta_edge[v] & 255);
                    for (int e = lo2; e < hi2; ++e) {
                        int w = csr_dst[e];
                        local_s += (w ^ delta_ver[w]);
                    }
                    partials[k] = local_s;
                });
                for (int k = 0; k < d1; ++k) score += partials[k];
            } else {
                for (int e1 = lo1; e1 < hi1; ++e1) {
                    int v = csr_dst[e1];
                    int lo2 = csr_off[v], hi2 = csr_off[v + 1];
                    score += delta_ver[v] * 7 + (delta_edge[v] & 255);
                    for (int e2 = lo2; e2 < hi2; ++e2) {
                        int w = csr_dst[e2];
                        score += (w ^ delta_ver[w]);
                    }
                }
            }
            walk_out[i] = score;
        });
    }

    uint64_t checksum() const {
        uint64_t h = 1469598103934665603ULL;
        for (int32_t v : walk_out) h = fnv1a_step(h, static_cast<uint32_t>(v));
        for (int32_t v : delta_ver) h = fnv1a_step(h, static_cast<uint32_t>(v));
        return h;
    }
};

} // namespace

int main(int argc, char **argv) {
    const char *app = "xgram";
    int n = 0;
    int grain = 0;
    int threads = 1;
    int chiplets = 1;
    int local_pct = 85;
    int wews_backoff = 0;
    uint32_t rng_seed = 0;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-a") == 0 && i + 1 < argc) app = argv[++i];
        else if (std::strcmp(argv[i], "-n") == 0 && i + 1 < argc) n = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-g") == 0 && i + 1 < argc) grain = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-t") == 0 && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-c") == 0 && i + 1 < argc) chiplets = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-p") == 0 && i + 1 < argc) local_pct = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-b") == 0 && i + 1 < argc) wews_backoff = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-s") == 0 && i + 1 < argc) rng_seed = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    }

    g_rt.num_chiplets = chiplets;
    g_rt.local_steal_pct = local_pct;
    g_rt.wews_backoff = wews_backoff;
    g_rt.rng_seed = rng_seed;

    uint64_t chk = 0;
    if (std::strcmp(app, "moe") == 0) {
        static MoeBenchmark bm;
        bm.init(n, grain);
        run_with_runtime(threads, [&]() { bm.run_roi(); });
        chk = bm.checksum();
    } else if (std::strcmp(app, "spattn") == 0) {
        static SparseAttnBenchmark bm;
        bm.init(n, grain);
        run_with_runtime(threads, [&]() { bm.run_roi(); });
        chk = bm.checksum();
    } else if (std::strcmp(app, "spectree") == 0) {
        static SpecTreeBenchmark bm;
        bm.init(n, grain);
        run_with_runtime(threads, [&]() { bm.run_roi(); });
        chk = bm.checksum();
    } else if (std::strcmp(app, "xgram") == 0) {
        static XGrammarBenchmark bm;
        bm.init(n, grain);
        run_with_runtime(threads, [&]() { bm.run_roi(); });
        chk = bm.checksum();
    } else if (std::strcmp(app, "inferlet") == 0) {
        static WasmInferletBenchmark bm;
        bm.init(n, grain);
        run_with_runtime(threads, [&]() { bm.run_roi(); });
        chk = bm.checksum();
    } else if (std::strcmp(app, "rpcdag") == 0) {
        static RpcRouterDagBenchmark bm;
        bm.init(n, grain);
        run_with_runtime(threads, [&]() { bm.run_roi(); });
        chk = bm.checksum();
    } else if (std::strcmp(app, "hnsw") == 0) {
        static HnswRagBenchmark bm;
        bm.init(n, grain);
        run_with_runtime(threads, [&]() { bm.run_roi(); });
        chk = bm.checksum();
    } else if (std::strcmp(app, "leann") == 0) {
        static LeannRecompBenchmark bm;
        bm.init(n, grain);
        run_with_runtime(threads, [&]() { bm.run_roi(); });
        chk = bm.checksum();
    } else if (std::strcmp(app, "graphrag") == 0) {
        static GraphRagMutBenchmark bm;
        bm.init(n, grain);
        run_with_runtime(threads, [&]() { bm.run_roi(); });
        chk = bm.checksum();
    } else {
        std::fprintf(stderr, "Unknown AgentLoop-9 app: %s\n", app);
        return 1;
    }

    std::printf("[ai-%s] n=%d grain=%d threads=%d ok=1 checksum=%016llx\n",
                app, n, grain, threads, static_cast<unsigned long long>(chk));
    return 0;
}
