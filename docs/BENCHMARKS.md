# Benchmark Suite Specification (`benchmarks/`)

The suite implements 13 dynamic task-parallel workloads spanning fine-grained divide-and-conquer parallelism (**Cilk-5**) and irregular, atomic-intensive graph analytics (**Ligra**). All workloads generate deterministic inputs serially *before* `m5_reset_stats()` and validate bit-exact output checksums *after* `m5_dump_stats()`.

## Cilk-5 Divide-and-Conquer Kernels (`benchmarks/cilk5_benchmarks.cpp`)

| Flag (`-a`) | Kernel | Default 64c Input | Description & Memory Characteristics |
| :--- | :--- | :--- | :--- |
| `cs` | Cilksort | `-n 65536 -g 1024` | Parallel mergesort + parallel merge; exercises partial-line word writes across stolen sub-arrays (FBI invariant stress test) |
| `lu` | LU Decomposition | `-n 128 -g 16` | Blocked recursive dense LU factorization; nested task dependencies with high temporal reuse |
| `mm` | Matrix Multiply | `-n 128 -g 16` | Cache-oblivious 8-way recursive divide-and-conquer GEMM; regular spatial locality |
| `mt` | Matrix Transpose | `-n 512 -g 32` | Recursive divide-and-conquer out-of-place transpose; memory-bandwidth and write-allocate intensive |
| `nq` | N-Queens | `-n 10 -g 4` | Backtracking tree search (`724` solutions for `n=10`); extreme irregular fine-grained load imbalance |

## Ligra Graph Analytics (`benchmarks/ligra_benchmarks.cpp`)

All 8 Ligra kernels operate on a deterministic RMAT CSR graph (`a=0.5, b=0.1, c=0.1, d=0.3`, average degree `d=10`, matching Ligra's `rMatGraph`):

| Flag (`-a`) | Kernel | Default 64c Input | Atomic / Synchronization Pattern |
| :--- | :--- | :--- | :--- |
| `bc` | Betweenness Centrality | `-n 8192 -g 32` | Two-phase Brandes BFS + reverse dependency accumulation (`atomic_add_f32` CAS loops) |
| `bf` | Bellman-Ford SSSP | `-n 8192 -g 32` | Frontier-based edge relaxation (`write_min_i32` CAS loops) |
| `bfs` | Breadth-First Search | `-n 16384 -g 32` | Direction-optimizing top-down/bottom-up traversal (`cas_i32` parent claim) |
| `bfsbv` | Bit-Vector BFS | `-n 16384 -g 32` | Compact bit-vector visited array (`amo_or_u32`) — high word-level atomic contention |
| `cc` | Connected Components | `-n 8192 -g 32` | Parallel label propagation (`write_min_i32` CAS loops on undirected RMAT) |
| `mis` | Maximal Independent Set | `-n 8192 -g 32` | Double-buffered deterministic Luby's algorithm (100% reproducible independent set size) |
| `radii` | Graph Radii | `-n 4096 -g 32` | Multi-source parallel BFS bitmask propagation (`amo_or_u64` 64-bit word atomics) |
| `tc` | Triangle Counting | `-n 4096 -g 16` | Sorted adjacency-list intersection across power-law degree distribution (skewed task cost) |

## Verification Protocol

Every binary prints a single deterministic summary line (e.g., `[cilk5-cs] n=65536 grain=1024 sorted=1 checksum=...` or `[ligra-tc] n=4096 ... triangles=...`). Correctness across any hardware/runtime configuration is verified by confirming identical checksums against `*_serial`.

---

## AgentLoop-9: Sub-50 µs AI & Agentic Inner-Loop Suite (`benchmarks/ai_agentic_benchmarks.cpp`)

Nine self-contained C++17 RV64GC kernels modeling the 0.2–50 µs synchronous serving control-plane and memory-plane inner loops of 2027+ AI superchips. Every kernel pre-allocates all buffers before ROI, registers immutable/read-mostly AI serving tables as **Epoch-0 persistent regions** (`register_persist_region()`), and verifies a bit-exact 64-bit FNV-1a checksum.

| Pillar | Flag (`-a`) | Kernel | Provenance | Persistent Epoch-0 State | Parallelism & Coherence Pattern |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A: Decode & MoE** | `moe` | Skewed MoE Routing & Sparse Experts | DeepSeek-V3 / KTransformers | 64 KB INT8 expert & router weights + tokens | Zipfian bucket skew (top-4 experts take 55% tokens); nested `parallel_for` |
| **A: Decode & MoE** | `spattn` | Dynamic Block-Sparse PagedAttention | BLASST / vLLM | 64 KB KV pool + centroids + page table | Data-dependent centroid pruning (~0.2 µs) vs dense Q·K/V block tasks |
| **A: Decode & MoE** | `spectree` | Speculative Draft-Tree Verification DAG | EAGLE-2 / Sequoia | 48 KB lm\_head slice + prefix KV table | Irregular variable-depth producer-consumer `DagNode` trees |
| **B: Constrained & RPC** | `xgram` | Batched PDA CFG Token Masking | XGrammar | 32 KB compiled grammar FSM + bitmasks | Skewed PDA backtracking (15% deep vs 85% fast-path); hot 32 KB table |
| **B: Constrained & RPC** | `inferlet` | Sandboxed Agentic Micro-VM | Pie Wasm Inferlets | 32 KB bytecode ROM + policy LUT | Isolated 256 B per-request linear-memory sandboxes; skewed instruction budgets |
| **B: Constrained & RPC** | `rpcdag` | Multi-Stage Tool-Router RPC DAG | AccelFlow / HyperRPCBench | 32 KB Aho-Corasick DFA + routing table | 256 4-stage diamond `DagNode`s (Decode → Safety ‖ Auth → Fan-in Route) |
| **C: Agentic Memory** | `hnsw` | Metadata-Filtered HNSW Vector RAG | DiskANN / Agent Memory | 60 KB INT8 vectors + CSR + metadata tags | Skewed filter selectivity (5 vs 24 hops); hot upper-layer hub reuse |
| **C: Agentic Memory** | `leann` | Compressed-Graph On-the-Fly MLP Recompute | LEANN | 56 KB micro-MLP weights + codes + graph | Fast compressed hits (~0.2 µs) + bursty 2-layer INT8 MLP recompute tasks |
| **C: Agentic Memory** | `graphrag` | Mutable Agentic GraphRAG + Delta-Log | HedraRAG / LEGO-GraphRAG | 160 KB power-law CSR base graph (4,096 entities) + 32 KB Phase-2 promoted delta-log | Concurrent atomic delta-log mutations → `hcc_phase_sync()` dynamic Epoch-0 promotion → hub-expanding multi-hop PPR walks |

### Sluice v2 2030+ HBM4E Footprint & Epoch-1 Scratchpad Upgrades
All 9 `AgentLoop-9` kernels scale persistent serving tables (`64–272 KB` in globally interleaved `.bss` Pool 0) to stress 16–32 KB Tiny L1Ds and HBM4E bandwidth: `moe` (256 KB, 256 experts), `spattn` (272 KB, 1024 KV blocks), `spectree` (128 KB lm_head + prefix KV), `xgram` (64 KB FSM + Epoch-1 PDA stack), `inferlet` (64 KB ROM/LUT + Epoch-1 `lin_mem` sandbox), `rpcdag` (64 KB DFA/routing + 64 B C2C/HBM4E accelerator descriptor output exercising No-RFO `G_MP`), `hnsw` (136 KB graph/vectors + Epoch-1 visited bitmap), `leann` (114 KB MLP/codes + Epoch-1 `h1` scratchpad), and `graphrag` (160 KB CSR + live multi-phase `delta_ver`/`delta_edge` Epoch-0 promotion).
