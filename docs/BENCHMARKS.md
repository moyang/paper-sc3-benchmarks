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
