# Dynamic Task-Parallel Benchmarks & Work-Stealing Runtimes (`AgentLoop-9`, Cilk-5, Ligra)

Standalone C++17 work-stealing runtime library and **22 dynamic task-parallel benchmarks** — **9 `AgentLoop-9` sub-50 µs AI & agentic serving inner-loop kernels** plus **13 legacy Cilk-5 and Ligra kernels** — targeting RV64GC (including **RISC-V Zacas** `amocas.w/d`, **Sluice epoch-scoped selective CMOs** `hcc.{inval,flush}.epoch` + 4-entry PMP persistent bounds CSRs, and **virtualized direct task stealing (`vDTS`)**) on monolithic and multi-chiplet `big.TINY` architectures.

Designed to run natively on [moyang/gem5](https://github.com/moyang/gem5) (branch `hcc-vdts-isca2027` for Sluice/vDTS/CHI extensions and `hcc-dts-isca2020` for ISCA 2020 reproduction) as well as standard Linux/macOS hosts for functional validation.

## Repository Layout

```text
paper-sc3-benchmarks/
├── Makefile                        # Cross-compiles all 21 RV64GC static ELF variants
├── runtime/
│   └── ws_runtime.hpp              # Header-only runtime: WS_MODE 0..6, DagNode, Epoch/PMP CSRs, Zacas, WEWS, adaptive chiplet stealing
├── benchmarks/
│   ├── ai_agentic_benchmarks.cpp   # AgentLoop-9: 9 sub-50 us AI & agentic inner-loop benchmarks (3 pillars)
│   ├── cilk5_benchmarks.cpp        # 5 Cilk-5 irregular/divide-and-conquer benchmarks
│   └── ligra_benchmarks.cpp        # 8 Ligra graph benchmarks + deterministic RMAT CSR generator
├── docs/
│   ├── RUNTIME.md                  # Architecture of all 7 WS_MODE variants, Epoch/PMP selective CMOs, DagNode & WEWS backoff
│   └── BENCHMARKS.md               # AgentLoop-9, Cilk-5, and Ligra kernel specs, datasets, and checksum verification
└── bin/                            # Generated static RV64GC ELF binaries (gitignored)
```

## Supported Runtime Modes (`WS_MODE 0..7`)

`Makefile` builds **22 static RV64GC binaries** (8 `ai_*`, 7 `cilk5_*`, 7 `ligra_*`):

| Binary Suffix | `WS_MODE` | `USE_ZACAS` | Target Architecture / Baseline |
| :--- | :---: | :---: | :--- |
| `*_serial` | `3` | `0` | Single-threaded serial execution (zero work-stealing overhead) |
| `*_mesi` | `0` | `0` | Hardware-coherent locked deque (ISCA 2020 MESI/CHI baseline) |
| `*_chlev` / `*_chlev_zacas` | `4` | `0 / 1` | Hardware-coherent lock-free **Chase-Lev** deque (`lr.w`/`sc.w` or RISC-V **Zacas** `amocas.w/d`) |
| `ai_wews` | `4` | `1` | Lock-free **Chase-Lev** + **WEWS** waste-bounded exponential backoff (`-b <base>`) |
| `ai_vdts` | `5` | `1` | Hardware-coherent **CHI / MESI + `vDTS`** (isolates vDTS transport from software coherence) |
| `*_hcc` | `1` | `0` | Software-coherent locked HCC deque (no DTS) |
| `*_dts` / `*_dts_zacas` | `2` | `0 / 1` | ISCA 2020 whole-cache HCC (`hcc.{inval,flush}.all`) + **`vDTS`** |
| `ai_edts_zacas` | `6` | `1` | **Sluice v1**: 4-slot Epoch-0/1 selective HCC (`hcc.{inval,flush}.epoch`) + **`vDTS`** + escaped-edge `DagNode` |
| `ai_sluice2_zacas` | `7` | `1` | **Sluice v2**: 8-slot Multi-Class Epoch HCC (Ep0 RO, Ep1 Core-Private `PrivateWorkerArena`, Ep2 Shared) + `hcc_phase_sync()` dynamic Epoch-0 promotion + **`vDTS`** |

## Building RV64GC Static Binaries

Requires a RISC-V 64-bit C++17 cross-compiler (defaults to `zig c++ -target riscv64-linux-musl`; override with `RISCV_CXX=riscv64-linux-gnu-g++` if desired):

```bash
make -j8
```

This builds all 21 static binaries under `bin/` with zero warnings.

## Running Benchmarks

### `AgentLoop-9` AI & Agentic Inner Loops CLI

```bash
./bin/ai_<mode> -a <moe|spattn|spectree|xgram|inferlet|rpcdag|hnsw|leann|graphrag> \
    -t <threads> [-c <chiplets>] [-p <local_pct_or_negK>] [-b <wews_backoff_base>]
```

- `-c <chiplets>`: Number of chiplets (default `1` = uniform random stealing).
- `-p <N>`: If `N > 0`, static `N%` intra-chiplet steal probability (e.g., `-p 85`); if `N < 0`, **adaptive chiplet backoff** with `K = -N` consecutive local NACKs before widening to cross-chiplet probes (e.g., `-c 4 -p -2`).
- `-b <base>`: WEWS exponential backoff base cycles on failed steals (e.g., `-b 8` for `ai_wews`).

### Cilk-5 & Ligra Legacy CLIs

```bash
./bin/cilk5_<mode> -a <cs|lu|mm|mt|nq> -n <size> -g <grain> -t <threads> [-c <chiplets>] [-p <local_pct>]
./bin/ligra_<mode> -a <bc|bf|bfs|bfsbv|cc|mis|radii|tc> -n <verts> -d <avg_deg> -g <grain> -t <threads> [-c <chiplets>] [-p <local_pct>]
```

Every benchmark brackets its Region of Interest (ROI) with gem5 `m5_reset_stats()` / `m5_dump_stats()` and prints a deterministic verification checksum checked bit-exact across all modes.

## Documentation

- [docs/RUNTIME.md](docs/RUNTIME.md): Architecture of all 7 `WS_MODE` variants, 4-bit epoch tags & PMP CSR registration, `DagNode` escaped-edge continuations, RISC-V `Zacas` atomics, WEWS backoff, and adaptive chiplet stealing.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): Detailed specifications for `AgentLoop-9`, Cilk-5, and Ligra kernels, persistent table layouts, and verification checksums.
