# Dynamic Task-Parallel Benchmarks & Work-Stealing Runtimes for Heterogeneous Cache-Coherent Systems

Standalone C++17 work-stealing runtime library and 13 dynamic task-parallel benchmarks (5 **Cilk-5** divide-and-conquer kernels + 8 **Ligra** irregular graph algorithms) targeting RV64GC (including **RISC-V Zacas** `amocas.w/d` remote atomic CAS and user-level interrupts / `vDTS`) on homogeneous, heterogeneous cache-coherent (`HCC`), and multi-chiplet `big.TINY` architectures.

Designed to run natively on [moyang/gem5](https://github.com/moyang/gem5) (branch `hcc-vdts-isca2027` for 2027 extensions and `hcc-dts-isca2020` for ISCA 2020 reproduction) as well as standard Linux/macOS hosts for functional validation.

## Repository Layout

```text
paper-sc3-benchmarks/
├── Makefile                    # Cross-compiles all 14 RV64GC static ELF variants
├── runtime/
│   └── ws_runtime.hpp          # Header-only work-stealing runtime (5 WS_MODE variants + Zacas + chiplet stealing)
├── benchmarks/
│   ├── cilk5_benchmarks.cpp    # 5 Cilk-5 irregular/divide-and-conquer benchmarks
│   └── ligra_benchmarks.cpp    # 8 Ligra graph benchmarks + deterministic RMAT CSR generator
├── docs/
│   ├── RUNTIME.md              # Architecture of all 5 work-stealing modes, Zacas CAS, FBI invariant & chiplet stealing
│   └── BENCHMARKS.md           # Benchmark descriptions, datasets, grain sizes, and verification checksums
└── bin/                        # Generated static RV64GC ELF binaries (gitignored)
```

## Supported Runtime Modes

Each benchmark suite compiles into 7 static RV64GC binaries controlled by `-DWS_MODE=<0..4>` and `-DUSE_ZACAS=<0|1>`:

| Binary Suffix | `WS_MODE` | `USE_ZACAS` | Target Architecture / Baseline |
| :--- | :---: | :---: | :--- |
| `*_serial` | `3` | `0` | Single-threaded serial execution (zero work-stealing overhead) |
| `*_mesi` | `0` | `0` | Hardware-coherent locked deque (ISCA 2020 MESI/CHI baseline) |
| `*_chlev` | `4` | `0` | Hardware-coherent lock-free **Chase-Lev** deque (`lr.w`/`sc.w` CAS) |
| `*_chlev_zacas` | `4` | `1` | Lock-free **Chase-Lev** deque + **RISC-V Zacas** (`amocas.w/d`) remote atomic CAS (SOTA 2027 CHI/MESI baseline) |
| `*_hcc` | `1` | `0` | Software-coherent locked HCC deque (`hcc.inval.all` + `hcc.flush.all`, no DTS) |
| `*_dts` | `2` | `0` | Scoped HCC + **Direct Task Stealing (`vDTS`)** with Flush-Before-Invalidate (FBI) join invariant |
| `*_dts_zacas` | `2` | `1` | Scoped HCC + **`vDTS`** + **RISC-V Zacas** (`amocas.w/d`) for irregular graph atomics |

## Building RV64GC Static Binaries

Requires a RISC-V 64-bit C++17 cross-compiler (defaults to `zig c++ -target riscv64-linux-musl`; override with `RISCV_CXX=riscv64-linux-gnu-g++` if desired):

```bash
make -j8
```

This builds all 14 static binaries under `bin/`.

## Running Benchmarks

### Cilk-5 CLI

```bash
./bin/cilk5_<mode> -a <cs|lu|mm|mt|nq> -n <size> -g <grain> -t <threads> [-c <chiplets>] [-p <local_pct>]
```

### Ligra CLI

```bash
./bin/ligra_<mode> -a <bc|bf|bfs|bfsbv|cc|mis|radii|tc> -n <verts> -d <avg_deg> -g <grain> -t <threads> [-c <chiplets>] [-p <local_pct>]
```

- `-c <chiplets>`: Number of chiplets (default `1` = uniform random stealing). Setting `-c 4` enables **chiplet-aware hierarchical stealing** (`-p 85` defaults to 85% intra-chiplet probes, 15% inter-chiplet probes).
- Every benchmark brackets its Region of Interest (ROI) with gem5 `m5_reset_stats()` and `m5_dump_stats()` so setup (graph generation, matrix initialization, thread pool creation) is excluded from timing statistics, and prints a deterministic output checksum verified bit-exact across all runtime modes.

## Documentation

- [docs/RUNTIME.md](docs/RUNTIME.md): Detailed design of the 5 work-stealing modes, RISC-V `Zacas` inline assembly, Flush-Before-Invalidate (FBI) scoped coherence invariant, ULI trap trampoline, and chiplet-aware hierarchical victim selection.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): Benchmark kernel specifications, default 64-core and 256-core input parameters, and bit-exact verification guide.
