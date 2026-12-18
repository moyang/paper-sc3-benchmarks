# Work-Stealing Runtime Architecture (`runtime/ws_runtime.hpp`)

`runtime/ws_runtime.hpp` provides a self-contained, header-only C++17 work-stealing runtime exposing TBB/Cilk-style `parallel_invoke` and `parallel_for` abstractions over five selectable synchronization and coherence backends.

## 1. Runtime Modes

### `WS_MODE=0` — Locked Coherent Deque (ISCA 2020 Baseline)
Per-worker task deques protected by a test-and-test-and-set spinlock (`amoswap.w.aqrl`). Included for direct reproduction of the ISCA 2020 hardware-coherent baseline and to quantify lock-induced invalidation storms under Arm AMBA 5 CHI.

### `WS_MODE=4` — Lock-Free Chase-Lev Deque (SOTA 2027 Coherent Baseline)
Implements the canonical weak-memory Chase-Lev work-stealing deque with `head` and `tail` placed on separate 64-byte cache lines (`alignas(64)`) to eliminate false sharing:
- **Owner `cl_push(t)`**: Plain store to `buf[b]`, release fence (`fence rw, w`), plain store `tail = b + 1` (zero locks, zero atomics).
- **Owner `cl_pop()`**: Decrements `tail`, executes a full sequential-consistency fence (`fence rw, rw`), reads `head`, and executes a single CAS only on the rare last-element race (`head == tail`).
- **Thief `cl_steal()`**: Reads `head`, acquire fence (`fence r, rw`), reads `tail`. If empty (`head >= tail`), returns immediately with **two shared loads and zero cache invalidations**. If non-empty, claims the task with a single `cas_i32(&head, t, t + 1)`.

### `WS_MODE=1` — Software-Coherent HCC (No DTS)
Runs on hardware-incoherent tiny cores (`DeNovoSync`, `GPU-WT`, `GPU-WB`). Every deque lock acquire/release executes full L1D cache self-invalidation (`hcc.inval.all`) and write-back flush (`hcc.flush.all`) to ensure task metadata visibility across non-coherent caches.

### `WS_MODE=2` — Scoped HCC + Virtualized Direct Task Stealing (`vDTS`)
Eliminates shared deque locks and unnecessary cache flushes by keeping each worker's task deque strictly private and serving steal requests via user-level interrupts (`ULI` / `vULI`):
- **Owner fast path (`spawn` / `wait`)**: Disables ULI (`csrci ustatus, 1`), pushes/pops its private deque with plain loads/stores (zero atomics, zero flushes), and re-enables ULI only when the deque is non-empty.
- **Zero empty-deque interrupts**: Inside the victim ULI trap handler (`hcc_uli_c_handler`), if the deque becomes empty after transferring a stolen task, the handler clears `ustatus.UPIE` (`csrci ustatus, 16`) so `uret` leaves ULI masked until the worker spawns new tasks. Idle cores automatically hardware-NACK incoming steals in hardware without ever trapping.
- **Scoped Flush-Before-Invalidate (FBI) Join Invariant**: Under write-back software coherence (`GPU-WB`), a parent and a stolen child may write disjoint words of the same 64B cache line (partial-line false sharing). At a stolen-child join (`p->has_stolen_child != 0`), the parent **flushes** its dirty word-granular `WriteMask` modifications (`hcc.flush.all`) to the shared L2 *before* self-invalidating (`hcc.inval.all`), guaranteeing word-level merge correctness without corrupting sibling words.
- **Zero-libc teardown**: Worker threads exit via raw Linux `SYS_exit` (`ecall` with `a7=93`), isolating non-coherent tiny cores from unmanaged `musl` `pthread_exit` futex state.

### `WS_MODE=3` — Pure Serial
Executes `parallel_invoke` and `parallel_for` inline with zero task allocation or runtime overhead.

## 2. RISC-V `Zacas` Remote Atomic CAS (`-DUSE_ZACAS=1`)

By default (`USE_ZACAS=0`), `cas_i32`, `cas_u32`, `cas_u64`, and `cas_f32` expand to RISC-V `A`-extension `lr.{w,d}.aqrl` / `sc.{w,d}.aqrl` loops. On directory-based protocols such as Arm AMBA 5 CHI, contending `LR/SC` pairs ping-pong exclusive ownership (`UD`) across tiles and suffer severe reservation-loss livelock.

Compiling with `-DUSE_ZACAS=1` emits ratified RISC-V `Zacas` single-instruction compare-and-swap (`amocas.w.aqrl` / `amocas.d.aqrl`, `opcode=0x2f, funct5=0x05, aq=1, rl=1`), which executes remotely in a single round-trip directly at the CHI HN-F (Home Node) or HCC L2 controller—benefiting both Chase-Lev steals and Ligra graph vertex updates (`write_min_i32`, `atomic_add_f32`, `cas_i32`).

## 3. Chiplet-Aware Hierarchical & Adaptive-Backoff Stealing (`-c <chiplets> -p <policy>`)

On multi-chiplet UCIe packages (e.g., 4 chiplets with 20-cycle die-to-die bridge latency), uniform random stealing (`-c 1`) sends 75% of steal probes across UCIe links. The runtime supports two chiplet-aware policies on contiguous per-chiplet worker IDs (`chiplet_id = tid / (nthreads / num_chiplets)`):

- **Static Chiplet-Local (`-c 4 -p 85`)**: Positive values `p ∈ [0, 100]` probe intra-chiplet peers with probability `p%` and remote chiplets with `(100 - p)%`, slashing cross-chiplet steal crossings by >4×.
- **Adaptive Backoff Chiplet Stealing (`-c 4 -p -K`, e.g., `-c 4 -p -2`)**: Negative values `-K` probe intra-chiplet peers first for high locality; after `K` consecutive local steal failures (`local_fails >= K`, indicating an empty local chiplet such as during single-root ramp-up), the worker immediately probes a remote chiplet and resets `local_fails = 0` on remote probe or successful steal.

### `WS_MODE=5` — Hardware-Coherent `vDTS` (`*_hw_vdts` for `MESI+vDTS` and `CHI+vDTS`)
Decouples interrupt-driven private-deque stealing (`vDTS`) from software cache coherence (`HCC`). Uses plain-load polling (`*ptr`) for shared flags/counters, compiles all HCC flushes/invalidates to no-ops, and inserts `hw_fence()` before `uli_send_resp()` on the victim plus a mailbox-visibility spin on the thief so hardware-coherent MESI/CHI stores drain cleanly before task handoff.

### `WS_MODE=6` — `Sluice v1` Epoch-Scoped Selective HCC + `vDTS` (`*_edts_zacas`)
Extends `WS_MODE=2` with hardware-assisted **Epoch-Scoped Selective Coherence**:
- Before ROI, each worker programs up to 4 hardware persistent read-only VA ranges via `CSR 0x806/0x807` (`hcc_rbase` / `hcc_rlimit`) and sets `CSR 0x805` (`hcc_epoch`, active epoch `1`, mask `0xFFFE`).
- On steal and join boundaries, `hcc.inval.epoch` (`0x0121200f`) and `hcc.flush.epoch` (`0x0131200f`) invalidate/flush **only** mutable task/DAG epochs (`1..15`), preserving all Epoch-0 persistent AI serving tables (XGrammar FSMs, MoE weights, HNSW graphs, KV prefix blocks) hot in 16–32 KB Tiny L1Ds.
- Idle workers amortize `ctrl_flags` L2-AMO checks (once per 32 consecutive NACKs) and omit redundant pre-invalidation flushes when entering from `worker_main()`.

### `WS_MODE=7` — `Sluice v2` Multi-Class Epochs + First-Touch `PrivateWorkerArena` + Phase Promotion (`ai_sluice2_zacas`)
Extends `WS_MODE=6` to exploit the full 4-bit epoch namespace and 8-slot VA region table:
- **First-Touch NUMA `PrivateWorkerArena`**: Each worker thread `tid` allocates a 4 KB-aligned anonymous `mmap` arena (`TaskDeque`, `ThreadRng`, and a 4 KB non-escaping `worker_scratch()` pad) and first-touches it on its own core so OS/gem5 NUMA first-touch maps it to its local chiplet's L2/HBM4E slice (applied symmetrically across all parallel modes).
- **Multi-Class Epoch Assignment**:
  - Slots `0..5` → **Epoch `0` (Shared-RO)**: up to 6 persistent serving tables.
  - Slot `6` → **Epoch `0` (Shared-RO)**: read-only `g_rt.priv[]` pointer table.
  - Slot `7` → **Epoch `1` (Core-Private RW, `allow_write=1`)**: the worker's own `PrivateWorkerArena`.
  - Active task epoch = **`2`**, selective CMO mask = **`0xFFFC`** — skipping both Epoch `0` (Shared-RO) and Epoch `1` (Core-Private RW) during task-steal flushes and invalidations while draining all epochs (`0xFFFF`) on OS context switches and table-rebuild barriers.
- **Synchronous Dynamic Multi-Phase Epoch Promotion (`hcc_phase_sync()`)**: Packs `(phase_gen << 1) | done_bit` into `g_rt.ctrl_flags` (zero extra AMOs during normal execution). Between workload phases (e.g., `graphrag` Phase 1 delta-log commit → Phase 2 read-only walks), `hcc_phase_sync()` coordinates a synchronous whole-cache drain across all cores and reprograms newly immutable tables into Epoch-0 slots `4..5`.

## 4. Producer-Consumer AI Task DAGs (`DagNode` & `run_dag`) and WEWS Backoff (`-b`)

- **`DagNode` / `run_dag()`**: Supports arbitrary producer-consumer task DAGs (e.g., `spectree`, `rpcdag`). Initial roots are distributed via a balanced $O(\log P)$ binary tree (`parallel_for`). Single-predecessor edges (`init_preds == 1`) execute on a zero-atomic, zero-flush local continuation fast path (flushing lazily on demand only if stolen); multi-predecessor fan-in joins (`init_preds > 1`) set `escaped_edge = 1` and hand off via remote atomic decrement.
- **WEWS-Style Exponential Backoff (`-b <base_cycles>`, e.g., `-b 1, 2, 4, 8`)**: Tracks consecutive failed steals (`consec_fails`) and backs off locally for `min(512, base << min(consec_fails, 6))` iterations with zero NoC/ULI probes, resetting to 0 on steal success.
- **Inward 64 B PMP Rounding (`hcc_program_persist_slot`)**: Rounds `base` upward and `limit` downward to 64 B cache-line boundaries (disabling a slot if empty), guaranteeing partial boundary lines adjacent to mutable heap words are never stamped Epoch 0.
- **Escaped-Edge `DagNode` Continuations**: Interior single-producer `DagNode`s override `needs_parent_flush() -> false` to keep outputs warm in L1D on local continuations (flushing lazily on remote steal or at leaf completion); multi-producer fan-in joins (`init_preds > 1 && escaped_edge != 0`) execute full Flush-Before-Invalidate (`hcc_cache_flush(); hcc_cache_invalidate();`) under `UIE=0`.
- **Multi-Seed Variance Trials (`-s <seed>`)**: Salts each worker's per-thread xorshift32 steal PRNG for reproducible multi-seed statistical evaluation.
