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
