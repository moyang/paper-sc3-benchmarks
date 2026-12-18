// ============================================================================
// Work-Stealing Runtime for Heterogeneous Cache-Coherent Systems (HCC + vDTS)
//
// Runtime variants (compile-time -DWS_MODE=N, optional -DUSE_ZACAS=1):
//   WS_MODE == 0 : Hardware-Coherent Locked Deque (ISCA'20 MESI/CHI baseline)
//   WS_MODE == 1 : Heterogeneous Cache Coherence (HCC, no DTS)
//   WS_MODE == 2 : Virtualized Direct Task Stealing (HCC + vULI / vDTS)
//   WS_MODE == 3 : Pure Serial Baseline (single thread, zero WS overhead)
//   WS_MODE == 4 : Hardware-Coherent Lock-Free Chase-Lev Deque (2027 SOTA
//                  MESI/CHI baseline; pair with -DUSE_ZACAS=1 for remote CAS)
// ============================================================================

#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <type_traits>

#ifndef WS_MODE
#define WS_MODE 0
#endif

namespace hcc_ws {

static constexpr int MAX_THREADS = 256;
static constexpr int DEQUE_CAP = 4096;

// ----------------------------------------------------------------------------
// RISC-V RV64GC Hardware Primitives (HCC cache ops, AMOs, LL/SC, ULI, m5ops)
// ----------------------------------------------------------------------------

#if defined(__riscv)

static inline void hcc_cache_invalidate() {
#if WS_MODE == 1 || WS_MODE == 2
    // hcc.inval.all sp: FUNCT12=0x010, rs1=x2(sp), funct3=2, rd=0, opcode=0x0f
    asm volatile(".word 0x0101200f" ::: "memory");
#elif WS_MODE == 6
    // Sluice hcc.inval.epoch sp: FUNCT12=0x012 (preserves persistent epoch-0 lines)
    asm volatile(".word 0x0121200f" ::: "memory");
#endif
}

static inline void hcc_cache_flush() {
#if WS_MODE == 1 || WS_MODE == 2
    // hcc.flush.all sp: FUNCT12=0x011, rs1=x2(sp), funct3=2, rd=0, opcode=0x0f
    asm volatile(".word 0x0111200f" ::: "memory");
#elif WS_MODE == 6
    // Sluice hcc.flush.epoch sp: FUNCT12=0x013 (flushes only matching mutable epochs)
    asm volatile(".word 0x0131200f" ::: "memory");
#endif
}

static inline void hcc_cache_invalidate_all() {
#if WS_MODE == 1 || WS_MODE == 2 || WS_MODE == 6
    asm volatile(".word 0x0101200f" ::: "memory");
#endif
}

static inline void hcc_cache_flush_all() {
#if WS_MODE == 1 || WS_MODE == 2 || WS_MODE == 6
    asm volatile(".word 0x0111200f" ::: "memory");
#endif
}

static inline void hcc_set_epoch(uint8_t active_epoch, uint16_t mask = 0xFFFEu) {
#if WS_MODE == 6
    asm volatile("fence rw, rw" ::: "memory");
    uint64_t val = (static_cast<uint64_t>(mask) << 16) |
                   static_cast<uint64_t>(active_epoch & 0xFu);
    asm volatile("csrw 0x805, %0" :: "r"(val) : "memory");
#else
    (void)active_epoch; (void)mask;
#endif
}

static inline void hcc_program_persist_slot(unsigned slot, uint64_t base, uint64_t limit) {
#if WS_MODE == 6
    // Inward 64 B cache-line rounding prevents boundary false sharing of adjacent mutable words
    uint64_t b_aligned = (base + 63ULL) & ~0x3FULL;
    uint64_t l_aligned = limit & ~0x3FULL;
    if (b_aligned >= l_aligned) {
        b_aligned = 0;
        l_aligned = 0;
    }
    uint64_t bval = b_aligned | (slot & 0x3ULL);
    uint64_t lval = l_aligned | (slot & 0x3ULL);
    asm volatile("csrw 0x806, %0" :: "r"(bval) : "memory");
    asm volatile("csrw 0x807, %0" :: "r"(lval) : "memory");
#else
    (void)slot; (void)base; (void)limit;
#endif
}

static inline void hw_fence() {
    asm volatile("fence rw, rw" ::: "memory");
}

static inline int32_t amo_add_w(volatile int32_t *ptr, int32_t val) {
    int32_t prev;
    asm volatile("amoadd.w.aqrl %0, %2, (%1)"
                 : "=r"(prev) : "r"(ptr), "r"(val) : "memory");
    return prev;
}

static inline int32_t amo_or_w(volatile int32_t *ptr, int32_t val) {
    int32_t prev;
    asm volatile("amoor.w.aqrl %0, %2, (%1)"
                 : "=r"(prev) : "r"(ptr), "r"(val) : "memory");
    return prev;
}

static inline uint32_t amo_or_u32(volatile uint32_t *ptr, uint32_t val) {
    uint32_t prev;
    asm volatile("amoor.w.aqrl %0, %2, (%1)"
                 : "=r"(prev) : "r"(ptr), "r"(val) : "memory");
    return prev;
}

static inline uint64_t amo_or_u64(volatile uint64_t *ptr, uint64_t val) {
    uint64_t prev;
    asm volatile("amoor.d.aqrl %0, %2, (%1)"
                 : "=r"(prev) : "r"(ptr), "r"(val) : "memory");
    return prev;
}

static inline int32_t amo_swap_w(volatile int32_t *ptr, int32_t val) {
    int32_t prev;
    asm volatile("amoswap.w.aqrl %0, %2, (%1)"
                 : "=r"(prev) : "r"(ptr), "r"(val) : "memory");
    return prev;
}

static inline bool cas_i32(volatile int32_t *ptr, int32_t expected, int32_t desired) {
#if defined(USE_ZACAS) && USE_ZACAS
    // RISC-V Zacas: amocas.w.aqrl rd, rs2, (rs1)
    // opcode=0x2f, funct3=0x2 (.w), funct7=(0x05<<2)|0x3=0x17 (.aqrl)
    int32_t val = expected;
    asm volatile(
        ".insn r 0x2f, 0x2, 0x17, %0, %1, %2"
        : "+r"(val)
        : "r"(ptr), "r"(desired)
        : "memory");
    return val == expected;
#else
    int32_t old_val, fail;
    asm volatile(
        "1:\n"
        "lr.w.aqrl %0, (%2)\n"
        "bne %0, %3, 2f\n"
        "sc.w.aqrl %1, %4, (%2)\n"
        "bnez %1, 1b\n"
        "li %1, 1\n"
        "j 3f\n"
        "2:\n"
        "li %1, 0\n"
        "3:\n"
        : "=&r"(old_val), "=&r"(fail)
        : "r"(ptr), "r"(expected), "r"(desired)
        : "memory");
    return fail != 0;
#endif
}

static inline bool cas_u32(volatile uint32_t *ptr, uint32_t expected, uint32_t desired) {
    return cas_i32(reinterpret_cast<volatile int32_t *>(ptr),
                   static_cast<int32_t>(expected),
                   static_cast<int32_t>(desired));
}

static inline bool cas_u64(volatile uint64_t *ptr, uint64_t expected, uint64_t desired) {
#if defined(USE_ZACAS) && USE_ZACAS
    // RISC-V Zacas: amocas.d.aqrl rd, rs2, (rs1)
    // opcode=0x2f, funct3=0x3 (.d), funct7=(0x05<<2)|0x3=0x17 (.aqrl)
    uint64_t val = expected;
    asm volatile(
        ".insn r 0x2f, 0x3, 0x17, %0, %1, %2"
        : "+r"(val)
        : "r"(ptr), "r"(desired)
        : "memory");
    return val == expected;
#else
    uint64_t old_val, fail;
    asm volatile(
        "1:\n"
        "lr.d.aqrl %0, (%2)\n"
        "bne %0, %3, 2f\n"
        "sc.d.aqrl %1, %4, (%2)\n"
        "bnez %1, 1b\n"
        "li %1, 1\n"
        "j 3f\n"
        "2:\n"
        "li %1, 0\n"
        "3:\n"
        : "=&r"(old_val), "=&r"(fail)
        : "r"(ptr), "r"(expected), "r"(desired)
        : "memory");
    return fail != 0;
#endif
}

static inline bool cas_f32(volatile float *ptr, float expected, float desired) {
    uint32_t e, d;
    std::memcpy(&e, &expected, sizeof(e));
    std::memcpy(&d, &desired, sizeof(d));
    return cas_u32(reinterpret_cast<volatile uint32_t *>(ptr), e, d);
}

static inline uint64_t uli_core_id() {
    uint64_t id;
    asm volatile("csrr %0, 0x804" : "=r"(id));
    return id;
}

static inline void uli_set_handler(void (*handler)()) {
    uint64_t addr = reinterpret_cast<uint64_t>(handler);
    asm volatile("csrw 0x005, %0" :: "r"(addr) : "memory"); // utvec
    asm volatile("csrsi 0x004, 1" ::: "memory");            // uie.usie = 1
}

static inline void uli_enable() {
    asm volatile("csrsi 0x000, 1" ::: "memory"); // ustatus.uie = 1
}

static inline void uli_disable() {
    asm volatile("csrci 0x000, 1" ::: "memory"); // ustatus.uie = 0
}

static inline void uli_send_req(uint64_t val) {
    asm volatile("csrw 0x800, %0" :: "r"(val) : "memory");
}

static inline uint64_t uli_recv_resp() {
    uint64_t val;
    asm volatile("csrr %0, 0x801" : "=r"(val) :: "memory");
    return val;
}

static inline uint64_t uli_recv_req() {
    uint64_t val;
    asm volatile("csrr %0, 0x802" : "=r"(val) :: "memory");
    return val;
}

static inline void uli_send_resp(uint64_t val) {
    asm volatile("csrw 0x803, %0" :: "r"(val) : "memory");
}

static inline void m5_reset_stats() {
    register uint64_t a0 asm("a0") = 0;
    register uint64_t a1 asm("a1") = 0;
    asm volatile(".word 0x8000007b" :: "r"(a0), "r"(a1) : "memory");
}

static inline void m5_dump_stats() {
    register uint64_t a0 asm("a0") = 0;
    register uint64_t a1 asm("a1") = 0;
    asm volatile(".word 0x8200007b" :: "r"(a0), "r"(a1) : "memory");
}

#else
// Host fallback for native compile/verification tests
static inline void hcc_cache_invalidate() {}
static inline void hcc_cache_flush() {}
static inline void hcc_cache_invalidate_all() {}
static inline void hcc_cache_flush_all() {}
static inline void hcc_set_epoch(uint8_t, uint16_t = 0xFFFEu) {}
static inline void hcc_program_persist_slot(unsigned, uint64_t, uint64_t) {}
static inline void hw_fence() { __sync_synchronize(); }
static inline int32_t amo_add_w(volatile int32_t *ptr, int32_t val) {
    return __sync_fetch_and_add(ptr, val);
}
static inline int32_t amo_or_w(volatile int32_t *ptr, int32_t val) {
    return __sync_fetch_and_or(ptr, val);
}
static inline uint32_t amo_or_u32(volatile uint32_t *ptr, uint32_t val) {
    return __sync_fetch_and_or(ptr, val);
}
static inline uint64_t amo_or_u64(volatile uint64_t *ptr, uint64_t val) {
    return __sync_fetch_and_or(ptr, val);
}
static inline int32_t amo_swap_w(volatile int32_t *ptr, int32_t val) {
    return __sync_lock_test_and_set(ptr, val);
}
static inline bool cas_i32(volatile int32_t *ptr, int32_t e, int32_t d) {
    return __sync_bool_compare_and_swap(ptr, e, d);
}
static inline bool cas_u32(volatile uint32_t *ptr, uint32_t e, uint32_t d) {
    return __sync_bool_compare_and_swap(ptr, e, d);
}
static inline bool cas_u64(volatile uint64_t *ptr, uint64_t e, uint64_t d) {
    return __sync_bool_compare_and_swap(ptr, e, d);
}
static inline bool cas_f32(volatile float *ptr, float e, float d) {
    uint32_t ei, di;
    std::memcpy(&ei, &e, sizeof(ei));
    std::memcpy(&di, &d, sizeof(di));
    return cas_u32(reinterpret_cast<volatile uint32_t *>(ptr), ei, di);
}
static inline uint64_t uli_core_id() { return 0; }
static inline void uli_set_handler(void (*)()) {}
static inline void uli_enable() {}
static inline void uli_disable() {}
static inline void uli_send_req(uint64_t) {}
static inline uint64_t uli_recv_resp() { return 0; }
static inline uint64_t uli_recv_req() { return 0; }
static inline void uli_send_resp(uint64_t) {}
static inline void m5_reset_stats() {}
static inline void m5_dump_stats() {}
#endif

static inline int32_t read_shared_i32(volatile int32_t *ptr) {
#if WS_MODE == 0 || WS_MODE == 3 || WS_MODE == 4 || WS_MODE == 5
    return *ptr;
#else
    return amo_or_w(ptr, 0);
#endif
}

static inline uint32_t read_shared_u32(volatile uint32_t *ptr) {
#if WS_MODE == 0 || WS_MODE == 3 || WS_MODE == 4 || WS_MODE == 5
    return *ptr;
#else
    return amo_or_u32(ptr, 0);
#endif
}

// Atomic writeMin helper used across Ligra benchmarks (BF, CC)
static inline bool write_min_i32(volatile int32_t *ptr, int32_t new_val) {
    int32_t old_val = read_shared_i32(ptr);
    while (new_val < old_val) {
        if (cas_i32(ptr, old_val, new_val)) return true;
        old_val = read_shared_i32(ptr);
    }
    return false;
}

static inline void atomic_add_f32(volatile float *ptr, float delta) {
    uint32_t old_bits = read_shared_u32(reinterpret_cast<volatile uint32_t *>(ptr));
    while (true) {
        float old_val;
        std::memcpy(&old_val, &old_bits, sizeof(old_val));
        float new_val = old_val + delta;
        uint32_t new_bits;
        std::memcpy(&new_bits, &new_val, sizeof(new_bits));
        if (cas_u32(reinterpret_cast<volatile uint32_t *>(ptr), old_bits, new_bits)) {
            return;
        }
        old_bits = read_shared_u32(reinterpret_cast<volatile uint32_t *>(ptr));
    }
}

// ----------------------------------------------------------------------------
// Task Base Class (TBB-like API, Figure 2(a) & Figure 3)
// ----------------------------------------------------------------------------

struct alignas(64) Task {
    Task *parent = nullptr;
    volatile int32_t rc = 0;
    volatile int32_t has_stolen_child = 0;
    virtual ~Task() = default;
    virtual void execute() = 0;
    virtual bool needs_parent_flush() const { return true; }
};

template <typename Fn>
struct LambdaTask final : public Task {
    Fn fn;
    explicit LambdaTask(Fn &&f) : fn(static_cast<Fn &&>(f)) {}
    void execute() override { fn(); }
};

// ----------------------------------------------------------------------------
// Per-Thread Work-Stealing Deque (cache-line padded to prevent false sharing)
// ----------------------------------------------------------------------------

struct alignas(64) TaskDeque {
    volatile int32_t lock_word = 0;
    alignas(64) volatile int32_t head = 0;
    alignas(64) volatile int32_t tail = 0;
    alignas(64) Task *buf[DEQUE_CAP];

    inline void lock_aq() {
        for (;;) {
#if WS_MODE == 0
            while (lock_word != 0) {}
#endif
            if (amo_swap_w(&lock_word, 1) == 0) break;
        }
    }

    inline void lock_rl() {
        amo_swap_w(&lock_word, 0);
    }

    inline bool empty() const {
        return tail <= head;
    }

    inline void enq(Task *t) {
        int32_t idx = tail & (DEQUE_CAP - 1);
        buf[idx] = t;
        tail++;
    }

    // Local LIFO dequeue from tail
    inline Task *deq() {
        if (tail <= head) return nullptr;
        tail--;
        return buf[tail & (DEQUE_CAP - 1)];
    }

    // Remote FIFO steal from head
    inline Task *steal() {
        if (tail <= head) return nullptr;
        Task *t = buf[head & (DEQUE_CAP - 1)];
        head++;
        return t;
    }

    // Lock-free Chase-Lev work-stealing deque operations (WS_MODE == 4)
    inline void cl_push(Task *t) {
        int32_t b = tail;
        buf[b & (DEQUE_CAP - 1)] = t;
#if defined(__riscv)
        asm volatile("fence rw, w" ::: "memory");
#else
        __sync_synchronize();
#endif
        tail = b + 1;
    }

    inline Task *cl_pop() {
        int32_t b = tail - 1;
        tail = b;
        hw_fence(); // Full SeqCst fence: store(tail) before load(head)
        int32_t t = head;
        if (t <= b) {
            Task *task = buf[b & (DEQUE_CAP - 1)];
            if (t == b) {
                if (!cas_i32(&head, t, t + 1)) {
                    task = nullptr;
                }
                tail = t + 1;
            }
            return task;
        } else {
            tail = t;
            return nullptr;
        }
    }

    inline Task *cl_steal() {
        int32_t t = head;
#if defined(__riscv)
        asm volatile("fence r, rw" ::: "memory");
#else
        __sync_synchronize();
#endif
        int32_t b = tail;
        if (t < b) {
            Task *task = buf[t & (DEQUE_CAP - 1)];
            if (cas_i32(&head, t, t + 1)) {
                return task;
            }
        }
        return nullptr;
    }
};

struct alignas(64) StealMailbox {
    Task *volatile task = nullptr;
};

struct alignas(64) ThreadRng {
    uint32_t state = 0x1234567u;
    int local_fails = 0;
    int consec_fails = 0;
    inline uint32_t next_u32() {
        uint32_t x = state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state = x;
        return x;
    }
    inline int next_victim(int my_tid, int nthreads, int num_chiplets = 1, int local_pct = 85) {
        if (nthreads <= 1) return 0;
        uint32_t x = next_u32();
        if (num_chiplets > 1 && nthreads >= num_chiplets * 2 &&
            (nthreads % num_chiplets) == 0) {
            int per_chip = nthreads / num_chiplets;
            int my_chip = my_tid / per_chip;
            bool try_local = false;
            if (local_pct < 0) {
                // Adaptive backoff chiplet stealing: probe local chiplet up to
                // K = -local_pct consecutive failures, then probe a remote chiplet
                // to guarantee rapid single-root ramp-up across all chiplets!
                int k_thresh = -local_pct;
                try_local = (local_fails < k_thresh);
            } else {
                int roll = static_cast<int>((x >> 16) % 100u);
                try_local = (roll < local_pct);
            }
            if (try_local) {
                int local_idx = static_cast<int>(x % static_cast<uint32_t>(per_chip - 1));
                int my_off = my_tid - my_chip * per_chip;
                if (local_idx >= my_off) local_idx++;
                return my_chip * per_chip + local_idx;
            } else {
                // Probe a remote chiplet to preserve global load balance
                local_fails = 0;
                int rem_count = nthreads - per_chip;
                int ridx = static_cast<int>(x % static_cast<uint32_t>(rem_count));
                int base = my_chip * per_chip;
                if (ridx >= base) ridx += per_chip;
                return ridx;
            }
        }
        int vid = static_cast<int>(x % static_cast<uint32_t>(nthreads - 1));
        if (vid >= my_tid) vid++;
        return vid;
    }
};

// ----------------------------------------------------------------------------
// Global Runtime State
// ----------------------------------------------------------------------------

struct PersistRegionDesc {
    uint64_t base = 0;
    uint64_t limit = 0;
    bool valid = false;
};

struct RuntimeState {
    int num_threads = 1;
    int num_chiplets = 1;
    int local_steal_pct = 85;
    int wews_backoff = 0; // 0=off, >0=WEWS exponential backoff base cycles (e.g. 8)
    uint32_t rng_seed = 0; // Optional PRNG seed salt for multi-seed variance trials
    PersistRegionDesc persist_regions[4];
    alignas(64) volatile int32_t start_barrier_count = 0;
    alignas(64) volatile int32_t start_go = 0;
    alignas(64) volatile int32_t done_flag = 0;
    alignas(64) volatile int32_t end_barrier_count = 0;

    TaskDeque deques[MAX_THREADS];
    StealMailbox mailboxes[MAX_THREADS];
    ThreadRng rngs[MAX_THREADS];
    pthread_t workers[MAX_THREADS];
    int worker_ids[MAX_THREADS];
};

static inline int32_t read_shared_flag(volatile int32_t *ptr) {
#if WS_MODE == 0 || WS_MODE == 3 || WS_MODE == 4 || WS_MODE == 5
    return *ptr;
#else
    return amo_or_w(ptr, 0);
#endif
}

inline RuntimeState g_rt;
inline thread_local int tls_tid = 0;

inline void register_persist_region(unsigned slot, const void *ptr, size_t bytes) {
    if (slot >= 4 || ptr == nullptr || bytes == 0) return;
    uint64_t b = reinterpret_cast<uint64_t>(ptr);
    g_rt.persist_regions[slot].base = b;
    g_rt.persist_regions[slot].limit = b + static_cast<uint64_t>(bytes);
    g_rt.persist_regions[slot].valid = true;
}

inline void clear_persist_regions() {
    for (int i = 0; i < 4; ++i) g_rt.persist_regions[i] = {};
}

inline void apply_persist_regions_to_core() {
    for (unsigned s = 0; s < 4; ++s) {
        if (g_rt.persist_regions[s].valid) {
            hcc_program_persist_slot(s, g_rt.persist_regions[s].base,
                                     g_rt.persist_regions[s].limit);
        } else {
            hcc_program_persist_slot(s, 0, 0);
        }
    }
    hcc_set_epoch(1, 0xFFFEu);
}

static inline int current_tid() {
#if defined(__riscv)
    return static_cast<int>(uli_core_id());
#else
    return tls_tid;
#endif
}

// ----------------------------------------------------------------------------
// ULI Trap Handler Trampoline (WS_MODE == 2: Direct Task Stealing)
// ----------------------------------------------------------------------------

#if defined(__riscv) && (WS_MODE == 2 || WS_MODE == 5 || WS_MODE == 6)
extern "C" __attribute__((noinline)) void hcc_uli_c_handler() {
    uint64_t req = uli_recv_req();
    if (!(req & 1ULL)) {
        return;
    }
    int thief_id = static_cast<int>((req >> 8) & 0xFFFFULL);
    int my_id = static_cast<int>(uli_core_id());

    Task *t = g_rt.deques[my_id].steal();
    uint64_t resp_payload = 0;
    if (t != nullptr) {
        if (t->parent != nullptr) {
            t->parent->has_stolen_child = 1;
        }
        g_rt.mailboxes[thief_id].task = t;
#if WS_MODE == 5
        // Hardware-coherent MESI/CHI + vDTS: drain store buffer before ULI ACK
        hw_fence();
#else
        // Flush victim's dirty task + user data + mailbox write (whole-L1 or epoch-scoped)
        hcc_cache_flush();
#endif
        resp_payload = 1ULL;
    }
    // If deque is now empty, clear ustatus.UPIE (bit 4 = 0x10) so uret leaves
    // ULI disabled until the core spawns new tasks (zero empty-deque ULI traps).
    if (g_rt.deques[my_id].empty()) {
        asm volatile("csrci 0x000, 16" ::: "memory");
    }
    uli_send_resp(static_cast<uint64_t>(thief_id) | (resp_payload << 16));
}

// Naked assembly trampoline preserving all caller-saved integer registers
extern "C" void __attribute__((naked, aligned(4))) hcc_uli_trap_entry() {
    asm volatile(
        "addi sp, sp, -128\n"
        "sd ra,   0(sp)\n"
        "sd t0,   8(sp)\n"
        "sd t1,  16(sp)\n"
        "sd t2,  24(sp)\n"
        "sd t3,  32(sp)\n"
        "sd t4,  40(sp)\n"
        "sd t5,  48(sp)\n"
        "sd t6,  56(sp)\n"
        "sd a0,  64(sp)\n"
        "sd a1,  72(sp)\n"
        "sd a2,  80(sp)\n"
        "sd a3,  88(sp)\n"
        "sd a4,  96(sp)\n"
        "sd a5, 104(sp)\n"
        "sd a6, 112(sp)\n"
        "sd a7, 120(sp)\n"
        "call hcc_uli_c_handler\n"
        "ld ra,   0(sp)\n"
        "ld t0,   8(sp)\n"
        "ld t1,  16(sp)\n"
        "ld t2,  24(sp)\n"
        "ld t3,  32(sp)\n"
        "ld t4,  40(sp)\n"
        "ld t5,  48(sp)\n"
        "ld t6,  56(sp)\n"
        "ld a0,  64(sp)\n"
        "ld a1,  72(sp)\n"
        "ld a2,  80(sp)\n"
        "ld a3,  88(sp)\n"
        "ld a4,  96(sp)\n"
        "ld a5, 104(sp)\n"
        "ld a6, 112(sp)\n"
        "ld a7, 120(sp)\n"
        "addi sp, sp, 128\n"
        ".word 0x00200073\n" // uret
    );
}
#endif

// ----------------------------------------------------------------------------
// Core spawn() and wait() — Exact Implementations of Figure 3(a), 3(b), 3(c)
// ----------------------------------------------------------------------------

inline void spawn(Task *t) {
#if WS_MODE == 3
    // Serial mode: execute inline immediately
    t->execute();
    if (t->parent) t->parent->rc -= 1;
#elif WS_MODE == 0
    // Figure 3(a): Hardware-Based Cache Coherence (MESI / CHI)
    int tid = current_tid();
    g_rt.deques[tid].lock_aq();
    g_rt.deques[tid].enq(t);
    g_rt.deques[tid].lock_rl();
#elif WS_MODE == 1
    // Figure 3(b): Heterogeneous Cache Coherence (no DTS)
    int tid = current_tid();
    g_rt.deques[tid].lock_aq();
    hcc_cache_invalidate();
    g_rt.deques[tid].enq(t);
    hcc_cache_flush();
    g_rt.deques[tid].lock_rl();
#elif WS_MODE == 2 || WS_MODE == 5 || WS_MODE == 6
    // Direct Task Stealing (Whole-L1 HCC / HW-Coherent MESI+CHI / Sluice Epoch-HCC)
    int tid = current_tid();
    uli_disable();
    g_rt.deques[tid].enq(t);
    uli_enable();
#elif WS_MODE == 4
    // Lock-Free Chase-Lev Deque (2027 SOTA MESI / CHI baseline)
    int tid = current_tid();
    g_rt.deques[tid].cl_push(t);
#endif
}

inline void try_steal_and_execute(int tid, bool from_worker_loop = false) {
#if WS_MODE == 3
    (void)tid; (void)from_worker_loop;
    return;
#else
    (void)from_worker_loop;
    int n = g_rt.num_threads;
    if (n <= 1) return;

    int vid = g_rt.rngs[tid].next_victim(
        tid, n, g_rt.num_chiplets, g_rt.local_steal_pct);
    Task *t = nullptr;

#if WS_MODE == 0
    // Figure 3(a): Hardware-Based Cache Coherence (Locked)
    g_rt.deques[vid].lock_aq();
    t = g_rt.deques[vid].steal();
    g_rt.deques[vid].lock_rl();
    if (t) {
        t->execute();
        if (t->parent) amo_add_w(&t->parent->rc, -1);
    }
#elif WS_MODE == 4
    // Lock-Free Chase-Lev Steal (zero locks, CAS only when non-empty)
    t = g_rt.deques[vid].cl_steal();
    if (t) {
        g_rt.rngs[tid].local_fails = 0;
        g_rt.rngs[tid].consec_fails = 0;
        t->execute();
        if (t->parent) amo_add_w(&t->parent->rc, -1);
    } else {
        g_rt.rngs[tid].local_fails++;
        g_rt.rngs[tid].consec_fails++;
        if (g_rt.wews_backoff > 0) {
            int shift = g_rt.rngs[tid].consec_fails < 6 ? g_rt.rngs[tid].consec_fails : 6;
            int spin = g_rt.wews_backoff << shift;
            if (spin > 512) spin = 512;
            for (int k = 0; k < spin; ++k) asm volatile("");
        }
    }
#elif WS_MODE == 1
    // Figure 3(b): Heterogeneous Cache Coherence (no DTS)
    g_rt.deques[vid].lock_aq();
    hcc_cache_invalidate();
    t = g_rt.deques[vid].steal();
    hcc_cache_flush();
    g_rt.deques[vid].lock_rl();
    if (t) {
        hcc_cache_invalidate();
        t->execute();
        hcc_cache_flush();
        if (t->parent) amo_add_w(&t->parent->rc, -1);
    }
#elif WS_MODE == 2 || WS_MODE == 5 || WS_MODE == 6
    // Virtualized Direct Task Stealing (vDTS):
    //   WS_MODE == 2: Whole-L1 HCC + vDTS (ISCA'20 style)
    //   WS_MODE == 5: Hardware-Coherent MESI/CHI + vDTS (zero flushes)
    //   WS_MODE == 6: Sluice Epoch-Scoped Selective HCC + vDTS (preserves epoch-0 tables)
    uli_disable();
    uli_send_req(static_cast<uint64_t>(vid));
    uint64_t resp = 0;
    while ((resp = uli_recv_resp()) == 0) {
        // Wait for single-word ACK or NACK over vULI mesh
    }
    bool is_nack = ((resp >> 1) & 1ULL) != 0;
    bool got_task = (!is_nack) && (((resp >> 24) & 1ULL) != 0);
    if (got_task) {
#if WS_MODE == 5
        // Hardware-coherent MESI/CHI + vDTS: spin briefly if victim's mailbox store
        // is still draining across Garnet/CHI after ULI ACK arrived.
        while ((t = g_rt.mailboxes[tid].task) == nullptr) {
            asm volatile("");
        }
        g_rt.mailboxes[tid].task = nullptr;
#else
        if (!from_worker_loop) {
            hcc_cache_flush();
        }
        hcc_cache_invalidate();
        t = g_rt.mailboxes[tid].task;
        g_rt.mailboxes[tid].task = nullptr;
#endif
    }

    if (t) {
        g_rt.rngs[tid].local_fails = 0;
        g_rt.rngs[tid].consec_fails = 0;
        t->execute();
#if WS_MODE != 5
        // Flush stolen task's dirty mutable writes before decrementing parent's rc
        hcc_cache_flush();
#endif
        if (t->parent) amo_add_w(&t->parent->rc, -1);
    } else {
        g_rt.rngs[tid].local_fails++;
        g_rt.rngs[tid].consec_fails++;
        if (g_rt.wews_backoff > 0) {
            int shift = g_rt.rngs[tid].consec_fails < 6 ? g_rt.rngs[tid].consec_fails : 6;
            int spin = g_rt.wews_backoff << shift;
            if (spin > 512) spin = 512;
            for (int k = 0; k < spin; ++k) asm volatile("");
        }
    }
#endif
#endif
}

inline void wait(Task *p) {
#if WS_MODE == 3
    (void)p;
    return;
#elif WS_MODE == 0
    // Figure 3(a): Hardware-Based Cache Coherence
    int tid = current_tid();
    while (p->rc > 0) {
        g_rt.deques[tid].lock_aq();
        Task *t = g_rt.deques[tid].deq();
        g_rt.deques[tid].lock_rl();

        if (t) {
            t->execute();
            if (t->parent) amo_add_w(&t->parent->rc, -1);
        } else {
            try_steal_and_execute(tid);
        }
    }
#elif WS_MODE == 1
    // Figure 3(b): Heterogeneous Cache Coherence (no DTS)
    int tid = current_tid();
    while (amo_or_w(&p->rc, 0) > 0) {
        g_rt.deques[tid].lock_aq();
        hcc_cache_invalidate();
        Task *t = g_rt.deques[tid].deq();
        hcc_cache_flush();
        g_rt.deques[tid].lock_rl();

        if (t) {
            t->execute();
            if (t->parent) amo_add_w(&t->parent->rc, -1);
        } else {
            try_steal_and_execute(tid);
        }
    }
    hcc_cache_flush();
    hcc_cache_invalidate();
#elif WS_MODE == 2 || WS_MODE == 5 || WS_MODE == 6
    // Virtualized Direct Task Stealing Wait (race-free UIE=0 critical section)
    int tid = current_tid();
    int32_t rc = p->rc;
    while (rc > 0) {
        uli_disable();
        Task *t = g_rt.deques[tid].deq();
        if (!g_rt.deques[tid].empty()) {
            uli_enable();
        }

        if (t) {
            t->execute();
            if (t->parent) {
                uli_disable();
                if (t->parent->has_stolen_child) {
#if WS_MODE != 5
                    if (t->needs_parent_flush()) hcc_cache_flush();
#endif
                    amo_add_w(&t->parent->rc, -1);
                } else {
                    t->parent->rc -= 1;
                }
                if (!g_rt.deques[tid].empty()) {
                    uli_enable();
                }
            }
        } else {
            try_steal_and_execute(tid);
        }

        uli_disable();
        if (p->has_stolen_child) {
            rc = read_shared_i32(&p->rc);
        } else {
            rc = p->rc;
        }
        if (!g_rt.deques[tid].empty()) {
            uli_enable();
        }
    }
#if WS_MODE != 5
    uli_disable();
    if (p->has_stolen_child) {
        hcc_cache_flush();
        hcc_cache_invalidate();
    }
    if (!g_rt.deques[tid].empty()) {
        uli_enable();
    }
#endif
#elif WS_MODE == 4
    // Lock-Free Chase-Lev Wait
    int tid = current_tid();
    while (p->rc > 0) {
        Task *t = g_rt.deques[tid].cl_pop();
        if (t) {
            t->execute();
            if (t->parent) amo_add_w(&t->parent->rc, -1);
        } else {
            try_steal_and_execute(tid);
        }
    }
#endif
}

// ----------------------------------------------------------------------------
// High-Level Parallel Patterns (Figure 2(b), 2(c): parallel_invoke, parallel_for)
// ----------------------------------------------------------------------------

template <typename F1, typename F2>
inline void parallel_invoke(F1 &&f1, F2 &&f2) {
#if WS_MODE == 3
    f1();
    f2();
#else
    struct DummyParent final : public Task {
        void execute() override {}
    } parent;
    LambdaTask<F1> t1(static_cast<F1 &&>(f1));
    LambdaTask<F2> t2(static_cast<F2 &&>(f2));
    t1.parent = &parent;
    t2.parent = &parent;
    parent.rc = 2;
    parent.has_stolen_child = 0;

    spawn(&t1);
    // Execute second branch directly on current thread (Cilk/TBB continuation style)
    // or spawn both so either can be stolen:
    spawn(&t2);
    wait(&parent);
#endif
}

template <typename Fn>
inline void parallel_for_rec(int64_t lo, int64_t hi, int64_t grain, const Fn &fn) {
    if (hi - lo <= grain) {
        for (int64_t i = lo; i < hi; ++i) {
            fn(i);
        }
        return;
    }
    int64_t mid = lo + (hi - lo) / 2;
    parallel_invoke(
        [&]() { parallel_for_rec(lo, mid, grain, fn); },
        [&]() { parallel_for_rec(mid, hi, grain, fn); }
    );
}

template <typename Fn>
inline void parallel_for(int64_t lo, int64_t hi, int64_t grain, const Fn &fn) {
    if (lo >= hi) return;
    if (grain < 1) grain = 1;
#if WS_MODE == 3
    for (int64_t i = lo; i < hi; ++i) fn(i);
#else
    parallel_for_rec(lo, hi, grain, fn);
#endif
}

// ----------------------------------------------------------------------------
// Producer-Consumer AI Task DAG Primitive (Escaped-Edge Coherence)
// ----------------------------------------------------------------------------

struct alignas(64) DagNode : public Task {
    volatile int32_t pred_cnt = 0;
    volatile int32_t escaped_edge = 0;
    int32_t init_preds = 0;
    int32_t num_succs = 0;
    DagNode *succs[4] = {nullptr, nullptr, nullptr, nullptr};
    Task *completion_sink = nullptr;
    void (*fn)(int32_t, void *) = nullptr;
    void *ctx = nullptr;
    int32_t node_id = 0;

    bool needs_parent_flush() const override {
        // Interior single-producer DagNodes keep outputs warm in L1D for local continuations;
        // leaf nodes (num_succs == 0) flush to L2 before signaling completion_sink.
        // Remote steals trigger hcc_cache_flush() lazily inside the victim's ULI handler.
        return (num_succs == 0);
    }

    void execute() override {
#if WS_MODE == 1 || WS_MODE == 2 || WS_MODE == 6
        if (init_preds > 1 && read_shared_i32(&escaped_edge) != 0) {
            // Full Flush-Before-Invalidate (FBI) under UIE=0 prevents partial-line staleness
            // when a dirty local word shares a 64 B line with a remote predecessor's output.
#if WS_MODE == 2 || WS_MODE == 6
            uli_disable();
#endif
            hcc_cache_flush();
            hcc_cache_invalidate();
#if WS_MODE == 2 || WS_MODE == 6
            if (!g_rt.deques[current_tid()].empty()) uli_enable();
#endif
        }
#endif
        if (fn) fn(node_id, ctx);
#if WS_MODE == 1 || WS_MODE == 2 || WS_MODE == 6
        bool has_fanin_succ = false;
        for (int i = 0; i < num_succs; ++i) {
            if (succs[i] && succs[i]->init_preds > 1) {
                has_fanin_succ = true;
                break;
            }
        }
        if (has_fanin_succ) {
            hcc_cache_flush();
        }
#endif
        for (int i = 0; i < num_succs; ++i) {
            DagNode *s = succs[i];
            if (!s) continue;
#if WS_MODE == 3
            if (--s->pred_cnt == 0) {
                s->execute();
            }
#else
            if (s->init_preds <= 1) {
                // Single-producer local fast path: zero atomics, zero flushes!
                // If stolen later, victim's ULI handler flushes on demand.
                s->pred_cnt = 0;
                s->parent = completion_sink;
                spawn(s);
            } else {
                // Multi-producer fan-in join: escaped-edge atomic handoff
                amo_or_w(&s->escaped_edge, 1);
                if (amo_add_w(&s->pred_cnt, -1) == 1) {
                    s->parent = completion_sink;
                    spawn(s);
                }
            }
#endif
        }
    }
};

// Execute a pre-constructed producer-consumer DAG whose nodes are stored in
// nodes[0..num_nodes-1]. Roots are distributed via a balanced binary tree
// (O(log P) hops instead of O(N) serial root steals on core 0).
inline void run_dag(DagNode *nodes, int num_nodes) {
    int root_idx[1024];
    int num_roots = 0;
    for (int i = 0; i < num_nodes; ++i) {
        nodes[i].init_preds = nodes[i].pred_cnt;
        if (nodes[i].init_preds == 0 && num_roots < 1024) {
            root_idx[num_roots++] = i;
        }
    }
#if WS_MODE == 3
    for (int r = 0; r < num_roots; ++r) {
        nodes[root_idx[r]].execute();
    }
#else
    struct SinkTask final : public Task {
        void execute() override {}
    } sink;
    sink.rc = num_nodes;
    sink.has_stolen_child = 1; // Conservative: DAG nodes may finish on remote cores
    for (int i = 0; i < num_nodes; ++i) {
        nodes[i].completion_sink = &sink;
        nodes[i].parent = &sink;
    }
    // Distribute DAG roots in parallel (log2(P) binary tree), executing roots directly
    parallel_for(0, num_roots, 1, [&](int64_t r) {
        DagNode *root = &nodes[root_idx[r]];
        root->execute();
#if WS_MODE == 1 || WS_MODE == 2 || WS_MODE == 6
        if (root->num_succs == 0) hcc_cache_flush();
#endif
        amo_add_w(&sink.rc, -1);
    });
    wait(&sink);
#endif
}

inline Task *pop_local_task(int tid) {
#if WS_MODE == 3
    (void)tid;
    return nullptr;
#elif WS_MODE == 0
    g_rt.deques[tid].lock_aq();
    Task *t = g_rt.deques[tid].deq();
    g_rt.deques[tid].lock_rl();
    return t;
#elif WS_MODE == 1
    g_rt.deques[tid].lock_aq();
    hcc_cache_invalidate();
    Task *t = g_rt.deques[tid].deq();
    hcc_cache_flush();
    g_rt.deques[tid].lock_rl();
    return t;
#elif WS_MODE == 4
    return g_rt.deques[tid].cl_pop();
#elif WS_MODE == 2 || WS_MODE == 5 || WS_MODE == 6
    uli_disable();
    Task *t = g_rt.deques[tid].deq();
    if (!g_rt.deques[tid].empty()) {
        uli_enable();
    }
    return t;
#endif
}

inline void finish_local_task_parent(Task *parent, int tid, bool do_flush = true) {
    (void)tid;
    if (!parent) return;
#if WS_MODE == 2 || WS_MODE == 5 || WS_MODE == 6
    uli_disable();
    if (parent->has_stolen_child) {
#if WS_MODE != 5
        if (do_flush) hcc_cache_flush();
#else
        (void)do_flush;
#endif
        amo_add_w(&parent->rc, -1);
    } else {
        parent->rc -= 1;
    }
    if (!g_rt.deques[tid].empty()) {
        uli_enable();
    }
#elif WS_MODE == 1
    if (do_flush) hcc_cache_flush();
    amo_add_w(&parent->rc, -1);
#else
    (void)tid; (void)do_flush;
    amo_add_w(&parent->rc, -1);
#endif
}

// ----------------------------------------------------------------------------
// Worker Thread Pool Lifecycle & ROI Helpers
// ----------------------------------------------------------------------------

inline void *worker_main(void *arg) {
    int tid = *reinterpret_cast<int *>(arg);
    tls_tid = tid;
    int my_id = current_tid();
    g_rt.rngs[my_id].state = (0x9E3779B9u ^ (g_rt.rng_seed * 0x85EBCA6Bu)) ^ static_cast<uint32_t>((my_id + 1) * 2654435761u);

#if defined(__riscv) && (WS_MODE == 2 || WS_MODE == 5 || WS_MODE == 6)
    uli_set_handler(hcc_uli_trap_entry);
    uli_disable(); // Deque starts empty; spawn() enables ULI
#endif
    apply_persist_regions_to_core();

    // Flush thread init state & wait for ROI start barrier
    hcc_cache_flush_all();
    amo_add_w(&g_rt.start_barrier_count, 1);
    while (read_shared_flag(&g_rt.start_go) == 0) {
        // Lightweight pre-ROI backoff so waiting workers don't saturate NoC during pthread_create
        for (int k = 0; k < 64; ++k) {
            asm volatile("");
        }
    }
    hcc_cache_invalidate_all();

    // Work-stealing scheduling loop until main sets done_flag.
    // Always drain locally spawned continuations (e.g., ready DagNode successors)
    // before attempting remote steals. On software-coherent modes, amortize the
    // L2-bypass done_flag poll to once every 32 failed steals to avoid idle AMO storms.
    while (true) {
        Task *local_t = pop_local_task(my_id);
        if (local_t) {
            local_t->execute();
            finish_local_task_parent(local_t->parent, my_id, local_t->needs_parent_flush());
        } else {
            int fails = g_rt.rngs[my_id].consec_fails;
            if ((fails & 31) == 0) {
                if (read_shared_flag(&g_rt.done_flag) != 0) break;
            }
            try_steal_and_execute(my_id, true);
        }
    }

#if defined(__riscv) && (WS_MODE == 2 || WS_MODE == 5 || WS_MODE == 6)
    uli_disable();
#endif
    hcc_cache_flush_all();
    amo_add_w(&g_rt.end_barrier_count, 1);
#if defined(__riscv)
    // Terminate worker cleanly via raw Linux SYS_exit (93), avoiding musl
    // pthread_exit futex races and unmanaged libc stores under GPU-WB.
    asm volatile("li a7, 93\nli a0, 0\necall\n" ::: "a0", "a7", "memory");
#endif
    return nullptr;
}

template <typename RoiFn>
inline void run_with_runtime(int num_threads, RoiFn &&roi_fn) {
    if (num_threads < 1) num_threads = 1;
    if (num_threads > MAX_THREADS) num_threads = MAX_THREADS;
#if WS_MODE == 3
    num_threads = 1;
#endif
    g_rt.num_threads = num_threads;
    g_rt.start_barrier_count = 0;
    g_rt.start_go = 0;
    g_rt.done_flag = 0;
    g_rt.end_barrier_count = 0;
    for (int i = 0; i < num_threads; ++i) {
        g_rt.deques[i].lock_word = 0;
        g_rt.deques[i].head = 0;
        g_rt.deques[i].tail = 0;
        g_rt.mailboxes[i].task = nullptr;
        g_rt.rngs[i].state = 0x9E3779B9u ^ static_cast<uint32_t>((i + 1) * 2654435761u);
        g_rt.rngs[i].local_fails = 0;
        g_rt.rngs[i].consec_fails = 0;
    }

    tls_tid = 0;
#if defined(__riscv) && (WS_MODE == 2 || WS_MODE == 5 || WS_MODE == 6)
    uli_set_handler(hcc_uli_trap_entry);
    uli_disable(); // Deque starts empty; spawn() enables ULI
#endif
    apply_persist_regions_to_core();

    // Spawn worker threads BEFORE ROI so thread creation is excluded from ROI stats
    for (int i = 1; i < num_threads; ++i) {
        g_rt.worker_ids[i] = i;
        int rc = pthread_create(&g_rt.workers[i], nullptr, worker_main, &g_rt.worker_ids[i]);
        if (rc != 0) {
            fprintf(stderr, "[ws_runtime] pthread_create(%d) failed: %d\n", i, rc);
            std::exit(1);
        }
    }

    // Wait until all workers are ready at the start barrier
    while (read_shared_flag(&g_rt.start_barrier_count) < num_threads - 1) {
        for (int k = 0; k < 32; ++k) {
            asm volatile("");
        }
    }
    hcc_cache_flush_all();
    hw_fence();

    // ---- BEGIN ROI ----
    m5_reset_stats();
    amo_swap_w(&g_rt.start_go, 1);

    roi_fn();

    amo_swap_w(&g_rt.done_flag, 1);
    while (read_shared_flag(&g_rt.end_barrier_count) < num_threads - 1) {
        for (int k = 0; k < 32; ++k) asm volatile("");
    }
    hcc_cache_invalidate_all();
    m5_dump_stats();
    // ---- END ROI ----

#if defined(__riscv) && (WS_MODE == 2 || WS_MODE == 5 || WS_MODE == 6)
    uli_disable();
#endif
    // Workers remain parked until main() exits via exit_group(0).
}

} // namespace hcc_ws
