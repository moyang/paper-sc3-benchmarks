# Build RV64GC static binaries for all 13 Cilk-5 & Ligra dynamic task-parallel
# benchmarks across all work-stealing runtime variants:
#   - serial       (WS_MODE=3): single-thread baseline (zero WS overhead)
#   - mesi         (WS_MODE=0): locked deque (ISCA'20 MESI/CHI baseline)
#   - chlev        (WS_MODE=4): lock-free Chase-Lev deque (LR/SC CAS)
#   - chlev_zacas  (WS_MODE=4, USE_ZACAS=1): lock-free Chase-Lev + RISC-V Zacas
#   - hcc          (WS_MODE=1): locked HCC deque (software flush/inval, no DTS)
#   - dts          (WS_MODE=2): HCC + Direct Task Stealing (vDTS, LR/SC CAS)
#   - dts_zacas    (WS_MODE=2, USE_ZACAS=1): HCC + vDTS + RISC-V Zacas

RISCV_CXX ?= /opt/homebrew/bin/zig c++ -target riscv64-linux-musl -mcpu=generic_rv64+m+a+f+d+c
CXXFLAGS := -O2 -std=c++17 -static -pthread -Wall -Wextra -Wno-unused-function
BUILD_DIR := bin

BINS := \
	$(BUILD_DIR)/cilk5_serial \
	$(BUILD_DIR)/cilk5_mesi \
	$(BUILD_DIR)/cilk5_chlev \
	$(BUILD_DIR)/cilk5_chlev_zacas \
	$(BUILD_DIR)/cilk5_hcc \
	$(BUILD_DIR)/cilk5_dts \
	$(BUILD_DIR)/cilk5_dts_zacas \
	$(BUILD_DIR)/ligra_serial \
	$(BUILD_DIR)/ligra_mesi \
	$(BUILD_DIR)/ligra_chlev \
	$(BUILD_DIR)/ligra_chlev_zacas \
	$(BUILD_DIR)/ligra_hcc \
	$(BUILD_DIR)/ligra_dts \
	$(BUILD_DIR)/ligra_dts_zacas \
	$(BUILD_DIR)/ai_serial \
	$(BUILD_DIR)/ai_mesi \
	$(BUILD_DIR)/ai_chlev_zacas \
	$(BUILD_DIR)/ai_hw_vdts \
	$(BUILD_DIR)/ai_hcc \
	$(BUILD_DIR)/ai_dts_zacas \
	$(BUILD_DIR)/ai_edts_zacas \
	$(BUILD_DIR)/ai_sluice2_zacas

.PHONY: all clean

all: $(BINS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/cilk5_serial: benchmarks/cilk5_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=3 $< -o $@

$(BUILD_DIR)/cilk5_mesi: benchmarks/cilk5_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=0 $< -o $@

$(BUILD_DIR)/cilk5_chlev: benchmarks/cilk5_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=4 $< -o $@

$(BUILD_DIR)/cilk5_chlev_zacas: benchmarks/cilk5_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=4 -DUSE_ZACAS=1 $< -o $@

$(BUILD_DIR)/cilk5_hcc: benchmarks/cilk5_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=1 $< -o $@

$(BUILD_DIR)/cilk5_dts: benchmarks/cilk5_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=2 $< -o $@

$(BUILD_DIR)/cilk5_dts_zacas: benchmarks/cilk5_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=2 -DUSE_ZACAS=1 $< -o $@

$(BUILD_DIR)/ligra_serial: benchmarks/ligra_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=3 $< -o $@

$(BUILD_DIR)/ligra_mesi: benchmarks/ligra_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=0 $< -o $@

$(BUILD_DIR)/ligra_chlev: benchmarks/ligra_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=4 $< -o $@

$(BUILD_DIR)/ligra_chlev_zacas: benchmarks/ligra_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=4 -DUSE_ZACAS=1 $< -o $@

$(BUILD_DIR)/ligra_hcc: benchmarks/ligra_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=1 $< -o $@

$(BUILD_DIR)/ligra_dts: benchmarks/ligra_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=2 $< -o $@

$(BUILD_DIR)/ligra_dts_zacas: benchmarks/ligra_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=2 -DUSE_ZACAS=1 $< -o $@

$(BUILD_DIR)/ai_serial: benchmarks/ai_agentic_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=3 $< -o $@

$(BUILD_DIR)/ai_mesi: benchmarks/ai_agentic_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=0 $< -o $@

$(BUILD_DIR)/ai_chlev_zacas: benchmarks/ai_agentic_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=4 -DUSE_ZACAS=1 $< -o $@

$(BUILD_DIR)/ai_hw_vdts: benchmarks/ai_agentic_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=5 -DUSE_ZACAS=1 $< -o $@

$(BUILD_DIR)/ai_hcc: benchmarks/ai_agentic_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=1 -DUSE_ZACAS=1 $< -o $@

$(BUILD_DIR)/ai_dts_zacas: benchmarks/ai_agentic_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=2 -DUSE_ZACAS=1 $< -o $@

$(BUILD_DIR)/ai_edts_zacas: benchmarks/ai_agentic_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=6 -DUSE_ZACAS=1 $< -o $@

$(BUILD_DIR)/ai_sluice2_zacas: benchmarks/ai_agentic_benchmarks.cpp runtime/ws_runtime.hpp | $(BUILD_DIR)
	$(RISCV_CXX) $(CXXFLAGS) -DWS_MODE=7 -DUSE_ZACAS=1 $< -o $@

clean:
	rm -rf $(BUILD_DIR)
