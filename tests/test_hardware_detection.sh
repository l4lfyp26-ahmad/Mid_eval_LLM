#!/bin/sh
# Hardware detection and hardware-aware tuning checks (run from the repo root
# after `make`; set LLM_LOADER to use another binary). Uses only local models; skips cases whose tools are missing.
# usage: tests/test_hardware_detection.sh [GGUF TOKENIZER_DIR]
set -u
LLM=${LLM_LOADER:-build/llm_loader}
fail=0
check() { if [ "$2" = "$3" ]; then echo "ok   $1 ($2)"; else echo "FAIL $1: got '$2', expected '$3'"; fail=1; fi; }

# 1. ISA flags agree with the kernel's /proc/cpuinfo flags
flags=$(grep -m1 '^flags' /proc/cpuinfo)
for f in avx avx2 fma f16c avx512f sse4_2; do
  k=$f; [ "$f" = sse4_2 ] && k=sse4.2
  d=$("$LLM" --hardware 2>/dev/null | grep -o " $k=[01]" | head -1 | cut -d= -f2)
  c=$(echo "$flags" | grep -qw "$f" && echo 1 || echo 0)
  check "isa $f matches /proc/cpuinfo" "$d" "$c"
done

# 2. affinity: effective logical = allowed CPUs; physical counts SMT siblings once
if command -v taskset >/dev/null; then
  check "affinity cpu0 -> 1 logical / 1 physical" \
    "$(taskset -c 0 "$LLM" --hardware 2>/dev/null | sed -n 's/^effective: \([0-9]*\) logical \/ \([0-9]*\) physical.*/\1 \2/p')" "1 1"
  sib=$(cut -d, -f2 /sys/devices/system/cpu/cpu0/topology/thread_siblings_list 2>/dev/null | cut -d- -f1)
  if [ -n "$sib" ] && [ "$sib" != 0 ]; then
    check "affinity on SMT siblings 0,$sib -> 2 logical / 1 physical" \
      "$(taskset -c 0,$sib "$LLM" --hardware 2>/dev/null | sed -n 's/^effective: \([0-9]*\) logical \/ \([0-9]*\) physical.*/\1 \2/p')" "2 1"
  fi
fi

# 3. cgroup quota (needs a systemd user session): 150% -> 2 usable threads
if command -v systemd-run >/dev/null && systemd-run --user --scope -q true 2>/dev/null; then
  q=$(systemd-run --user --scope -q -p CPUQuota=150% "$LLM" --hardware 2>/dev/null | sed -n 's/^cgroup cpu quota: \([0-9.]*\) CPUs/\1/p')
  check "cgroup CPUQuota=150% detected" "$q" "1.50"
  check "cgroup quota caps effective logical" "$(systemd-run --user --scope -q -p CPUQuota=150% "$LLM" --hardware 2>/dev/null | sed -n 's/^effective: \([0-9]*\) logical.*/\1/p')" "2"
else
  echo "skip cgroup quota check (no systemd user session)"
fi

# 4. tuning respects the CPUs actually available, and the portable fallback works
if [ $# -ge 2 ]; then
  out=$(taskset -c 0 env LLM_DISABLE_TUNING_CACHE=1 "$LLM" --model "$1" --tokenizer "$2" --hardware 2>&1)
  check "quant autotune under 1 allowed CPU picks 1 thread" \
    "$(echo "$out" | sed -n 's/^selected quantized threads: //p' | tr ' ' '\n' | sed -n 's/.*->//p' | sort -u | tr '\n' ' ')" "1 "
  out=$(LLM_DISABLE_AVX2=1 LLM_DISABLE_TUNING_CACHE=1 "$LLM" --model "$1" --tokenizer "$2" --hardware 2>&1)
  check "LLM_DISABLE_AVX2=1 selects portable quantized kernels" "$(echo "$out" | sed -n 's/^selected quantized kernels: \([^;]*\);.*/\1/p')" "portable C"
  out=$(LLM_DISABLE_AUTOTUNE=1 "$LLM" --model "$1" --tokenizer "$2" --hardware 2>&1)
  check "LLM_DISABLE_AUTOTUNE=1 skips quantized benchmarking" "$(echo "$out" | grep -c '  decode ')" "0"
  out=$(LLM_QUANT_THREADS=1 "$LLM" --model "$1" --tokenizer "$2" --hardware 2>&1)
  check "LLM_QUANT_THREADS override is reported" "$(echo "$out" | sed -n 's/^override: //p')" "LLM_QUANT_THREADS=1"
fi
[ $fail = 0 ] && echo "hardware detection checks passed" || { echo "hardware detection checks FAILED"; exit 1; }
