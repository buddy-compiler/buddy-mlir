#!/bin/bash
# Step 5 input: Buddy's built-in thread-pool profile (BUDDY_THREAD_POOL_PROFILE=1) for the same workload,
# plus the symbol table of the extracted model .so (to name the region functions printed as .so+0xOFF).
set -u
cd "$(dirname "$0")"; source ./common.sh
D=$OUT/tpprof; mkdir -p $D
state | tee -a $D/state.log
BUDDY_THREAD_POOL_PROFILE=1 ai $CLI --model $RAX --prompt "$P458" --max-tokens 586 > /dev/null 2> $D/tp_profile.txt
echo "tp-profile run: prefill $(prefill_s $D/tp_profile.txt) s, decode $(decode_tps $D/tp_profile.txt) tok/s" | tee -a $D/state.log
state | tee -a $D/state.log
SO=$(tr -d '\033' < $D/tp_profile.txt | grep -aoP '\.so\s+=\s+\K\S+' | head -n 1)
echo "model .so: $SO" | tee -a $D/state.log
nm -n $SO | grep -v ' \$x' > $D/model_so.nm           # drop the RISC-V ISA mapping symbols ($x<isa>)
readelf -SW $SO | grep -E 'symtab|eh_frame|debug|note' > $D/model_so.sections
readelf -n $SO > $D/model_so.notes 2>&1
file $SO $CLI $(dirname $SO)/deepseek_r1_runner.so > $D/files.txt
