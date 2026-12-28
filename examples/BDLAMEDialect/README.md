# BDLAME Matrix Multiplication Simulation

Run the steps in order in the same Bash session. They use the built Buddy-MLIR
tools and RA-mini SystemC v0.3.1.

## 1. Generate the object file with Make

Run these commands from the Buddy-MLIR repository root. Choose a demo from the
table and set `name` to its Make target prefix.

| Make target prefix | Operation | Input and accumulator |
| --- | --- | --- |
| `bdlame-matmul` | BDLAME dialect operations | i8 to i32 |
| `linalg-to-bdlame-matmul-i8` | `linalg.matmul` | i8 to i32 |
| `linalg-to-bdlame-matmul-f16` | `linalg.matmul` | f16 to f32 |
| `linalg-to-bdlame-generic-i8` | `linalg.generic` | i8 to i32 |
| `linalg-to-bdlame-generic-f16` | `linalg.generic` | f16 to f32 |

Make writes the object to `examples/BDLAMEDialect/$name.o`.

```bash
cd "$HOME/buddy-mlir"
repo="$PWD"
demo="$repo/examples/BDLAMEDialect"
work="$repo/build/bdlame-ra-mini"
name=bdlame-matmul
mkdir -p "$work"

make -C examples/BDLAMEDialect "${name}-obj"
```

## 2. Set up the simulator

**Use the downloaded prebuilt package.** Extract the archive from `~/Kaixin`
into `build/bdlame-ra-mini/` in the repository. Step 4 uses `run.sh` from the
extracted directory.

```bash
release=ra-mini-systemc-v0.3.1-linux-x86_64
sim="$work/$release"
(cd "$HOME/Kaixin" && tar -xzf "$release.tar.gz" -C "$work")
```

**Build from source.** Download `ra-mini-systemc-v0.3.1-source-replay.tar.gz`.
Follow its instructions to set up the matching SoC sources and build tools.
Generate the RTL from the SoC repository root, then build the simulator from
the source-replay project root. Set the paths below to match your setup. The
build writes the simulator binary to `$model_build/ra-mini-systemc`.

```bash
soc=/path/to/paired-soc
replay=/path/to/source-replay-project
systemc=/path/to/systemc-install
verilator=/path/to/verilator
model_build="$work/systemc-build"

(
  cd "$soc" &&
  python3.12 scripts/asic/generate.py DMA RVVCore RVMCore SPM PPMU AICB Event &&
  python3.12 scripts/asic/ppmu/prepare.py &&
  python3.12 scripts/asic/ra_mini/build.py &&
  python3.12 scripts/asic/ra_mini/soc.py &&
  cd "$replay" &&
  python3.12 model/systemc/mini_standalone.py build \
    --soc "$soc" --build-dir "$model_build" --systemc-prefix "$systemc" \
    --verilator "$verilator" --cxx "$(command -v g++)" --jobs 8 \
    --memory-bytes 134217728 --threads 8 --optimization=-O3
)
```

## 3. Link the object file into an ELF executable

Run these commands from the Buddy-MLIR repository root. Compile the bare-metal
startup and UART code, then use RISC-V GNU ld to link them with the
`$name.o` from step 1. Set `riscv_toolchain` to your installation path.

```bash
clang="$repo/llvm/build/bin/clang"
riscv_toolchain=/path/to/riscv-toolchain
riscv_ld="$riscv_toolchain/bin/riscv64-unknown-linux-gnu-ld"
flags=(--target=riscv64-unknown-elf -march=rv64im_zicsr -mabi=lp64 -mno-relax)
elf="$work/$name-ra-mini.elf"

"$clang" "${flags[@]}" -c "$demo/ra-mini/start.S" -o "$work/start.o"
"$clang" "${flags[@]}" -O2 -ffreestanding -fno-unwind-tables \
  -fno-asynchronous-unwind-tables -c "$demo/ra-mini/uart.c" -o "$work/uart.o"

"$riscv_ld" -m elf64lriscv --no-relax -T "$demo/ra-mini/link.ld" \
  "$work/start.o" "$demo/$name.o" "$work/uart.o" -o "$elf"
```

The executable is `build/bdlame-ra-mini/$name-ra-mini.elf`.

## 4. Run the ELF in the simulator

For the prebuilt package, run this command from the Buddy-MLIR repository root.
Each run creates a new log directory.

```bash
run="$work/$name-$(date +%s%N)"
"$sim/run.sh" --image "$elf" --out "$run" --max-cycles 30000 \
  --expect-uart-hex 392031320a392031320a
```

For a simulator built from source, run this command.

```bash
run="$work/$name-$(date +%s%N)"
python3.12 "$replay/model/systemc/mini_standalone.py" run \
  --build-dir "$model_build" --image "$elf" --out "$run" \
  --max-cycles 30000 --expect-uart-hex 392031320a392031320a
```

## 5. View the results

The simulator prints matrix C to `build/bdlame-ra-mini/$name-*/serial.log`.
The `$run` variable from step 4 points to the current run directory. Its
`result.json` records the UART check and should show a status of `passed`.

```bash
cat "$run/serial.log"
cat "$run/result.json"
```

All five demos produce the same UART output. The floating-point demos check
that the FP32 results can be printed exactly through the integer UART format.

```text
9 12
9 12
```
