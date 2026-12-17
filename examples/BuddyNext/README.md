# Next Exploration Steps in Buddy MLIR

## Build llvm/mlir

```
$ cd buddy-mlir/llvm
$ mkdir build && cd build
$ cmake -G Ninja ../llvm \
    -DLLVM_ENABLE_PROJECTS="mlir;clang" \
    -DLLVM_ENABLE_RUNTIMES="openmp" \
    -DLLVM_TARGETS_TO_BUILD="host" \
    -DLLVM_ENABLE_ASSERTIONS=ON \
    -DCMAKE_BUILD_TYPE=RELEASE
$ ninja check-clang check-mlir check-openmp
```
Some test errors may occur when running check-mlir on RISC-V platforms, please ignore them.


## Build buddy-mlir

Build MLIR/LLVM toolchains and libraries

```
$ cd buddy-mlir
$ mkdir build && cd build
$ cmake -G Ninja .. \
    -DMLIR_DIR=$PWD/../llvm/build/lib/cmake/mlir \
    -DLLVM_DIR=$PWD/../llvm/build/lib/cmake/llvm \
    -DLLVM_ENABLE_ASSERTIONS=ON \
    -DCMAKE_BUILD_TYPE=RELEASE
$ ninja
```

## Run the examples

```
$ cd buddy-mlir/examples/BuddyNext
$ make <target name> (e.g. `make next-mhsa-core-aot-omp`)
```
