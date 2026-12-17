# MLIR Python Bindings Examples

## Build MLIR Python Bindings

Build MLIR Python Binding in Buddy-MLIR.

```bash
# [Option] Enter your Python virtual environment and install dependencies.
$ cd buddy-mlir
$ pip install -r requirements.txt

$ cd llvm
$ mkdir -p build && cd build
$ cmake -G Ninja ../llvm \
    -DLLVM_ENABLE_PROJECTS="mlir;clang" \
    -DLLVM_TARGETS_TO_BUILD="host;RISCV" \
    -DLLVM_ENABLE_ASSERTIONS=ON \
    -DCMAKE_BUILD_TYPE=RELEASE \
    -DMLIR_ENABLE_BINDINGS_PYTHON=ON \
    -DPython3_EXECUTABLE="$(which python3)"
$ ninja check-mlir
```

Add MLIR Python bindings to your Python path.

```bash
# In the LLVM build directory.
$ export PYTHONPATH=$(pwd)/tools/mlir/python_packages/mlir_core
```

Test the MLIR python bindings environment.

```
$ python3
>>> from mlir.ir import Context, Module
>>> ...
```

## TorchDynamo and Buddy Python Importer

> **Note:** The early `FXGraphImporter` prototype scripts (`arith_add.py`, `addmm.py`) previously kept in this directory were superseded by `DynamoCompiler` in [`frontend/Python`](../../frontend/Python). For importing PyTorch functions and models into MLIR, see [`examples/BuddyPython`](../BuddyPython/README.md) (`module_gen.py` and `bert.py`).

### BERT Training Benchmark (`transformer.py`)

[`transformer.py`](./transformer.py) is a CUDA training benchmark using Hugging Face `BertForMaskedLM` that compares PyTorch eager execution against `torch.compile(..., backend="inductor")` with [TorchDynamo](https://pytorch.org/docs/stable/torch.compiler.html).

#### How to run

Install PyTorch with CUDA support and `transformers`, then run:

```bash
$ cd buddy-mlir/examples/MLIRPython
$ python3 transformer.py
```
