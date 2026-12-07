# -*- Python -*-

import os
import platform
import re
import subprocess

import lit.formats
import lit.util
from lit.llvm import llvm_config
from lit.llvm.subst import ToolSubst

# Configuration file for the 'lit' test runner.

# name: The name of this test suite.
config.name = "BUDDY"

config.test_format = lit.formats.ShTest(execute_external=False)

# suffixes: A list of file extensions to treat as test files.
config.suffixes = [".mlir", ".c", ".cpp"]
if config.buddy_mlir_enable_python_packages:
    config.suffixes.append(".py")

# test_source_root: The root path where tests are located.
config.test_source_root = os.path.dirname(__file__)

# test_exec_root: The root path where tests should be run.
config.test_exec_root = os.path.join(config.buddy_obj_root, "tests")

config.substitutions.append(("%PATH%", config.environment["PATH"]))
if config.buddy_test_has_lapack:
    config.available_features.add("buddy-lapack")

config.substitutions.append(("%shlibext", config.llvm_shlib_ext))

openmp_runtime_dir = config.mlir_runner_utils_dir
openmp_runtime_candidates = [
    os.path.join(config.llvm_build_dir, "lib"),
    os.path.join(
        config.llvm_build_dir,
        "runtimes",
        "runtimes-bins",
        "openmp",
        "runtime",
        "src",
    ),
]
for candidate in openmp_runtime_candidates:
    if os.path.exists(
        os.path.join(candidate, "libomp" + config.llvm_shlib_ext)
    ):
        openmp_runtime_dir = candidate
        break
config.openmp_runtime_dir = openmp_runtime_dir
config.substitutions.append(("%openmp_runtime_dir", config.openmp_runtime_dir))

# A RISC-V host with the vector extension (V in the base ISA of
# /proc/cpuinfo): tests that run RVV code natively.
if platform.machine() == "riscv64":
    try:
        with open("/proc/cpuinfo") as f:
            isa = next(
                (l.split(":", 1)[1].strip() for l in f if l.startswith("isa")),
                "",
            )
        if re.match(r"rv64[a-z]*v", isa.split("_")[0]):
            config.available_features.add("riscv-vector")
    except OSError:
        pass

llvm_config.with_system_environment(["HOME", "INCLUDE", "LIB", "TMP", "TEMP"])

llvm_config.use_default_substitutions()

# excludes: A list of directories to exclude from the testsuite. The 'Inputs'
# subdirectories contain auxiliary inputs for various tests in their parent
# directories.
config.excludes = [
    "Inputs",
    "Examples",
    "CMakeLists.txt",
    "README.txt",
    "LICENSE.txt",
    "lit.cfg.py",
    "lit.site.cfg.py",
]

# test_source_root: The root path where tests are located.
config.test_source_root = os.path.dirname(__file__)

# test_exec_root: The root path where tests should be run.
config.test_exec_root = os.path.join(config.buddy_obj_root, "tests")
# config.buddy_tools_dir = os.path.join(config.buddy_obj_root, 'bin')

# Tweak the PATH to include the tools dir.
llvm_config.with_environment("PATH", config.buddy_tools_dir, append_path=True)
llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)
config.environment["BUDDY_OPT"] = os.path.join(
    config.buddy_tools_dir, "buddy-opt"
)

# So The execution engine in frontend can find out-of-tree llvm librarys
config.environment["LLVM_LIBS_DIR"] = config.mlir_runner_utils_dir
config.environment["BUDDY_SRC_ROOT"] = config.buddy_src_root

tool_dirs = [config.buddy_tools_dir, config.llvm_tools_dir]
tools = [
    "buddy-opt",
    "buddy-kernel-contract-policy-test",
    "buddy-translate",
    "buddy-llc",
    "buddy-container-test",
    "buddy-audio-container-test",
    "buddy-text-container-test",
    "buddy-rax-dependencies-test",
    "buddy-sampler-test",
    "buddy-perplexity-test",
    "buddy-text-generation-test",
    "buddy-legacy-generation-test",
    "buddy-deepseek-resident-model-test",
    "buddy-serving-generation-test",
    "mlir-runner",
]

tools.extend(
    [
        ToolSubst(
            "%mlir_runner_utils_dir",
            config.mlir_runner_utils_dir,
            unresolved="ignore",
        ),
    ]
)

python_executable = config.python_executable
tools.extend(
    [
        ToolSubst("%PYTHON", python_executable, unresolved="ignore"),
    ]
)

# Add the python path for both upstream MLIR and Buddy Compiler python packages.
if config.buddy_mlir_enable_python_packages:
    llvm_config.with_environment(
        "PYTHONPATH",
        [
            os.path.join(
                config.llvm_build_dir,
                "tools",
                "mlir",
                "python_packages",
                "mlir_core",
            ),
            config.buddy_python_packages_dir,
        ],
        append_path=True,
    )
    # Same as examples/lit.cfg.py: PyTorch + Buddy ExecutionEngine can load two
    # libomp copies (OMP Error #15); LLVM OpenMP documents this workaround.
    llvm_config.with_environment("KMP_DUPLICATE_LIB_OK", "TRUE")
    # Prevent CUDA context initialization in CPU-only Python tests.
    # When many workers run in parallel, each torch._dynamo import eagerly
    # initialises a CUDA context; this exhausts GPU memory and causes
    # spurious AcceleratorError / CUDA OOM failures.
    llvm_config.with_environment("CUDA_VISIBLE_DEVICES", "")

    # Query the interpreter used by %PYTHON. ATen overloads can differ even
    # between builds of the same PyTorch release.
    packets = (
        "_foreach_clone",
        "_foreach_mm",
        "_foreach_powsum",
        "_grouped_mm",
        "_philox_key_fold_in",
        "_philox_key_split",
        "_philox_normal_",
        "_philox_randint_",
        "_philox_uniform_",
        "_upsample_inter_area2d",
        "_upsample_lanczos2d_aa",
        "_upsample_lanczos2d_aa_backward",
        "linalg__powsum",
        "linalg_matrix_sqrth",
        "linalg_polar",
    )
    probe = """
import sys
import torch

if torch._C.has_lapack:
    print("torch-lapack")
for name in sys.argv[1:]:
    packet = getattr(torch.ops.aten, name, None)
    if packet is not None:
        for overload in packet.overloads():
            op = getattr(packet, overload)
            if torch._C._dispatch_has_computed_kernel_for_dispatch_key(
                op.name(), "CPU"
            ):
                print(f"aten-{name}.{overload}")
"""
    features = subprocess.check_output(
        [python_executable, "-c", probe, *packets],
        env=config.environment,
        text=True,
    )
    config.available_features.update(features.splitlines())

    buddy_init = os.path.join(
        config.buddy_python_packages_dir, "buddy_mlir", "__init__.py"
    )
    if not os.path.exists(buddy_init):
        pycache_dir = os.path.join(
            config.buddy_python_packages_dir, "buddy_mlir", "__pycache__"
        )
        if os.path.isdir(pycache_dir):
            for name in os.listdir(pycache_dir):
                if name.startswith("__init__.") and name.endswith(".pyc"):
                    os.remove(os.path.join(pycache_dir, name))

if config.buddy_enable_opencv == "ON":
    tools.append("buddy-image-container-test")

if config.buddy_mlir_enable_dip_lib == "ON":
    tools.append("buddy-new-image-container-test-bmp")
    if config.buddy_enable_png == "ON":
        tools.append("buddy-new-image-container-test-png")
# Ignore Models if e2e not enabled
if config.buddy_enable_e2e_test == "ON":
    tools.append("buddy-lenet-run-test-cpu")
else:
    config.excludes.append("Models")

llvm_config.add_tool_substitutions(tools, tool_dirs)
