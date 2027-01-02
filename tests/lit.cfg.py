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

# The CMake option as a bool: the string "OFF" is true in Python.
config.buddy_mlir_enable_python_packages = lit.util.pythonize_bool(
    config.buddy_mlir_enable_python_packages
)

# suffixes: A list of file extensions to treat as test files.
config.suffixes = [".mlir", ".c", ".cpp"]
if config.buddy_mlir_enable_python_packages:
    config.suffixes.append(".py")

# test_source_root: The root path where tests are located.
config.test_source_root = os.path.dirname(__file__)

# test_exec_root: The root path where tests should be run.
config.test_exec_root = os.path.join(config.buddy_obj_root, "tests")

config.substitutions.append(("%PATH%", config.environment["PATH"]))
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
    "buddy-ltx-package-test",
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

# transformers with the Qwen4-MoE models (5.26 or later), which the Qwen4
# tests trace: tests/Python/test_qwen4_moe*.py.
try:
    subprocess.run(
        [python_executable, "-c", "import transformers.models.qwen4_moe"],
        check=True,
        capture_output=True,
        timeout=120,
    )
    config.available_features.add("transformers-qwen4")
except (OSError, subprocess.SubprocessError):
    pass

# Add the python path for both upstream MLIR and Buddy Compiler python packages.
if config.buddy_mlir_enable_python_packages:
    # For tests that use the packages but are not .py files.
    config.available_features.add("buddy-python")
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
