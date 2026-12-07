# macOS ARM64 CI

## Runner routing and bounded queues

macOS ARM64 jobs are isolated from the Linux (`x64`, `riscv64`) matrices so an
offline or busy Mac cannot stall or cancel Linux checks. All three macOS ARM64
workflows (`verify-macos-arm64.yml`, `TestBuild.yml`, and `test-example.yml`)
default to GitHub's built-in ARM64 runner (`macos-26`) and fall back to the
self-hosted Mac pool (`[self-hosted, arm64]`) **only when no GitHub-hosted
runner is allocated**.

- **External fork pull requests**:
  - Run directly on GitHub-hosted `macos-26` (`hosted` / `macos-hosted`) with
    read-only `GITHUB_TOKEN` permissions across all three workflows, and never
    enter the self-hosted pool.
- **Pushes to `main`, same-repository pull requests, and manual runs**:
  - Call `macos-attempts.yml` (`native`, `build`, or `examples`):
    1. An Ubuntu monitor dispatches the workflow's `pool=hosted` (`macos-26`)
       worker through `test-example.yml` and enforces a 25-minute queue deadline
       from child creation (requiring an assigned `runner_id`/`runner_name` or
       started step to end queue timing). Once allocated, `verify-macos-arm64.yml`
       allows 25 minutes of execution and `TestBuild.yml` / `test-example.yml`
       allow up to six hours.
    2. If no `macos-26` runner is allocated by the 25-minute queue deadline (or
       the hosted job terminates/cancels while still unallocated), the monitor
       cancels only that child run, emits `fallback=true`, and dispatches the
       same commit SHA to `[self-hosted, arm64]` with a 10-minute queue deadline.
    3. Once a `macos-26` runner **is** allocated, the hosted attempt is
       authoritative: both passing and failing builds finish without re-running
       on `[self-hosted, arm64]`. Controller interruptions or API errors also
       fail without authorizing another dispatch.
  - `TestBuild.yml` keeps macOS ARM64 builds experimental via `continue-on-error`
    (`macos-hosted` on fork pull requests and `experimental: true` in
    `macos-attempts.yml`). `test-example.yml` reports queue timeouts and
    checkout/setup failures while preserving step-level tolerance on `arm64`
    build and example execution.

## Ephemeral GitHub-hosted macOS build tuning

Because standard `macos-26` VMs provide 3 vCPUs, 7 GB RAM, and ~14 GB free SSD
without persistent LLVM caches:

- `.github/actions/checkout_llvm/action.yml` fetches the pinned LLVM commit with
  `--no-tags --depth=1` on `github-hosted` macOS runners.
- `.github/scripts/prepare_macos_build.sh` sets `CMAKE_BUILD_PARALLEL_LEVEL=3`,
  disables `ccache` writes (`CCACHE_DISABLE=true`), and installs Homebrew build
  dependencies without auto-updating taps.
- `.github/actions/ci-common/action.yml` enables
  `LLVM_ENABLE_RUNTIMES="compiler-rt;openmp"` on macOS ARM64 with non-builtin
  `compiler-rt` runtimes and non-macOS SDK slices disabled so the just-built
  Clang has `libclang_rt.osx.a` (`___divdc3`/`___divsc3`) when linking
  `libomp.dylib`. On ephemeral `github-hosted` macOS runners, it also limits
  concurrent links (`-DLLVM_PARALLEL_LINK_JOBS=1`), builds
  `--target all FileCheck count not` instead of compiling and running upstream
  `check-clang check-mlir check-openmp` unit tests (which remain active when
  populating persistent self-hosted caches), and deletes intermediate LLVM
  `CMakeFiles/*.o` objects after linking to reclaim SSD space.
- `.github/scripts/test_examples.sh` runs `buddy-lenet-run` and
  `buddy-qwen3-0.6b-run` on ephemeral `github-hosted` macOS runners to stay
  within the 7 GB RAM / 14 GB SSD budget, while persistent self-hosted macOS
  runners execute the full `arm64` example suite.

## Concurrency, checkout SHA, and permissions

Controllers in `macos-attempts.yml` and Mac workers share task-scoped
concurrency groups keyed by pull request number or git ref with
`cancel-in-progress: true`. Pushing a newer commit cancels both the superseded
controller and any active child worker so stale commits do not accumulate on
either Mac pool. Manually cancelling only a still-queued hosted child in the UI
while leaving its parent running exercises the self-hosted fallback, whereas
cancelling an already-running worker exits cleanly without falling back.

The dispatch ref selects the workflow definition (`refs/heads/<head>` on pull
requests or `github.ref` on branch/tag runs), while every worker checks out the
**parent's `github.sha`** (including the tested merge commit on a pull request).
Workflow dispatch requires `test-example.yml` on the default branch (`main`) to
define the router inputs (`fallback_task`, `fallback_sha`, `pool`, `source_key`),
so full dispatch routing takes effect once those inputs land on `main`.

Controllers require `actions: write` to dispatch and cancel child runs. Nested
reusable-workflow callers in `test-example.yml` (`build-worker`, `native-worker`)
declare the same static permission ceiling to satisfy GitHub's workflow-graph
validator, while every Mac job (`hosted`, `macos-hosted`, and `macos-worker`)
explicitly drops its own `permissions` to `contents: read`.

## Native smoke and LLVM patch cache keys

- **Lightweight native check (`.github/scripts/smoke_macos.sh`)**: creates a
  disposable Python 3.12 `uv` environment under `$RUNNER_TEMP`, installs CPU
  wheels from `requirements.txt`, verifies native `Darwin arm64` on macOS 14+,
  runs `float64` matmul, `torch.compile(..., backend="aot_eager", fullgraph=True)`,
  and `autograd` checks, records logs plus `torch.json`, and removes the
  temporary virtual environment on exit.
- **LLVM patch cache fingerprint (`.github/actions/ci-common/action.yml`,
  `scripts/apply_llvm_patches.sh`)**: `LLVM_BUILD_DIR` hashes the contents of
  `scripts/apply_llvm_patches.sh` together with the ordered top-level
  `patches/llvm/*.patch` files (supporting custom relative or absolute
  `LLVM_PATCH_DIR` and empty patch directories under macOS Bash 3.2 `set -u`).
  Adding, removing, or editing an LLVM patch invalidates the LLVM build cache
  even when the submodule commit is unchanged.

## Self-hosted Mac requirements

Register native Apple Silicon runners with both `self-hosted` and `arm64` labels
in **Settings -> Actions -> Runners**. Reserve this label pair for native macOS
ARM64 hosts; if Linux ARM64 runners are added later, introduce an OS-specific
label first and update all worker selectors together.

Provision macOS 14 or newer, Xcode Command Line Tools, Python 3.12, and native
Homebrew (`/opt/homebrew`) with `cmake`, `ninja`, `ccache`, `libomp`, `libpng`,
and `flatbuffers`. Verify the host before starting the runner service:

```sh
uname -sm
sw_vers -productVersion
xcrun --find clang
```

## Verifying changes

From the repository root, run:

```sh
python3 -m unittest discover -s .github/scripts/tests -p 'test_wait_macos_fallback.py'
printf 'self-hosted-runner:\n  labels: [riscv64, macos-26]\n' > "${TMPDIR:-/tmp}/buddy-actionlint.yaml"
actionlint -config-file "${TMPDIR:-/tmp}/buddy-actionlint.yaml" \
  .github/workflows/{TestBuild,test-example,verify-macos-arm64,macos-attempts}.yml
yamllint -d '{extends: relaxed, rules: {line-length: disable, truthy: disable, brackets: disable}}' \
  .github/workflows/{TestBuild,test-example,verify-macos-arm64,macos-attempts}.yml \
  .github/actions/macos-fallback/action.yml
```
