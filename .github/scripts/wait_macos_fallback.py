#!/usr/bin/env python3
"""Bound the queue for one dispatched Mac worker and report its terminal result."""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

JOB_NAME = "Self-hosted macOS ARM64 fallback"
HOSTED_JOB_NAME = "Native check on GitHub macOS ARM64"
HOSTED_JOB_NAMES = (
    HOSTED_JOB_NAME,
    "Build (macos-arm64-py3.12, GitHub hosted)",
    "Example Test (macos-arm64-py3.12, GitHub hosted)",
)


def gh_api(path, method="GET", paginate=False):
    command = ["gh", "api", path, "--method", method]
    if paginate:
        command += ["--paginate", "--slurp"]
    for attempt in range(3):
        try:
            result = subprocess.run(
                command, text=True, capture_output=True, timeout=30
            )
            if result.returncode == 0:
                return (
                    json.loads(result.stdout) if result.stdout.strip() else None
                )
            error = result.stderr.strip()
        except subprocess.TimeoutExpired:
            error = "gh api timed out"
        print(
            f"::warning::GitHub API attempt {attempt + 1}/3: {error}",
            flush=True,
        )
        if attempt < 2:
            time.sleep(2**attempt)
    raise RuntimeError(f"GitHub API failed for {path}: {error}")


def worker(pages, pool="self-hosted", hosted_label="macos-26"):
    def matches_name(name, target):
        # GitHub prefixes reusable jobs and appends matrix values, which may
        # be truncated before the closing parenthesis.
        prefix, marker, suffix = name.partition(target)
        return (
            bool(marker)
            and (not prefix or prefix.endswith(" / "))
            and (not suffix or suffix.startswith(" ("))
        )

    def matches_worker(job):
        if pool == "hosted":
            return any(
                matches_name(job["name"], target) for target in HOSTED_JOB_NAMES
            ) or hosted_label in job.get("labels", [])
        return matches_name(job["name"], JOB_NAME)

    matches = [
        job
        for page in pages
        for job in page["jobs"]
        if job.get("conclusion") != "skipped" and matches_worker(job)
    ]
    if len(matches) > 1:
        raise RuntimeError("Multiple non-skipped fallback workers matched")
    return matches[0] if matches else None


def has_allocated_runner(job):
    if not job:
        return False
    if (
        bool(job.get("runner_id"))
        or bool(job.get("runner_name"))
        or any(
            step.get("status") in ("in_progress", "completed")
            for step in job.get("steps", [])
        )
    ):
        return True
    if (
        "runner_id" not in job
        and "runner_name" not in job
        and "steps" not in job
    ):
        return job.get("status") == "completed" and job.get(
            "conclusion"
        ) not in (None, "cancelled", "skipped")
    return False


def has_started(job, pool):
    if not job or job["status"] not in ("in_progress", "completed"):
        return False
    if has_allocated_runner(job):
        return True
    return pool == "self-hosted" and job["status"] == "in_progress"


def wait(
    run_id,
    queue_timeout=600,
    *,
    pool="self-hosted",
    hosted_label="macos-26",
    fetch=gh_api,
    clock=time.time,
    sleep=time.sleep,
):
    path = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{run_id}"
    jobs_path = path + "/jobs?filter=latest&per_page=100"
    run = fetch(path)
    dispatched = datetime.fromisoformat(
        run["created_at"].replace("Z", "+00:00")
    ).timestamp()
    started = False
    cancel_deadline = None
    print(
        f"{pool} run {run_id}: queue limit {queue_timeout}s from dispatch",
        flush=True,
    )
    while True:
        if run["status"] == "completed":
            conclusion = run.get("conclusion")
            if conclusion == "cancelled":
                print(f"{pool} child cancellation confirmed", flush=True)
                if cancel_deadline is not None:
                    return 2
                if pool == "hosted" and not started:
                    final_job = worker(
                        fetch(jobs_path, paginate=True), pool, hosted_label
                    )
                    if not has_allocated_runner(final_job):
                        return 2
                return 130
            final_job = worker(
                fetch(jobs_path, paginate=True), pool, hosted_label
            )
            passed = (
                conclusion == "success"
                and final_job is not None
                and final_job["status"] == "completed"
                and final_job.get("conclusion") == "success"
            )
            allocated = started or has_allocated_runner(final_job)
            worker_result = (
                final_job.get("conclusion") if final_job else "missing"
            )
            print(
                f"{pool} run {run_id}: run={conclusion}, worker={worker_result}, allocated={allocated}",
                flush=True,
            )
            if passed:
                return 0
            if pool == "hosted" and final_job is not None and not allocated:
                print(
                    "::warning::Hosted macOS job ended without an allocated runner; falling back to self-hosted",
                    flush=True,
                )
                return 2
            print(
                f"::error::{pool} run or its worker did not succeed",
                flush=True,
            )
            return 1
        if cancel_deadline is not None:
            if clock() >= cancel_deadline:
                raise RuntimeError(
                    "Child cancellation was requested but not confirmed"
                )
        elif not started:
            current = worker(
                fetch(jobs_path, paginate=True), pool, hosted_label
            )
            if has_started(current, pool):
                started = True
                print(
                    f"{pool} worker left the queue; waiting for completion",
                    flush=True,
                )
            elif clock() - dispatched >= queue_timeout:
                try:
                    fetch(path + "/cancel", method="POST")
                except RuntimeError:
                    # The run may have finished between the job read and the POST.
                    run = fetch(path)
                    if run["status"] == "completed":
                        continue
                    raise
                cancel_deadline = clock() + 5 * 60
                print(
                    "::warning::Queue deadline exceeded; cancelling the child run only",
                    flush=True,
                )
        # Long-running workers need only one run-status request per minute.
        sleep(5 if cancel_deadline is not None else 60 if started else 15)
        run = fetch(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument(
        "--pool", choices=("hosted", "self-hosted"), default="self-hosted"
    )
    parser.add_argument("--hosted-label", default="macos-26")
    parser.add_argument("--queue-timeout-seconds", type=int, default=600)
    args = parser.parse_args(argv)
    if args.run_id <= 0 or args.queue_timeout_seconds <= 0:
        parser.error("Run ID and queue timeout must be positive")
    try:
        result = wait(
            args.run_id,
            args.queue_timeout_seconds,
            pool=args.pool,
            hosted_label=args.hosted_label,
        )
        if args.pool == "hosted":
            # Only fall back when no hosted machine was allocated (result == 2).
            # Allocated runs that fail or cancel after starting propagate failure.
            with open(
                os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8"
            ) as output:
                print(
                    f"fallback={'true' if result == 2 else 'false'}",
                    file=output,
                )
            return 0 if result in (0, 2) else result
        return result
    except KeyboardInterrupt:
        print(
            "::warning::Fallback monitor interrupted; parent cleanup owns child cancellation",
            flush=True,
        )
        return 130
    except (RuntimeError, ValueError, KeyError, OSError) as error:
        print(f"::error::Fallback monitor: {error}", flush=True)
        return 3


if __name__ == "__main__":
    sys.exit(main())
