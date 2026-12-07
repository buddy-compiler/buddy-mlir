import contextlib
import importlib.util
import io
import os
import subprocess
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "wait_macos_fallback.py"
SPEC = importlib.util.spec_from_file_location("wait_macos_fallback", SCRIPT)
monitor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(monitor)
START = datetime.fromisoformat("2026-12-01T00:00:00+00:00").timestamp()


def run(status="in_progress", conclusion=None):
    return {
        "status": status,
        "conclusion": conclusion,
        "created_at": "2026-12-01T00:00:00Z",
    }


def job(status="queued", conclusion=None, name=monitor.JOB_NAME):
    return {"name": name, "status": status, "conclusion": conclusion}


class FakeAPI:
    def __init__(self, runs, jobs):
        self.runs, self.jobs = list(runs), list(jobs)
        self.cancellations = []
        self.job_reads = 0

    def __call__(self, path, method="GET", paginate=False):
        if method == "POST":
            self.cancellations.append(path)
            return None
        if "/jobs?" in path:
            self.job_reads += 1
            value = self.jobs.pop(0) if len(self.jobs) > 1 else self.jobs[0]
            return [{"jobs": value}]
        return self.runs.pop(0) if len(self.runs) > 1 else self.runs[0]


class MonitorTests(unittest.TestCase):
    def setUp(self):
        captured = contextlib.redirect_stdout(io.StringIO())
        captured.__enter__()
        self.addCleanup(captured.__exit__, None, None, None)

    def watch(self, api, age=0, pool="self-hosted", queue_timeout=600):
        now = [START + age]
        sleeps = []

        def sleep(seconds):
            sleeps.append(seconds)
            now[0] += seconds

        with patch.dict(
            os.environ,
            {"GITHUB_REPOSITORY": "owner/repo", "GITHUB_RUN_ID": "99"},
        ):
            result = monitor.wait(
                7,
                queue_timeout,
                pool=pool,
                fetch=api,
                clock=lambda: now[0],
                sleep=sleep,
            )
        return result, sleeps

    def test_queue_clock_starts_at_dispatch_and_cancels_only_child(self):
        api = FakeAPI([run(), run("completed", "cancelled")], [[job()]])
        result, sleeps = self.watch(api, age=601)
        self.assertEqual(result, 2)
        self.assertEqual(
            api.cancellations, ["repos/owner/repo/actions/runs/7/cancel"]
        )
        self.assertEqual(sleeps, [5])

    def test_running_or_completed_worker_permanently_ends_queue_limit(self):
        for status in ["in_progress", "completed"]:
            with self.subTest(status=status):
                current = (
                    job("completed", "success")
                    if status == "completed"
                    else job(status)
                )
                api = FakeAPI(
                    [run(), run(), run("completed", "success")],
                    [[current], [job("completed", "success")]],
                )
                result, sleeps = self.watch(api, age=700)
                self.assertEqual(result, 0)
                self.assertEqual(sleeps, [60, 60])
                self.assertEqual(api.job_reads, 2)
                self.assertEqual(api.cancellations, [])

    def test_hosted_queue_deadline_ignores_other_jobs_and_run_status(self):
        other = job("in_progress")
        queued = dict(job(name="build-worker / Build"), labels=["macos-26"])
        api = FakeAPI(
            [run(), run(), run("completed", "cancelled")], [[other, queued]]
        )
        result, sleeps = self.watch(
            api, age=1490, pool="hosted", queue_timeout=1500
        )
        self.assertEqual((result, sleeps), (2, [15, 5]))
        self.assertEqual(
            api.cancellations, ["repos/owner/repo/actions/runs/7/cancel"]
        )

    def test_hosted_queue_clock_requires_a_runner_or_started_step(self):
        unassigned = dict(job("in_progress"), runner_id=0, steps=[])
        self.assertFalse(monitor.has_started(unassigned, "hosted"))
        for assigned in [
            dict(unassigned, runner_id=42),
            dict(unassigned, runner_name="GitHub Actions 42"),
            dict(unassigned, steps=[{"status": "in_progress"}]),
        ]:
            self.assertTrue(monitor.has_started(assigned, "hosted"))

    def test_hosted_worker_matches_all_three_workflows_across_runner_upgrades(
        self,
    ):
        for name in (
            "native-worker / " + monitor.HOSTED_JOB_NAMES[0],
            "build-worker / " + monitor.HOSTED_JOB_NAMES[1],
            monitor.HOSTED_JOB_NAMES[2],
        ):
            with self.subTest(name=name):
                upgraded = dict(
                    job("completed", "success", name),
                    labels=["macos-27"],
                )
                self.assertIs(
                    monitor.worker(
                        [{"jobs": [job("completed", "skipped"), upgraded]}],
                        "hosted",
                    ),
                    upgraded,
                )

    def test_hosted_allocated_vs_unallocated_terminal_results(self):
        # Allocated runner outcomes: success -> 0, failure/timed_out -> 1, cancelled -> 130.
        for conclusion, expected in (
            ("success", 0),
            ("failure", 1),
            ("timed_out", 1),
        ):
            with self.subTest(allocated=True, conclusion=conclusion):
                mac = dict(
                    job("completed", conclusion),
                    labels=["macos-26"],
                    runner_id=42,
                    steps=[{"status": "completed"}],
                )
                api = FakeAPI([run("completed", conclusion)], [[mac]])
                result, _ = self.watch(api, pool="hosted")
                self.assertEqual(result, expected)

        allocated_cancelled = dict(
            job("completed", "cancelled"),
            labels=["macos-26"],
            runner_id=42,
            steps=[{"status": "completed"}],
        )
        result, _ = self.watch(
            FakeAPI([run("completed", "cancelled")], [[allocated_cancelled]]),
            pool="hosted",
        )
        self.assertEqual(result, 130)

        # Unallocated hosted outcomes (cancelled in queue or runner never provisioned) -> 2.
        for run_conclusion, job_conclusion in (
            ("cancelled", "cancelled"),
            ("failure", "failure"),
        ):
            with self.subTest(allocated=False, conclusion=job_conclusion):
                unallocated = dict(
                    job("completed", job_conclusion),
                    labels=["macos-26"],
                    runner_id=None,
                    runner_name="",
                    steps=[],
                )
                api = FakeAPI(
                    [run("completed", run_conclusion)], [[unallocated]]
                )
                result, _ = self.watch(api, pool="hosted")
                self.assertEqual(result, 2)

    def test_only_unallocated_hosted_child_triggers_self_hosted_fallback(self):
        cases = (
            (0, 0, "fallback=false"),
            (2, 0, "fallback=true"),
            (1, 1, "fallback=false"),
            (130, 130, "fallback=false"),
        )
        for result, expected_rc, expected_output in cases:
            with self.subTest(result=result), TemporaryDirectory() as tmp:
                output = Path(tmp) / "output"
                with (
                    patch.dict(os.environ, GITHUB_OUTPUT=str(output)),
                    patch.object(monitor, "wait", return_value=result),
                ):
                    rc = monitor.main(["--run-id", "7", "--pool", "hosted"])
                self.assertEqual(rc, expected_rc)
                self.assertEqual(output.read_text().strip(), expected_output)

    def test_interrupted_or_failed_monitor_does_not_request_a_retry(self):
        for error in (KeyboardInterrupt(), RuntimeError("API unavailable")):
            with self.subTest(error=error), TemporaryDirectory() as tmp:
                output = Path(tmp) / "output"
                with (
                    patch.dict(os.environ, GITHUB_OUTPUT=str(output)),
                    patch.object(monitor, "wait", side_effect=error),
                ):
                    rc = monitor.main(["--run-id", "7", "--pool", "hosted"])
                self.assertNotEqual(rc, 0)
                self.assertFalse(output.exists())

    def test_child_finishes_during_cancel_request(self):
        class Finished(FakeAPI):
            def __call__(self, path, method="GET", paginate=False):
                if method == "POST":
                    raise RuntimeError("HTTP 409")
                return super().__call__(path, method, paginate)

        queued = dict(job(), labels=["macos-26"], runner_id=None, steps=[])
        passed = dict(
            job("completed", "success"),
            labels=["macos-26"],
            runner_id=42,
            steps=[{"status": "completed"}],
        )
        api = Finished(
            [run(), run("completed", "success")], [[queued], [passed]]
        )
        result, _ = self.watch(api, age=1501, pool="hosted", queue_timeout=1500)
        self.assertEqual(result, 0)

    def test_reusable_suffix_and_skipped_route_placeholder(self):
        jobs = [
            job("completed", "skipped"),
            job("completed", "success", "caller / " + monitor.JOB_NAME),
        ]
        result, _ = self.watch(FakeAPI([run("completed", "success")], [jobs]))
        self.assertEqual(result, 0)

    def test_matrix_names_include_truncated_reusable_worker_from_real_run(self):
        observed = (
            "build-worker / Self-hosted macOS ARM64 fallback "
            "(arm64, macos, 3.12, true, "
            "$HOME/actions-runner/workspace/llvm-p..."
        )
        for name in [
            monitor.JOB_NAME,
            "build-worker / " + monitor.JOB_NAME,
            "router / build-worker / " + monitor.JOB_NAME,
            monitor.JOB_NAME + " (arm64, macos, 3.12)",
            "caller (matrix) / " + monitor.JOB_NAME + " (arm64)",
            monitor.JOB_NAME + " (value / with separator)",
            observed,
        ]:
            with self.subTest(name=name):
                expected = job("completed", "success", name)
                self.assertIs(monitor.worker([{"jobs": [expected]}]), expected)

        result, _ = self.watch(
            FakeAPI(
                [run("completed", "success")],
                [[job("completed", "success", observed)]],
            )
        )
        self.assertEqual(result, 0)

    def test_similar_names_are_not_fallback_workers(self):
        for name in [
            "Other " + monitor.JOB_NAME,
            "caller/" + monitor.JOB_NAME,
            "caller / Other " + monitor.JOB_NAME,
            monitor.JOB_NAME + " extra",
            monitor.JOB_NAME + "-other (arm64)",
            monitor.JOB_NAME + "(arm64)",
            "caller / " + monitor.JOB_NAME + " extra (arm64)",
            monitor.JOB_NAME + " / different job",
        ]:
            with self.subTest(name=name):
                self.assertIsNone(monitor.worker([{"jobs": [job(name=name)]}]))

    def test_matrix_workers_preserve_skipped_filter_and_unique_match(self):
        skipped = job(
            "completed", "skipped", "caller / " + monitor.JOB_NAME + " (arm64)"
        )
        active = job(
            "in_progress", name="build-worker / " + monitor.JOB_NAME + " (arm64"
        )
        self.assertIsNone(monitor.worker([{"jobs": [skipped]}]))
        self.assertIs(
            monitor.worker([{"jobs": [skipped]}, {"jobs": [active]}]), active
        )
        with self.assertRaisesRegex(RuntimeError, "Multiple non-skipped"):
            monitor.worker([{"jobs": [active]}, {"jobs": [job()]}])

    def test_success_without_successful_effective_worker_is_failure(self):
        for jobs in [
            [],
            [job("completed", "skipped")],
            [job("completed", "failure")],
        ]:
            with self.subTest(jobs=jobs):
                result, _ = self.watch(
                    FakeAPI([run("completed", "success")], [jobs])
                )
                self.assertEqual(result, 1)

    def test_failure_and_external_cancellation_remain_visible(self):
        for conclusion, expected in [("failure", 1), ("cancelled", 130)]:
            with self.subTest(conclusion=conclusion):
                api = FakeAPI(
                    [run("completed", conclusion)],
                    [[job("completed", conclusion)]],
                )
                result, _ = self.watch(api)
                self.assertEqual(result, expected)
                self.assertEqual(api.cancellations, [])

    def test_queue_cancellation_must_be_confirmed(self):
        api = FakeAPI([run()], [[job()]])
        with self.assertRaisesRegex(RuntimeError, "not confirmed"):
            self.watch(api, age=601)
        self.assertEqual(len(api.cancellations), 1)

    def test_ambiguous_worker_is_not_accepted(self):
        with self.assertRaises(RuntimeError):
            monitor.worker([{"jobs": [job(), job()]}])

    def test_gh_api_retries_and_uses_pagination(self):
        failure = SimpleNamespace(returncode=1, stderr="HTTP 503", stdout="")
        success = SimpleNamespace(
            returncode=0, stderr="", stdout='[{"jobs": []}]'
        )
        with (
            patch.object(
                monitor.subprocess, "run", side_effect=[failure, success]
            ) as command,
            patch.object(monitor.time, "sleep") as sleep,
        ):
            self.assertEqual(
                monitor.gh_api("jobs", paginate=True), [{"jobs": []}]
            )
        self.assertIn("--paginate", command.call_args.args[0])
        self.assertIn("--slurp", command.call_args.args[0])
        sleep.assert_called_once_with(1)

    def test_gh_api_errors_and_monitor_errors_are_not_hidden(self):
        failure = SimpleNamespace(returncode=1, stderr="HTTP 403", stdout="")
        with (
            patch.object(
                monitor.subprocess, "run", return_value=failure
            ) as command,
            patch.object(monitor.time, "sleep"),
            self.assertRaisesRegex(RuntimeError, "HTTP 403"),
        ):
            monitor.gh_api("run")
        self.assertEqual(command.call_count, 3)
        with patch.object(
            monitor, "wait", side_effect=RuntimeError("API unavailable")
        ):
            self.assertEqual(monitor.main(["--run-id", "7"]), 3)

    def test_network_timeout_is_retried(self):
        success = SimpleNamespace(returncode=0, stderr="", stdout="{}")
        with (
            patch.object(
                monitor.subprocess,
                "run",
                side_effect=[subprocess.TimeoutExpired("gh", 30), success],
            ),
            patch.object(monitor.time, "sleep"),
        ):
            self.assertEqual(monitor.gh_api("run"), {})


if __name__ == "__main__":
    unittest.main()
