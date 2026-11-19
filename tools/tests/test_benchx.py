"""Exercise the benchmark driver with real Git repositories and pyperf workers.

Run with ``pixi run -e bench python -m pytest tools/tests/test_benchx.py``.
The small Python-only SciPy stand-in keeps checkout/failure tests independent
of a compiler; the documented smoke test exercises a real SciPy build.
"""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest


spec = importlib.util.spec_from_file_location(
    "scipy_bench_driver", Path(__file__).resolve().parents[1] / "benchx.py"
)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def init(root):
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.name", "Benchmark test")
    git(root, "config", "user.email", "benchmark@example.invalid")


def commit(root, message):
    git(root, "add", ".")
    git(root, "commit", "-qm", message)
    return git(root, "rev-parse", "HEAD")


def install(directory, sha, work):
    package = (
        Path(f"{directory}-install")
        / "usr/lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages/scipy"
    )
    if package.exists():
        shutil.rmtree(package)
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        f'__version__ = "0.0.test"\ndef work():\n    sum(range({work}))\n'
    )
    (package / "version.py").write_text(f'git_revision = "{sha}"\n')


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "subject"
    init(root)
    (root / ".gitignore").write_text("build*\nresults/\n__pycache__/\n")
    suite = root / "benchmarks/benchmarks"
    suite.mkdir(parents=True)
    (suite / "__init__.py").touch()
    (suite / "work.py").write_text(
        "import scipy\n\ndef time_work():\n    scipy.work()\n"
        "\nclass Skipped:\n"
        "    def setup(self):\n"
        "        raise NotImplementedError('intentional fixture skip')\n"
        "    def time_work(self):\n"
        "        pass\n"
    )
    (root / "subject.txt").write_text("baseline\n")
    base = commit(root, "baseline")
    git(root, "checkout", "-qb", "feature")
    (root / "subject.txt").write_text("contender\n")
    head = commit(root, "contender")
    # Model the reusable comparison install and the current environment's
    # install, with unmistakably different workloads.
    install(root / "build-bench-benchx-compare", base, 100)
    install(root / "build", head, 100000)
    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", "bench")
    monkeypatch.delenv("SPIN_BUILD_DIR", raising=False)
    monkeypatch.setattr(driver, "ROOT", root)
    monkeypatch.chdir(root)
    return root, base, head


@pytest.mark.parametrize("build", [False, True])
def test_real_workers_compare_current_and_reusable_builds(
    repo, monkeypatch, build, capfd
):
    root, base, head = repo
    built = []
    if build:
        monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", "custom")
        monkeypatch.setenv("SPIN_BUILD_DIR", "build-custom")

        class Builder:
            def __init__(self, scratch):
                pass

            def build(self, directory):
                sha = git(root, "rev-parse", "HEAD")
                built.append((directory, sha))
                install(directory, sha, 100 if sha == base else 100000)

        monkeypatch.setattr(driver, "Builder", Builder)
    driver.main(
        [
            "--compare",
            base,
            head,
            *([] if build else ["--no-build"]),
            "--quick",
            "--case",
            "work.time_work",
            "--case",
            "work.Skipped.time_work",
            "--out",
            str(root / "results"),
            "--run-key",
            "paired",
        ]
    )
    assert git(root, "symbolic-ref", "--short", "HEAD") == "feature"
    assert git(root, "status", "--porcelain") == ""
    output = capfd.readouterr().out
    assert "Before [" in output and "After [" in output
    assert "| ?" in output  # --all includes the skipped case in the change table
    assert "not-measured: baseline skipped, contender skipped" in output
    assert "insufficient-rounds" not in output
    directory = root / "results/paired"
    result = json.loads((directory / "artifacts/scipy/comparison.json").read_text())
    assert result["failed_invariants"] == []
    measured = next(
        u for u in result["units"] if u["workload"]["name"] == "work.time_work"
    )
    skipped = next(
        u for u in result["units"] if u["workload"]["name"] == "work.Skipped.time_work"
    )
    assert measured["rounds"] == 3
    assert measured["effect"] > 10
    assert skipped["reason"] == "not-measured" and skipped["rounds"] == 0
    assert skipped["attempts"] == {
        "baseline": {"skipped": 3},
        "contender": {"skipped": 3},
    }
    documents = [json.loads(p.read_text()) for p in directory.glob("*_wall-time*.json")]
    assert {d["revision"]["key"] for d in documents} == {base, head}
    assert len(documents) == 12
    assert {d["measurement"]["status"] for d in documents} == {"success", "skipped"}
    facts = [
        json.loads(p.read_text())
        for p in (directory / "artifacts/scipy").glob("build-*.json")
    ]
    assert len({f["path"] for f in facts}) == 2
    assert len(facts) == 6
    current = root / ("build-custom" if build else "build")
    comparison = root / (
        "build-custom-benchx-compare" if build else "build-bench-benchx-compare"
    )
    assert {f["path"] for f in facts if f["revision"] == head} == {
        str(driver.site_packages(current) / "scipy/__init__.py")
    }
    assert {f["path"] for f in facts if f["revision"] == base} == {
        str(driver.site_packages(comparison) / "scipy/__init__.py")
    }
    if build:
        assert built == [(comparison, base), (current, head)]
    # Wrapper metadata must not masquerade as measurement documents when
    # BenchX re-ingests a result directory without its existing Parquet store.
    replay = json.loads(
        driver.bx(
            [
                "compare",
                "--run",
                "paired",
                "--profile",
                "revisions",
                "--baseline",
                base,
                "--results",
                str(directory),
                "--json",
            ],
            env=os.environ,
            capture=True,
        )
    )
    assert replay["failed_invariants"] == []
    assert replay["units"] == result["units"]


@pytest.mark.parametrize("head_first", [False, True])
def test_comparison_directory_reused_across_revisions(repo, monkeypatch, head_first):
    root, base, head = repo
    (root / "subject.txt").write_text("third revision\n")
    original = commit(root, "third revision")
    current = root / "build"
    comparison = root / "build-bench-benchx-compare"
    install(current, original, 100000)
    built = []
    measured = []

    class Builder:
        def build(self, directory):
            sha = driver.revision("HEAD")
            built.append((directory, sha))
            install(directory, sha, 100)

    def measure(args, directory, out, key, pattern, **kwargs):
        sha = driver.revision("HEAD")
        driver.verify_build(directory, driver.worker_env(directory, out), sha)
        measured.append((directory, sha))
        (out / key / "artifacts/scipy").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(driver, "measure", measure)
    monkeypatch.setattr(driver, "bx", lambda *a, **k: '{"failed_invariants": []}')
    out = root / "results"
    # Two successive comparisons must reuse the same comparison directory,
    # including when HEAD is the baseline rather than the contender.
    for index, other in enumerate((base, head)):
        refs = [original, other] if head_first else [base, head]
        args = driver.parser().parse_args(["--compare", *refs])
        driver.compare(args, out, f"reuse-{index}", None, Builder())
        assert driver.revision("HEAD") == original
        assert git(root, "symbolic-ref", "--short", "HEAD") == "feature"
    if head_first:
        assert built == [
            (current, original),
            (comparison, base),
            (current, original),
            (comparison, head),
        ]
        assert measured == [
            pair
            for other in (base, head)
            for _ in range(3)
            for pair in ((current, original), (comparison, other))
        ]
    else:
        # Discovery builds both refs, then each paired round rebuilds the
        # shared directory. The normal installation is never overwritten.
        assert built == [(comparison, sha) for sha in (base, head) * 8]
        assert measured == [(comparison, sha) for sha in (base, head) * 6]
        driver.verify_build(current, driver.worker_env(current, out), original)
        with pytest.raises(driver.BenchError, match="--no-build requires"):
            driver.compare(args, out, "no-build", None, None)
    assert not list(root.glob("build-benchx-*"))


@pytest.mark.parametrize(
    "failure", [driver.BenchError("build failed"), KeyboardInterrupt()]
)
def test_restores_after_failure_or_interrupt(repo, failure):
    root, base, head = repo
    with pytest.raises(type(failure)):
        with driver.comparison_checkout(root / "results"):
            driver.select_revision(base)
            raise failure
    assert git(root, "symbolic-ref", "--short", "HEAD") == "feature"
    assert git(root, "rev-parse", "HEAD") == head
    assert not (root / ".git/benchx-checkout.json").exists()


def test_refuses_dirty_tree_without_switching(repo):
    root, base, head = repo
    (root / "subject.txt").write_text("uncommitted work\n")
    with pytest.raises(driver.BenchError, match="clean tracked files"):
        driver.main(
            ["--compare", base, head, "--no-build", "--out", str(root / "results")]
        )
    assert git(root, "rev-parse", "HEAD") == head
    assert (root / "subject.txt").read_text() == "uncommitted work\n"


def test_untracked_checkout_collision_is_preserved(repo):
    root, base, head = repo
    (root / "new.txt").write_text("tracked in new revision\n")
    other = commit(root, "extra file")
    git(root, "checkout", "--detach", head)
    (root / "new.txt").write_text("user file\n")
    with pytest.raises(driver.BenchError):
        with driver.comparison_checkout(root / "results"):
            driver.select_revision(other)
    assert git(root, "rev-parse", "HEAD") == head
    assert (root / "new.txt").read_text() == "user file\n"


@pytest.mark.parametrize("refs", [("no-such-branch", "HEAD"), ("HEAD", "HEAD")])
def test_bad_revisions_do_not_switch(repo, refs):
    root, _, head = repo
    with pytest.raises(driver.BenchError):
        driver.main(["--compare", *refs, "--no-build", "--out", str(root / "results")])
    assert git(root, "symbolic-ref", "--short", "HEAD") == "feature"
    assert git(root, "rev-parse", "HEAD") == head


def test_rejects_stale_or_wrong_build(repo):
    root, base, head = repo
    build = root / "build-bench-benchx-compare"
    env = driver.worker_env(build, root / "results")
    with pytest.raises(driver.BenchError, match="Stale build"):
        driver.verify_build(build, env, head)
    other = root / "build"
    env["PYTHONPATH"] = str(driver.site_packages(other))
    with pytest.raises(driver.BenchError, match="Wrong SciPy"):
        driver.verify_build(build, env, base)


def test_empty_selection_restores_checkout(repo):
    root, base, head = repo
    with pytest.raises(driver.BenchError):
        driver.main(
            [
                "--compare",
                base,
                head,
                "--no-build",
                "-t",
                "no_such_benchmark",
                "--out",
                str(root / "results"),
            ]
        )
    assert git(root, "symbolic-ref", "--short", "HEAD") == "feature"


def test_submodule_revision_and_branch_are_restored(repo, tmp_path, monkeypatch):
    root, base, _ = repo
    sub = tmp_path / "dependency"
    init(sub)
    (sub / "data").write_text("one")
    sub_base = commit(sub, "one")
    (sub / "data").write_text("two")
    sub_head = commit(sub, "two")
    # Local test fixture only; no network protocol policy changes.
    git(
        root,
        "-c",
        "protocol.file.allow=always",
        "submodule",
        "add",
        "-q",
        str(sub),
        "sub",
    )
    git(root / "sub", "checkout", "--detach", sub_base)
    parent_base = commit(root, "old dependency")
    git(root / "sub", "checkout", "main")
    parent_head = commit(root, "new dependency")
    with driver.comparison_checkout(root / "results"):
        driver.select_revision(parent_base)
        assert git(root / "sub", "rev-parse", "HEAD") == sub_base
    assert git(root, "rev-parse", "HEAD") == parent_head
    assert git(root / "sub", "rev-parse", "HEAD") == sub_head
    assert git(root / "sub", "symbolic-ref", "--short", "HEAD") == "main"
    (root / "sub/data").write_text("uncommitted")
    with pytest.raises(driver.BenchError, match="clean tracked files"):
        driver.clean_checkout()


def test_comparison_lock_prevents_second_checkout(repo):
    root, _, _ = repo
    with driver.comparison_checkout(root / "results"):
        with pytest.raises(driver.BenchError, match="Another comparison"):
            with driver.comparison_checkout(root / "different-output"):
                pytest.fail("must not enter second comparison")


def test_submodule_to_vendored_directory_and_back(repo, tmp_path):
    root, _, _ = repo
    sub = tmp_path / "dependency"
    init(sub)
    (sub / "data").write_text("dependency")
    commit(sub, "dependency")
    git(
        root,
        "-c",
        "protocol.file.allow=always",
        "submodule",
        "add",
        "-q",
        str(sub),
        "sub",
    )
    sub_revision = commit(root, "submodule")
    git(root, "submodule", "deinit", "sub")
    git(root, "rm", "-q", "sub")
    (root / "sub").mkdir(exist_ok=True)
    (root / "sub/data").write_text("vendored")
    vendor_revision = commit(root, "vendored dependency")
    with driver.comparison_checkout(root / "results"):
        driver.select_revision(sub_revision)
        assert (root / "sub/.git").is_file()
        assert (root / "sub/data").read_text() == "dependency"
        driver.select_revision(vendor_revision)
        assert not (root / "sub/.git").exists()
        assert (root / "sub/data").read_text() == "vendored"
    assert git(root, "status", "--porcelain") == ""


def test_benchmark_failure_is_not_reported_as_success(repo):
    root, _, head = repo
    package = driver.site_packages(root / "build") / "scipy"
    (package / "__init__.py").write_text(
        '__version__ = "0.0.test"\ndef work():\n    raise ValueError("broken")\n'
    )
    with pytest.raises(driver.BenchError, match="failed benchmark cases"):
        driver.main(
            [
                "--no-build",
                "--quick",
                "--build-dir",
                str(root / "build"),
                "--out",
                str(root / "results"),
            ]
        )


@pytest.mark.skipif(os.name == "nt", reason="POSIX session/process-group regression")
def test_interrupt_stops_workers_in_separate_sessions(tmp_path, monkeypatch):
    import psutil

    pid_file = tmp_path / "worker.pid"
    worker = "import time; time.sleep(120)"
    parent = (
        "import pathlib, subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', {worker!r}], "
        "start_new_session=True); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid)); time.sleep(120)"
    )

    def interrupt_when_ready(self):
        deadline = time.monotonic() + 10
        while not pid_file.exists():
            if time.monotonic() > deadline:
                pytest.fail("worker did not start")
            time.sleep(0.01)
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupt_when_ready)
    with pytest.raises(KeyboardInterrupt):
        driver.run([sys.executable, "-c", parent], cwd=tmp_path)
    worker_pid = int(pid_file.read_text())
    assert not psutil.pid_exists(worker_pid) or (
        psutil.Process(worker_pid).status() == psutil.STATUS_ZOMBIE
    )


def test_precision_rejects_invalid_options_before_build(repo):
    for options in (
        ["--loops", "0"],
        ["--processes", "-1"],
        ["--warmups", "-1"],
        ["--loops", "2", "--min-time", ".1"],
    ):
        with pytest.raises(SystemExit) as exc:
            driver.main(options)
        assert exc.value.code == 2
