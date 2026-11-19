"""BenchX front end for ``spin bench``; all environments are supplied by Pixi.

Keep this driver loaded while switching revisions. In particular, never invoke
Pixi or load Spin's configuration from a different revision during a comparison.
"""

import argparse
import contextlib
from datetime import datetime, UTC
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid

import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/results/benchx"


class BenchError(Exception):
    pass


def run(argv, *, cwd=None, env=None, capture=False, check=True):
    """Stop the child and its workers before restoring a checkout on interruption."""
    argv = [str(arg) for arg in argv]
    with subprocess.Popen(
        argv,
        cwd=ROOT if cwd is None else cwd,
        env=env,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        start_new_session=os.name != "nt",
    ) as proc:
        try:
            stdout, _ = proc.communicate()
        except BaseException:
            if proc.poll() is None:
                # BenchX starts pyperf in another session, so killing just
                # our process group would leave its workers using the tree.
                import psutil

                try:
                    children = psutil.Process(proc.pid).children(recursive=True)
                except psutil.NoSuchProcess:
                    children = []
                for child in reversed(children):
                    with contextlib.suppress(psutil.NoSuchProcess):
                        child.terminate()
                if os.name == "nt":
                    proc.terminate()
                else:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    if os.name == "nt":
                        proc.kill()
                    else:
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                _, alive = psutil.wait_procs(children, timeout=10)
                for child in alive:
                    with contextlib.suppress(psutil.NoSuchProcess):
                        child.kill()
            raise
        if check and proc.returncode:
            raise BenchError(f"Command failed ({proc.returncode}): {shlex.join(argv)}")
        return (stdout or "").strip()


def git(*args, cwd=None, check=True):
    return run(["git", *args], cwd=cwd, capture=True, check=check)


def revision(ref):
    return git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")


def clean_checkout():
    changed = git(
        "status", "--porcelain", "--untracked-files=no", "--ignore-submodules=untracked"
    )
    if changed:
        raise BenchError(
            "Comparison requires clean tracked files and submodules. "
            "Commit or stash your changes first:\n" + changed
        )


def checkout_state():
    state = {
        "revision": revision("HEAD"),
        "branch": git("symbolic-ref", "--quiet", "--short", "HEAD", check=False),
        "submodules": [],
        "submodule_config": [
            entry.split("\n", 1)
            for entry in git(
                "config",
                "--local",
                "--null",
                "--get-regexp",
                r"^submodule\.",
                check=False,
            ).split("\0")
            if entry
        ],
    }
    for line in git("submodule", "status", "--recursive").splitlines():
        # git() strips the leading blank on the first initialized submodule.
        if line.startswith(("-", "+", "U")):
            raise BenchError(
                "Initialize submodules at their recorded revisions first: "
                "git submodule update --init --recursive"
            )
        sha, path, *_ = line.split()
        state["submodules"].append(
            {
                "path": path,
                "revision": sha,
                "branch": git(
                    "symbolic-ref",
                    "--quiet",
                    "--short",
                    "HEAD",
                    cwd=ROOT / path,
                    check=False,
                ),
            }
        )
    return state


def gitlinks(ref):
    return {
        line.split("\t", 1)[1]
        for line in git("ls-tree", "-r", ref).splitlines()
        if line.startswith("160000 ")
    }


def switch_checkout(ref, *, detach=False):
    # A removed submodule can become a vendored directory (e.g. cobyqa).
    # Clear only clean initialized submodules that the target no longer uses;
    # their Git objects remain in .git/modules for restoration.
    for path in sorted(gitlinks("HEAD") - gitlinks(ref)):
        if not (ROOT / path / ".git").exists():
            continue
        if git("status", "--porcelain", "--untracked-files=all", cwd=ROOT / path):
            raise BenchError(
                f"Cannot remove submodule {path}: it contains local files."
            )
        run(["git", "submodule", "deinit", "--", path])
    git("checkout", *(["--detach"] if detach else []), ref)
    run(["git", "submodule", "update", "--init", "--recursive"])


def select_revision(sha):
    switch_checkout(sha, detach=True)


def restore_checkout(state):
    # deinit removes local submodule settings, including custom clone URLs.
    for key, value in state["submodule_config"]:
        git("config", "--local", "--replace-all", key, value)
    switch_checkout(state["branch"] or state["revision"], detach=not state["branch"])
    if revision("HEAD") != state["revision"]:
        raise BenchError("The original branch moved during the comparison.")
    for sub in state["submodules"]:
        if sub["branch"]:
            git("checkout", sub["branch"], cwd=ROOT / sub["path"])
        if git("rev-parse", "HEAD", cwd=ROOT / sub["path"]) != sub["revision"]:
            raise BenchError(f"Submodule {sub['path']} moved during the comparison.")


@contextlib.contextmanager
def comparison_checkout(out):
    clean_checkout()
    state = checkout_state()
    lock = Path(git("rev-parse", "--git-path", "benchx-checkout.json"))
    if not lock.is_absolute():
        lock = ROOT / lock
    try:
        with lock.open("x") as f:
            json.dump(state, f, indent=2)
    except FileExistsError:
        raise BenchError(
            f"Another comparison or interrupted recovery exists: {lock}. "
            "Check its recorded checkout before removing this file."
        ) from None
    try:
        yield state
    finally:
        # Finish recovery even if another interrupt arrives.
        handlers = {
            s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGINT, signal.SIGTERM)
        }
        try:
            restore_checkout(state)
            lock.unlink()
        except BaseException as exc:
            raise BenchError(
                f"Could not restore the checkout: {exc}. Recovery state: "
                f"{lock}. Run git checkout {state['branch'] or state['revision']} "
                "and git submodule update --init --recursive."
            ) from exc
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


# Run the captured Spin command in the captured build environment. Supplying
# Click's config explicitly avoids reading a compared revision's pyproject.toml.
BUILD_SCRIPT = """
import json, sys, types
from spin.containers import DotDict
data = json.load(open(sys.argv[1], encoding="utf-8"))
module = types.ModuleType("scipy_bench_build")
module.__file__ = data["filename"]
exec(compile(data["source"], module.__file__, "exec"), module.__dict__)
ctx = module.build.make_context("build", sys.argv[2:])
ctx.meta["config"] = DotDict(data["config"])
with ctx:
    module.build.invoke(ctx)
"""


class Builder:
    def __init__(self, scratch):
        # Do this once, before changing branches. --locked prevents solving a
        # different environment part way through an experiment.
        activation = json.loads(
            run(
                ["pixi", "shell-hook", "-e", "build", "--locked", "--json"],
                capture=True,
            )
        )
        self.env = {**os.environ, **activation["environment_variables"]}
        self.env.pop("PYTHONPATH", None)
        self.python = shutil.which("python", path=self.env["PATH"])
        manifest = tomllib.loads((ROOT / "pixi.toml").read_text())
        feature = manifest["feature"]["build-task"]
        task = feature["tasks"]["build"]
        if sys.platform == "win32":
            task = feature["target"]["win-64"]["tasks"]["build"]
        commands = task["cmd"].split(" && ")
        argv = shlex.split(commands[0])
        if argv[:2] != ["spin", "build"]:
            raise BenchError(
                "Expected the default Pixi build task to start with spin build."
            )
        # The Windows task additionally copies the OpenBLAS DLL; handle that
        # below with the selected install directory, not hard-coded build-install.
        if len(commands) > 1 and not (
            sys.platform == "win32"
            and len(commands) == 2
            and commands[1].startswith("cp ")
        ):
            raise BenchError("Unsupported post-build command in the default Pixi task.")
        self.args = argv[2:]
        self.recipe = scratch / "build.json"
        self.recipe.write_text(
            json.dumps(
                {
                    "filename": str(ROOT / ".spin/cmds.py"),
                    "source": (ROOT / ".spin/cmds.py").read_text(),
                    "config": tomllib.loads((ROOT / "pyproject.toml").read_text()),
                }
            )
        )

    def build(self, directory):
        print(f"Building {revision('HEAD')[:12]} in {directory}", flush=True)
        run(
            [
                self.python,
                "-c",
                BUILD_SCRIPT,
                self.recipe,
                *self.args,
                "--build-dir",
                directory,
            ],
            env=self.env,
        )
        if sys.platform == "win32":
            prefix = Path(self.env["CONDA_PREFIX"])
            shutil.copy2(
                prefix / "Library/bin/openblas.dll",
                site_packages(directory) / "scipy/linalg/openblas.dll",
            )


def site_packages(build_dir):
    # Spin resolves the interpreter-specific directory, including installations
    # that retain artifacts from more than one Python version.
    from spin.cmds.meson import _get_site_packages

    try:
        found = _get_site_packages(str(build_dir))
    except FileNotFoundError as exc:
        raise BenchError(f"{exc}. Run without --no-build first.") from exc
    if not found:
        raise BenchError("BenchX requires a Spin build/install directory.")
    return Path(found).resolve()


def worker_env(build_dir, out):
    env = dict(os.environ)
    env.update(
        PYTHONPATH=str(site_packages(build_dir)),
        PYTHONSAFEPATH="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        SCIPY_ALLOW_BENCH_IMPORT_ERRORS="0",
        SCIPY_GLOBAL_BENCH_NUMTRIALS="1",
        BENCHX_HOME=str(out),
    )
    # BenchX selects the workers' interpreter using PATH.
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    return env


PROBE = """
import json, scipy, scipy.version
print(json.dumps({"path": scipy.__file__, "version": scipy.__version__,
                  "revision": scipy.version.git_revision}))
"""


def verify_build(build_dir, env, expected):
    with tempfile.TemporaryDirectory() as cwd:
        facts = json.loads(
            run([sys.executable, "-c", PROBE], env=env, cwd=cwd, capture=True)
        )
    if not Path(facts["path"]).resolve().is_relative_to(site_packages(build_dir)):
        raise BenchError(f"Wrong SciPy imported: {facts['path']}")
    if facts["revision"] != expected:
        raise BenchError(
            f"Stale build: SciPy reports {facts['revision']}, "
            f"expected {expected}. Rebuild without --no-build."
        )
    print(f"SciPy {facts['version']}: {facts['path']}", flush=True)
    return facts


DISCOVER = """
import json, sys
from benchx.adapters import asv
runnable = asv.locate(sys.argv[1], "benchmarks/benchmarks", __import__("os").environ)
cases = asv.list_cases(runnable, sys.argv[2] or None, __import__("os").environ)
print(json.dumps({case: runnable["benchmarks"][runnable["cases"][case][0]]
                  for case in cases}))
"""


def selected_cases(env, pattern):
    with tempfile.TemporaryDirectory() as cwd:
        return json.loads(
            run(
                [sys.executable, "-c", DISCOVER, ROOT, pattern or ""],
                cwd=cwd,
                env=env,
                capture=True,
            )
        )


def bx(args, *, env, capture=False):
    return run([sys.executable, "-m", "benchx.cli", *args], env=env, capture=capture)


def precision(args):
    flags = []
    defaults = (
        {"processes": 1, "values": 1, "loops": 1, "warmups": 0} if args.quick else {}
    )
    for name in ("processes", "values", "loops", "min_time", "warmups", "case_timeout"):
        value = getattr(args, name)
        if value is None:
            value = defaults.get(name)
        if value is not None:
            flags.extend(["--" + name.replace("_", "-"), str(value)])
    return flags


def measure(args, directory, out, key, pattern, *, round_=None, slot=None):
    env = worker_env(directory, out)
    facts = verify_build(directory, env, revision("HEAD"))
    destination = out / key
    destination.mkdir(exist_ok=True)
    metadata = destination / "artifacts/scipy"
    metadata.mkdir(parents=True, exist_ok=True)
    suffix = "local" if slot is None else str(slot)
    (metadata / f"build-{suffix}.json").write_text(json.dumps(facts, indent=2) + "\n")
    argv = [
        "bench",
        str(ROOT),
        "--adapter",
        "asv",
        "--suite",
        "benchmarks/benchmarks",
        "--project",
        "scipy",
        "--run-key",
        key,
        "--out",
        str(destination),
        *precision(args),
    ]
    if pattern:
        argv += ["--filter", pattern]
    if slot is not None:
        argv += ["--round", str(round_), "--slot", str(slot)]
    bx(argv, env=env)
    # bx 0.1.0 returns success when ingestion succeeds even if timing failed.
    result_glob = (
        "*_wall-time.json" if slot is None else f"*_wall-time_slot-{slot}.json"
    )
    documents = [json.loads(p.read_text()) for p in destination.glob(result_glob)]
    failures = [
        d["measurement"]["status"]
        for d in documents
        if d["measurement"]["status"] not in ("success", "skipped")
    ]
    if failures or not any(d["measurement"]["status"] == "success" for d in documents):
        raise BenchError(
            f"No successful timings, or failed benchmark cases. See {destination}"
        )


def compare(args, out, key, pattern, builder):
    refs = args.revisions or ["main", "HEAD"]
    if len(refs) == 1:
        refs = [*refs, "HEAD"]
    shas = [revision(ref) for ref in refs]
    if shas[0] == shas[1]:
        raise BenchError("The baseline and contender resolve to the same commit.")
    head = revision("HEAD")
    environment = os.environ.get("PIXI_ENVIRONMENT_NAME", "bench")
    current_directory = (ROOT / args.build_dir).resolve()
    comparison_directory = ROOT / f"build-{environment}-benchx-compare"
    if current_directory == comparison_directory.resolve():
        raise BenchError("The current and comparison build directories must differ.")
    if builder is None and head not in shas:
        raise BenchError(
            "--no-build requires one comparison ref to be the starting HEAD; "
            "two other revisions must rebuild the shared comparison directory."
        )
    directories = [
        current_directory if sha == head else comparison_directory for sha in shas
    ]
    prepared = {}

    def prepare(sha, directory):
        select_revision(sha)
        if prepared.get(directory) != sha:
            if builder:
                builder.build(directory)
            env = worker_env(directory, out)
            verify_build(directory, env, sha)
            prepared[directory] = sha

    with comparison_checkout(out):
        definitions = []
        for sha, directory in zip(shas, directories):
            prepare(sha, directory)
            env = worker_env(directory, out)
            definitions.append(selected_cases(env, pattern))
        if definitions[0] != definitions[1]:
            raise BenchError(
                "Selected benchmark definitions or parameters differ between "
                "revisions. Select unchanged benchmarks for a comparison."
            )
        for round_ in range(args.rounds):
            for side, (sha, directory) in enumerate(zip(shas, directories)):
                prepare(sha, directory)
                print(
                    f"Round {round_ + 1}/{args.rounds}, {refs[side]} ({sha[:12]})",
                    flush=True,
                )
                measure(
                    args,
                    directory,
                    out,
                    key,
                    pattern,
                    round_=round_,
                    slot=2 * round_ + side,
                )
    env = worker_env(directories[0], out)
    command = ["compare", "--run", key, "--profile", "revisions", "--baseline", shas[0]]
    report = json.loads(bx([*command, "--json"], env=env, capture=True))
    report_path = out / key / "artifacts/scipy/comparison.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    bx([*command, "--tables", "--all"], env=env)
    if report["failed_invariants"]:
        raise BenchError(f"Comparison invariants failed; see {report_path}")


def parser():
    p = argparse.ArgumentParser(
        prog="spin bench",
        description=(
            "Run existing ASV-format timing benchmarks with BenchX and pyperf. "
            "Dependencies and default build settings come from pixi.toml."
        ),
    )
    p.add_argument(
        "-t",
        "--tests",
        "--filter",
        action="append",
        default=[],
        metavar="REGEX",
        help="select benchmark names or name(parameters); repeated filters are ORed",
    )
    p.add_argument("-s", "--submodule", help="select a benchmark module, e.g. linalg")
    p.add_argument(
        "--case",
        action="append",
        default=[],
        metavar="NAME",
        help="literal benchmark name, optionally with parameters; no regex escaping",
    )
    p.add_argument(
        "-c",
        "--compare",
        action="store_true",
        help="compare BASE HEAD (default: main HEAD)",
    )
    p.add_argument("revisions", nargs="*", metavar="REVISION")
    p.add_argument(
        "--build-dir",
        default=os.environ.get("SPIN_BUILD_DIR", "build"),
        help="current environment's build directory, also used for HEAD in comparisons",
    )
    p.add_argument(
        "--no-build",
        action="store_true",
        help="use existing builds, checking their revisions",
    )
    p.add_argument(
        "--rounds", type=int, default=3, help="paired comparison rounds (default: 3)"
    )
    p.add_argument(
        "-q",
        "--quick",
        action="store_true",
        help="smoke test: one process/value/loop, no warmup",
    )
    for option in ("processes", "values", "loops", "warmups"):
        p.add_argument("--" + option, type=int, help="pyperf " + option)
    p.add_argument(
        "--min-time", type=float, help="minimum time per pyperf sample, in seconds"
    )
    p.add_argument("--case-timeout", type=float, help="timeout per case, in seconds")
    p.add_argument(
        "--out",
        type=Path,
        default=RESULTS,
        help="result/store root (default: benchmarks/results/benchx)",
    )
    p.add_argument(
        "--run-key", help="unique result directory name (default: generated)"
    )
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["results"]:
        bx(
            ["head", "--table", *argv[1:]],
            env={**os.environ, "BENCHX_HOME": str(RESULTS)},
        )
        return
    p = parser()
    args = p.parse_args(argv)
    if len(args.revisions) > 2 or (args.revisions and not args.compare):
        p.error("revisions require --compare, with at most two revisions")
    if args.rounds < 3:
        p.error("--rounds must be at least 3 for a paired comparison")
    for name in ("processes", "values", "loops", "min_time", "case_timeout"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if args.warmups is not None and args.warmups < 0:
        p.error("--warmups cannot be negative")
    if args.min_time is not None and (args.loops is not None or args.quick):
        p.error("--min-time cannot be combined with --loops or --quick")
    filters = list(args.tests)
    for case in args.case:
        # Match BenchX's exact-name semantics: a bare name includes all its
        # parameter combinations, while name(parameters) selects one case.
        filters.append("^" + re.escape(case) + r"(\(.*\))?$")
    if args.submodule:
        filters.append("^" + re.escape(args.submodule) + r"\.")
    pattern = "|".join(f"(?:{f})" for f in filters) or None
    try:
        re.compile(pattern or "")
    except re.error as exc:
        p.error(f"invalid benchmark filter: {exc}")
    key = args.run_key or (
        "bench-"
        + datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        + "-"
        + uuid.uuid4().hex[:8]
    )
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", key):
        p.error("--run-key must be a simple directory name")
    out = args.out.resolve()
    if (out / key).exists():
        p.error(f"run already exists: {out / key}; choose another --run-key")
    if args.compare:
        clean_checkout()
    out.mkdir(parents=True, exist_ok=True)
    if args.quick:
        print(
            "Quick smoke test: these timings are not suitable "
            "for performance conclusions.",
            flush=True,
        )
    with tempfile.TemporaryDirectory(prefix="scipy-benchx-") as scratch:
        builder = None if args.no_build else Builder(Path(scratch))
        if args.compare:
            compare(args, out, key, pattern, builder)
        else:
            directory = (ROOT / args.build_dir).resolve()
            if builder:
                builder.build(directory)
            measure(args, directory, out, key, pattern)
    print(f"Results: {out / key}\nStore: {out / 'store.parquet'}", flush=True)


if __name__ == "__main__":

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        main()
    except BenchError as exc:
        sys.exit(f"spin bench: {exc}")
    except KeyboardInterrupt:
        sys.exit("spin bench: interrupted")
