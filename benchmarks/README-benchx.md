# Trying BenchX with SciPy

The default `pixi run bench` task now calls `spin bench`, which uses
[BenchX](https://github.com/benchx-dev/benchx) to read the existing ASV-format
benchmarks in `benchmarks/benchmarks` and time them with **pyperf**. The benchmark
files do not need converting. `--adapter asv` names the input format; the timing
harness is pyperf.

Dependencies and the default build settings come from `pixi.toml`, with versions
resolved in `pixi.lock`. `pyarrow`, `pyperf`, and `tomli` come from conda-forge;
BenchX is pinned to commit `488125c` of
[PR #118](https://github.com/benchx-dev/benchx/pull/118) to test its comparison
output improvements. Pixi installs it from Git. `asv_runner` is still required by
SciPy's `benchmarks/benchmarks/common.py`. No separate pip installation is needed.
The URI/date-time format validators are explicit conda dependencies because
Pixi does not activate `jsonschema[format-nongpl]` for its conda package.

## Run one existing benchmark

From the repository root, run a quick smoke test of a 20-by-20 linear solve:

```bash
pixi run bench --case "linalg.Bench.time_solve(20, 'contig', 'scipy')" --quick
```

`--case` takes a literal benchmark name, so no regular-expression escaping is
needed. The parameters select just `(20, 'contig', 'scipy')`. Repeat `--case`
to select additional cases. Omit the parameters to run every combination:

```bash
pixi run bench --case linalg.Bench.time_solve --quick
```

For broader searches, `-t linalg` selects names containing `linalg`. The `-t`
option still accepts regular expressions; repeated selectors are ORed.

The task first builds the default configuration into `build`/`build-install`,
then verifies the imported SciPy path and revision. Remove `--quick` for normal
measurements. Use `--no-build` to reuse a current installation:

```bash
pixi run bench --no-build --case "linalg.Bench.time_solve(20, 'contig', 'scipy')"
pixi run bench --help
pixi run bench-results
```

`--quick` uses one process, one value, one loop, and no warmups: it tests the
workflow, not performance. `--processes`, `--values`, `--loops`, `--min-time`,
`--warmups`, and `--case-timeout` expose timing controls. Otherwise BenchX uses
the benchmark's timing attributes and its ASV-adapter defaults. BLAS and OpenMP
threads are fixed to one. `--build-dir` (or `SPIN_BUILD_DIR`) selects the current
build directory, still using the default build configuration. Comparisons also
use this directory for the starting `HEAD`.

An ordinary run includes working-tree changes when it builds. `--no-build` checks
the installed revision but cannot detect unbuilt edits within that revision.
Rebuild after editing SciPy. BenchX marks dirty source trees in its results.

## Compare two branches

Commit or stash tracked changes first, including changes in submodules. Then:

```bash
pixi run bench --compare main HEAD \
  --case "linalg.Bench.time_solve(20, 'contig', 'scipy')" --rounds 3
```

The first ref is the baseline, the second the contender. One ref means that ref
versus `HEAD`; no refs means `main` versus `HEAD`. Tags and commit hashes also
work. Both refs must resolve to different commits. The selected benchmarks and
their parameters must be unchanged between the revisions.

The command temporarily checks out each revision and updates its submodules.
The starting `HEAD` uses the current environment's normal build (`build` and
`build-install` by default). The other revision uses one reusable comparison
build per Pixi environment: `build-<envname>-benchx-compare` and its corresponding
`-install` directory. For `pixi run bench`, these are `build-bench-benchx-compare`
and `build-bench-benchx-compare-install`. Direct Spin use outside Pixi uses
`bench` as the environment name. Comparing a different branch later updates the
same comparison build instead of creating another directory for each commit.

Baseline and contender alternate for each paired round. If neither ref resolves
to the starting `HEAD`, both use the comparison directory, rebuilding it whenever
the measured revision changes; the normal build is left untouched. There are no
Git worktrees. Build settings, Spin's build command, and the Pixi environments
are captured before switching branches, so older revisions need not contain this
integration.

Each measurement uses the corresponding checkout for source provenance and its
own installed SciPy through `PYTHONPATH`. The driver checks the imported path
and revision before timing. It calls `bx bench` with a shared run key, a round,
and a unique slot, then runs `bx compare --run ... --profile revisions` on the
saved results. A direct two-target `bx compare` would read the same live source
checkout for both builds, so this driver controls the measurement loop instead.
The final comparison includes ASV-style tables for both sides and every case
(`bx compare --tables --all`), including unchanged and skipped cases.

The original branch (or detached commit) and initialized submodule branches are
restored on success, failure, and interruption. Do not edit the checkout while
a comparison runs. Unrelated untracked files are retained; a checkout collision
fails without overwriting them. If recovery is interrupted by an uncatchable
termination, `.git/benchx-checkout.json` records the original state and blocks
another comparison until you recover it and remove the file.

Add `--no-build` to repeat a comparison against the starting `HEAD` using the
existing normal and comparison installations. Both must match the requested
commits; a stale comparison build is rejected. Comparisons between two other
revisions require rebuilding and cannot use `--no-build`.
The driver still switches source revisions for provenance. At least three
paired rounds are required. BenchX reports the paired relative effect and a
noise-aware verdict; inconclusive results are valid, and smoke-test timings
should not be used to claim an improvement.

## Results and limitations

Results are saved under the ignored `benchmarks/results/benchx/` directory:

- `store.parquet`: ingested measurements for `pixi run bench-results`.
- `<run-key>/`: results and work orders, with native pyperf data and worker logs
  under `artifacts/`.
- `<run-key>/artifacts/scipy/build-*.json`: the verified SciPy import path,
  version, and revision for each measurement.
- `<run-key>/artifacts/scipy/comparison.json`: the machine-readable comparison
  report.

Use `--run-key NAME` to choose a new run name, or `--out DIR` to relocate both
results and store. Existing run directories are refused. To inspect a relocated
store or repeat a comparison directly, activate the bench environment and set
`BENCHX_HOME` to that directory before running `bx head --table` or
`bx compare --run NAME --profile revisions --baseline BASE_SHA`.

You can also re-read a comparison directly from its result files, without the
Parquet store (use the baseline's commit hash, not its branch name):

```bash
pixi run -e bench bx compare --run NAME --profile revisions \
  --baseline BASE_SHA --results benchmarks/results/benchx/NAME
```

Add `--tables --all` to this `bx compare` command for the same tables that
`spin bench --compare` includes automatically. `--tables` alone lists only
changed cases in the final table. The tables follow the usual summary.
Cases with no successful attempt on either side are marked `not-measured`, with
the summary identifying which side skipped or failed. Old results lack the declared
parameter order and display parameters alphabetically; new runs record that
order. The table's Ratio is the ratio of per-side medians, while the comparison's
effect is the mean of paired relative differences, so the two need not agree.

BenchX runs `time_*` cases; it reports and skips memory, tracking, and raw
timing benchmarks. Import failures are reported on stderr; a filter selecting
no runnable cases fails. Setup/teardown and parameterization are preserved.
For setup-heavy tiny cases, BenchX may report `setup-per-call-unbatched` because
each timed call gets fresh setup state; the setup itself is outside the timer.

The previous ASV command is available as `spin bench-asv`. Existing backend
tasks such as `pixi run bench-cpu` and `pixi run bench-torch` continue to use it.
This experiment changes the default build workflow, not those backend tasks.

The driver tests use real Git repositories, submodules, and pyperf workers with
a small Python-only fixture:

```bash
pixi run -e bench python -m pytest tools/tests/test_benchx.py
```

See also the [BenchX documentation](https://github.com/benchx-dev/benchx/blob/main/docs/benchx.md)
and its [NumPy/Spin example](https://github.com/benchx-dev/benchx_examples/tree/main/examples/numpy-spin).
