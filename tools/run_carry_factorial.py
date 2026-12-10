"""Run native DRQN factorial continuations from existing common checkpoints."""

import argparse
import importlib.metadata
import platform
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from intelligence_dynamics.native import (  # noqa: E402
    DRQNExecutor,
    NativeCheckpoint,
    NativeLifecycle,
    execution_state,
)
from intelligence_dynamics.records import MultiscaleRun  # noqa: E402
from intelligence_dynamics.storage import digest, file_digest, loads, write_records  # noqa: E402
from intelligence_dynamics.validation import integer  # noqa: E402
from tools import run_carry_study as pilot  # noqa: E402


def measure(upstream, archive, indices, interactions):
    import jax

    integer(interactions, "interactions", minimum=1)
    run = loads((archive / "run.json").read_bytes())
    contract = run["contract"]
    if digest(contract) != run["identity"]:
        raise ValueError("archived run identity differs from its contract")
    config = contract["config"]
    if (
        not indices
        or len(set(indices)) != len(indices)
        or not set(indices) <= set(config["indices"])
    ):
        raise ValueError("select unique indices from the archived run")
    checked = pilot.verify_upstream(upstream, ROOT / "configs/carry-upstream.json", config)
    if checked != contract["upstream"]:
        raise ValueError("upstream files differ from the archived run")
    recorded_packages = {
        name.lower().replace("_", "-"): version for name, version in contract["packages"]
    }
    runtime_packages = {
        name: importlib.metadata.version(name)
        for name in (
            "jax",
            "jaxlib",
            "numpy",
            "ml-dtypes",
            "optax",
            "flax",
            "chex",
            "dm-haiku",
            "flashbax",
            "gymnax",
            "continual-foragax",
        )
    }
    if (
        platform.system() != "Linux"
        or jax.default_backend() != contract["backend"]
        or bool(jax.config.x64_enabled) != contract["jax_enable_x64"]
        or any(recorded_packages.get(k) != v for k, v in runtime_packages.items())
    ):
        raise ValueError("native model packages or JAX execution mode differ from the archived run")
    sys.path.insert(0, str(upstream / "src"))
    from experiment.ExperimentModel import load
    from ml_instrumentation.Collector import Collector
    from ml_instrumentation.Sampler import Ignore
    from problems.registry import getProblem

    experiment = load(str(upstream / config["experiment"]))
    boundary = config["boundary"]
    sources = {
        p.relative_to(ROOT).as_posix(): file_digest(p)
        for p in sorted((ROOT / "src/intelligence_dynamics").rglob("*.py"))
    }
    study = digest(
        {
            "original_run": run["identity"],
            "interactions": interactions,
            "runtime": {
                "python": sys.version,
                "platform": platform.platform(),
                "packages": runtime_packages,
            },
            "runner": file_digest(__file__),
            "pilot_reader": file_digest(pilot.__file__),
            "sources": sources,
        }
    )
    for index in indices:
        collector = Collector(config={}, default=Ignore())
        collector.set_experiment_id(index)
        problem = getProblem(experiment.problem)(experiment, index, collector)
        stage = archive / f"index-{index}" / f"common-{boundary:09d}"
        record = loads((stage / "stage.json").read_bytes())
        if (record["phase"], record["step"]) != ("common", boundary):
            raise ValueError("expected the common branch point")
        manifest = stage / "native" / "manifest.json"
        manifest_bytes = manifest.read_bytes()
        state, traces, meta = pilot.load_stage(stage, config, run["identity"])
        if manifest.read_bytes() != manifest_bytes:
            raise ValueError("common checkpoint manifest changed during loading")
        payload_sha256 = loads(manifest_bytes)["payload_sha256"]
        if (meta["index"], meta["seed"]) != (index, problem.seed):
            raise ValueError("common checkpoint belongs to a different seed")
        common = NativeCheckpoint(execution_state(state), tuple(traces["rewards"].tolist()))
        unit = MultiscaleRun(
            f"{study}-{index}",
            study,
            str(index),
            "engineered_adaptive_system",
            "native_rl",
            "DRQN",
            config["experiment"],
            problem.seed,
        )
        lifecycle = NativeLifecycle(DRQNExecutor(problem.getAgent(), problem.getEnvironment()))
        _, *measurements = lifecycle.carry_factorial(
            common, unit, boundary=boundary, interactions=interactions
        )
        yield unit
        for measurement in measurements:
            yield replace(measurement, history_sha256=payload_sha256)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--indices", required=True, type=int, nargs="+")
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if any(
        args.output.resolve().is_relative_to(p.resolve())
        for p in (ROOT, args.archive, args.upstream)
    ):
        parser.error("write the derived stream outside the sources and archive")
    write_records(
        args.output,
        measure(args.upstream.resolve(), args.archive.resolve(), args.indices, args.steps),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
