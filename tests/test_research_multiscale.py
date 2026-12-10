import hashlib
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from intelligence_dynamics.adapters import dal_generation_measurements
from intelligence_dynamics.cli import main, validate_stream
from intelligence_dynamics.records import MultiscaleRun, ScaleMeasurement, from_object, to_object
from intelligence_dynamics.research.archive import archived_carry_records
from intelligence_dynamics.research.carry import TRACE_FIELDS, summarize_carry_pair
from intelligence_dynamics.research.multiscale import compare_measurements, factorial_effects
from intelligence_dynamics.storage import digest, file_digest, write_json, write_records
from tests.test_native_lifecycle import make_lifecycle


def run_for(seed):
    return MultiscaleRun(
        f"run-{seed}",
        "study",
        str(seed),
        "engineered_adaptive_system",
        "native_rl",
        "DRQN",
        "Foragax",
        seed,
    )


def arm(carry, learning):
    return {"carry": carry, "learning": learning}


class MultiscaleTests(unittest.TestCase):
    def setUp(self):
        self.records = []
        for seed in (1, 2):
            run = run_for(seed)
            self.records.append(run)
            for carry, learning, value in (
                ("retain", "freeze", 2),
                ("reset", "freeze", 3),
                ("retain", "continue", 4),
                ("reset", "continue", 7),
            ):
                self.records.append(
                    ScaleMeasurement(
                        run.run_id,
                        "real_time_control",
                        "interaction",
                        4,
                        8,
                        "mean_reward",
                        "reward/interaction",
                        arm(carry, learning),
                        value * seed,
                        boundary=4,
                        history_sha256=str(seed) * 64,
                    )
                )

    def compare(self, records):
        return compare_measurements(
            records,
            metric="mean_reward",
            units=["1", "2"],
            control=arm("retain", "freeze"),
            treatment=arm("reset", "freeze"),
        )

    def test_four_cells_and_exact_direction(self):
        self.assertEqual(validate_stream(self.records)["runs"], 2)
        self.assertEqual([from_object(to_object(r)) for r in self.records], self.records)
        direct = self.compare(self.records)
        self.assertEqual(direct["mean_effect"], 1.5)
        self.assertEqual(direct["one_sided_sign_test"]["p_value"], 0.25)
        result = factorial_effects(self.records, units=["1", "2"])
        self.assertEqual(result["reset_under_freeze"]["mean_effect"], 1.5)
        self.assertEqual(result["reset_under_continue"]["mean_effect"], 4.5)
        self.assertEqual(result["interaction"]["mean_effect"], 3.0)

    def test_pair_refuses_wrong_history_scale_window_missing_and_duplicates(self):
        for change in (
            dict(history_sha256="a" * 64),
            dict(boundary=3),
            dict(stop=9),
            dict(value=None),
            dict(unit="return"),
            dict(mechanism_scale="individual_learning"),
            dict(mechanism_scale="intergenerational_evolution", clock="generation"),
        ):
            rows = list(self.records)
            rows[2] = replace(rows[2], **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.compare(rows)
        for rows in (self.records[:-4], self.records + [self.records[1]]):
            with self.assertRaises(ValueError):
                self.compare(rows)
        with self.assertRaises(ValueError):
            replace(self.records[1], mechanism_scale="intergenerational_evolution")
        with self.assertRaises(ValueError):
            factorial_effects(self.records[:-1], units=["1", "2"])

    def test_native_checkpoint_to_four_measured_arms(self):
        lifecycle, agent, _ = make_lifecycle()
        common = lifecycle.run(lifecycle.start(seed=3), interactions=3)
        identity = common.sha256
        rows = lifecycle.carry_factorial(common, run_for(3), boundary=3, interactions=4)
        self.assertEqual(len(rows), 9)
        self.assertEqual(common.sha256, identity)
        updates = {
            (r.condition["carry"], r.condition["learning"]): r.value
            for r in rows[1:]
            if r.metric == "learning_updates"
        }
        self.assertEqual(
            updates,
            {
                ("retain", "freeze"): 0,
                ("reset", "freeze"): 0,
                ("retain", "continue"): 2,
                ("reset", "continue"): 2,
            },
        )
        self.assertIn("optimizer.update", agent.calls)
        self.assertEqual(factorial_effects(rows, units=["3"])["interaction"]["sample_count"], 1)
        with self.assertRaises(ValueError):
            lifecycle.carry_factorial(common, run_for(3), boundary=2, interactions=4)

    def test_generation_clock_and_unpaired_biological_observation(self):
        lineage = MultiscaleRun(
            "line",
            "selection",
            "founder",
            "engineered_adaptive_system",
            "digital_evolution",
            "DAL",
            "navigation",
            7,
        )
        rows = list(
            dal_generation_measurements(
                ["3,7,1,1,1,1,0.3,1,0.5,None,None"], lineage, condition={"selection": "variable"}
            )
        )
        self.assertEqual(
            (rows[0].start, rows[0].stop, rows[0].clock, rows[0].value), (3, 4, "generation", 7.0)
        )
        animal = MultiscaleRun(
            "animal",
            "observation",
            "subject",
            "natural_living_system",
            "biological_observation",
            "individual",
            "arena",
        )
        observation = ScaleMeasurement(
            "animal",
            "real_time_control",
            "time_tick",
            0,
            1,
            "latency",
            "ms",
            {"cue": "present"},
            None,
        )
        self.assertEqual(validate_stream([animal, observation])["records"], 2)
        with self.assertRaises(ValueError):
            replace(animal, evidence_role="native_rl")

    def test_cli_stream_and_explicit_factorial_endpoint(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "arms.jsonl"
            write_records(path, self.records)
            original = path.read_bytes()
            for argv in (
                ["validate", str(path)],
                ["summarize", str(path)],
                ["carry-factorial", str(path), "--units", "1", "2"],
                [
                    "compare-scale",
                    str(path),
                    "--units",
                    "1",
                    "2",
                    "--metric",
                    "mean_reward",
                    "--control",
                    json.dumps(arm("retain", "continue")),
                    "--treatment",
                    json.dumps(arm("reset", "continue")),
                ],
            ):
                out = StringIO()
                with redirect_stdout(out):
                    self.assertEqual(main(argv), 0)
                self.assertIsInstance(json.loads(out.getvalue()), dict)
            self.assertEqual(path.read_bytes(), original)

    def test_archived_pair_and_bad_stage(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is required for NPZ")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {"indices": [1], "boundary": 2, "endpoint": 4, "experiment": "fixture"}
            contract = {"config": config}
            identity = digest(contract)
            write_json(root / "run.json", {"contract": contract, "identity": identity})
            unit = root / "index-1"
            unit.mkdir()
            arms = {}
            for phase, n in (("common", 2), ("continued", 4), ("reset", 4)):
                stage = unit / f"{phase}-{n:09d}"
                stage.mkdir()
                traces = {
                    k: np.zeros(n, dtype="int32" if k == "biome_id" else "float16")
                    for k in TRACE_FIELDS
                }
                if phase == "reset":
                    traces["rewards"][2:] = 2
                arms[phase] = traces
                np.savez(stage / "traces.npz", **traces)
                meta = {
                    "index": 1,
                    "seed": 7,
                    "boundary": 2,
                    "common_payload_sha256": "b" * 64,
                    "common_state_sha256": "a" * 64,
                    "intervention_paths": [["agent_state", "carry"]] if phase == "reset" else [],
                }
                ids = {
                    k: {
                        "dtype": str(v.dtype),
                        "shape": [n],
                        "sha256": hashlib.sha256(v.tobytes()).hexdigest(),
                    }
                    for k, v in traces.items()
                }
                write_json(
                    stage / "stage.json",
                    {
                        "metadata": meta,
                        "phase": phase,
                        "step": n,
                        "run_identity": identity,
                        "traces": ids,
                        "traces_file_sha256": file_digest(stage / "traces.npz"),
                    },
                )
            native = unit / "common-000000002/native"
            native.mkdir()
            write_json(
                native / "manifest.json",
                {
                    "format": "native-checkpoint-v1",
                    "codec": "local-pickle5-zlib6",
                    "bytes": 100,
                    "checkpoint_sha256": "a" * 64,
                    "payload_sha256": "b" * 64,
                },
            )
            summary = summarize_carry_pair(arms["continued"], arms["reset"], boundary=2, endpoint=4)
            summary.update(index=1, seed=7, run_identity=identity)
            write_json(unit / "summary.json", summary)
            write_json(
                root / "summary.json",
                {
                    "run_identity": identity,
                    "indices": [summary],
                    "mean_paired_reward_effect": 2.0,
                    "scientific_interactions": 6,
                },
            )
            before = {p: file_digest(p) for p in root.rglob("*") if p.is_file()}
            rows = archived_carry_records(root)
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[2].value - rows[1].value, 2.0)
            with self.assertRaises(ValueError):
                factorial_effects(rows, units=["1"])
            self.assertEqual(before, {p: file_digest(p) for p in root.rglob("*") if p.is_file()})
            path = unit / "reset-000000004/stage.json"
            corrupted = json.loads(path.read_bytes())
            corrupted["metadata"]["boundary"] = 1
            write_json(path, corrupted, overwrite=True)
            with self.assertRaisesRegex(ValueError, "checkpoint|boundary"):
                archived_carry_records(root)
