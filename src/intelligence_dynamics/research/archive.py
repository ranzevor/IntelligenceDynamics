"""Read completed native carry studies through the recorded stage and trace identities."""

import hashlib
import re
from pathlib import Path
from zipfile import BadZipFile

from ..records import MultiscaleRun, ScaleMeasurement
from ..storage import digest, file_digest, loads
from ..validation import integer
from .carry import TRACE_FIELDS, summarize_carry_pair
from .confirmation import confirm_carry_effects


def _stage(directory, phase, step, identity):
    import numpy as np

    root = directory / f"{phase}-{step:09d}"
    stage = loads((root / "stage.json").read_bytes())
    if (stage["run_identity"], stage["phase"], stage["step"]) != (identity, phase, step):
        raise ValueError("archived stage has the wrong run, phase or boundary")
    path = root / "traces.npz"
    if file_digest(path) != stage["traces_file_sha256"]:
        raise ValueError("archived NPZ file digest differs")
    try:
        with np.load(path, allow_pickle=False) as data:
            if sorted(data.files) != sorted(TRACE_FIELDS):
                raise ValueError("archive requires five unique typed traces")
            traces = {key: data[key] for key in TRACE_FIELDS}
    except BadZipFile as exc:
        raise ValueError("invalid archived NPZ") from exc
    for key, values in traces.items():
        expected = {
            "dtype": str(values.dtype),
            "shape": [step],
            "sha256": hashlib.sha256(values.tobytes()).hexdigest(),
        }
        if (
            values.shape != (step,)
            or values.dtype != ("int32" if key == "biome_id" else "float16")
            or stage["traces"][key] != expected
        ):
            raise ValueError("archived trace shape, dtype or identity differs")
    return stage["metadata"], traces


def archived_carry_records(directory):
    """Derive two observed continue-learning arms per unit without decoding checkpoints."""
    root = Path(directory)
    run = loads((root / "run.json").read_bytes())
    contract, identity = run["contract"], run["identity"]
    summary = loads((root / "summary.json").read_bytes())
    if digest(contract) != identity or summary["run_identity"] != identity:
        raise ValueError("run contract identity differs from the completed summary")
    config = contract["config"]
    boundary = integer(config["boundary"], "boundary", minimum=1)
    endpoint = integer(config["endpoint"], "endpoint", minimum=boundary + 1)
    indices = config["indices"]
    if (
        not indices
        or len(set(indices)) != len(indices)
        or [r["index"] for r in summary["indices"]] != indices
    ):
        raise ValueError("archive requires every configured index once in order")
    results, records = [], []
    for index, root_row in zip(indices, summary["indices"]):
        integer(index, "index")
        unit = root / f"index-{index}"
        row = loads((unit / "summary.json").read_bytes())
        common, history = _stage(unit, "common", boundary, identity)
        if (row["index"], row["seed"], row["run_identity"], row["boundary"], row["endpoint"]) != (
            index,
            common["seed"],
            identity,
            boundary,
            endpoint,
        ) or common["index"] != index:
            raise ValueError("archived unit identity or boundary differs")
        manifest = loads(
            (unit / f"common-{boundary:09d}" / "native" / "manifest.json").read_bytes()
        )
        if manifest["format"] != "native-checkpoint-v1" or not all(
            isinstance(manifest.get(k), str) and re.fullmatch(r"[0-9a-f]{64}", manifest[k])
            for k in ("payload_sha256", "checkpoint_sha256")
        ):
            raise ValueError("invalid native checkpoint manifest")
        arms, sources = {}, []
        for phase in ("continued", "reset"):
            meta, traces = _stage(unit, phase, endpoint, identity)
            allowed = [[], [["agent_state", "carry"]]] if phase == "reset" else [[]]
            if (
                meta["boundary"] != boundary
                or meta["common_payload_sha256"] != manifest["payload_sha256"]
                or meta["intervention_paths"] not in allowed
            ):
                raise ValueError("archived arm intervention or common checkpoint differs")
            if any(a.tobytes() != traces[k][:boundary].tobytes() for k, a in history.items()):
                raise ValueError("archived arm differs from the common prehistory")
            sources.append(meta["common_state_sha256"])
            arms[phase] = traces
        if (
            not isinstance(sources[0], str)
            or not re.fullmatch(r"[0-9a-f]{64}", sources[0])
            or sources[0] != sources[1]
        ):
            raise ValueError("archived arms started from different native states")
        pair = summarize_carry_pair(
            arms["continued"], arms["reset"], boundary=boundary, endpoint=endpoint
        )
        if any(row[k] != v or root_row[k] != v for k, v in pair.items()) or any(
            root_row[k] != row[k] for k in ("index", "seed", "run_identity")
        ):
            raise ValueError("archived summary differs from observed traces")
        results.append(row)
        metadata = MultiscaleRun(
            f"{identity}-{index}",
            identity,
            str(index),
            "engineered_adaptive_system",
            "native_rl",
            "DRQN",
            config["experiment"],
            row["seed"],
        )
        records.append(metadata)
        for phase, carry in (("continued", "retain"), ("reset", "reset")):
            records.append(
                ScaleMeasurement(
                    metadata.run_id,
                    "real_time_control",
                    "interaction",
                    boundary,
                    endpoint,
                    "mean_reward",
                    "reward/interaction",
                    {"carry": carry, "learning": "continue"},
                    pair[phase]["post_boundary_mean_reward"],
                    boundary,
                    manifest["checkpoint_sha256"],
                )
            )
    inference = confirm_carry_effects(results, indices=indices)
    required = (
        inference
        if "execution_profile" in contract
        else {"mean_paired_reward_effect": inference["mean_paired_reward_effect"]}
    )
    if any(summary[k] != v for k, v in required.items()) or summary[
        "scientific_interactions"
    ] != len(indices) * (boundary + 2 * (endpoint - boundary)):
        raise ValueError("archived aggregate differs from its independent units")
    return records
