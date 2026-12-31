"""Audit coverage and score pilot or full outputs with the locked evaluators."""

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from human_eval.data import read_problems
from mmengine.config import Config, ConfigDict
from opencompass.tasks import OpenICLEvalTask
from opencompass.utils import get_infer_output_path

from pilot_evaluator import evaluate


METRICS = {
    "humaneval": "humaneval_pass@1", "mbpp": "score", "gsm8k": "accuracy",
    "math500": "accuracy", "ifeval": "Prompt-level-strict-accuracy", "mmlu": "accuracy",
}
REFERENCE = dict(humaneval=87.2, mbpp=71.6, gsm8k=91.4, math500=77.8, ifeval=60.6, mmlu=82.8)


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as file:
        return [json.loads(line) for line in file]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    temp.replace(path)


def score_sample(items, predictions, datasets, destination):
    groups = defaultdict(list)
    for output in predictions:
        item = items[output["item_id"]]
        groups[item["dataset_abbr"]].append((item, output))
    assert {item["benchmark"] for pairs in groups.values() for item, _ in pairs} == set(METRICS)
    code_problems = read_problems()
    result = {abbr: evaluate(datasets[abbr], pairs, code_problems) for abbr, pairs in groups.items()}
    save(destination, result)


def preflight(reference, config):
    manifest = load(reference / "manifest.json")
    previous_items = {item["item_id"]: item for item in manifest["items"]}
    chosen = {}
    for gpu in (0, 1):
        for output in rows(reference / f"pilot-gpu{gpu}" / "requests.jsonl"):
            bench = previous_items[output["item_id"]]["benchmark"]
            if bench in METRICS:
                chosen.setdefault(bench, output)
    score_sample(previous_items, chosen.values(), config, Path("scorer-preflight.json"))
    print("All six locked evaluators ran on archived predictions", flush=True)


def repeated_suffix(ids):
    for period in range(1, min(64, len(ids) // 4) + 1):
        length = period
        while length < len(ids) and ids[-length - 1] == ids[-length - 1 + period]:
            length += 1
        if length >= max(64, 4 * period):
            return {"period_tokens": period, "suffix_tokens": length}
    return None


def evaluate_run(run, config, mode):
    frozen = load(run / "frozen.json")
    manifest_file = run / "manifest.json"
    assert hashlib.sha256(manifest_file.read_bytes()).hexdigest() == frozen["manifest_sha256"]
    manifest = load(manifest_file)
    items = {item["item_id"]: item for item in manifest["items"]}
    outputs = {}
    counts = {}
    assert mode == "full"
    for gpu in range(frozen["workers"]):
        directory = run / f"gpu{gpu}"
        metadata = load(directory / "metadata.json")
        assert metadata["sampling"] == manifest["sampling"] and metadata["backend"] == "pinned"
        predictions, audit = (rows(directory / name) for name in ("requests.jsonl", "scheduler-audit.jsonl"))
        assert metadata["routing"] == frozen["routing"]
        counts[f"gpu{gpu}"] = len(predictions)
        for row, evidence in zip(predictions, audit, strict=True):
            key = row["item_id"]
            assert key not in outputs and key == evidence["item_id"] and row["rid"] == evidence["rid"]
            assert len(items[key]["input_ids"]) == row["input_tokens"] == evidence["input_tokens"]
            assert evidence["block_size"] == 4 and evidence["threshold"] == 0.85
            assert evidence["expert_slots"] == 32 and evidence["fused_commit"]
            outputs[key] = row
    dataset_cfgs = {dataset["abbr"]: dataset for dataset in config.datasets}

    assert outputs.keys() == items.keys()
    abbr = "sdar-b4-cw2-lam010-th085-dsw-pinned-32"
    model = ConfigDict(config.models[0])
    model.abbr = abbr
    buckets = defaultdict(list)
    predictions = defaultdict(dict)
    for key, item in items.items():
        output = outputs[key]
        name = item["dataset_abbr"]
        buckets[item["benchmark"]].append((name, output))
        predictions[name][str(item["test_index"])] = {
            "origin_prompt": item["source_prompt"], "prediction": output["text"], "gold": item["reference"],
        }
    datasets = [dataset_cfgs[name] for name in predictions]
    assert len(datasets) == 2
    for cfg in datasets:
        path = get_infer_output_path(model, cfg, str(run / "predictions"))
        save(Path(path), predictions[cfg["abbr"]])
    task = OpenICLEvalTask(ConfigDict(
        models=[model], datasets=[datasets], work_dir=str(run), eval=config.eval,
    ))
    task.run()
    anomalies = {}
    for key, row in outputs.items():
        reason, ids = row["finish_reason"], row["output_ids"]
        body = ids[:-1] if ids and ids[-1] == reason.get("matched") else ids
        repeated = repeated_suffix(body)
        if reason["type"] == "length" or repeated:
            anomalies[key] = {"benchmark": items[key]["benchmark"], "tokens": len(ids),
                              "finish_reason": reason, "repeated_suffix": repeated}
    save(run / "generation-anomalies.json", anomalies)
    results = {}
    for bench, group in buckets.items():
        scores = {}
        for name in sorted({name for name, _ in group}):
            cfg = dataset_cfgs[name]
            score = load(Path(get_infer_output_path(model, cfg, str(run / "results"))))
            scores[name] = score[METRICS[bench]]
        assert len(scores) == (57 if bench == "mmlu" else 1)
        value = mean(scores.values())
        results[bench] = {
            "requests": len(group), "score": value, "metric": "subject_macro_accuracy" if bench == "mmlu" else METRICS[bench],
            "reference_sdar_b4": REFERENCE[bench], "difference_pp": value - REFERENCE[bench],
            "length_stops": sum(row["finish_reason"]["type"] == "length" for _, row in group),
            "dataset_scores": scores,
        }
    save(run / "summary.json", {
        "results": results, "total": len(outputs), "workers": counts,
        "manifest_sha256": frozen["manifest_sha256"], "checkpoint_commit": frozen["checkpoint_commit"],
    })


def main():
    mode, root, config_path = sys.argv[1:]
    config = Config.fromfile(config_path)
    root = Path(root)
    if mode == "preflight":
        preflight(root, {dataset["abbr"]: dataset for dataset in config.datasets})
    else:
        frozen = load(root / "frozen.json")
        assert hashlib.sha256(Path(config_path).read_bytes()).hexdigest() == frozen["config_sha256"]
        evaluate_run(root, config, mode)


if __name__ == "__main__":
    main()
