"""Run the SDAR OpenCompass evaluators on the measured pilot subset."""

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path

from human_eval.data import read_problems
from human_eval.execution import check_correctness
from mmengine.config import Config


def postprocess(config, value):
    if config is None:
        return value
    args = dict(config)
    return args.pop("type")(value, **args)


def evaluate(cfg, pairs, code_problems):
    e = cfg["eval_cfg"]
    predictions = [postprocess(e.get("pred_postprocessor"), request["text"]) for item, request in pairs]
    references = [postprocess(e.get("dataset_postprocessor"), copy.deepcopy(item["reference"]))
                  for item, _ in pairs]
    origin = [item["source_prompt"] for item, _ in pairs]
    kwargs = dict(e["evaluator"])
    evaluator = kwargs.pop("type")(**kwargs)
    name = cfg["abbr"]
    if name == "openai_humaneval":
        # The full official wrapper requires all 164 prompts. Use its pinned
        # test cases, postprocessor, executor and timeout on these four.
        details = [check_correctness(code_problems[task_id], completion, 3.0)
                   for task_id, completion in zip(references, predictions, strict=True)]
        return {"correct": [bool(d["passed"]) for d in details], "details": details}
    if name.startswith("mathbench-") and "single_choice" in name:
        assert len(pairs) == 4
        result = evaluator.score(predictions, references)
        assert result["perf_4"] in (0.0, 100.0)
        # The result is one circular group, represented by all four request IDs.
        return {"correct": [result["perf_4"] == 100.0] * 4, "group_metric": result}
    if name == "math_prm800k_500" or name.startswith("mathbench-"):
        scores = [evaluator.score([p], [r]) for p, r in zip(predictions, references, strict=True)]
        return {"correct": [x["accuracy"] == 100.0 for x in scores], "details": scores}
    if name.startswith("lukaemon_mmlu_") or name == "IFEval":
        result = evaluator.score(predictions, references, origin_prompt=origin)
    else:
        result = evaluator.score(predictions, references)
    details = result["details"]
    if isinstance(details, dict):
        details = [details[str(i)] for i in range(len(pairs))]
    assert len(details) == len(pairs)
    return {"correct": [bool(d["is_correct"] if "is_correct" in d else d["correct"]) for d in details],
            "details": details}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text())
    cases = {item["item_id"]: item for item in manifest["items"]}
    configs = Config.fromfile(str(Path.home() / "sdar/project/eval_sdar30b_lmdeploy_baseline_draft.py"))
    configs = {cfg["abbr"]: cfg for cfg in configs.datasets}
    code = read_problems()
    for mode in ("ar", "redhat-1", "redhat-2", "redhat-3"):
        directory = args.run / mode
        with (directory / "requests.jsonl").open() as stream:
            predictions = [json.loads(line) for line in stream]
        assert len(predictions) == 25
        groups = defaultdict(list)
        scores, detail = {}, {}
        for request in predictions:
            item = cases[request["item_id"]]
            groups[item["dataset_abbr"]].append((item, request))
        for name, pairs in groups.items():
            result = evaluate(configs[name], pairs, code)
            for (item, _), correct in zip(pairs, result.pop("correct"), strict=True):
                scores[item["item_id"]] = correct
            detail[name] = {"item_ids": [item["item_id"] for item, _ in pairs], **result}
            print(mode, name, sum(scores[item["item_id"]] for item, _ in pairs), len(pairs), flush=True)
        (directory / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
        (directory / "scores-details.json").write_text(
            json.dumps(detail, indent=2, ensure_ascii=False, default=str) + "\n"
        )


if __name__ == "__main__":
    main()
