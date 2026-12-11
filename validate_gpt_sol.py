"""Validate the GPT results against the ordered 400-image experiment."""
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import zipfile

from run_gpt_sol import (arguments, atomic_text, image_input, jsonl,
                         reference_rows, resolve_members)

MODEL = "gpt-6-sol"
SETTINGS = {
    "reasoning_effort": "low",
    "input_mode": "image_and_prompt",
    "interface": "codex_subagent",
}
FIELDS = {
    "dataset", "image_id", "source_image_id", "group", "batch", "path",
    "model", "model_version", "prompt", "settings", "caption",
    "runtime_seconds", "error",
}


def check_subscription_record(row, ref):
    if (set(row) != FIELDS
            or any(row[k] != ref[k] for k in ("dataset", "image_id", "source_image_id",
                                               "group", "batch", "path"))
            or row["model"] != MODEL
            or row["prompt"] != ref["prompt"]
            or row["settings"] != SETTINGS
            or row["model_version"] is not None
            or not isinstance(row["caption"], str) or not row["caption"].strip()
            or row["runtime_seconds"] is not None
            or row["error"] is not None):
        raise ValueError(f"Invalid subscription output schema or metadata for {ref['path']}")


def main():
    parser = arguments(__doc__)
    parser.add_argument("--summary", type=Path, default=Path("gpt_sol_validation.json"))
    args = parser.parse_args()
    dataset, reference, output, summary_path = (
        getattr(args, key).resolve() for key in ("dataset", "reference", "output", "summary"))
    if summary_path in {dataset, reference, output}:
        parser.error("--summary overlaps an input or the model output")
    refs = reference_rows(reference)
    with zipfile.ZipFile(dataset) as archive:
        members = resolve_members(archive, refs)
        for ref in refs:
            image_input(archive, members[ref["path"]])
    by_id = {ref["image_id"]: ref for ref in refs}
    errors, failures, latencies, valid_ids = [], [], [], []
    rows = []
    if output.exists():
        try:
            rows.extend(jsonl(output))
        except ValueError as exc:
            errors.append(str(exc))
    else:
        errors.append("Results file has not been created")
    seen = set()
    for row in rows:
        image_id = row.get("image_id")
        if not isinstance(image_id, str) or image_id not in by_id or image_id in seen:
            errors.append(f"Duplicate or unknown output ID: {image_id!r}")
            continue
        seen.add(image_id)
        try:
            check_subscription_record(row, by_id[image_id])
        except ValueError as exc:
            errors.append(str(exc))
            continue
        valid_ids.append(image_id)
        if isinstance(row["runtime_seconds"], (int, float)):
            latencies.append(row["runtime_seconds"])
        if row["error"] is not None:
            failures.append({"path": row["path"], "error": row["error"]})
    if valid_ids != [ref["image_id"] for ref in refs if ref["image_id"] in set(valid_ids)]:
        errors.append("Output records are out of reference order")
    if len(valid_ids) != 400:
        errors.append(f"Expected 400 valid records, found {len(valid_ids)}")
    if failures:
        errors.append(f"{len(failures)} inference failures")
    expected = Counter(ref["group"] for ref in refs)
    summary = {
        "status": "complete" if not errors else "incomplete",
        "requested_model": MODEL,
        "returned_models": sorted({r["model"] for r in rows
                                    if r.get("model") == MODEL}),
        "dataset": str(dataset), "reference": str(reference), "output": str(output),
        "selection_seed_metadata": 4705,
        "reference_records": len(refs), "archive_matches": len(members),
        "reference_unique_source_ids": len({ref["source_image_id"] for ref in refs}),
        "reference_categories": dict(expected),
        "output_records": len(rows), "successful_captions": len(valid_ids) - len(failures),
        "failed_captions": len(failures), "failures": failures,
        "missing_or_invalid_records": len(refs) - len(valid_ids),
        "output_unique_ids": len(valid_ids),
        "output_unique_paths": len({by_id[i]["path"] for i in valid_ids}),
        "output_categories": dict(Counter(by_id[i]["group"] for i in valid_ids)),
        "total_recorded_inference_seconds": round(sum(latencies), 3),
        "average_latency_seconds": round(statistics.mean(latencies), 3) if latencies else None,
        "median_latency_seconds": round(statistics.median(latencies), 3) if latencies else None,
        "p95_latency_seconds": sorted(latencies)[math.ceil(.95 * len(latencies)) - 1] if latencies else None,
        "errors": errors,
    }
    if summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if (not isinstance(previous, dict)
                or previous.get("requested_model") not in {"gpt-5.6-sol", MODEL}):
            parser.error("Refusing to overwrite an unrelated summary file")
    atomic_text(summary_path, [json.dumps(summary, indent=2) + "\n"])
    print(json.dumps(summary, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        raise SystemExit(str(exc))
