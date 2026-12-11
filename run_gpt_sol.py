"""Run the matched CSE 4705 evaluation sequentially through the Responses API."""
import argparse
import base64
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import math
import mimetypes
import os
from pathlib import Path
import platform
import tempfile
import time
import zipfile

MODEL = "gpt-5.6-sol"
PROMPT = ("Describe this traffic scene in one factual sentence. Mention important road "
          "users, traffic conditions, and visible road or weather conditions.")
METADATA = ("dataset", "image_id", "source_image_id", "group", "batch", "path")
FIELDS = set(METADATA) | {"model", "model_version", "prompt", "settings", "caption",
                          "runtime_seconds", "error"}
SETTINGS = {"reasoning_effort": "none", "image_detail": "high",
            "input_mode": "image_and_prompt", "max_output_tokens": 96}
GROUPS = dict.fromkeys(("pedestrians", "bad_weather", "night", "heavy_traffic", "clear_day"), 80)


def jsonl(path):
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                yield row
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc


def reference_rows(path):
    rows = list(jsonl(path))
    paths = {r["path"] for r in rows}
    ids = {r["image_id"] for r in rows}
    if (len(rows), len(paths), len(ids), len({r["source_image_id"] for r in rows})) != (400, 400, 400, 394):
        raise ValueError("Reference counts must be 400 records, paths and IDs, with 394 source IDs")
    if Counter(r["group"] for r in rows) != GROUPS:
        raise ValueError("Reference category counts differ from the completed experiment")
    for row in rows:
        if (set(row) != FIELDS or row["dataset"] != "BDD100K" or row["prompt"] != PROMPT
                or row["model"] != "Qwen/Qwen-Drive-1.0-4B"
                or row["image_id"] != hashlib.sha256(row["path"].encode("utf-8")).hexdigest()):
            raise ValueError(f"Reference metadata or schema mismatch for {row['path']}")
    return rows


def resolve_members(archive, rows):
    paths = {r["path"] for r in rows}
    matches = defaultdict(list)
    for member in archive.infolist():
        if member.is_dir():
            continue
        parts = member.filename.split("/")
        for start in range(len(parts)):
            suffix = "/".join(parts[start:])
            if suffix in paths:
                matches[suffix].append(member)
    invalid = sorted(p for p in paths if len(matches[p]) != 1)
    if invalid:
        raise ValueError(f"{len(invalid)} missing or ambiguous paths, first: {invalid[0]}")
    return {p: matches[p][0] for p in paths}


def image_input(archive, member):
    mime = mimetypes.guess_type(member.filename)[0]
    data = archive.read(member)
    signatures = {"image/jpeg": b"\xff\xd8\xff", "image/png": b"\x89PNG\r\n\x1a\n",
                  "image/gif": b"GIF"}
    if mime == "image/webp":
        valid = data.startswith(b"RIFF") and data[8:12] == b"WEBP"
    else:
        valid = mime in signatures and data.startswith(signatures[mime])
    if not valid:
        raise ValueError(f"Invalid or unsupported image: {member.filename}")
    return mime, data


def make_record(ref, version, caption, elapsed, error):
    return {**{key: ref[key] for key in METADATA}, "model": MODEL, "model_version": version,
            "prompt": PROMPT, "settings": {**SETTINGS, "python": platform.python_version()},
            "caption": caption, "runtime_seconds": round(elapsed, 3), "error": error}


def check_record(row, ref):
    settings = row.get("settings")
    elapsed = row.get("runtime_seconds")
    if (set(row) != FIELDS or any(row[k] != ref[k] for k in METADATA)
            or row["model"] != MODEL or row["prompt"] != PROMPT
            or not isinstance(settings, dict) or set(settings) != {*SETTINGS, "python"}
            or any(settings[k] != v for k, v in SETTINGS.items())
            or not isinstance(settings["python"], str) or not settings["python"]
            or type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0
            or any(row[k] is not None and not isinstance(row[k], str)
                   for k in ("model_version", "caption", "error"))):
        raise ValueError(f"Invalid output schema, metadata, or settings for {ref['path']}")
    if row["error"] is None and (not (row["caption"] or "").strip()
                                 or not (row["model_version"] or "").strip()):
        raise ValueError(f"Incomplete successful result for {ref['path']}")
    if row["error"] is not None and not row["error"].strip():
        raise ValueError(f"Empty error for {ref['path']}")


def atomic_text(path, chunks):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.writelines(chunks)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def infer(client, archive, member, ref):
    start = time.perf_counter()
    version = caption = None
    usage = Counter()
    stop = False
    try:
        mime, data = image_input(archive, member)
        image_url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
        for attempt in range(3):
            try:
                result = client.responses.create(
                    model=MODEL, reasoning={"effort": "none"}, max_output_tokens=96,
                    input=[{"role": "user", "content": [
                        {"type": "input_image", "image_url": image_url, "detail": "high"},
                        {"type": "input_text", "text": PROMPT}]}])
                break
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                code = getattr(exc, "code", None)
                stop = status in (400, 401, 402, 403, 404) or code in {
                    "insufficient_quota", "billing_hard_limit_reached", "model_not_found"}
                transient = (status in (408, 409, 429) or (status is not None and status >= 500)
                             or type(exc).__name__ in {"APIConnectionError", "APITimeoutError"})
                if stop or not transient or attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        version = result.model
        caption = result.output_text
        if result.usage:
            usage.update(input_tokens=result.usage.input_tokens, output_tokens=result.usage.output_tokens)
        if result.status != "completed":
            raise ValueError(f"Response status {result.status}: {result.incomplete_details or result.error}")
        if not version or not caption or not caption.strip():
            raise ValueError("Model returned no identifier or empty caption")
        error = None
    except Exception as exc:
        message = str(exc)
        secret = os.environ.get("OPENAI_API_KEY")
        if secret:
            message = message.replace(secret, "[redacted]")
        error = f"{type(exc).__name__}: {message}"
        caption = caption if caption and caption.strip() else None
    return make_record(ref, version, caption, time.perf_counter() - start, error), stop, usage


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", type=Path, default=Path.home() / "Downloads/sorted_batches.zip")
    parser.add_argument("--reference", type=Path, default=Path.home() / "Downloads/qwen_drive (1).jsonl")
    parser.add_argument("--output", type=Path, default=Path("gpt_sol.jsonl"))
    return parser


def main():
    parser = arguments(__doc__)
    parser.add_argument("--limit", type=int, default=400, help="Process the first N reference records")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.limit <= 400:
        parser.error("--limit must be between 1 and 400")
    for key in ("dataset", "reference", "output"):
        print(f"{key}: {getattr(args, key).resolve()}", flush=True)
    rows = reference_rows(args.reference)
    with zipfile.ZipFile(args.dataset) as archive:
        members = resolve_members(archive, rows)
        for ref in rows:
            image_input(archive, members[ref["path"]])
        # Exercise the same record builder and validation without creating a result.
        check_record(make_record(rows[0], None, None, 0, "Dry-run schema check"), rows[0])
        print("Preflight passed: 400 images, archive data, path hashes, prompt and schema.", flush=True)
        if args.dry_run:
            return 0
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY is not configured")
        from openai import OpenAI

        output = args.output.resolve()
        if output in {args.reference.resolve(), args.dataset.resolve()}:
            raise ValueError("Output overlaps an input")
        with output.with_name(output.name + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            refs = {r["image_id"]: r for r in rows}
            saved = {}
            if output.exists():
                for record in jsonl(output):
                    image_id = record.get("image_id")
                    if image_id in saved or image_id not in refs:
                        raise ValueError("Output contains a duplicate or unfamiliar ID")
                    check_record(record, refs[image_id])
                    saved[image_id] = record
            usage = Counter()
            client = OpenAI(max_retries=0, timeout=90)
            for index, ref in enumerate(rows[:args.limit], 1):
                image_id = ref["image_id"]
                if image_id in saved and saved[image_id]["error"] is None:
                    continue
                record, stop, tokens = infer(client, archive, members[ref["path"]], ref)
                usage.update(tokens)
                saved[image_id] = record
                atomic_text(output, (json.dumps(saved[r["image_id"]], ensure_ascii=False) + "\n"
                                     for r in rows if r["image_id"] in saved))
                print(f"{index}/{args.limit} {ref['path']}: {record['error'] or 'saved'}", flush=True)
                if stop:
                    break
            print("Reported token usage for this invocation:", dict(usage))
            return int(any(saved.get(r["image_id"], {}).get("error", "missing") is not None
                           for r in rows[:args.limit]))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, ImportError, zipfile.BadZipFile) as exc:
        raise SystemExit(str(exc))
