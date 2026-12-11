# CSE 4705 traffic-scene captioning

The main evaluation uses 400 BDD100K archive paths, with 80 each for pedestrians, bad weather, night, heavy traffic, and clear day. The ordered Qwen-Drive results define the reference set. Image IDs are SHA-256 hashes of relative paths. Keep repeated source filenames in their respective category folders.

## Dataset

Use the original course archive `sorted_batches.zip`. Obtain it from the project owner. Its SHA-256 checksum is `d8770125709745db20f76f6b475a1fe48b856a452b4b7e52ad818544fbbfd146`.

## Model evaluations

- In Kaggle, attach the archive as an input and run `traffic_scene_kaggle_unrestricted.ipynb` with `MODEL` set to `qwen_drive` or `internvl`. The notebook uses seed 4705. Compare the generated paths and IDs against `results/qwen_drive.jsonl`. The notebook also supports BLIP-2. The completed comparison in `results/` contains Qwen-Drive, InternVL, and GPT.
- The saved GPT captions use GPT-6 Sol through Codex subagents with low reasoning and no enforced output cap. For a repeat, use one fresh GPT-6 Sol request per reference row, in reference order, with only that image and the exact prompt recorded in the reference. The recorded run has no returned model snapshot or comparable timings. `run_gpt_sol.py` contains shared archive and reference helpers plus the earlier GPT-5.6 Sol API implementation, which was a different configuration.

## Verify and grade

Run from the repository root with Python 3 and the original archive:

```sh
python3 validate_gpt_sol.py --dataset /path/to/sorted_batches.zip \
  --reference results/qwen_drive.jsonl --output results/gpt_sol.jsonl
python3 build_grading_dashboard.py --dataset /path/to/sorted_batches.zip
```

Open the generated `grading_ready.html` in a browser. It embeds the same 30 photos for all three runs, six per category sampled with seed 4705, and the rubric for all 90 captions. Export scores as CSV from the dashboard.
