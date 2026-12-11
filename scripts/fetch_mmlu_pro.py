"""Download TIGER-Lab/MMLU-Pro (MIT licence, per its dataset card) to data/ as JSONL.

  pip install -e ".[data]" && python scripts/fetch_mmlu_pro.py

Network, but no API quota. Records the exact dataset revision for reproducibility.
"""
import json, pathlib

from datasets import load_dataset
from huggingface_hub import HfApi

REPO = "TIGER-Lab/MMLU-Pro"
OUT = pathlib.Path(__file__).resolve().parents[1] / "data"


def main():
    sha = HfApi().dataset_info(REPO).sha
    ds = load_dataset(REPO, split="test", revision=sha)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "mmlu_pro_test.jsonl", "w") as f:
        for rec in ds:
            f.write(json.dumps({k: rec[k] for k in ("question_id", "question", "options",
                                                     "answer_index", "category", "src")}) + "\n")
    (OUT / "SOURCE.txt").write_text(
        f"{REPO} test split, revision {sha}, {len(ds)} questions.\n"
        "Licence: MIT (dataset card). Sub-sources (original MMLU, STEM websites, TheoremQA,\n"
        "SciBench) may carry their own terms; see the MMLU-Pro paper, arXiv 2406.01574.\n")
    print(f"{len(ds)} questions at revision {sha} -> {OUT}")


if __name__ == "__main__":
    main()
