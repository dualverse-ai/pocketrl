"""Prepare paper rows from the reference MATH and Thinker JSON files."""

from collections import Counter
from importlib.resources import files
import json
from pathlib import Path

from .data import PAPER_SETS


SPLITS = ("math500", "aime24", "aime25", "amc23", "minerva_math", "olympiadbench")
SIZES = (500, 30, 30, 40, 272, 675)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_paper_data(math_train, panels, output):
    source = _read(Path(math_train))
    panel_root = Path(panels)
    destination = Path(output)
    holdout = set(json.loads(files("pocketrl").joinpath("recipes", "math_holdout_ids.json").read_text()))
    evaluations = []
    for split, name, size in zip(SPLITS, PAPER_SETS, SIZES, strict=True):
        panel = _read(panel_root / f"{split}.json")
        if len(panel) != size:
            raise ValueError(f"{name} needs {size} rows, found {len(panel)}")
        for row in panel:
            prompt = row["problem"] if "problem" in row else row["prompt"][0]["value"]
            answer = row["answer"] if "answer" in row else row["final_answer"]
            evaluations.append({"prompt": prompt, "answer": answer, "dataset": name})
    excluded = {row["prompt"] for row in evaluations if row["dataset"] == "MATH-500"}
    rows = [
        {"prompt": row["problem"], "answer": row["answer"]}
        for row in source
        if row["level"] in {"Level 3", "Level 4", "Level 5"}
        and str(row["unique_id"]).split("/")[-1].removesuffix(".json") not in holdout
        and row["problem"] not in excluded
    ]
    if len(rows) != 8552:
        raise ValueError(f"Expected 8,552 original training rows after filtering, found {len(rows)}")
    destination.mkdir(parents=True, exist_ok=True)
    for name, records in (("paper-train", rows), ("paper-eval", evaluations)):
        with (destination / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"train": len(rows), "eval": dict(Counter(row["dataset"] for row in evaluations))}


_RAW = "https://raw.githubusercontent.com/"
_THINKER = _RAW + "stephen-chung-mh/thinker-task/a30d48a2f486243bdc24b2ede6032713506f047e/data/eval_data/"
# Pinned public sources and their SHA-256 digests.
SOURCES = {
    "math_train.json": (_RAW + "rasbt/math_full_minus_math500/1636438eae81f1a7179de613f1c4aa52782b3a18/"
                        "math_full_minus_math500.json",
                        "25677d1623060e59c23dde70ec570fe9f3f1cc9bdead787e1fa592018fb54a94"),
    "panels/math500.json": (_RAW + "rasbt/reasoning-from-scratch/a788466dc85cfe8617b6c0b809ed4ab9084485de/"
                            "ch03/01_main-chapter-code/math500_test.json",
                            "a9eccff7e25ecaf3952614e5b92fe081b4f0549c68ae6a387b96e131df9ddf41"),
    "panels/aime24.json": (_THINKER + "aime24.json", "ef02255e61539115f6274a0765ff10076df416db5f90d41500d472cb5184e560"),
    "panels/aime25.json": (_THINKER + "aime25.json", "122a9f857fe5b8dbc4a557c9fdebe7d605f962967457800fa533870ea955667e"),
    "panels/amc23.json": (_THINKER + "amc23.json", "c8d6a28195823aa573a291f43c6c28f361b6c74971be5bd71409f52bc94cead3"),
    "panels/minerva_math.json": (_THINKER + "minerva_math.json",
                                 "103035424ee8438d47831db831afe7885a7e18dc3b8cc2e229d86afa1649c8b9"),
    "panels/olympiadbench.json": (_THINKER + "olympiadbench.json",
                                  "943e29af5ab58b476f6f06cb04ef8da13890b8f7c0acc00aa3264bacf980ec43"),
}


def download_paper_data(output):
    """Download the pinned sources, check their digests, and write the paper JSONL files to output."""
    import hashlib
    import tempfile
    import urllib.request

    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as scratch:
        root = Path(scratch)
        for name, (url, digest) in SOURCES.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(url, timeout=120) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError(f"Unexpected contents for {url}")
            path.write_bytes(payload)
        staged = root / "out"
        summary = prepare_paper_data(root / "math_train.json", root / "panels", staged)
        for name in ("paper-train.jsonl", "paper-eval.jsonl"):
            (staged / name).replace(destination / name)
    return summary
