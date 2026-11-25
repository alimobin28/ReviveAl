"""User-study tooling: build blind, shuffled ranking material and tabulate the responses.

Build:      python -m src.eval.user_study build --methods input pix2pix ours_full ... --n-photos 20 --participants 15
Tabulate:   python -m src.eval.user_study tabulate

build writes outputs/user_study/:
  photo_<id>/<label>.png     the outputs of all methods under anonymous labels (label order shuffled per photo)
  key.json                   PRIVATE label -> method map, do not show participants
  responses_template.csv     one row per (participant, photo); participants fill `ranking` with the labels
                             best to worst, e.g. "C,A,D,B" (one criterion: overall restoration quality)
tabulate reads responses.csv (same columns) and prints top-k percentages per method (paper Table 2 format)
and the mean rank. The proposal asks for 3 criteria (defect removal, detail, naturalness): use one
responses file per criterion, `--responses <file>`.
"""
import argparse
import csv
import json
import logging
import random
import shutil
from collections import defaultdict
from pathlib import Path

from src.logging_config import log_startup, setup_logging
from src.utils import ROOT, load_config

logger = logging.getLogger(__name__)

OUT = ROOT / "outputs" / "user_study"


def build(methods, n_photos, participants, seed):
    cfg = load_config()
    rng = random.Random(seed)
    out = ROOT / cfg["paths"]["outputs"]
    ids = sorted(p.stem for p in (out / methods[0] / "real").glob("*.png"))
    for m in methods:
        ids = [i for i in ids if (out / m / "real" / f"{i}.png").exists()]
    if len(ids) < n_photos:
        logger.warning("Only %d photos have outputs for all %d methods (requested %d)", len(ids), len(methods), n_photos)
    photos = sorted(rng.sample(ids, min(n_photos, len(ids))))
    key = {}
    if OUT.exists():
        logger.warning("Replacing the existing user-study folder %s (previous key and responses template are deleted)", OUT)
        shutil.rmtree(OUT)
    for pid in photos:
        labels = [chr(65 + i) for i in range(len(methods))]
        order = methods[:]
        rng.shuffle(order)
        key[pid] = dict(zip(labels, order))
        (OUT / f"photo_{pid}").mkdir(parents=True)
        for lab, m in key[pid].items():
            shutil.copy(out / m / "real" / f"{pid}.png", OUT / f"photo_{pid}" / f"{lab}.png")
    (OUT / "key.json").write_text(json.dumps(key, indent=1))
    with open(OUT / "responses_template.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["participant", "photo", "ranking"])
        for p in range(1, participants + 1):
            for pid in photos:
                w.writerow([f"P{p}", pid, ""])
    logger.info("%d photos, %d methods, %d participants -> %s", len(photos), len(methods), participants, OUT)


def tabulate(responses=None):
    try:
        key = json.loads((OUT / "key.json").read_text())
    except (OSError, ValueError):
        logger.exception("Cannot read the user-study key %s (run `build` first)", OUT / "key.json")
        raise
    ranks = defaultdict(list)
    skipped = 0
    with open(responses or OUT / "responses.csv", newline="") as f:
        for row in csv.DictReader(f):
            if not row["ranking"].strip():
                skipped += 1
                continue
            order = [s.strip() for s in row["ranking"].split(",")]
            lab2m = key[row["photo"]]
            if sorted(order) != sorted(lab2m):
                logger.error("Invalid ranking for participant=%s photo=%s: labels %s do not match %s",
                             row.get("participant"), row.get("photo"), order, sorted(lab2m))
            assert sorted(order) == sorted(lab2m), f"bad ranking {row}"
            for pos, lab in enumerate(order, 1):
                ranks[lab2m[lab]].append(pos)
    if skipped:
        logger.warning("%d response rows had no ranking and were skipped", skipped)
    n_methods = len(next(iter(key.values())))
    res = {}
    for m, r in ranks.items():
        res[m] = {f"top{k}": 100 * sum(x <= k for x in r) / len(r) for k in range(1, n_methods + 1)}
        res[m]["mean_rank"] = sum(r) / len(r)
        res[m]["n"] = len(r)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "tabulate"])
    ap.add_argument("--methods", nargs="+")
    ap.add_argument("--n-photos", type=int, default=20)
    ap.add_argument("--participants", type=int, default=15)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--responses", default=None)
    a = ap.parse_args()
    setup_logging(f"user_study_{a.cmd}")
    log_startup(logger, f"User study {a.cmd}", cmd=a.cmd)
    if a.cmd == "build":
        build(a.methods, a.n_photos, a.participants, a.seed if a.seed is not None else load_config()["seed"])
    else:
        for m, r in sorted(tabulate(a.responses).items(), key=lambda kv: kv[1]["mean_rank"]):
            logger.info("%s %s", m, {k: round(v, 2) for k, v in r.items()})


if __name__ == "__main__":
    main()
