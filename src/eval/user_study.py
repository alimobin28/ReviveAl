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
import random
import shutil
from collections import defaultdict
from pathlib import Path

from src.utils import ROOT, load_config

OUT = ROOT / "outputs" / "user_study"


def build(methods, n_photos, participants, seed):
    cfg = load_config()
    rng = random.Random(seed)
    out = ROOT / cfg["paths"]["outputs"]
    ids = sorted(p.stem for p in (out / methods[0] / "real").glob("*.png"))
    for m in methods:
        ids = [i for i in ids if (out / m / "real" / f"{i}.png").exists()]
    photos = sorted(rng.sample(ids, min(n_photos, len(ids))))
    key = {}
    if OUT.exists():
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
    print(f"{len(photos)} photos, {len(methods)} methods -> {OUT}")


def tabulate(responses=None):
    key = json.loads((OUT / "key.json").read_text())
    ranks = defaultdict(list)
    with open(responses or OUT / "responses.csv", newline="") as f:
        for row in csv.DictReader(f):
            if not row["ranking"].strip():
                continue
            order = [s.strip() for s in row["ranking"].split(",")]
            lab2m = key[row["photo"]]
            assert sorted(order) == sorted(lab2m), f"bad ranking {row}"
            for pos, lab in enumerate(order, 1):
                ranks[lab2m[lab]].append(pos)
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
    if a.cmd == "build":
        build(a.methods, a.n_photos, a.participants, a.seed if a.seed is not None else load_config()["seed"])
    else:
        for m, r in sorted(tabulate(a.responses).items(), key=lambda kv: kv[1]["mean_rank"]):
            print(m, {k: round(v, 2) for k, v in r.items()})


if __name__ == "__main__":
    main()
