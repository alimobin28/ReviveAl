import csv
import json

import src.eval.user_study as us


def test_tabulate_known_ranks(tmp_path, monkeypatch):
    monkeypatch.setattr(us, "OUT", tmp_path)
    (tmp_path / "key.json").write_text(json.dumps({"p1": {"A": "ours", "B": "base"}, "p2": {"A": "base", "B": "ours"}}))
    with open(tmp_path / "responses.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["participant", "photo", "ranking"])
        w.writerow(["P1", "p1", "A,B"])  # ours first
        w.writerow(["P1", "p2", "A,B"])  # base first
        w.writerow(["P2", "p1", "A,B"])  # ours first
        w.writerow(["P2", "p2", ""])     # skipped
    r = us.tabulate()
    assert r["ours"]["top1"] == 100 * 2 / 3 and r["base"]["top1"] == 100 / 3
    assert abs(r["ours"]["mean_rank"] - (1 + 2 + 1) / 3) < 1e-9 and r["ours"]["n"] == 3


def test_build_shuffles_and_hides_methods(tmp_path, monkeypatch):
    monkeypatch.setattr(us, "OUT", tmp_path / "study")
    out = tmp_path / "outputs"
    for m in ("a", "b", "c"):
        (out / m / "real").mkdir(parents=True)
        for i in range(5):
            (out / m / "real" / f"{i}.png").write_bytes(m.encode())
    monkeypatch.setattr(us, "load_config", lambda: {"paths": {"outputs": "outputs"}, "seed": 1})
    monkeypatch.setattr(us, "ROOT", tmp_path)
    us.build(["a", "b", "c"], 4, 2, 1)
    key = json.loads((tmp_path / "study" / "key.json").read_text())
    assert len(key) == 4 and all(sorted(v.values()) == ["a", "b", "c"] for v in key.values())
    # the anonymous file at label L must be the output of method key[L]
    pid = next(iter(key))
    for lab, m in key[pid].items():
        assert (tmp_path / "study" / f"photo_{pid}" / f"{lab}.png").read_bytes() == m.encode()
    assert len(list(csv.DictReader(open(tmp_path / "study" / "responses_template.csv")))) == 8
