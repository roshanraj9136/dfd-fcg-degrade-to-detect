"""Screen frozen disagreement rules on validation only; never modifies production."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import weighted_fusion as W

ROOT = Path(__file__).resolve().parents[2]
FUSION = ROOT / "service/app/fusion.json"
PLAN = ROOT / "results/ensemble/disagreement_guard/PLAN.md"
ANCHORS = ("released", "released_dfd", "released_selfcal")


def predict(X, fusion, anchor=None, mix=0.0):
    X = W.finite_array(X, "five member logits", ndim=2)
    if X.shape[1] != 5 or tuple(fusion["members"]) != W.MEMBERS:
        raise ValueError("expected the five deployed members in their original order")
    baseline = W.sigmoid(X @ np.asarray(fusion["coef"]) + fusion["intercept"])
    disagreement = (X[:, 3] >= 0) != (X[:, 1] >= 0)
    if anchor is None:
        return baseline, disagreement
    if mix not in (0.5, 1.0):
        raise ValueError("mix must be one of the two predeclared weights")
    p = W.sigmoid(X)
    if anchor == "released":
        target = p[:, 3]
    elif anchor == "released_dfd":
        target = (p[:, 3] + p[:, 0]) / 2
    elif anchor == "released_selfcal":
        target = (p[:, 3] + p[:, 4]) / 2
    else:
        raise ValueError("unknown predeclared anchor")
    return np.where(disagreement, (1 - mix) * baseline + mix * target, baseline), disagreement


def snapshot(data):
    paths = [FUSION, Path(__file__), Path(W.__file__), PLAN]
    paths += [data / "new" / n for n in ("sets.csv", "sets_gated.csv", "sets_more.csv")]
    paths += [data / "ens" / n for n in ("dfd_val_old.jsonl", "valdmg_dfd.npz",
              "gend_pe_new.npz", "gend_peft_new.npz", "valdmg_pe.npz", "valdmg_peft.npz")]
    return {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p):
            hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def select(data, output):
    if (output / "selection.json").exists():
        raise FileExistsError("selection already frozen; use a new experiment directory")
    before = snapshot(data)
    live = json.loads(FUSION.read_text(encoding="utf-8"))
    X, y, src, cond, vids, missing = W.validation_rows(data, live)
    keep = ~np.isin(src, ["synth", "dfdc"])
    X, y, src, cond, vids = [v[keep] for v in (X, y, src, cond, vids)]
    baseline, disagree = predict(X, live)
    base = W.statistics(y, baseline - 0.5, src, cond)
    options = []
    for anchor in ANCHORS:
        for mix in (0.5, 1.0):
            p, _ = predict(X, live, anchor, mix)
            stats = W.statistics(y, p - 0.5, src, cond)
            gates = dict(
                improves_bacc=stats["bacc"] >= base["bacc"] + 0.005,
                retains_recall=stats["caught"] >= base["caught"] - 0.01,
                no_more_ffpp_false_alarms=stats["ffpp_clean_false_alarm"] <= base["ffpp_clean_false_alarm"],
                retains_each_group=all(s["bacc"] >= base["per_source"][k]["bacc"] - 0.02
                                       for k, s in stats["per_source"].items()),
            )
            record = dict(id=f"{anchor}_mix{mix:g}", anchor=anchor, mix=mix,
                          metrics=stats, gates=gates, eligible=all(gates.values()),
                          changed_answers=int(np.count_nonzero((p >= 0.5) != (baseline >= 0.5))))
            options.append(record)
            print(record["id"], {k:v for k,v in stats.items() if k != "per_source"}, gates, flush=True)
    eligible = [o for o in options if o["eligible"]]
    chosen = max(eligible, key=lambda r:(round(r["metrics"]["bacc"],3), -r["mix"], -ANCHORS.index(r["anchor"]))) if eligible else None
    if snapshot(data) != before:
        raise RuntimeError("experiment inputs changed during selection")
    result = dict(protocol=str(PLAN.relative_to(ROOT)), videos=len(set(vids)), rows=len(y),
                  disagreement_rows=int(disagree.sum()), baseline=base, options=options,
                  chosen=chosen["id"] if chosen else None, snapshot=before,
                  excluded_sources=["synth", "dfdc"], excluded_incomplete=missing,
                  video_ids=sorted(set(vids)))
    output.mkdir(parents=True, exist_ok=True)
    (output / "selection.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("BASELINE", {k:v for k,v in base.items() if k != "per_source"}, flush=True)
    print("FROZEN CHOICE", result["chosen"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,default=Path("D:/dfd-data"))
    parser.add_argument("--output",type=Path,default=PLAN.parent)
    args = parser.parse_args()
    select(args.data_root,args.output)
