"""Frozen validation search for bounded/interaction fusion; see robust_fusion/PLAN.md.

The select stage reads validation rows only. Test evaluation is a separate command.
No production configuration or model files are modified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service/app"))
from reliability import finite_array, sigmoid
import weighted_fusion as W

FAMILIES = ("identity", "clip2", "clip4", "probability", "quadratic_probability")
FUSION = ROOT / "service/app/fusion.json"


def fit(X, y, weights, C):
    model = LogisticRegression(C=C, max_iter=3000, tol=1e-9).fit(X, y, sample_weight=weights)
    if int(model.n_iter_[0]) >= 3000:
        raise RuntimeError("fusion solver failed to converge")
    return model.coef_[0], float(model.intercept_[0])


def features(X, family):
    X = finite_array(X, "fusion inputs", ndim=2)
    if family == "identity":
        return X
    if family in ("clip2", "clip4"):
        limit = int(family[-1])
        return np.clip(X, -limit, limit)
    if family in ("probability", "quadratic_probability"):
        z = 2 * sigmoid(X) - 1
        if family == "probability":
            return z
        return np.column_stack([z] + [z[:, i] * z[:, j] for i in range(z.shape[1]) for j in range(i, z.shape[1])])
    raise ValueError(f"unknown feature family: {family}")


def snapshot(data):
    paths = [FUSION, FUSION.parent / "model.json", FUSION.parent / "gend_pe_ft.pt"]
    paths += [data / "new" / n for n in ("sets.csv", "sets_gated.csv", "sets_more.csv")]
    paths += [data / "ens" / n for n in ("dfd_val_old.jsonl", "valdmg_dfd.npz",
              "gend_pe_new.npz", "gend_peft_new.npz", "valdmg_pe.npz", "valdmg_peft.npz")]
    paths += [Path(__file__), ROOT / "results/ensemble/robust_fusion/PLAN.md"]
    return {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def select(data, output):
    if (output / "selection.json").exists():
        raise FileExistsError("selection already frozen; use a new experiment directory")
    live = json.loads(FUSION.read_text(encoding="utf-8"))
    if live["members"] != list(W.MEMBERS):
        raise ValueError("this protocol requires the original five members")
    X, y, src, cond, vids, missing = W.validation_rows(data, live)
    keep = ~np.isin(src, ["synth", "dfdc"])
    X, y, src, cond, vids = [x[keep] for x in (X, y, src, cond, vids)]
    folds = W.folds_by_video(vids)
    options = []
    for family in FAMILIES:
        Z = features(X, family)
        for C in (0.1, 1.0, 10.0):
            oof = np.zeros(len(y))
            for fold in range(5):
                tr, te = folds != fold, folds == fold
                coef, intercept = fit(Z[tr], y[tr], W.sample_weights(y[tr], src[tr], cond[tr]), C)
                oof[te] = Z[te] @ coef + intercept
            coef, intercept = fit(Z, y, W.sample_weights(y, src, cond), C)
            record = dict(id=f"{family}_C{C:g}", family=family, C=C, features=Z.shape[1],
                          coef=coef.tolist(), intercept=intercept, cv=W.statistics(y, oof, src, cond))
            options.append(record)
            print(record["id"], {k: v for k, v in record["cv"].items() if k != "per_source"}, flush=True)
    base = next(r for r in options if r["id"] == "identity_C1")
    eligible = []
    for r in options:
        a, b = r["cv"], base["cv"]
        r["eligible"] = (a["bacc"] >= b["bacc"] + 0.005 and a["caught"] >= b["caught"] - 0.01
                         and a["ffpp_clean_false_alarm"] <= b["ffpp_clean_false_alarm"] + 1e-12)
        if r["eligible"]:
            eligible.append(r)
    chosen = max(eligible, key=lambda r: (round(r["cv"]["bacc"], 3), -r["features"], -r["C"])) if eligible else None
    result = dict(protocol="results/ensemble/robust_fusion/PLAN.md", members=list(W.MEMBERS),
                  videos=len(set(vids)), rows=len(y), excluded_incomplete=missing,
                  excluded_sources=["synth", "dfdc"], video_ids=sorted(set(vids)),
                  options=options, chosen=chosen["id"] if chosen else None, snapshot=snapshot(data))
    output.mkdir(parents=True, exist_ok=True)
    (output / "selection.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print("FROZEN CHOICE", result["chosen"], flush=True)


class Frozen:
    def __init__(self, record):
        self.record = record

    def decision_function(self, X):
        r = self.record
        return features(np.asarray(X), r.get("family", "identity")) @ np.asarray(r["coef"]) + r["intercept"]


def test(data, output):
    if (output / "test.json").exists():
        raise FileExistsError("test results already recorded")
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    if selection["snapshot"] != snapshot(data):
        raise ValueError("validation inputs or experiment changed after selection")
    if not selection["chosen"]:
        print("No qualifying validation candidate; production retained.")
        return
    import data as Dt
    import evaluate as Ev
    from select_clip_fusion import release_rule
    live = json.loads(FUSION.read_text(encoding="utf-8"))
    meta = W.metadata(data)
    allowed = {v for v, r in meta.items() if r["set"] in ("test", "test_open")}
    new = W.load_new(data, allowed, live)
    dfdrep, repmeta = Dt.dfd_rep()
    rep = {"dfd": {k: float(W.logit(p)) for k, p in dfdrep.items()}}
    for raw, tag in (("pe_ft", "peft"), ("pe", "pe")):
        rep.update(W.gend_scores(data / "ens" / f"gend_{tag}_rep.npz", set(repmeta), raw, live))
    coverage = {}
    for name, scores in (("new", new), ("reported", rep)):
        keys = set.intersection(*(set(scores[m]) for m in W.MEMBERS))
        coverage[name] = dict(videos=len({k[0] for k in keys}), faces=len(keys),
                              missing_per_member={m:len(set.union(*(set(scores[x]) for x in W.MEMBERS)) - set(scores[m])) for m in W.MEMBERS})
        if any(coverage[name]["missing_per_member"].values()):
            raise ValueError("candidate and baseline coverage differ")
    Dt.rows = lambda: meta
    Dt.dfd_rep = lambda: (dfdrep, repmeta)
    baseline = Ev.table(new, rep, list(W.MEMBERS), Frozen(live))
    candidate_record = next(r for r in selection["options"] if r["id"] == selection["chosen"])
    candidate = Ev.table(new, rep, list(W.MEMBERS), Frozen(candidate_record))
    rule = release_rule(candidate, baseline)
    rule["checks"]["clean_ffpp_false_alarms_no_increase"] = candidate["ffpp:clean"]["false_alarm"] <= baseline["ffpp:clean"]["false_alarm"]
    rule["metrics_pass"] = all(rule["checks"].values())
    result = dict(chosen=selection["chosen"], coverage=coverage, exact_live_baseline=baseline,
                  candidate=candidate, release=rule)
    (output / "test.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print("BASELINE", Ev.fmt(baseline))
    print("CANDIDATE", Ev.fmt(candidate))
    print(json.dumps(rule, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("select", "test"))
    parser.add_argument("--data-root", type=Path, default=Path("D:/dfd-data"))
    parser.add_argument("--output", type=Path, default=ROOT / "results/ensemble/robust_fusion")
    args = parser.parse_args()
    (select if args.command == "select" else test)(args.data_root, args.output)
