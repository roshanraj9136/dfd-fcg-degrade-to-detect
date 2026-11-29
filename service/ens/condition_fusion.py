"""Validate request-condition-specific fusion without modifying production."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import robust_fusion as R
import weighted_fusion as W

CONDS = ("clean", "blur", "comp")


def delta_features(X, cond):
    return np.column_stack([X] + [np.column_stack([X, np.ones(len(X))]) * (cond == c)[:, None] for c in CONDS[1:]])


def fit(X, y, src, cond, family, C):
    weights = W.sample_weights(y, src, cond)
    if family == "separate":
        out = {}
        for c in CONDS:
            keep = cond == c
            w, b = R.fit(X[keep], y[keep], weights[keep], C)
            out[c] = dict(coef=w.tolist(), intercept=b)
        return out
    w, b = R.fit(delta_features(X, cond), y, weights, C)
    out = {"clean": dict(coef=w[:5].tolist(), intercept=b)}
    for i, c in enumerate(CONDS[1:]):
        offset = 5 + i * 6
        out[c] = dict(coef=(w[:5] + w[offset:offset+5]).tolist(), intercept=b+w[offset+5])
    return out


def predict(X, cond, models):
    s = np.zeros(len(X))
    for c, m in models.items():
        keep = cond == c
        s[keep] = X[keep] @ np.asarray(m["coef"]) + m["intercept"]
    return s


def snapshot(data):
    out = R.snapshot(data)
    for p in (Path(__file__), R.ROOT / "results/ensemble/condition_fusion/PLAN.md"):
        out[str(p.relative_to(R.ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def select(data, output):
    if (output / "selection.json").exists():
        raise FileExistsError("selection already frozen")
    live = json.loads(R.FUSION.read_text(encoding="utf-8"))
    X, y, src, cond, vids, missing = W.validation_rows(data, live)
    keep = ~np.isin(src, ["synth", "dfdc"])
    X, y, src, cond, vids = [x[keep] for x in (X, y, src, cond, vids)]
    folds = W.folds_by_video(vids)
    baseline = np.zeros(len(y))
    for f in range(5):
        tr, te = folds != f, folds == f
        w, b = R.fit(X[tr], y[tr], W.sample_weights(y[tr], src[tr], cond[tr]), 1)
        baseline[te] = X[te] @ w + b
    base = W.statistics(y, baseline, src, cond)
    options = []
    for family in ("separate", "shared_delta"):
        for C in (0.1, 1.0, 10.0):
            oof = np.zeros(len(y))
            for f in range(5):
                tr, te = folds != f, folds == f
                models = fit(X[tr], y[tr], src[tr], cond[tr], family, C)
                oof[te] = predict(X[te], cond[te], models)
            cv = W.statistics(y, oof, src, cond)
            eligible = (cv["bacc"] >= base["bacc"] + 0.005 and cv["caught"] >= base["caught"] - 0.01
                        and cv["ffpp_clean_false_alarm"] <= base["ffpp_clean_false_alarm"] + 1e-12)
            r = dict(id=f"{family}_C{C:g}", family=family, C=C, cv=cv, eligible=eligible,
                     models=fit(X, y, src, cond, family, C))
            options.append(r)
            print(r["id"], {k:v for k,v in cv.items() if k != "per_source"}, "eligible", eligible, flush=True)
    eligible = [r for r in options if r["eligible"]]
    chosen = max(eligible, key=lambda r:(round(r["cv"]["bacc"],3), r["family"]=="separate", -r["C"])) if eligible else None
    result = dict(videos=len(set(vids)), rows=len(y), video_ids=sorted(set(vids)), excluded_incomplete=missing,
                  excluded_sources=["synth","dfdc"], baseline=base, options=options,
                  chosen=chosen["id"] if chosen else None, snapshot=snapshot(data))
    (output / "selection.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print("FROZEN CHOICE", result["chosen"],flush=True)


def test(data, output):
    if (output / "test.json").exists():
        raise FileExistsError("test results already recorded")
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    if selection["snapshot"] != snapshot(data):
        raise ValueError("experiment changed after selection")
    if not selection["chosen"]:
        print("No qualifying candidate; production retained.")
        return
    import data as Dt
    import evaluate as Ev
    from select_clip_fusion import release_rule
    live = json.loads(R.FUSION.read_text(encoding="utf-8"))
    meta = W.metadata(data)
    allowed = {v for v,r in meta.items() if r["set"] in ("test","test_open")}
    new = W.load_new(data, allowed, live)
    dfdrep, repmeta = Dt.dfd_rep()
    rep = {"dfd":{k:float(W.logit(p)) for k,p in dfdrep.items() if k[1] in Ev.REP_CONDS}}
    for raw, tag in (("pe_ft","peft"),("pe","pe")):
        scores = W.gend_scores(data / "ens" / f"gend_{tag}_rep.npz", set(repmeta), raw, live)
        rep.update({m:{k:v for k,v in rows.items() if k[1] in Ev.REP_CONDS} for m,rows in scores.items()})
    coverage = {}
    for name, scores in (("new",new),("reported",rep)):
        common = set.intersection(*(set(scores[m]) for m in W.MEMBERS))
        coverage[name] = dict(videos=len({k[0] for k in common}), face_rows=len(common))
        if any(set(rows) != common for rows in scores.values()):
            raise ValueError("inconsistent score coverage")
    Dt.rows = lambda:meta
    Dt.dfd_rep = lambda:(dfdrep,repmeta)
    baseline = Ev.table(new,rep,list(W.MEMBERS),R.Frozen(live))
    record = next(r for r in selection["options"] if r["id"] == selection["chosen"])
    tables = {c:Ev.table(new,rep,list(W.MEMBERS),R.Frozen(model)) for c,model in record["models"].items()}
    candidate = tables["clean"].copy()
    for c,repcond in (("blur","GB_5"),("comp","VC_5")):
        for group in ("ffpp","dfdc","fsh"):
            key=f"{group}:{repcond}"
            candidate[key]=tables[c][key]
    for group in ("ffpp","dfdc","fsh"):
        candidate[group]={m:float(np.mean([candidate[f"{group}:{c}"][m] for c in Ev.REP_CONDS])) for m in ("bacc","auroc","false_alarm","caught")}
    candidate["mean_all_bacc"]=float(np.mean([candidate[g]["bacc"] for g in ("celebdf","social","mavos","mavos_open","ffpp","fsh","dfdc")]))
    rule=release_rule(candidate,baseline)
    rule["checks"]["clean_ffpp_false_alarms_no_increase"]=candidate["ffpp:clean"]["false_alarm"]<=baseline["ffpp:clean"]["false_alarm"]
    rule["metrics_pass"]=all(rule["checks"].values())
    result=dict(chosen=selection["chosen"],coverage=coverage,exact_live_baseline=baseline,candidate=candidate,release=rule)
    (output/'test.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print("BASELINE",Ev.fmt(baseline));print("CANDIDATE",Ev.fmt(candidate));print(json.dumps(rule,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("select","test"))
    parser.add_argument("--data-root",type=Path,default=Path("D:/dfd-data"))
    parser.add_argument("--output",type=Path,default=R.ROOT/'results/ensemble/condition_fusion')
    args=parser.parse_args()
    (select if args.command=="select" else test)(args.data_root,args.output)
