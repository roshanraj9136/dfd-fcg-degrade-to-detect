"""Train a small nonlinear score combiner; validation selection precedes testing.

No GPU, scipy or neural-model imports. Commands: select / test --output <new dir>.
This file is an offline experiment; production does not import it.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import weighted_fusion as W

ROOT = Path(__file__).resolve().parents[2]
FUSION = ROOT / "service/app/fusion.json"
PLAN = ROOT / "results/ensemble/residual_fusion/PLAN.md"
RATE, L2, MIN_LEAF, MIN_HESS = 0.05, 10.0, 15, 1.0
ROUNDS = (25, 50, 100)


def folds_by_video(vids):
    ordered = sorted(set(vids), key=lambda v: hashlib.sha256(("residual-v1:" + str(v)).encode()).hexdigest())
    lookup = {v: i % 5 for i, v in enumerate(ordered)}
    return np.array([lookup[v] for v in vids])


def tree_predict(tree, X):
    if "value" in tree:
        return np.full(len(X), tree["value"], dtype=float)
    mask = X[:, tree["feature"]] <= tree["threshold"]
    out = np.empty(len(X))
    out[mask] = tree_predict(tree["left"], X[mask])
    out[~mask] = tree_predict(tree["right"], X[~mask])
    return out


def train_tree(X, gradient, hessian, thresholds, depth):
    def node(ids, remaining):
        G, H = float(gradient[ids].sum()), float(hessian[ids].sum())
        leaf = dict(value=float(np.clip(-G / (H + L2), -2, 2)))
        if not remaining or len(ids) < 2 * MIN_LEAF:
            return leaf
        best, split = 1e-12, None
        for feature, cuts in enumerate(thresholds):
            for cut in cuts:
                left = X[ids, feature] <= cut
                if min(int(left.sum()), int((~left).sum())) < MIN_LEAF:
                    continue
                li, ri = ids[left], ids[~left]
                gl, hl = float(gradient[li].sum()), float(hessian[li].sum())
                gr, hr = G - gl, H - hl
                if min(hl, hr) < MIN_HESS:
                    continue
                gain = 0.5 * (gl * gl / (hl + L2) + gr * gr / (hr + L2) - G * G / (H + L2))
                if gain > best:
                    best, split = gain, (feature, float(cut), li, ri)
        if split is None:
            return leaf
        feature, cut, li, ri = split
        return dict(feature=feature, threshold=cut, left=node(li, remaining - 1), right=node(ri, remaining - 1))
    return node(np.arange(len(X)), depth)


def train(X, y, weights, depth, rounds, initial=None):
    X = W.finite_array(X, "training features", ndim=2)
    y = W.finite_array(y, "labels", ndim=1)
    weights = W.finite_array(weights, "sample weights", ndim=1)
    if X.shape[1] != 5 or len(X) != len(y) or len(y) != len(weights) or set(y) != {0, 1} or (weights <= 0).any():
        raise ValueError("invalid five-member binary training data")
    if depth not in (1, 2) or rounds < 1:
        raise ValueError("invalid tree depth/rounds")
    coef, intercept = W.fit_logistic(X, y, weights, 1.0) if initial is None else initial
    model = dict(members=list(W.MEMBERS), coef=np.asarray(coef).tolist(), intercept=float(intercept),
                 rate=RATE, trees=[], depth=depth, rounds=rounds)
    score = X @ np.asarray(coef) + intercept
    thresholds = [np.unique(np.r_[0.0, np.quantile(X[:, j], np.arange(1, 10) / 10)]) for j in range(X.shape[1])]
    for _ in range(rounds):
        p = W.sigmoid(score)
        tree = train_tree(X, weights * (p - y), weights * p * (1 - p), thresholds, depth)
        model["trees"].append(tree)
        score += RATE * tree_predict(tree, X)
    return model


def predict(model, X, rounds=None):
    X = W.finite_array(X, "fusion features", ndim=2)
    if X.shape[1] != 5 or tuple(model["members"]) != W.MEMBERS:
        raise ValueError("expected the five original fusion members")
    score = X @ np.asarray(model["coef"]) + model["intercept"]
    for tree in model.get("trees", [])[:rounds]:
        score += model.get("rate", RATE) * tree_predict(tree, X)
    return W.finite_array(score, "fusion outputs", ndim=1)


def snapshot(data):
    paths = [FUSION, FUSION.parent / "model.json", PLAN, Path(__file__), Path(W.__file__)]
    paths += [data / "new" / n for n in ("sets.csv", "sets_gated.csv", "sets_more.csv")]
    paths += [data / "ens" / n for n in ("dfd_val_old.jsonl", "valdmg_dfd.npz",
              "gend_pe_new.npz", "gend_peft_new.npz", "valdmg_pe.npz", "valdmg_peft.npz")]
    return {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def write(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


def select(data, output):
    if (output / "selection.json").exists():
        raise FileExistsError("selection already frozen")
    before = snapshot(data)
    live = json.loads(FUSION.read_text(encoding="utf-8"))
    X, y, src, cond, vids, missing = W.validation_rows(data, live)
    keep = ~np.isin(src, ["synth", "dfdc"])
    X, y, src, cond, vids = [v[keep] for v in (X, y, src, cond, vids)]
    folds = folds_by_video(vids)
    base_oof = np.empty(len(y))
    scores = {(d, n):np.empty(len(y)) for d in (1, 2) for n in ROUNDS}
    for fold in range(5):
        tr, te = folds != fold, folds == fold
        weights = W.sample_weights(y[tr], src[tr], cond[tr])
        initial = W.fit_logistic(X[tr], y[tr], weights, 1.0)
        base_oof[te] = X[te] @ initial[0] + initial[1]
        for depth in (1, 2):
            model = train(X[tr], y[tr], weights, depth, max(ROUNDS), initial)
            for n in ROUNDS:
                scores[(depth, n)][te] = predict(model, X[te], n)
        print("Completed validation fold", fold + 1, flush=True)
    base = W.statistics(y, base_oof, src, cond)
    options = []
    for (depth, n), score in scores.items():
        cv = W.statistics(y, score, src, cond)
        gates = dict(improves_bacc=cv["bacc"] >= base["bacc"] + 0.005,
                     retains_recall=cv["caught"] >= base["caught"] - 0.01,
                     no_more_ffpp_false_alarms=cv["ffpp_clean_false_alarm"] <= base["ffpp_clean_false_alarm"])
        rec = dict(id=f"depth{depth}_rounds{n}", depth=depth, rounds=n, cv=cv, gates=gates, eligible=all(gates.values()))
        options.append(rec)
        print(rec["id"], {k:v for k,v in cv.items() if k != "per_source"}, gates, flush=True)
    eligible = [r for r in options if r["eligible"]]
    chosen = max(eligible, key=lambda r:(round(r["cv"]["bacc"],3), -r["depth"], -r["rounds"])) if eligible else None
    model = train(X, y, W.sample_weights(y, src, cond), chosen["depth"], chosen["rounds"]) if chosen else None
    if snapshot(data) != before:
        raise RuntimeError("inputs changed during selection")
    result = dict(protocol=str(PLAN.relative_to(ROOT)), videos=len(set(vids)), rows=len(y),
                  excluded_sources=["synth", "dfdc"], excluded_incomplete=missing,
                  video_folds={str(v):int(f) for v,f in zip(vids,folds)}, baseline=base, options=options,
                  chosen=chosen["id"] if chosen else None, model=model, snapshot=before)
    write(output / "selection.json", result)
    print("BASELINE", {k:v for k,v in base.items() if k != "per_source"}, flush=True)
    print("FROZEN CHOICE", result["chosen"], flush=True)


def metrics(rows):
    y, s = np.asarray([r[0] for r in rows]), np.asarray([r[1] for r in rows])
    pred = s >= 0
    out = dict(n=len(y), acc=float(np.mean(pred == y)))
    if (y == 0).any():
        out["false_alarm"] = float(np.mean(pred[y == 0]))
    if (y == 1).any():
        out["caught"] = float(np.mean(pred[y == 1]))
    if (y == 0).any() and (y == 1).any():
        out["bacc"] = (1 - out["false_alarm"] + out["caught"]) / 2
    return out


def benchmark(new, rep, meta, repmeta, model):
    import data as Dt
    def video(scores, vid, cond):
        faces = [f for f in range(3) if all((vid,cond,f) in scores[m] for m in W.MEMBERS)]
        if not faces:
            return None
        X = np.array([[scores[m][(vid,cond,f)] for m in W.MEMBERS] for f in faces])
        return float(predict(model, X).max())
    groups = {}
    for v,r in meta.items():
        if r["set"] in ("test", "test_open"):
            s = video(new, v, "clean")
            if s is not None:
                groups.setdefault(Dt.group(r),[]).append((r["label"],s))
    for cond in ("clean", "GB_5", "VC_5"):
        for v,(lab,method) in repmeta.items():
            s = video(rep,v,cond)
            if s is None:
                continue
            group = Dt.rep_group(v,method)
            groups.setdefault(f"{group}:{cond}",[]).append((lab,s))
            if group == "ffpp" and lab == 0:
                groups.setdefault(f"fsh:{cond}",[]).append((lab,s))
    out = {k:metrics(v) for k,v in groups.items()}
    for group in ("ffpp","fsh","dfdc"):
        out[group] = {m:float(np.mean([out[f"{group}:{c}"][m] for c in ("clean","GB_5","VC_5")]))
                      for m in ("bacc","false_alarm","caught")}
    out["mean_new_bacc"] = float(np.mean([out[g]["bacc"] for g in ("celebdf","social","mavos","mavos_open")]))
    return out


def test(data, output):
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    if selection["snapshot"] != snapshot(data):
        raise ValueError("inputs changed after validation selection")
    if not selection["chosen"]:
        print("No eligible validation candidate; no test data evaluated.")
        return
    if (output / "test.json").exists():
        raise FileExistsError("test results already recorded")
    import data as Dt
    Dt.D = data
    live = json.loads(FUSION.read_text(encoding="utf-8"))
    meta = W.metadata(data)
    allowed = {v for v,r in meta.items() if r["set"] in ("test","test_open")}
    new = W.load_new(data,allowed,live)
    dfd, repmeta = Dt.dfd_rep()
    rep = {"dfd":{k:float(W.logit(p)) for k,p in dfd.items()}}
    for raw,tag in (("pe_ft","peft"),("pe","pe")):
        rep.update(W.gend_scores(data / "ens" / f"gend_{tag}_rep.npz",set(repmeta),raw,live))
    coverage = {}
    for name,scores in (("new",new),("reported",rep)):
        common = set.intersection(*(set(scores[m]) for m in W.MEMBERS))
        all_keys = set.union(*(set(scores[m]) for m in W.MEMBERS))
        if common != all_keys:
            raise ValueError("incomplete member coverage; do not silently drop videos")
        coverage[name] = dict(videos=len({k[0] for k in common}),faces=len(common))
    baseline = benchmark(new,rep,meta,repmeta,live)
    candidate = benchmark(new,rep,meta,repmeta,selection["model"])
    gates = dict(newer_mean_improves=candidate["mean_new_bacc"] > baseline["mean_new_bacc"],
                 ffpp_no_loss=candidate["ffpp"]["bacc"] >= baseline["ffpp"]["bacc"],
                 dfdc_retained=candidate["dfdc"]["bacc"] >= baseline["dfdc"]["bacc"] - 0.02,
                 faceshifter_retained=candidate["fsh"]["bacc"] >= baseline["fsh"]["bacc"] - 0.02,
                 sf_retained=candidate["sf"]["caught"] >= baseline["sf"]["caught"] - 0.02,
                 synth_retained=candidate["synth"]["caught"] >= baseline["synth"]["caught"] - 0.02,
                 no_more_ffpp_false_alarms=candidate["ffpp:clean"]["false_alarm"] <= baseline["ffpp:clean"]["false_alarm"])
    write(output / "test.json",dict(chosen=selection["chosen"], coverage=coverage, baseline=baseline,
                                   candidate=candidate,gates=gates,metrics_pass=all(gates.values())))
    print(json.dumps(dict(gates=gates,metrics_pass=all(gates.values())),indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("select","test"))
    parser.add_argument("--data-root",type=Path,default=Path("D:/dfd-data"))
    parser.add_argument("--output",type=Path,default=PLAN.parent)
    args = parser.parse_args()
    (select if args.command == "select" else test)(args.data_root,args.output)
