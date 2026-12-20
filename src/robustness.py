"""Robustness experiments requested in the project feedback -> results/robustness/

1. Tuned tree baselines: random search for Random Forest / XGBoost on the handcrafted
   features (selection on the validation set only).
2. Multiple seeds + confidence intervals: tree / hybrid models retrained with 3 seeds
   (mean +- std on test) and 95 % bootstrap CIs (2,000 resamples) for every model.
3. Domain shift: hybrid + tuned XGBoost trained on Commons only vs. Commons + 100
   TrashNet 'pool' images per class; tested on the held-out TrashNet test part
   (trashnet_split.py, group-aware) and on the Commons test set.
4. Per-class error analysis: per-class P/R/F1 with CIs, most frequent confusions, and a
   paper learning curve (hybrid, fraction of paper training images kept).

    python trashnet_split.py && python robustness.py
"""
import json
import time
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from xgboost import XGBClassifier
from config import ROOT, RESULTS, SLUGS, DISPLAY
from common import load_split, build_mobilenet, balanced_weights, AUG_COPIES, LABEL2IDX
from train_tree import featurize, _aug_feat
from train_hybrid import embeddings
from inference import CNNModel
from common import load_rgb, pil_aug, eval_tf
from torchvision import transforms
from joblib import Parallel, delayed

OUT = RESULTS / "robustness"
SEEDS = [0, 1, 2]
B = 2000
NAMES = [DISPLAY[s] for s in SLUGS]
torch.set_num_threads(4)


def avail(df):
    return df[[(ROOT / p).exists() for p in df.path]].reset_index(drop=True)


def boot_ci(y, pred, fn, b=B, seed=0):
    rng = np.random.default_rng(seed); n = len(y)
    vals = [fn(y[i], pred[i]) for i in (rng.integers(0, n, n) for _ in range(b))]
    return np.percentile(vals, [2.5, 97.5])


acc = accuracy_score
mf1 = lambda y, p: f1_score(y, p, average="macro", labels=range(len(SLUGS)), zero_division=0)


def xgb(seed, **kw):
    p = dict(n_estimators=500, learning_rate=0.1, max_depth=5, subsample=0.8, colsample_bytree=0.4)
    p.update(kw)
    return XGBClassifier(**p, tree_method="hist", n_jobs=4, early_stopping_rounds=30,
                         eval_metric="mlogloss", random_state=seed)


def fit_xgb(m, X, y, Xv, yv):
    m.fit(X, y, sample_weight=balanced_weights(y), eval_set=[(Xv, yv)], verbose=False); return m


def compute_features(tr, va, te, tn_pool, tn_val, tn_test, t0):
    H = {k: featurize(d.path) for k, d in [("tr", tr), ("va", va), ("te", te), ("tnp", tn_pool), ("tnv", tn_val), ("tnt", tn_test)]}
    jobs = [(p, k * 100000 + i) for k in range(AUG_COPIES) for i, p in enumerate(tr.path)]
    H["tra"] = np.stack(Parallel(n_jobs=-1)(delayed(_aug_feat)(p, s) for p, s in jobs))
    print(f"handcrafted features done {time.time()-t0:.0f}s", flush=True)
    bb = build_mobilenet().eval()
    E = {k: embeddings(bb, d) for k, d in [("tr", tr), ("va", va), ("te", te), ("tnp", tn_pool), ("tnv", tn_val), ("tnt", tn_test)]}
    torch.manual_seed(0)
    E["tra"] = np.concatenate([embeddings(bb, tr, transforms.Compose([pil_aug, eval_tf])) for _ in range(AUG_COPIES)])
    print(f"embeddings done {time.time()-t0:.0f}s", flush=True)
    return H, E


def main():
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    tr, va, te = avail(load_split("train")), avail(load_split("val")), avail(load_split("test"))
    tn = pd.read_csv(ROOT / "data" / "trashnet_split.csv"); tn["y"] = tn.label.map(LABEL2IDX)
    tn_pool = pd.concat([g.sample(min(100, len(g)), random_state=0) for _, g in tn[tn.split == "pool"].groupby("label")])
    tn_val, tn_test = tn[tn.split == "val"], tn[tn.split == "test"]
    print(f"train {len(tr)} val {len(va)} test {len(te)} | TrashNet pool {len(tn_pool)} val {len(tn_val)} test {len(tn_test)}", flush=True)

    # ---------- features (cached in models/robustness_features.npz)
    cache = ROOT / "models" / "robustness_features.npz"
    if cache.exists():
        d = np.load(cache); H = {k[2:]: d[k] for k in d.files if k.startswith("H_")}; E = {k[2:]: d[k] for k in d.files if k.startswith("E_")}
    else:
        H, E = compute_features(tr, va, te, tn_pool, tn_val, tn_test, t0)
        np.savez_compressed(cache, **{f"H_{k}": v for k, v in H.items()}, **{f"E_{k}": v for k, v in E.items()})
    ytr, yva, yte = tr.y.values, va.y.values, te.y.values
    yta = np.tile(ytr, AUG_COPIES)
    Xh, yh = np.concatenate([H["tr"], H["tra"]]), np.concatenate([ytr, yta])
    Xe = np.concatenate([E["tr"], E["tra"]])

    # ---------- 1. tuning (validation set only)
    rng = np.random.default_rng(0); tune = []
    rf_grid = [dict(n_estimators=400, max_features=str(rng.choice(["sqrt", "log2"])) if rng.random() < .7 else float(rng.choice([0.05, 0.1])),
                    min_samples_leaf=int(rng.choice([1, 2, 4])), max_depth=None if rng.random() < .6 else int(rng.choice([16, 32])),
                    class_weight=str(rng.choice(["balanced", "balanced_subsample"]))) for _ in range(5)]
    for p in rf_grid:
        m = RandomForestClassifier(**p, n_jobs=4, random_state=0).fit(Xh, yh)
        tune.append(dict(model="RF", params=json.dumps(p), val_acc=acc(yva, m.predict(H["va"])))); print("tune", tune[-1], f"{time.time()-t0:.0f}s", flush=True)
    xgb_grid = [dict(max_depth=int(rng.choice([3, 4, 6, 8])), learning_rate=float(rng.choice([0.1, 0.15])),
                     colsample_bytree=float(rng.choice([0.1, 0.2, 0.4])), min_child_weight=int(rng.choice([1, 3, 5])),
                     reg_lambda=float(rng.choice([1, 5, 10])), subsample=float(rng.choice([0.7, 0.9]))) for _ in range(5)]
    for p in xgb_grid:
        m = fit_xgb(xgb(0, **p), Xh, yh, H["va"], yva)
        tune.append(dict(model="XGB", params=json.dumps(p), val_acc=acc(yva, m.predict(H["va"])))); print("tune", tune[-1], f"{time.time()-t0:.0f}s", flush=True)
    tune = pd.DataFrame(tune).sort_values("val_acc", ascending=False); tune.to_csv(OUT / "tuning.csv", index=False)
    best_rf = json.loads(tune[tune.model == "RF"].params.iloc[0]); best_xgb = json.loads(tune[tune.model == "XGB"].params.iloc[0])
    print("best RF", best_rf, "\nbest XGB", best_xgb, f"{time.time()-t0:.0f}s", flush=True)

    # ---------- 2. seeds + bootstrap CIs
    models = {
        "Random Forest – original params": lambda s: RandomForestClassifier(n_estimators=600, max_features="sqrt", class_weight="balanced", n_jobs=4, random_state=s).fit(Xh, yh),
        "Random Forest – tuned": lambda s: RandomForestClassifier(**best_rf, n_jobs=4, random_state=s).fit(Xh, yh),
        "XGBoost – original params": lambda s: fit_xgb(xgb(s), Xh, yh, H["va"], yva),
        "XGBoost – tuned": lambda s: fit_xgb(xgb(s, **best_xgb), Xh, yh, H["va"], yva),
        "Hybrid (CNN features + XGBoost)": lambda s: fit_xgb(xgb(s, max_depth=4, colsample_bytree=0.3), Xe, yh, E["va"], yva),
    }
    feats = {k: ("E" if k.startswith("Hybrid") else "H") for k in models}
    rows, preds = [], {}
    for name, mk in models.items():
        X_te = E["te"] if feats[name] == "E" else H["te"]
        a, f, P = [], [], None
        for s in SEEDS:
            m = mk(s); p = m.predict(X_te); a.append(acc(yte, p)); f.append(mf1(yte, p))
            if P is None: P = p
        preds[name] = P
        lo, hi = boot_ci(yte, P, acc)
        rows.append(dict(model=name, acc_mean=np.mean(a), acc_std=np.std(a), f1_mean=np.mean(f), f1_std=np.std(f),
                         acc_ci_low=lo, acc_ci_high=hi))
        print(rows[-1], flush=True)
    cnn = CNNModel()
    Pc = np.stack([cnn.predict_proba(load_rgb(ROOT / p)) for p in te.path]); pc = Pc.argmax(1); preds["MobileNetV2 (fine-tuned CNN)"] = pc
    lo, hi = boot_ci(yte, pc, acc)
    rows.append(dict(model="MobileNetV2 (fine-tuned CNN)", acc_mean=acc(yte, pc), acc_std=np.nan, f1_mean=mf1(yte, pc), f1_std=np.nan, acc_ci_low=lo, acc_ci_high=hi))
    seeds = pd.DataFrame(rows); seeds.to_csv(OUT / "seeds_and_ci.csv", index=False)

    # ---------- 3. domain shift
    ds = []
    def eval_both(name, m, Xc, Xt):
        pc_, pt_ = m.predict(Xc), m.predict(Xt)
        ds.append(dict(model=name, commons_test_acc=acc(yte, pc_), trashnet_test_acc=acc(tn_test.y.values, pt_), trashnet_test_f1=mf1(tn_test.y.values, pt_)))
        print(ds[-1], flush=True)
    yp = tn_pool.y.values
    Xv_mix_h = np.concatenate([H["va"], H["tnv"]]); Xv_mix_e = np.concatenate([E["va"], E["tnv"]]); yv_mix = np.concatenate([yva, tn_val.y.values])
    eval_both("XGBoost tuned – Commons only", fit_xgb(xgb(0, **best_xgb), Xh, yh, H["va"], yva), H["te"], H["tnt"])
    eval_both("XGBoost tuned – Commons + TrashNet", fit_xgb(xgb(0, **best_xgb), np.concatenate([Xh, H["tnp"]]), np.concatenate([yh, yp]), Xv_mix_h, yv_mix), H["te"], H["tnt"])
    hyb = dict(max_depth=4, colsample_bytree=0.3)
    eval_both("Hybrid – Commons only", fit_xgb(xgb(0, **hyb), Xe, yh, E["va"], yva), E["te"], E["tnt"])
    eval_both("Hybrid – Commons + TrashNet", fit_xgb(xgb(0, **hyb), np.concatenate([Xe, E["tnp"]]), np.concatenate([yh, yp]), Xv_mix_e, yv_mix), E["te"], E["tnt"])
    pt = np.stack([cnn.predict_proba(load_rgb(ROOT / p)) for p in tn_test.path]).argmax(1)
    ds.append(dict(model="MobileNetV2 – Commons only", commons_test_acc=acc(yte, pc), trashnet_test_acc=acc(tn_test.y.values, pt), trashnet_test_f1=mf1(tn_test.y.values, pt)))
    pd.DataFrame(ds).to_csv(OUT / "domain_shift.csv", index=False)

    # ---------- 4. per-class analysis
    pcs = []
    for name in ["MobileNetV2 (fine-tuned CNN)", "Hybrid (CNN features + XGBoost)", "XGBoost – tuned"]:
        p = preds[name]; P_, R_, F_, S_ = precision_recall_fscore_support(yte, p, labels=range(len(SLUGS)), zero_division=0)
        for k in range(len(SLUGS)):
            lo, hi = boot_ci(yte, p, lambda a, b, k=k: f1_score(a, b, labels=[k], average="macro", zero_division=0), b=1000)
            pcs.append(dict(model=name, cls=NAMES[k], train_images=int((ytr == k).sum()), test_images=int(S_[k]),
                            precision=P_[k], recall=R_[k], f1=F_[k], f1_ci_low=lo, f1_ci_high=hi))
    pd.DataFrame(pcs).to_csv(OUT / "per_class.csv", index=False)
    cm = confusion_matrix(yte, pc, labels=range(len(SLUGS)))
    conf = sorted(((cm[i, j], NAMES[i], NAMES[j]) for i in range(len(SLUGS)) for j in range(len(SLUGS)) if i != j), reverse=True)[:6]
    pd.DataFrame(conf, columns=["count", "true", "predicted"]).to_csv(OUT / "top_confusions_cnn.csv", index=False)
    # paper learning curve (hybrid): keep a fraction of the paper TRAINING images (originals + their aug copies)
    lc = []; pk = LABEL2IDX["paper"]
    for frac in [0.25, 0.5, 0.75, 1.0]:
        r = []
        for s in SEEDS:
            g = np.random.default_rng(s); idx = np.where(ytr == pk)[0]
            drop = set(g.choice(idx, int(round(len(idx) * (1 - frac))), replace=False))
            keep = np.array([i not in drop for i in range(len(ytr))]); keep = np.concatenate([keep] * (AUG_COPIES + 1))
            m = fit_xgb(xgb(s, **hyb), Xe[keep], yh[keep], E["va"], yva); p = m.predict(E["te"])
            r.append(f1_score(yte, p, labels=[pk], average="macro", zero_division=0))
        lc.append(dict(paper_fraction=frac, paper_train_images=int(round((ytr == pk).sum() * frac)), paper_f1_mean=np.mean(r), paper_f1_std=np.std(r)))
        print(lc[-1], flush=True)
    pd.DataFrame(lc).to_csv(OUT / "paper_learning_curve.csv", index=False)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
