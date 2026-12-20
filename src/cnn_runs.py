"""Extra MobileNetV2 runs for the robustness experiments (same schedule as train_cnn.py).

    python cnn_runs.py --seed 1                 # same data, different seed
    python cnn_runs.py --seed 42 --mix 100      # + up to 100 TrashNet 'pool' images per class

Models -> models/extra/cnn_<tag>.pt, histories -> results/extra/cnn_<tag>_history.json
"""
import argparse
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from config import MODELS, RESULTS, SLUGS, DATA
from common import ImageDataset, build_mobilenet, load_split, train_tf, eval_tf, set_seed, LABEL2IDX
from train_cnn import run_epoch, EPOCHS_HEAD, EPOCHS_FT, BS

torch.set_num_threads(4)
OUT_M, OUT_R = MODELS / "extra", RESULTS / "extra"


def trashnet(split, per_class=None, seed=0):
    df = pd.read_csv(DATA / "trashnet_split.csv")
    df = df[df.split == split]
    if per_class:
        df = pd.concat([g.sample(min(per_class, len(g)), random_state=seed) for _, g in df.groupby("label")])
    df = df.reset_index(drop=True); df["y"] = df.label.map(LABEL2IDX)
    return df


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--mix", type=int, default=0)
    a = ap.parse_args()
    tag = f"seed{a.seed}" + (f"_mix{a.mix}" if a.mix else "")
    OUT_M.mkdir(parents=True, exist_ok=True); OUT_R.mkdir(parents=True, exist_ok=True)
    set_seed(a.seed)
    exists = lambda d: d[[(DATA.parent / p).exists() for p in d.path]].reset_index(drop=True)
    dtr, dva = exists(load_split("train")), exists(load_split("val"))
    if a.mix:
        dtr = pd.concat([dtr, trashnet("pool", a.mix, a.seed)], ignore_index=True)
        dva = pd.concat([dva, trashnet("val")], ignore_index=True)
    print(tag, "train", len(dtr), "val", len(dva), flush=True)
    g = torch.Generator().manual_seed(a.seed)
    tr = DataLoader(ImageDataset(dtr, train_tf), BS, shuffle=True, num_workers=3, generator=g)
    va = DataLoader(ImageDataset(dva, eval_tf), 64, num_workers=3)
    model = build_mobilenet()
    cnt = np.bincount(dtr.y, minlength=len(SLUGS))
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cnt.sum() / (len(SLUGS) * cnt), dtype=torch.float32), label_smoothing=0.1)
    hist, best = [], [0.0]

    def fit(epochs, opt, phase):
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for _ in range(epochs):
            trl, tra = run_epoch(model, tr, crit, opt); val, vaa = run_epoch(model, va, nn.CrossEntropyLoss()); sched.step()
            hist.append(dict(phase=phase, epoch=len(hist) + 1, train_loss=trl, train_acc=tra, val_loss=val, val_acc=vaa))
            if vaa > best[0]:
                best[0] = vaa; torch.save(model.state_dict(), OUT_M / f"cnn_{tag}.pt")
            print(f"{tag} ep{len(hist):02d} train {tra:.3f} val {vaa:.3f}", flush=True)

    for p in model.features.parameters():
        p.requires_grad = False
    fit(EPOCHS_HEAD, torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4), "head")
    for p in model.features[-5:].parameters():
        p.requires_grad = True
    fit(EPOCHS_FT, torch.optim.AdamW([{"params": model.features[-5:].parameters(), "lr": 2e-4},
                                      {"params": model.classifier.parameters(), "lr": 5e-4}], weight_decay=1e-4), "finetune")
    json.dump(hist, open(OUT_R / f"cnn_{tag}_history.json", "w"), indent=1)
    # test-set evaluation of the best-on-validation checkpoint
    from sklearn.metrics import accuracy_score, f1_score
    model.load_state_dict(torch.load(OUT_M / f"cnn_{tag}.pt")); model.eval()
    dte = exists(load_split("test")); ys, ps = [], []
    with torch.no_grad():
        for x, y in DataLoader(ImageDataset(dte, eval_tf), 64, num_workers=3):
            ps += model(x).argmax(1).tolist(); ys += y.tolist()
    res = dict(tag=tag, n_test=len(ys), best_val=best[0], test_acc=accuracy_score(ys, ps), test_macro_f1=f1_score(ys, ps, average="macro"))
    if a.mix:  # also evaluate on the held-out TrashNet test split (never trained on)
        dtn = trashnet("test"); yt, pt = [], []
        with torch.no_grad():
            for x, y in DataLoader(ImageDataset(dtn, eval_tf), 64, num_workers=3):
                pt += model(x).argmax(1).tolist(); yt += y.tolist()
        res.update(n_trashnet_test=len(yt), trashnet_acc=accuracy_score(yt, pt), trashnet_macro_f1=f1_score(yt, pt, average="macro"))
    json.dump(res, open(OUT_R / f"cnn_{tag}_test.json", "w"), indent=1); print(res, flush=True)
    print(tag, "best val", best[0])


if __name__ == "__main__":
    main()
