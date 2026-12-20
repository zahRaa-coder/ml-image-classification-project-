"""Group-aware split of TrashNet for the domain-shift experiment -> data/trashnet_split.csv

TrashNet photos of the same object from slightly different angles are near-duplicates, so
images are grouped by MobileNetV2 (ImageNet) embedding cosine similarity >= 0.92 and every
group stays in ONE part:
  test  50 %  - external test set (never used for training)
  val   10 %  - checkpoint selection for the mixed model
  pool  40 %  - images that may be added to training (domain-shift mitigation)
"""
import numpy as np
import pandas as pd
import torch
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
from config import ROOT, DATA, SLUGS, SEED, TRASHNET_DIR
from common import build_mobilenet, LABEL2IDX
from train_hybrid import embeddings

SIM = 0.92


def main():
    torch.set_num_threads(4)
    rows = [(str(p.relative_to(ROOT)), s) for s in SLUGS for p in sorted((TRASHNET_DIR / s).glob("*.jpg"))]
    df = pd.DataFrame(rows, columns=["path", "label"]); df["y"] = df.label.map(LABEL2IDX)
    E = embeddings(build_mobilenet().eval(), df)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    _, df["group"] = connected_components((E @ E.T) >= SIM, directed=False)
    folds = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    df["fold"] = -1
    for k, (_, idx) in enumerate(folds.split(df, df.label, df.group)):
        df.loc[idx, "fold"] = k
    df["split"] = df.fold.map(lambda k: "test" if k < 5 else "val" if k == 5 else "pool")
    df.drop(columns=["fold", "y"]).to_csv(DATA / "trashnet_split.csv", index=False)
    print(df.groupby(["label", "split"]).size().unstack())
    print("groups:", df.group.nunique(), "for", len(df), "images")


if __name__ == "__main__":
    main()
