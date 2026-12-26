"""02_skin_tone.py - methodology data steps 11-12 (Code 5) and the main manifest.

First run:
  - ITA skin tone for every pool and external image (Code 5)
  - writes outputs/manifest.csv with the columns the methodology lists
  - writes outputs/skin/mst_annotations.csv: 1,200 test images to label by hand
    with the Monk Skin Tone scale (column mst_a1, values 1-10); the first 300 rows
    also get a second person's label (column mst_a2)
After the labels are filled in, run again:
  - merges MST into the manifest (MST 1-3 light, 4-7 medium, 8-10 dark)
  - weighted Cohen's kappa (quadratic): annotator 1 vs 2, and ITA group vs MST group

Run from the project root:  .\\venv\\Scripts\\python.exe src\\02_skin_tone.py
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from tqdm import tqdm

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SKIN = OUT / "skin"
ANNOT = SKIN / "mst_annotations.csv"
SEED = 2026
N_MST, N_SECOND = 1200, 300
GROUPS = ["light", "medium", "dark"]


# ---------- Code 5 ----------
def ita_skin_tone(path):
    bgr = cv2.imread(path)
    h, w = bgr.shape[:2]
    roi = bgr[int(.25 * h):int(.75 * h), int(.25 * w):int(.75 * w)]     # central face region
    ycc = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycc, (0, 133, 77), (255, 173, 127)) > 0          # skin-coloured pixels
    if mask.sum() < 500:
        return np.nan, "unknown"
    lab = cv2.cvtColor(roi.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)  # L in 0-100
    L, b = lab[..., 0][mask].mean(), lab[..., 2][mask].mean()
    ita = np.degrees(np.arctan2(L - 50, b))
    return ita, ("light" if ita > 41 else "medium" if ita > 10 else "dark")


def mst_group(v):
    if pd.isna(v):
        return np.nan
    v = int(v)
    return "light" if v <= 3 else "medium" if v <= 7 else "dark"


def kappa(a, b, labels=None):
    ok = a.notna() & b.notna()
    if ok.sum() < 2:
        return np.nan, int(ok.sum())
    return cohen_kappa_score(a[ok], b[ok], weights="quadratic", labels=labels), int(ok.sum())


def main():
    SKIN.mkdir(parents=True, exist_ok=True)
    pool = pd.read_csv(OUT / "pool" / "pool.csv")
    ext = pd.read_csv(OUT / "pool" / "external.csv").assign(split="external", family="", group_id=None)
    df = pd.concat([pool, ext], ignore_index=True)
    df["family"] = df.family.fillna("")
    df["method"] = df.method.fillna("")

    audit = pd.read_csv(OUT / "audit" / "manifest.csv", low_memory=False,
                        usecols=["rel_path", "width", "height", "format"])
    df = df.merge(audit.rename(columns={"width": "orig_width", "height": "orig_height",
                                        "format": "orig_format"}), on="rel_path", how="left")

    with ProcessPoolExecutor() as ex:
        res = list(tqdm(ex.map(ita_skin_tone, [str(ROOT / p) for p in df.path], chunksize=64),
                        total=len(df), desc="ITA"))
    df["ita"] = [r[0] for r in res]
    df["skin_group"] = [r[1] for r in res]

    # ---- MST annotation sheet (created once, never overwritten) ----
    if not ANNOT.exists():
        test = df[(df.split == "test") & (df.skin_group != "unknown")]
        per = N_MST // 3
        pick = pd.concat([g.sample(n=min(len(g), per), random_state=SEED)
                          for _, g in test.groupby("skin_group")])
        if len(pick) < N_MST:  # top up from any test image if a group was short
            rest = test.drop(pick.index)
            pick = pd.concat([pick, rest.sample(n=min(len(rest), N_MST - len(pick)), random_state=SEED)])
        pick = pick.sample(frac=1, random_state=SEED)  # shuffle so groups are mixed
        sheet = pick[["image_id", "path"]].reset_index(drop=True)
        sheet["mst_a1"] = ""
        sheet["mst_a2"] = ""
        sheet["second_annotator"] = [i < N_SECOND for i in range(len(sheet))]
        sheet.to_csv(ANNOT, index=False)
        print(f"MST annotation sheet written: {ANNOT} ({len(sheet)} images, "
              f"first {N_SECOND} also for a second person)")

    # ---- merge MST if labels exist ----
    ann = pd.read_csv(ANNOT)
    for c in ("mst_a1", "mst_a2"):
        ann[c] = pd.to_numeric(ann[c], errors="coerce")
    bad = ann[(ann.mst_a1 < 1) | (ann.mst_a1 > 10) | (ann.mst_a2 < 1) | (ann.mst_a2 > 10)]
    if len(bad):
        print(f"WARNING: {len(bad)} MST values outside 1-10; fix them in {ANNOT}")
    df = df.merge(ann[["image_id", "mst_a1", "mst_a2"]], on="image_id", how="left")
    df["mst"] = df.mst_a1
    df["mst_group"] = df.mst.map(mst_group)

    cols = ["image_id", "path", "source", "family", "method", "label", "group_id", "split",
            "orig_width", "orig_height", "orig_format", "ita", "skin_group", "mst", "mst_group",
            "part", "race", "gender", "age"]
    df[cols].to_csv(OUT / "manifest.csv", index=False)

    # ---- report ----
    counts = df.groupby(["split", "skin_group"]).size().unstack(fill_value=0)
    counts.to_csv(SKIN / "ita_counts.csv")
    print("\nITA skin groups by split:\n" + counts.to_string())
    print("\nITA skin groups, FairFace race (pool):\n" +
          df[df.source == "fairface"].groupby(["race", "skin_group"]).size().unstack(fill_value=0).to_string())

    n_done = int(ann.mst_a1.notna().sum())
    if n_done:
        k12, n12 = kappa(ann.mst_a1, ann.mst_a2, labels=list(range(1, 11)))
        lab = df[df.mst.notna() & (df.skin_group != "unknown")]
        k_im, n_im = kappa(lab.skin_group.map(GROUPS.index), lab.mst_group.map(GROUPS.index), labels=[0, 1, 2])
        kap = pd.DataFrame([dict(comparison="annotator 1 vs 2 (MST 1-10)", n=n12, kappa_quadratic=k12),
                            dict(comparison="ITA group vs MST group", n=n_im, kappa_quadratic=k_im)])
        kap.to_csv(SKIN / "kappa.csv", index=False)
        print(f"\nMST labels found: {n_done} of {len(ann)}\n" + kap.to_string(index=False))
    else:
        print(f"\nNo MST labels yet. Fill mst_a1 (and mst_a2 for the first {N_SECOND} rows) in:\n{ANNOT}")
    print(f"\nManifest written: {OUT / 'manifest.csv'} ({len(df):,} rows)")


if __name__ == "__main__":
    main()
