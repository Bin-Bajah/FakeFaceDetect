"""03_make_variants.py - compression variants (methodology, Code 6).

Test ladder : JPEG q = 90, 70, 50, 30 (Pillow, 4:2:0) for every test image in the pool, no resize.
Train views : 2 views per train/val image; JPEG quality random 30-95; with p = 0.5 also
              downscale by a factor 0.5-1.0 and upscale back to 256. Fixed seed.
External sets get nothing. WhatsApp/Telegram are NOT simulated here (real phone images, later).
Options: --root PATH (default = folder above src), --limit N (first N images per split, quick test).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

SEED = 2026
SIZE = 256
LADDER = [90, 70, 50, 30]
N_VIEWS = 2
Q_MIN, Q_MAX = 30, 95
P_RESCALE = 0.5
F_MIN, F_MAX = 0.5, 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "data" / "variants"
    log_dir = root / "outputs" / "variants"
    log_dir.mkdir(parents=True, exist_ok=True)

    pool = pd.read_csv(root / "outputs" / "pool" / "pool.csv")
    pool = pool.sort_values("image_id").reset_index(drop=True)
    pool["k"] = np.arange(len(pool))          # row number is fixed BEFORE any limit
    cols = ["image_id", "split", "part", "label", "family"]
    rows, bad = [], 0

    def folder(*p):
        d = out.joinpath(*p)
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ---- test ladder ----
    test = pool[pool.split == "test"]
    if a.limit:
        test = test.head(a.limit)
    for r in tqdm(test.itertuples(), total=len(test), desc="test ladder"):
        im = Image.open(root / r.path).convert("RGB")
        if im.size != (SIZE, SIZE):
            bad += 1
        for q in LADDER:
            dst = folder("test_jpeg", f"q{q}") / f"{r.image_id}.jpg"
            if not dst.exists():
                im.save(dst, format="JPEG", quality=q, subsampling=2)
            rows.append(dict(image_id=r.image_id, split="test", part=r.part, label=r.label,
                             family=r.family, variant=f"jpeg_q{q}", view=0, quality=q,
                             rescale=np.nan, path=dst.relative_to(root).as_posix()))

    # ---- training views (train + val) ----
    tv = pool[pool.split.isin(["train", "val"])]
    if a.limit:
        tv = pd.concat([tv[tv.split == s].head(a.limit) for s in ["train", "val"]])
    for r in tqdm(tv.itertuples(), total=len(tv), desc="train views"):
        im = Image.open(root / r.path).convert("RGB")
        if im.size != (SIZE, SIZE):
            bad += 1
        for v in range(1, N_VIEWS + 1):
            rng = np.random.default_rng([SEED, int(r.k), v])
            q = int(rng.integers(Q_MIN, Q_MAX + 1))
            coin = rng.random() < P_RESCALE
            f = float(rng.uniform(F_MIN, F_MAX))
            x = im
            if coin:
                n = max(1, round(SIZE * f))
                x = x.resize((n, n), Image.BILINEAR).resize((SIZE, SIZE), Image.BILINEAR)
            dst = folder("train_views", f"v{v}") / f"{r.image_id}.jpg"
            if not dst.exists():
                x.save(dst, format="JPEG", quality=q, subsampling=2)
            rows.append(dict(image_id=r.image_id, split=r.split, part=r.part, label=r.label,
                             family=r.family, variant=f"train_v{v}", view=v, quality=q,
                             rescale=(f if coin else np.nan), path=dst.relative_to(root).as_posix()))

    df = pd.DataFrame(rows)
    df.to_csv(log_dir / "variants_manifest.csv", index=False)
    print("\nFiles by variant and split:")
    print(df.groupby(["variant", "split"]).size().unstack(fill_value=0).to_string())
    tvs = df[df.variant.str.startswith("train_v")]
    if len(tvs):
        print(f"\nTraining views rescaled: {tvs.rescale.notna().mean():.3f} (expected about 0.5)")
        print(f"Training quality min/max: {tvs.quality.min()} / {tvs.quality.max()}")
    print(f"\nImages not 256x256: {bad}")
    print(f"Log: {log_dir / 'variants_manifest.csv'}  ({len(df)} rows)")


if __name__ == "__main__":
    main()