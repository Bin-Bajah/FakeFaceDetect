"""01_build_pool.py - methodology data steps 4-10 (Codes 1-4).

  4. Families (Table A2)            gan / diffusion / faceswap / reenact
  5. Sampling caps (Table A3)       seed 2026, 10% buffer to replace near-duplicates
  6. Harmonise (Code 1)             RGB, shorter side 256 bicubic, centre crop, PNG
  7. Near-duplicates                pHash, Hamming <= 4, removed per source and reported
  8. Group IDs (Code 2)             union-find; DeepFakeFace fakes joined to their wiki photo,
                                    LivePortrait reenactments joined to their source image
  9. Splits (Code 3)                70/10/20 by group, seed 2026; asserted group-disjoint
 10. LOGO folds (Code 4)            written once the reenactment family exists

Reenactment family: after 01a, put data/reenact/manifest.csv with columns
  file             (path of the PNG, relative to the project root)
  source_image_id  (image_id of the real pool image it was made from)
then run this script again; existing outputs are reused, only new parts are added.

Run from the project root:  .\\venv\\Scripts\\python.exe src\\01_build_pool.py
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
POOL_DIR = ROOT / "data" / "pool"
EXT_DIR = ROOT / "data" / "external"
REENACT = ROOT / "data" / "reenact" / "manifest.csv"
OUT = ROOT / "outputs" / "pool"
MANIFEST = ROOT / "outputs" / "audit" / "manifest.csv"

SEED = 2026
SIZE = 256
HAMMING = 4
BUFFER = 1.10
FAMILIES = ["gan", "diffusion", "faceswap", "reenact"]
SCALE = float(__import__("os").environ.get("FFD_CAP_SCALE", "1"))  # testing only

# (part, label, family, cap, pandas query on the audit manifest)  - Table A3
POOL_PARTS = [
    ("gan_stylegan",       1, "gan",       3000, "source=='140k' and label=='fake'"),
    ("diff_text2img",      1, "diffusion", 1500, "source=='deepfakeface' and subset=='text2img'"),
    ("diff_inpainting",    1, "diffusion", 1500, "source=='deepfakeface' and subset=='inpainting'"),
    ("swap_insightface",   1, "faceswap",  3000, "source=='deepfakeface' and subset=='insight'"),
    ("real_ffhq",          0, "",          4000, "source=='140k' and label=='real'"),
    ("real_imdbwiki",      0, "",          4000, "source=='deepfakeface' and subset=='wiki'"),
    ("real_fairface_black", 0, "",         2000, "source=='fairface' and race=='Black'"),
    # the other 2,000 FairFace images are spread equally over the other six groups (below)
]
FAIRFACE_OTHER = 2000
EXT_PARTS = [
    ("ext_ffgenai_real",    0, 1000, "source=='ffgenai' and label=='real'"),
    ("ext_ffgenai_fake",    1, 1000, "source=='ffgenai' and label=='fake'"),
    ("ext_deepdetect_real", 0, 1000, "source=='deepdetect2025' and label=='real'"),
    ("ext_deepdetect_fake", 1, 1000, "source=='deepdetect2025' and label=='fake'"),
]


# ---------- Code 1 ----------
def harmonise(src, dst, size=SIZE):
    im = Image.open(src).convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - size) // 2, (h - size) // 2
    im = im.crop((left, top, left + size, top + size))
    im.save(dst, format="PNG")
    return im


def harmonise_and_hash(job):
    src, dst = job
    dst = Path(dst)
    if dst.exists():
        im = Image.open(dst).convert("RGB")
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        im = harmonise(src, dst)
    return int(str(imagehash.phash(im)), 16)


def image_id(rel_path: str) -> str:
    return Path(rel_path).with_suffix("").as_posix().replace("/", "__")


def cap(n):
    return max(1, round(n * SCALE))


def take(df, n, seed=SEED):
    n = min(len(df), n)
    return df.sample(n=n, random_state=seed)


# ---------- pHash distances ----------
def close_pairs(ha, hb=None, chunk=500):
    """Pairs (i, j) with Hamming distance <= HAMMING; within ha (i < j) or between ha and hb."""
    same = hb is None
    hb = ha if same else hb
    pairs = []
    for s in range(0, len(ha), chunk):
        d = np.bitwise_count(ha[s:s + chunk, None] ^ hb[None, :])
        i, j = np.nonzero(d <= HAMMING)
        i = i + s
        keep = i < j if same else np.ones(len(i), bool)
        pairs.append(np.stack([i[keep], j[keep]], 1))
    return np.concatenate(pairs) if pairs else np.empty((0, 2), int)


# ---------- Code 2 ----------
parent: dict = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def union(a, b):
    parent[find(a)] = find(b)


# ---------- Code 3 ----------
def group_split(part, seed=SEED):
    g = part["group_id"]
    gss = GroupShuffleSplit(1, test_size=0.20, random_state=seed)
    trval_i, test_i = next(gss.split(part, groups=g))
    trval = part.iloc[trval_i]
    gss = GroupShuffleSplit(1, test_size=0.125, random_state=seed)  # 0.125 x 0.8 = 0.10
    tr_i, val_i = next(gss.split(trval, groups=trval["group_id"]))
    part.loc[trval.index[tr_i], "split"] = "train"
    part.loc[trval.index[val_i], "split"] = "val"
    part.loc[part.index[test_i], "split"] = "test"
    return part


# ---------- Code 4 ----------
def logo_fold(df, held_out):
    real, fake = df[df.label == 0], df[df.label == 1]
    seen = fake[fake.family != held_out]
    return {
        "train": pd.concat([real[real.split == "train"], seen[seen.split == "train"]]),
        "val": pd.concat([real[real.split == "val"], seen[seen.split == "val"]]),
        "test_seen": pd.concat([real[real.split == "test"], seen[seen.split == "test"]]),
        "test_unseen": pd.concat([real[real.split == "test"], fake[fake.family == held_out]]),
    }


def run_harmonise(df, out_dir, desc):
    jobs = [(str(RAW / r), str(out_dir / f"{i}.png")) for r, i in zip(df.rel_path, df.image_id)]
    with ProcessPoolExecutor() as ex:
        hashes = list(tqdm(ex.map(harmonise_and_hash, jobs, chunksize=64), total=len(jobs), desc=desc))
    df = df.copy()
    df["path"] = [Path(j[1]).relative_to(ROOT).as_posix() for j in jobs]
    df["phash"] = np.array(hashes, dtype=np.uint64)
    return df


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(MANIFEST, low_memory=False)
    m = m[m.error.isna() | (m.error == "")]

    # ---- step 5: sample pool parts (with buffer) ----
    picks = []
    for part, label, fam, n, q in POOL_PARTS:
        s = take(m.query(q), round(cap(n) * BUFFER)).assign(part=part, label_int=label, family=fam, cap=cap(n))
        picks.append(s)
    others = m.query("source=='fairface' and race!='Black' and race==race")
    groups = sorted(others.race.unique())
    base, extra = divmod(cap(FAIRFACE_OTHER), len(groups))
    for k, r in enumerate(groups):
        n = base + (1 if k < extra else 0)
        picks.append(take(others[others.race == r], round(n * BUFFER))
                     .assign(part=f"real_fairface_{r.replace(' ', '_')}", label_int=0, family="", cap=n))
    pool = pd.concat(picks, ignore_index=True)
    pool["image_id"] = pool.rel_path.map(image_id)

    # ---- step 6: harmonise + pHash ----
    pool = run_harmonise(pool, POOL_DIR, "harmonising pool")

    # ---- step 8: person IDs -> groups (Code 2) ----
    def person_ids(r):
        if r.source == "deepfakeface":
            return [f"wiki:{r.source_key}"]  # fakes and wiki photos share the IMDB-WIKI key
        return []
    pool["person_ids"] = pool.apply(person_ids, axis=1)

    if REENACT.exists():
        re = pd.read_csv(REENACT)
        src_pid = dict(zip(pool.image_id, pool.person_ids))
        rows = []
        for f, sid in zip(re.file, re.source_image_id):
            pid = src_pid.get(sid) or [sid]
            rows.append(dict(image_id=image_id(f), path=Path(f).as_posix(), source="liveportrait",
                             subset="reenact", part="reenact_liveportrait", label_int=1,
                             family="reenact", method="LivePortrait", cap=len(re), person_ids=pid,
                             rel_path=f))
        rdf = pd.DataFrame(rows)
        with ProcessPoolExecutor() as ex:
            rdf["phash"] = np.array(list(ex.map(harmonise_and_hash,
                                                [(str(ROOT / p), str(ROOT / p)) for p in rdf.path])), np.uint64)
        # a real image that was used as a LivePortrait source gets its own ID in its person list
        used = set(re.source_image_id)
        pool["person_ids"] = [p if (i not in used or p) else [i]
                              for i, p in zip(pool.image_id, pool.person_ids)]
        pool = pd.concat([pool, rdf], ignore_index=True)

    parent.clear()
    for ids in pool.person_ids:
        for other in ids[1:]:
            union(ids[0], other)
    pool["group_id"] = [find(ids[0]) if ids else img for ids, img in zip(pool.person_ids, pool.image_id)]

    # ---- step 7: near-duplicates (only between different groups; linked pairs stay together) ----
    pairs = close_pairs(pool.phash.to_numpy())
    g = pool.group_id.to_numpy()
    removed = np.zeros(len(pool), bool)
    for i, j in pairs:
        if g[i] != g[j] and not removed[i] and not removed[j]:
            removed[j] = True
    pool["dup_removed"] = removed
    dedup_rep = pool.groupby("part").agg(sampled=("image_id", "size"), dup_removed=("dup_removed", "sum"))
    kept = pool[~pool.dup_removed]
    pool = pd.concat([grp.head(int(grp.cap.iloc[0])) for _, grp in kept.groupby("part", sort=False)],
                     ignore_index=True)

    # ---- step 9: splits (Code 3) ----
    # Reals are split once; a fake whose group already contains a real image takes that
    # group's split (so the assert below holds); remaining fakes are split per family.
    pool["split"] = None
    real = group_split(pool[pool.label_int == 0].copy())
    pool.loc[real.index, "split"] = real.split
    gsplit = dict(zip(real.group_id, real.split))
    for fam in [f for f in FAMILIES if f in set(pool.family)]:
        idx = pool.index[(pool.label_int == 1) & (pool.family == fam)]
        inherit = pool.loc[idx, "group_id"].map(gsplit)
        pool.loc[idx, "split"] = inherit
        rest = pool.loc[idx[inherit.isna().to_numpy()]].copy()
        if len(rest):
            rest = group_split(rest)
            pool.loc[rest.index, "split"] = rest.split
            gsplit.update(zip(rest.group_id, rest.split))  # later families inherit these groups
    assert pool.split.notna().all()
    assert pool.groupby("group_id")["split"].nunique().max() == 1, "group appears in two splits"

    # ---- external test sets (no pHash overlap with the pool) ----
    ext = pd.concat([take(m.query(q), round(cap(n) * BUFFER)).assign(part=p, label_int=lab, cap=cap(n))
                     for p, lab, n, q in EXT_PARTS], ignore_index=True)
    ext["image_id"] = ext.rel_path.map(image_id)
    ext = run_harmonise(ext, EXT_DIR, "harmonising external")
    ov = close_pairs(ext.phash.to_numpy(), pool.phash.to_numpy())
    ext["overlaps_pool"] = False
    ext.loc[ext.index[np.unique(ov[:, 0])], "overlaps_pool"] = True
    ext_rep = ext.groupby("part").agg(sampled=("image_id", "size"), overlaps_pool=("overlaps_pool", "sum"))
    ext = pd.concat([grp.head(int(grp.cap.iloc[0])) for _, grp in ext[~ext.overlaps_pool].groupby("part", sort=False)],
                    ignore_index=True)

    # ---- outputs ----
    pool["label"] = pool.label_int
    ext["label"] = ext.label_int
    pool["phash"] = pool.phash.map(lambda h: f"{int(h):016x}")
    ext["phash"] = ext.phash.map(lambda h: f"{int(h):016x}")
    cols = ["image_id", "path", "label", "family", "part", "source", "subset", "method",
            "group_id", "split", "race", "gender", "age", "rel_path", "phash"]
    pool.reindex(columns=cols).to_csv(OUT / "pool.csv", index=False)
    ext.reindex(columns=[c for c in cols if c not in ("family", "group_id", "split")]).to_csv(
        OUT / "external.csv", index=False)

    all_rows = pd.read_csv(OUT / "pool.csv")
    summary = all_rows.groupby(["part", "split"]).size().unstack(fill_value=0)
    summary["total"] = summary.sum(axis=1)
    summary.to_csv(OUT / "split_summary.csv")
    dedup_rep["in_pool"] = all_rows.groupby("part").size()
    dedup_rep.to_csv(OUT / "dedup_report.csv")
    ext_rep["in_external"] = ext.groupby("part").size()
    ext_rep.to_csv(OUT / "external_report.csv")

    folds_dir = OUT / "folds"
    present = [f for f in FAMILIES if f in set(pool.family)]
    if present == FAMILIES:
        folds_dir.mkdir(exist_ok=True)
        for fam in FAMILIES:
            fold = logo_fold(pool, fam)
            pd.concat([d.assign(fold_part=k) for k, d in fold.items()])[
                ["image_id", "path", "label", "family", "group_id", "split", "fold_part"]
            ].to_csv(folds_dir / f"fold_{fam}.csv", index=False)
        fold_msg = f"LOGO folds written to {folds_dir}"
    else:
        fold_msg = "LOGO folds NOT written yet: the reenactment family (LivePortrait) is missing."

    print("\nPool by part and split:\n" + summary.to_string())
    print(f"\nNear-duplicates (pHash <= {HAMMING}, different groups):\n" + dedup_rep.to_string())
    print("\nExternal test sets:\n" + ext_rep.to_string())
    print("\n" + fold_msg)
    print(f"Done in {time.time() - t0:.0f} s.")


if __name__ == "__main__":
    main()
