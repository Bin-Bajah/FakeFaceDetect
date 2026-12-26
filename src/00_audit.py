"""00_audit.py - Stage 0 audit of every raw source (methodology, data step 3).

Counts every image and reads its header (width, height, format, colour mode,
file size). Writes to outputs/audit/:
  manifest.csv     one row per image (reused later by 01_build_pool)
  summary.csv      per source / subset / label: counts, formats, resolution range
  resolutions.csv  three most common resolutions per source / subset / label
  sources.csv      licence, URL, role and documented generation method per source
  caps_check.csv   Table A3 sampling caps vs images available
  checks.txt       DeepFakeFace source-link check and FairFace label check

Run from the project root:
  .\\venv\\Scripts\\python.exe src\\00_audit.py
Optional: pass a different project root as the first argument.
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs" / "audit"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

DFF_METHOD = {
    "text2img": "Stable Diffusion 1.5 text-to-image",
    "inpainting": "Stable Diffusion inpainting",
    "insight": "InsightFace face swap",
}

SOURCES = {
    "140k": dict(
        folder="xhlulu__140k-real-and-fake-faces",
        licence="Other (see Kaggle page; to be checked)",
        url="https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces",
        role="GAN family (fakes); FFHQ real faces for the pool",
        method="StyleGAN (dataset description; not verified)",
    ),
    "deepdetect2025": dict(
        folder="ayushmandatta1__deepdetect-2025",
        licence="Apache-2.0",
        url="https://www.kaggle.com/datasets/ayushmandatta1/deepdetect-2025",
        role="Reference-protocol reproduction; external test set",
        method="Not documented (external test only)",
    ),
    "ffgenai": dict(
        folder="argonautex__flickr-face-hq-and-genai-dataset-ff-genai",
        licence="CC-BY-SA-3.0",
        url="https://www.kaggle.com/datasets/argonautex/flickr-face-hq-and-genai-dataset-ff-genai",
        role="Real pool (FFHQ part); reference reproduction; external test set",
        method="Not documented (external test only)",
    ),
    "deepfakeface": dict(
        folder="OpenRL__DeepFakeFace",
        licence="openrail (Hugging Face card)",
        url="https://huggingface.co/datasets/OpenRL/DeepFakeFace",
        role="Diffusion and face-swap families; IMDB-WIKI real faces",
        method="SD 1.5 text-to-image; SD inpainting; InsightFace swap",
    ),
    "fairface": dict(
        folder="joojs__fairface",
        licence="CC BY 4.0",
        url="https://github.com/joojs/fairface",
        role="Darker-skinned real faces for the pool; LivePortrait source faces",
        method="Real only (Padding=0.25 variant)",
    ),
}


def classify(source: str, parts: tuple[str, ...]):
    """Return (subset, label, method, source_key) from a path relative to the source folder."""
    low = [p.lower() for p in parts]
    if source == "140k":          # real_vs_fake/real-vs-fake/{split}/{real|fake}/file
        label = low[-2] if low[-2] in ("real", "fake") else "unknown"
        method = SOURCES[source]["method"] if label == "fake" else ""
        return low[-3], label, method, ""
    if source == "deepdetect2025":  # ddata/{split}/{real|fake}/file
        label = low[-2] if low[-2] in ("real", "fake") else "unknown"
        method = SOURCES[source]["method"] if label == "fake" else ""
        return low[-3], label, method, ""
    if source == "ffgenai":       # dataset/{real|fake}/file
        label = low[-2] if low[-2] in ("real", "fake") else "unknown"
        method = SOURCES[source]["method"] if label == "fake" else ""
        return "all", label, method, ""
    if source == "deepfakeface":  # {wiki|text2img|inpainting|insight}/NN/file
        sub = low[0]
        key = f"{parts[-2]}/{Path(parts[-1]).stem}"
        if sub == "wiki":
            return sub, "real", "", key
        return sub, ("fake" if sub in DFF_METHOD else "unknown"), DFF_METHOD.get(sub, ""), key
    if source == "fairface":      # {train|val}/file
        return low[0], "real", "", ""
    return "", "unknown", "", ""


def list_files(source: str) -> list[tuple[str, str]]:
    base = RAW / SOURCES[source]["folder"]
    rows = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "docs"]
        for f in filenames:
            if Path(f).suffix.lower() in IMG_EXT:
                rows.append((source, os.path.join(dirpath, f)))
    return rows


def read_header(path: str):
    try:
        size = os.path.getsize(path)
        with Image.open(path) as im:
            return im.width, im.height, im.format, im.mode, size, ""
    except Exception as e:  # unreadable or corrupt header
        return None, None, None, None, None, type(e).__name__


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    files = []
    for s in SOURCES:
        if not (RAW / SOURCES[s]["folder"]).exists():
            print(f"WARNING: {s} folder missing, skipped")
            continue
        found = list_files(s)
        print(f"{s:15s} {len(found):>8,} image files")
        files += found

    paths = [p for _, p in files]
    workers = max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        headers = list(tqdm(ex.map(read_header, paths, chunksize=1000),
                            total=len(paths), desc="reading headers"))

    rows = []
    for (s, p), h in zip(files, headers):
        rel_src = Path(p).relative_to(RAW / SOURCES[s]["folder"])
        subset, label, method, key = classify(s, rel_src.parts)
        rows.append(dict(source=s, subset=subset, label=label, method=method,
                         rel_path=Path(p).relative_to(RAW).as_posix(), source_key=key,
                         width=h[0], height=h[1], format=h[2], mode=h[3],
                         bytes=h[4], error=h[5]))
    m = pd.DataFrame(rows)

    # FairFace labels (race, gender, age)
    ff_dir = RAW / SOURCES["fairface"]["folder"]
    ff_csv = [ff_dir / "fairface_label_train.csv", ff_dir / "fairface_label_val.csv"]
    ff_note = "FairFace label files not found"
    if all(c.exists() for c in ff_csv):
        lab = pd.concat([pd.read_csv(c) for c in ff_csv], ignore_index=True)
        lab["rel_path"] = SOURCES["fairface"]["folder"] + "/" + lab["file"].astype(str)
        m = m.merge(lab[["rel_path", "race", "gender", "age"]], on="rel_path", how="left")
        ffm = m[m.source == "fairface"]
        ff_note = (f"FairFace: {len(lab):,} labels, {len(ffm):,} images, "
                   f"{int(ffm.race.isna().sum()):,} images without a label")
    else:
        m[["race", "gender", "age"]] = None

    m.to_csv(OUT / "manifest.csv", index=False)

    ok = m[m.error == ""]
    g = ["source", "subset", "label", "method"]
    summ = m.groupby(g, dropna=False).agg(
        n=("rel_path", "size"),
        n_unreadable=("error", lambda e: int((e != "").sum())),
    ).join(ok.groupby(g, dropna=False).agg(
        formats=("format", lambda x: "; ".join(f"{k} {v}" for k, v in x.value_counts().items())),
        modes=("mode", lambda x: "; ".join(f"{k} {v}" for k, v in x.value_counts().items())),
        w_min=("width", "min"), w_med=("width", "median"), w_max=("width", "max"),
        h_min=("height", "min"), h_med=("height", "median"), h_max=("height", "max"),
        pct_square=("width", lambda w: round(100 * (w == ok.loc[w.index, "height"]).mean(), 1)),
        mean_kb=("bytes", lambda b: round(b.mean() / 1024, 1)),
    )).reset_index()
    summ.to_csv(OUT / "summary.csv", index=False)

    res = (ok.groupby(["source", "subset", "label", "width", "height"]).size()
             .rename("n").reset_index()
             .sort_values(["source", "subset", "label", "n"], ascending=[True, True, True, False])
             .groupby(["source", "subset", "label"]).head(3))
    res.to_csv(OUT / "resolutions.csv", index=False)

    src = pd.DataFrame([dict(source=k, **{kk: vv for kk, vv in v.items() if kk != "folder"},
                             folder=v["folder"], n_images=int((m.source == k).sum()))
                        for k, v in SOURCES.items()])
    src.to_csv(OUT / "sources.csv", index=False)

    def avail(q):
        return int(len(ok.query(q))) if len(ok) else 0

    caps = [
        ("Fake: GAN (StyleGAN, 140k)", 3000, "source=='140k' and label=='fake'"),
        ("Fake: diffusion text-to-image (DFF)", 1500, "source=='deepfakeface' and subset=='text2img'"),
        ("Fake: diffusion inpainting (DFF)", 1500, "source=='deepfakeface' and subset=='inpainting'"),
        ("Fake: face-swap InsightFace (DFF)", 3000, "source=='deepfakeface' and subset=='insight'"),
        ("Fake: face-reenactment (LivePortrait)", 3000, None),
        ("Real: FFHQ (140k)", 4000, "source=='140k' and label=='real'"),
        ("Real: IMDB-WIKI (DFF wiki)", 4000, "source=='deepfakeface' and subset=='wiki'"),
        ("Real: FairFace Black", 2000, "source=='fairface' and race=='Black'"),
        ("Real: FairFace other six groups", 2000, "source=='fairface' and race!='Black' and race==race"),
        ("External test: FF-GenAI real", 1000, "source=='ffgenai' and label=='real'"),
        ("External test: FF-GenAI fake", 1000, "source=='ffgenai' and label=='fake'"),
        ("External test: DeepDetect2025 real", 1000, "source=='deepdetect2025' and label=='real'"),
        ("External test: DeepDetect2025 fake", 1000, "source=='deepdetect2025' and label=='fake'"),
    ]
    cap_rows = []
    for part, need, q in caps:
        a = avail(q) if q else 0
        status = "generate in step 6" if q is None else ("ok" if a >= need else "SHORT")
        cap_rows.append(dict(part=part, cap=need, available_before_dedup=a, status=status))
    pd.DataFrame(cap_rows).to_csv(OUT / "caps_check.csv", index=False)

    dff = m[m.source == "deepfakeface"]
    wiki_keys = set(dff.loc[dff.subset == "wiki", "source_key"])
    link_lines = []
    for sub in DFF_METHOD:
        keys = dff.loc[dff.subset == sub, "source_key"]
        link_lines.append(f"DeepFakeFace {sub}: {len(keys):,} fakes, "
                          f"{int((~keys.isin(wiki_keys)).sum()):,} without a matching wiki source")
    checks = "\n".join(link_lines + [ff_note,
                       f"Unlabelled paths (label=='unknown'): {int((m.label == 'unknown').sum()):,}",
                       f"Unreadable images: {int((m.error != '').sum()):,}"])
    (OUT / "checks.txt").write_text(checks + "\n", encoding="utf-8")

    pd.set_option("display.width", 200)
    print("\n" + summ[["source", "subset", "label", "n", "n_unreadable", "formats",
                       "w_min", "w_max", "h_min", "h_max", "pct_square"]].to_string(index=False))
    print("\n" + pd.DataFrame(cap_rows).to_string(index=False))
    print("\n" + checks)
    print(f"\nDone in {time.time() - t0:.0f} s. Files written to {OUT}")


if __name__ == "__main__":
    main()
