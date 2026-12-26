"""01a_select_sources.py - LivePortrait step 2 (methodology 3.1).

Picks 1,000 source faces from the real pool, about one third per ITA skin group
(seed 2026), and packages them for upload to Kaggle as a private dataset.

Run from the project root (replace YOURNAME with your Kaggle username):
  .\\venv\\Scripts\\python.exe src\\01a_select_sources.py YOURNAME
Then upload:
  kaggle datasets create -p data\\liveportrait_upload
"""
import json
import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "data" / "liveportrait_upload"
SEED, N = 2026, 1000
SLUG = "ffd-liveportrait-sources"


def main():
    if len(sys.argv) < 2:
        sys.exit("Give your Kaggle username, e.g.  python src\\01a_select_sources.py adammusa")
    user = sys.argv[1]
    m = pd.read_csv(ROOT / "outputs" / "manifest.csv")
    real = m[(m.label == 0) & (m.split != "external") & (m.skin_group != "unknown")]
    groups = ["light", "medium", "dark"]
    sizes = [N - 2 * (N // 3), N // 3, N // 3]  # 334, 333, 333
    pick = pd.concat([real[real.skin_group == g].sample(n=n, random_state=SEED)
                      for g, n in zip(groups, sizes)])

    if UP.exists():
        shutil.rmtree(UP)
    UP.mkdir(parents=True)
    with zipfile.ZipFile(UP / "sources.zip", "w", zipfile.ZIP_STORED) as z:
        for iid, p in zip(pick.image_id, pick.path):
            z.write(ROOT / p, f"sources/{iid}.png")
    pick[["image_id", "skin_group", "source", "split"]].to_csv(UP / "sources.csv", index=False)
    (UP / "dataset-metadata.json").write_text(json.dumps(
        {"title": SLUG, "id": f"{user}/{SLUG}", "licenses": [{"name": "other"}]}, indent=2))
    pick[["image_id", "skin_group", "source", "split"]].to_csv(
        ROOT / "outputs" / "pool" / "liveportrait_sources.csv", index=False)

    print(pick.groupby(["skin_group", "source"]).size().unstack(fill_value=0).to_string())
    print(f"\n{len(pick)} sources packaged in {UP}")
    print("Upload (private by default):  kaggle datasets create -p data\\liveportrait_upload")


if __name__ == "__main__":
    main()
