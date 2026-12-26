import shutil, sys
from pathlib import Path
import pandas as pd

man = Path("outputs/manifest.csv")
lab = Path("outputs/skin/mst_v2/labels_a1.csv")
bak = Path("outputs/manifest_before_mst_merge.csv")

def norm(s):
    return s.str.strip().str.replace("\\", "/", regex=False).str.lower()

m = pd.read_csv(man, dtype=str, keep_default_na=False)
a = pd.read_csv(lab, dtype=str, keep_default_na=False)
ak = norm(a["path"])
key = norm(m["path"])
v = pd.to_numeric(a["mst"], errors="coerce")
if ak.duplicated().any() or not v.isin(range(1, 11)).all():
    sys.exit("STOP: duplicate paths or bad mst values. Nothing changed.")
look = dict(zip(ak, v.astype(int)))
hit = key.isin(look)
print("labels:", len(a), "matched rows:", hit.sum())
if len(a) != 1200 or hit.sum() != 1200 or key[hit].nunique() != 1200:
    print("label paths:", a["path"].head(3).tolist())
    print("manifest paths:", m["path"].head(3).tolist())
    sys.exit("STOP: expected 1200 matches. Nothing changed.")
if not bak.exists():
    shutil.copy2(man, bak)
mst = key[hit].map(look)
m["mst"] = ""
m["mst_group"] = ""
m.loc[hit, "mst"] = mst.astype(str)
m.loc[hit, "mst_group"] = mst.map(lambda x: "light" if x <= 3 else "medium" if x <= 7 else "dark")
tmp = man.with_suffix(".tmp")
m.to_csv(tmp, index=False)
tmp.replace(man)
print(m.loc[hit, "mst_group"].value_counts())
print(pd.crosstab(m.loc[hit, "split"], m.loc[hit, "mst_group"]))
print("SAVED. rows:", len(m))
