import pandas as pd
from pathlib import Path
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pool = pd.read_csv("outputs/pool/pool.csv", low_memory=False)
raw = pd.read_csv("outputs/audit/manifest.csv", low_memory=False,
                  usecols=["rel_path", "width", "height", "format", "bytes"])
re_ = pool.family == "reenact"
d = pool[~re_].merge(raw, on="rel_path", how="left", validate="many_to_one")
assert d[["width", "height", "format", "bytes"]].notna().all().all(), "metadata missing"

X = pd.get_dummies(d[["width", "height", "bytes", "format"]], columns=["format"], dtype=float)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
cv = StratifiedKFold(5, shuffle=True, random_state=2026)
s = cross_val_score(model, X, d.label, cv=cv, scoring="roc_auc")

pd.DataFrame(dict(fold=range(1, 6), auroc=s, n=len(d))).to_csv(
    "outputs/audit/shortcut_audit.csv", index=False)
print("images used:", len(d), "| reenactment left out:", int(re_.sum()))
print("AUROC per fold:", s.round(4).tolist())
print("MEAN AUROC:", round(s.mean(), 4), "| bias flag (> 0.70):", bool(s.mean() > 0.70))

sizes = {}
for p in pool[re_].path:
    f = Path(str(p).replace("\\", "/"))
    if f.exists():
        with Image.open(f) as im:
            sizes[(im.size, im.format)] = sizes.get((im.size, im.format), 0) + 1
print("reenactment files on laptop (size, format): count")
print(sorted(sizes.items(), key=lambda x: -x[1])[:5])
