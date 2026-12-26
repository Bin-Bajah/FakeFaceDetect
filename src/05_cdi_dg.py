import io, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

files = {}
for pat in ["fusion_v2-*.zip", "drive-download-20261224T211214Z*.zip"]:
    for z in (Path.home() / "Downloads").glob(pat):
        with zipfile.ZipFile(z) as f:
            for n in f.namelist():
                if n.endswith(".csv.gz"):
                    files[Path(n).name] = pd.read_csv(io.BytesIO(f.read(n)), compression="gzip", dtype={"image_id": str})
print("files:", len(files))
if len(files) != 140:
    sys.exit("STOP: expected 140 files. Nothing saved.")
d = pd.concat(files.values(), ignore_index=True)
d = d[d.protocol == "LOGO"]
one = d[(d.model == d.model.iloc[0]) & (d.fold == "diffusion") & (d.seed == 0)]
print(one.groupby(["condition", "y_true"]).size().unstack(fill_value=0).to_string())

trapz = getattr(np, "trapezoid", None) or np.trapz
rows = []
for (m, fold, seed), g in d.groupby(["model", "fold", "seed"]):
    c = {k: h for k, h in g.groupby("condition")}
    au = {q: roc_auc_score(c[k].y_true, c[k].prob_fake) for q, k in
          [(30, "jpeg_q30"), (50, "jpeg_q50"), (70, "jpeg_q70"), (90, "jpeg_q90"), (100, "test_unseen")]}
    x = np.array(sorted(au), float)
    cdi = trapz([au[100] - au[int(q)] for q in x], x) / (x.max() - x.min())
    acc, bal = {}, {}
    for k in ["test_seen", "test_unseen"]:
        h = c[k]
        ok = h.y_pred == h.y_true
        acc[k] = ok.mean()
        bal[k] = (ok[h.y_true == 0].mean() + ok[h.y_true == 1].mean()) / 2
    rows.append(dict(model=m, fold=fold, seed=seed, clean=au[100], q90=au[90], q70=au[70],
                     q50=au[50], q30=au[30], cdi=cdi,
                     dG_acc=acc["test_seen"] - acc["test_unseen"],
                     dG_bal=bal["test_seen"] - bal["test_unseen"]))
r = pd.DataFrame(rows)
r.to_csv("outputs/metrics_cdi_dg.csv", index=False)
s = r.drop(columns="seed").groupby(["model", "fold"]).mean()
print(s.round(4).to_string())
print(s.groupby("model").mean().round(4).to_string())
