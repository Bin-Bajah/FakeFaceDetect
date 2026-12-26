import io, sys, zipfile
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_auc_score

files = {}
for z in (Path.home() / "Downloads").glob("drive-download-20261224T211214Z*.zip"):
    with zipfile.ZipFile(z) as f:
        for n in f.namelist():
            if n.endswith(".csv.gz"):
                files[Path(n).name] = pd.read_csv(io.BytesIO(f.read(n)), compression="gzip", dtype={"image_id": str})
print("files:", len(files))
if len(files) != 20:
    sys.exit("STOP: expected 20 files. Nothing saved.")
rows = []
for d in files.values():
    for (p, fold, seed, c), h in d.groupby(["protocol", "fold", "seed", "condition"]):
        rec = h[h.y_true == 1].y_pred.mean()
        fpr = h[h.y_true == 0].y_pred.mean()
        auc = roc_auc_score(h.y_true, h.prob_fake) if h.y_true.nunique() == 2 else float("nan")
        rows.append(dict(protocol=p, fold=fold, condition=c, seed=seed, auroc=auc,
                         recall=rec, bal_acc=(rec + 1 - fpr) / 2, fpr=fpr))
s = pd.DataFrame(rows).groupby(["protocol", "fold", "condition"])[["auroc", "recall", "bal_acc", "fpr"]].mean()
s.to_csv("outputs/mobilenet_summary.csv")
print(s.round(4).to_string())
