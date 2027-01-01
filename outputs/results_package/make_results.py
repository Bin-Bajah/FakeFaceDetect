import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = "outputs/results_package/"
a = pd.read_csv("app_data/results/final/all_runs.csv")
a["protocol"] = a.protocol.str.upper()
key = ["protocol", "model", "condition"]
met = ["acc", "bal_acc", "auroc", "precision", "recall", "f1", "mcc", "fpr"]

g = a.groupby(key)
full = g[met].agg(["mean", "std"])
full.columns = ["_".join(c) for c in full.columns]
full.insert(0, "runs", g.size())
full.round(4).to_csv(out + "metrics_all_conditions.csv")

print("=== RUNS AND MISSING VALUES ===")
chk = pd.DataFrame({"runs": g.size(), "missing": g[met].apply(lambda d: int(d.isna().sum().sum()))})
print(chk.to_string())

print("=== EXTERNAL (means) ===")
ext = full[full.index.get_level_values("condition") == "external"]
ext.round(4).to_csv(out + "external_results.csv")
print(ext[["runs"] + [m + "_mean" for m in met]].round(4).to_string())

def pick(proto):
    p = a[a.protocol.str.contains(proto)]
    if proto == "LOGO":
        return p[p.condition == "test_unseen"]
    return p[p.condition.str.startswith("test")]

ran = pick("RANDOM").groupby("model")[["acc", "bal_acc"]].mean()
logo = pick("LOGO").groupby("model")[["acc", "bal_acc"]].mean()
t = ran.add_prefix("random_").join(logo.add_prefix("logo_"), how="inner")
for c in ["acc", "bal_acc"]:
    t["delta_L_" + c] = t["random_" + c] - t["logo_" + c]
t.round(4).to_csv(out + "delta_L.csv")
print("=== DELTA L ===")
print(t.round(4).to_string())

ax = t[["delta_L_acc", "delta_L_bal_acc"]].plot.bar(figsize=(9, 5))
ax.set_ylabel("Delta L (random minus LOGO unseen)")
plt.tight_layout(); plt.savefig(out + "delta_L.png", dpi=150); plt.close()

for proto in ["RANDOM", "LOGO", "REFERENCE"]:
    c = pick(proto).groupby("model")[["TN", "FP", "FN", "TP"]].mean()
    if not len(c):
        print("No test rows for", proto); continue
    c.round(1).to_csv(out + f"confusion_{proto}.csv")
    cols = 3
    rows = int(np.ceil(len(c) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows), squeeze=False)
    for x in axes.ravel():
        x.axis("off")
    for x, (name, r) in zip(axes.ravel(), c.iterrows()):
        m = np.array([[r.TN, r.FP], [r.FN, r.TP]])
        x.axis("on")
        x.imshow(m / m.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                v = m[i, j] / m[i].sum()
                x.text(j, i, f"{m[i, j]:.0f}\n{v:.1%}", ha="center", va="center",
                       color="white" if v > 0.5 else "black")
        x.set_xticks([0, 1], ["Real", "Fake"]); x.set_yticks([0, 1], ["Real", "Fake"])
        x.set_title(name); x.set_xlabel("Predicted"); x.set_ylabel("True")
    fig.suptitle(f"{proto}: mean counts per run")
    plt.tight_layout(); plt.savefig(out + f"confusion_{proto}.png", dpi=150); plt.close()

lp = pd.read_csv("app_data/results/layer_probe.csv")
print("=== LAYER PROBE ===", len(lp), "rows, max iterations", lp.n_iter.max())
print(lp.groupby(["group", "condition"])[["auroc", "acc"]].mean().round(4).to_string())
