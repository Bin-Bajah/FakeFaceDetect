import io, re, tempfile, time
from pathlib import Path
import numpy as np, pandas as pd, streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from sklearn import metrics as M

ROOT = Path(__file__).parent
DATA, OUTPUTS = ROOT / "app_data", ROOT / "outputs"
st.set_page_config(page_title="FakeFaceDetect", layout="wide")


@st.cache_data
def read(path):
    return pd.read_csv(path, low_memory=False)


def find(*names):
    """First file with this name under outputs or app_data."""
    for n in names:
        for base in (OUTPUTS, DATA):
            hit = sorted(base.rglob(n))
            if hit:
                return str(hit[0])


def table(name, title=None, filters=False):
    st.subheader(title or name)
    p = find(name)
    if not p:
        st.warning(f"{name} was not found in outputs or app_data.")
        return None
    d = read(p)
    if filters:
        cols = [c for c in d.columns if d[c].dtype == object and 1 < d[c].nunique() <= 30]
        for c, box in zip(cols, st.columns(len(cols) or 1)):
            pick = box.multiselect(c, sorted(d[c].dropna().unique()), key=name + c)
            if pick:
                d = d[d[c].isin(pick)]
    st.dataframe(d, use_container_width=True, hide_index=True)
    st.download_button("Download CSV", d.to_csv(index=False), name, key="dl" + name + str(title))
    return d


def chart(fig, name):
    st.pyplot(fig)
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=150, bbox_inches="tight")
    st.download_button("Download PNG", b.getvalue(), name, key=name)
    plt.close(fig)


@st.cache_data
def runs():
    """Index of saved prediction files."""
    rows = []
    for f in (DATA / "predictions").rglob("*_seed*.csv.gz"):
        s = f.name[:-7]
        if m := re.match(r"(.+)_(random|reference)_seed(\d)$", s):
            model, proto, seed = m.groups()
            fold = "all"
        elif m := re.match(r"(.+)_(gan|diffusion|faceswap|reenact)_seed(\d)$", s):
            model, fold, seed = m.groups()
            proto = "logo"
        else:
            continue
        rows.append((proto.upper(), model, fold, int(seed), str(f)))
    return pd.DataFrame(rows, columns=["protocol", "model", "fold", "seed", "file"])


def score(d):
    y, p = d.y_true.values, d.prob_fake.values
    h = (p >= 0.5).astype(int)
    tn, fp, fn, tp = M.confusion_matrix(y, h, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return dict(accuracy=M.accuracy_score(y, h),
                balanced_accuracy=M.balanced_accuracy_score(y, h),
                precision=M.precision_score(y, h, zero_division=0),
                recall=M.recall_score(y, h, zero_division=0),
                f1=M.f1_score(y, h, zero_division=0), mcc=M.matthews_corrcoef(y, h),
                auroc=M.roc_auc_score(y, p) if both else np.nan,
                fpr=fp / (fp + tn) if fp + tn else np.nan,
                TN=tn, FP=fp, FN=fn, TP=tp)


def exploration():
    p = find("manifest.csv")
    lists = DATA / "lists" / "manifest.csv"
    p = str(lists) if lists.exists() else p
    d = read(p)
    for col in ["source", "family", "method", "label", "skin_group"]:
        if col in d:
            st.subheader(f"Images by {col}")
            st.bar_chart(d[col].fillna("real").astype(str).value_counts())
    st.subheader("Sample images")
    d["family"] = d.family.fillna("real")
    fam = st.selectbox("Family", sorted(d.family.unique()))
    paths = [ROOT / str(x).replace("\\", "/") for x in d[d.family == fam].path]
    paths = [x for x in paths if x.exists()][:8]
    if paths:
        st.image([str(x) for x in paths], width=160)
    else:
        st.info("The image files for this family are not on this computer.")
    table("summary.csv", "Data audit")
    table("dedup_report.csv", "Duplicates removed")
    table("shortcut_audit.csv", "Shortcut audit (metadata only, AUROC)")


def configuration():
    r = runs()
    proto = st.selectbox("Protocol", sorted(r.protocol.unique()))
    r = r[r.protocol == proto]
    model = st.selectbox("Model", sorted(r.model.unique()))
    r = r[r.model == model]
    fold = st.selectbox("Held-out family", ["all"] + sorted(set(r.fold) - {"all"}))
    seed = st.selectbox("Seed", ["all"] + sorted(r.seed.unique()))
    if fold != "all":
        r = r[r.fold == fold]
    if seed != "all":
        r = r[r.seed == seed]
    conds = sorted(read(r.file.iloc[0]).condition.unique())
    cond = st.selectbox("Test condition", conds,
                        index=conds.index("test_unseen") if "test_unseen" in conds else 0)
    st.session_state.pick = (proto, model, cond, r.file.tolist())
    st.success(f"{len(r)} saved runs selected. Open Model evaluation to see them.")
    retrain_section()


@st.cache_resource(show_spinner="Loading cached features")
def retrain_cache():
    z = np.load(DATA / "retrain" / "retrain_cache.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def train_live(fold, seed, bar):
    """LOGO training of the gated model on cached features. Nothing is saved."""
    import torch, torch.nn as nn
    from torch.utils.data import WeightedRandomSampler
    c = retrain_cache()
    SA, FA, y, vver = c["SA"], c["FA"], c["y"], c["vver"]
    family, split = c["family"], c["split"]
    seen = family != fold  # the held-out family is never used for train or val
    tr = np.where((split == "train") & seen)[0]
    va = np.where((split == "val") & seen)[0]
    te = np.where((split == "test") & ((family == "real") | (family == fold)))[0]

    mu, sd = FA[0, tr].mean(0), FA[0, tr].std(0)
    sd[sd == 0] = 1

    def batch(ver, idx):
        s = torch.from_numpy(SA[ver, idx].astype(np.float32))
        f = torch.from_numpy(((FA[ver, idx] - mu) / sd).astype(np.float32))
        return s, f

    class Net(nn.Module):
        def __init__(self, d=256, p=0.3):
            super().__init__()
            self.sem = nn.Sequential(nn.Linear(2048, d), nn.LayerNorm(d), nn.GELU())
            self.freq = nn.Sequential(nn.Linear(204, d), nn.LayerNorm(d), nn.GELU())
            self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.Sigmoid())
            self.head = nn.Sequential(nn.Dropout(p), nn.Linear(d, 128), nn.GELU(),
                                      nn.Dropout(p), nn.Linear(128, 1))

        def forward(self, s, f):
            s, f = self.sem(s), self.freq(f)
            g = self.gate(torch.cat([s, f], 1))
            return self.head(g * s + (1 - g) * f).squeeze(1)

    def predict_probs(m, ver, idx):
        m.eval()
        with torch.no_grad():
            return torch.sigmoid(m(*batch(ver, idx))).numpy()

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    cell = pd.Series(y[tr]).astype(str) + "_" + pd.Series(c["skin"][tr])
    w = 1.0 / cell.map(cell.value_counts())
    sampler = WeightedRandomSampler(torch.tensor(w.values, dtype=torch.double),
                                    num_samples=len(tr), replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    m = Net()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    best, best_epoch, state = -1, 0, None
    for epoch in range(1, 51):
        m.train()
        order = np.array(list(sampler))
        ver = rng.integers(0, 3, len(tr))
        for start in range(0, len(tr), 256):
            b = order[start:start + 256]
            opt.zero_grad()
            target = torch.tensor(y[tr[b]], dtype=torch.float32)
            lossf(m(*batch(ver[b], tr[b])), target).backward()
            opt.step()
        auc = M.roc_auc_score(y[va], predict_probs(m, vver[va], va))
        bar.progress(epoch / 50, text=f"Epoch {epoch}, validation AUROC {auc:.4f}")
        if auc > best:
            best, best_epoch = auc, epoch
            state = {k: v.clone() for k, v in m.state_dict().items()}
        elif epoch - best_epoch >= 5:
            break
    m.load_state_dict(state)
    bar.progress(1.0, text="Finished")
    d = pd.DataFrame({"y_true": y[te], "prob_fake": predict_probs(m, 0, te)})
    return d, best_epoch, best


def retrain_section():
    st.subheader("Live retraining (proposed model, LOGO)")
    if not (DATA / "retrain" / "retrain_cache.npz").exists():
        st.warning("app_data/retrain/retrain_cache.npz was not found.")
        return
    fold = st.selectbox("Fold (held-out family)", ["diffusion", "faceswap", "gan", "reenact"],
                        key="rt_fold")
    seed = st.selectbox("Training seed", [0, 1, 2, 3, 4], key="rt_seed")
    if st.button("Retrain now"):
        start = time.time()
        d, epoch, auc = train_live(fold, seed, st.progress(0.0, text="Starting"))
        st.session_state.live = (fold, seed, d, epoch, auc, time.time() - start)
    if "live" not in st.session_state:
        return
    fold, seed, d, epoch, auc, secs = st.session_state.live
    st.write(f"Fold **{fold}**, seed **{seed}**: best epoch {epoch}, "
             f"validation AUROC {auc:.4f}, time {secs:.0f} s (CPU)")

    def row(t):
        s = score(t)
        return {"images": len(t), "fakes": int(t.y_true.sum()), **s}

    cols = {"live retraining": row(d)}
    r = runs()
    old = r[(r.protocol == "LOGO") & (r.model == "gated") & (r.fold == fold) & (r.seed == seed)]
    if len(old):
        t = read(old.file.iloc[0])
        cols["saved run"] = row(t[t.condition == "test_unseen"])
    st.write("Unseen test, threshold 0.5")
    st.dataframe(pd.DataFrame(cols))
    st.caption("A live CPU run does not exactly repeat the saved GPU run. "
               "Reported results come from the saved prediction files only.")


def evaluation():
    if "pick" not in st.session_state:
        st.info("Choose runs in Experimental configuration first.")
    else:
        proto, model, cond, fs = st.session_state.pick
        st.subheader(f"{model}, {proto}, {cond}")
        parts = [read(f).pipe(lambda d: d[d.condition == cond]) for f in fs]
        parts = [d for d in parts if len(d)]
        if parts:
            s = pd.DataFrame([score(d) for d in parts])
            st.dataframe(pd.DataFrame({"mean": s.mean(), "std": s.std()}).iloc[:8])
            st.write("Confusion matrix (mean counts per run)")
            st.dataframe(s[["TN", "FP", "FN", "TP"]].mean().to_frame().T, hide_index=True)
            fig, ax = plt.subplots(figsize=(5, 4))
            for d in parts:
                if d.y_true.nunique() == 2:
                    x, y, _ = M.roc_curve(d.y_true, d.prob_fake)
                    ax.plot(x, y, color="C0", alpha=0.3)
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.set(xlabel="False positive rate", ylabel="True positive rate")
            chart(fig, "roc.png")
    table("table_mean_std.csv", "All models")
    table("table_worst_generator.csv", "Worst-generator recall")
    table("table_per_family.csv", "Per held-out family")
    table("delta_G_per_run.csv", "Generalisation drop (seen minus unseen)", True)
    table("layer_probe.csv", "CLIP layer probing", True)
    table("wilcoxon_ablation.csv", "Ablation tests")
    table("gate_per_run.csv", "Gate values", True)


def robustness():
    d = table("table_auroc_by_condition.csv", "AUROC by condition")
    if d is not None:
        d = d.set_index("model")
        pick = st.multiselect("Models", list(d.index), default=list(d.index)[:4])
        cols = ["test_unseen", "jpeg_q90", "jpeg_q70", "jpeg_q50", "jpeg_q30"]
        fig, ax = plt.subplots(figsize=(7, 4))
        for m in pick:
            ax.plot(["clean", "90", "70", "50", "30"], d.loc[m, cols].astype(float), marker="o", label=m)
        ax.set(xlabel="JPEG quality", ylabel="AUROC (unseen family)")
        if pick:
            ax.legend()
        chart(fig, "auroc_vs_quality.png")
    a = read(find("all_runs.csv"))
    st.subheader("F1 by condition (LOGO, mean)")
    a = a[a.protocol.str.upper().str.contains("LOGO")]
    st.dataframe(a.pivot_table(index="model", columns="condition", values="f1").round(3))
    for n in ["metrics_cdi_dg.csv", "metrics_cdi_dg_univfd.csv", "metrics_cdi_dg_xception.csv"]:
        table(n, f"CDI and generalisation drop: {n}", True)


def fairness():
    st.caption("ITA skin groups are automatically estimated. Small MST groups are unreliable.")
    table("fairness_groups.csv", "Rates per skin group", True)
    table("fairness_sfg.csv", "Skin-tone fairness gap", True)
    table("fairness_dsfg.csv", "Change in gap after social media", True)


def statistics():
    table("stats_wilcoxon.csv", "Wilcoxon with Holm correction", True)
    table("stats_mcnemar.csv", "McNemar", True)
    st.caption("UnivFD seeds are copies, so its Wilcoxon p-values are overstated.")


def literature():
    st.subheader("REFERENCE PAPER: Yuliani and Aulia (2026), reported %")
    st.dataframe(pd.DataFrame(
        [["MobileNet (DeepDetect2025)", 96.00, 93.50, 98.86, 96.11],
         ["Xception low (FF-GenAI)", 98.03, 98.78, 97.26, 98.03],
         ["Xception middle (FF-GenAI)", 99.71, 99.68, 99.74, 99.71],
         ["Xception high (FF-GenAI)", 99.14, 99.14, 99.10, 99.14]],
        columns=["Model", "Accuracy", "Precision", "Recall", "F1"]), hide_index=True)
    a = read(find("all_runs.csv"))
    proto = a.protocol.str.upper()
    cols = ["acc", "bal_acc"]

    def mean(name, test):
        return a[proto.str.contains(name) & test].groupby("model")[cols].mean()

    ref = mean("REFERENCE", a.condition.str.startswith("test"))
    ran = mean("RANDOM", a.condition.str.startswith("test"))
    logo = mean("LOGO", a.condition == "test_unseen")
    st.subheader("Our REFERENCE PROTOCOL reproduction")
    st.dataframe(ref.round(4))
    st.subheader("RANDOM SPLIT, LOGO unseen and leakage inflation")
    t = ran.add_prefix("random_").join(logo.add_prefix("logo_"), how="inner")
    for c in cols:
        t[f"delta_L_{c}"] = t[f"random_{c}"] - t[f"logo_{c}"]
    st.dataframe(t.round(4))
    st.download_button("Download CSV", t.to_csv(), "delta_L.csv")


@st.cache_resource(show_spinner="Loading models (first time downloads CLIP)")
def demo_models():
    import torch, torch.nn as nn, open_clip
    clip, _, prep = open_clip.create_model_and_transforms("ViT-L-14-quickgelu", pretrained="openai")
    clip.eval().requires_grad_(False)

    class Net(nn.Module):
        def __init__(self, d=256, p=0.3):
            super().__init__()
            self.sem = nn.Sequential(nn.Linear(2048, d), nn.LayerNorm(d), nn.GELU())
            self.freq = nn.Sequential(nn.Linear(204, d), nn.LayerNorm(d), nn.GELU())
            self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.Sigmoid())
            self.head = nn.Sequential(nn.Dropout(p), nn.Linear(d, 128), nn.GELU(),
                                      nn.Dropout(p), nn.Linear(128, 1))

        def forward(self, s, f):
            s, f = self.sem(s), self.freq(f)
            g = self.gate(torch.cat([s, f], 1))
            return self.head(g * s + (1 - g) * f).squeeze(1), g.mean()

    ck = torch.load(DATA / "demo" / "gated_all_seed0.pt", map_location="cpu", weights_only=False)
    net = Net()
    net.load_state_dict(ck["state"])
    return clip, prep, net.eval(), ck


def frequency_features(path):
    import cv2
    from scipy.fft import dctn
    from scipy.stats import skew, kurtosis
    srm_k = [np.array([[0, 0, 0], [0, -1, 1], [0, 0, 0]], np.float32),
             np.array([[0, 0, 0], [1, -2, 1], [0, 0, 0]], np.float32),
             np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
                       [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], np.float32) / 12]
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    P = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2)
    yy, xx = np.indices(P.shape)
    r = np.hypot(yy - 128, xx - 128).astype(int)
    radial = (np.bincount(r.ravel(), P.ravel()) / np.bincount(r.ravel()))[:128]
    blocks = g.reshape(32, 8, 32, 8).transpose(0, 2, 1, 3)
    dct = np.log1p(np.abs(dctn(blocks, axes=(2, 3), norm="ortho")).mean(axis=(0, 1))).ravel()
    srm = []
    for k in srm_k:
        res = cv2.filter2D(g, -1, k).ravel()
        srm += [np.abs(res).mean(), res.std(), skew(res), kurtosis(res)]
    return np.concatenate([radial, dct, srm]).astype(np.float32)


def predict():
    st.caption("Demonstration only. This model is never used to report accuracy.")
    up = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png", "webp"])
    if not up:
        return
    import torch
    import torch.nn.functional as F
    im = Image.open(up).convert("RGB")
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BICUBIC)
    left, top = (im.width - 256) // 2, (im.height - 256) // 2
    im = im.crop((left, top, left + 256, top + 256))
    with tempfile.TemporaryDirectory() as tmp:
        im.save(f"{tmp}/a.png")
        freq = frequency_features(f"{tmp}/a.png")
    clip, prep, net, ck = demo_models()
    blocks, store = clip.visual.transformer.resblocks, {}

    def cls(name):
        def hook(m, i, o):
            store[name] = o[:, 0] if o.shape[1] == 257 else o[0]
        return hook

    def act(m, i, o):
        o.retain_grad()
        store["A"] = o

    hooks = [blocks[11].register_forward_hook(cls("a")), blocks[15].register_forward_hook(cls("b")),
             blocks[15].ln_1.register_forward_hook(act)]
    try:
        clip.encode_image(prep(im)[None].requires_grad_(True))
        sem = F.normalize(torch.cat([store["a"], store["b"]], 1), dim=1)
        f = torch.tensor(((freq - ck["mu"]) / ck["sd"]).astype(np.float32))[None]
        logit, gate = net(sem, f)
        prob = torch.sigmoid(logit).item()
        (logit if prob >= 0.5 else -logit).sum().backward()
    finally:
        for hk in hooks:
            hk.remove()
    a, g = store["A"].detach(), store["A"].grad
    if a.shape[1] != 257:
        a, g = a.permute(1, 0, 2), g.permute(1, 0, 2)
    cam = (a[:, 1:] * g[:, 1:].mean(1, keepdim=True)).sum(2).reshape(1, 1, 16, 16).relu()
    cam = F.interpolate(cam, (256, 256), mode="bilinear")[0, 0].numpy()
    st.metric("Probability of being fake", f"{prob:.1%}")
    st.write(f"Decision: **{'Fake' if prob >= 0.5 else 'Real'}**. Mean gate: {gate.item():.3f}")
    left, right = st.columns(2)
    left.image(im, caption="Input")
    heat = plt.cm.jet(cam / (cam.max() + 1e-8))[..., :3] * 255
    right.image((0.6 * np.array(im) + 0.4 * heat).astype(np.uint8), caption="Grad-CAM (CLIP branch)")


def export():
    files = sorted([*(DATA / "results").rglob("*.csv"), *(DATA / "results").rglob("*.png"),
                    *OUTPUTS.glob("*.csv")])
    f = st.selectbox("File", files, format_func=lambda x: str(x.relative_to(ROOT)))
    if f:
        st.download_button("Download file", f.read_bytes(), f.name)
        if f.suffix == ".png":
            st.image(str(f))


PAGES = {"Dataset exploration": exploration, "Experimental configuration": configuration,
         "Model evaluation": evaluation, "Robustness testing": robustness,
         "Fairness analysis": fairness, "Statistical analysis": statistics,
         "Literature comparison": literature, "New image prediction": predict,
         "Export results": export}
page = st.sidebar.radio("FakeFaceDetect", list(PAGES))
st.title(page)
PAGES[page]()
