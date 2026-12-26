# RANDOM SPLIT: proposed (gated) + UnivFD, seeds 0-4
import os, io, glob, zipfile, joblib
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import WeightedRandomSampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score, matthews_corrcoef)
from google.colab import drive
drive.mount('/content/drive')
D = '/content/drive/MyDrive'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
SPL, RES = f'{D}/results/random_split', f'{D}/results/random_split'
PRED, MOD = f'{D}/predictions/random_split', f'{D}/models/random_split'
for d in [SPL, f'{PRED}/gated', f'{PRED}/univfd', f'{MOD}/gated', f'{MOD}/univfd']:
    os.makedirs(d, exist_ok=True)

with zipfile.ZipFile(f'{D}/clip_input/clip_input.zip') as z:
    h = [n for n in z.namelist() if os.path.basename(n.replace('\\', '/')) == 'pool.csv']
    assert len(h) == 1, h
    df = pd.read_csv(io.BytesIO(z.read(h[0])), dtype={'image_id': str}, low_memory=False)
man = pd.read_csv(f'{D}/clip_input/manifest.csv', low_memory=False).set_index('image_id')
rs = pd.read_csv(f'{D}/clip_input/reenact_source_group.csv').set_index('image_id')
df['family'] = df.family.fillna('real')
df['skin'] = df.image_id.map(man.skin_group)
re_ = df.family == 'reenact'
df.loc[re_, 'skin'] = df.loc[re_, 'image_id'].map(rs.source_skin_group)
assert len(df) == 23964 and df.image_id.is_unique and df.skin.notna().all()
df = df.sort_values('image_id').reset_index(drop=True)

# split: 70 train / 20 val / 10 test, per class, new for each seed, no identity grouping
def make_split(seed):
    f = f'{SPL}/split_seed{seed}.csv'
    if not os.path.exists(f):
        s = pd.Series('test', index=df.index)
        rng = np.random.default_rng(seed)
        for lab in [0, 1]:
            i = rng.permutation(df.index[df.label == lab].to_numpy())
            a, b = round(0.7 * len(i)), round(0.9 * len(i))
            s[i[:a]], s[i[a:b]] = 'train', 'val'
        df[['image_id', 'label']].assign(split=s).to_csv(f, index=False)
    t = pd.read_csv(f, dtype={'image_id': str}).set_index('image_id')
    return df.image_id.map(t.split)

# features
def load(name):
    out = {}
    for folder, key in [('clip_features', 'cls'), ('clip_features', 'emb'), ('freq_features', 'freq')]:
        if key == 'emb' and name != 'pool_clean':
            continue
        files = sorted(glob.glob(f'{D}/{folder}/{name}_part*.npz'))
        assert files, (folder, name)
        ids, x = [], []
        for f in files:
            a = np.load(f, allow_pickle=True)
            ids.append(a['ids'].astype(str))
            v = a[key]
            x.append((v[:, 2048:4096] if key == 'cls' else v).astype(np.float32))
        out[key] = (pd.Index(np.concatenate(ids)), np.concatenate(x))
    ids, S = out['cls']
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    F = out['freq'][1][out['freq'][0].get_indexer(ids)]
    E = None
    if 'emb' in out:
        E = out['emb'][1][out['emb'][0].get_indexer(ids)]
        E /= np.linalg.norm(E, axis=1, keepdims=True)
    return ids, S, F, E

print('loading features')
FEAT = {k: load(k) for k in ['pool_clean', 'train_v1', 'train_v2']}

def align(name):  # rows in df order; no saved augmented version -> clean
    ids, S, F, _ = FEAT[name]
    _, S0, F0, _ = FEAT['pool_clean']
    p0 = FEAT['pool_clean'][0].get_indexer(df.image_id)
    assert (p0 >= 0).all()
    p = ids.get_indexer(df.image_id)
    has = p >= 0
    S2, F2 = S0[p0].copy(), F0[p0].copy()
    S2[has], F2[has] = S[p[has]], F[p[has]]
    return S2, F2, has

V = [align(n) for n in ['pool_clean', 'train_v1', 'train_v2']]
SA = np.stack([v[0] for v in V]); FA = np.stack([v[1] for v in V])
has_aug = V[1][2] & V[2][2]
EMB = FEAT['pool_clean'][3][FEAT['pool_clean'][0].get_indexer(df.image_id)]
print('images with augmented versions:', int(has_aug.sum()), 'of', len(df))

val_file = f'{D}/results/val_versions.csv'
VAL = pd.read_csv(val_file, dtype={'image_id': str}).set_index('image_id').version
vver = df.image_id.map(VAL).fillna(0).astype(int).to_numpy()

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
        return self.head(g * s + (1 - g) * f).squeeze(1), g.mean(1)

@torch.no_grad()
def predict(m, S, F):
    m.eval()
    logit, g = m(torch.tensor(S, device=dev), torch.tensor(F, device=dev))
    return torch.sigmoid(logit).cpu().numpy(), g.cpu().numpy()

def save(model, seed, split, p, g):
    parts = []
    for c in ['val', 'test']:
        i = np.where(split == c)[0]
        parts.append(pd.DataFrame(dict(
            image_id=df.image_id.values[i], model=model, protocol='RANDOM',
            fold='random_split', seed=seed, condition=c, y_true=df.label.values[i],
            prob_fake=p[i], y_pred=(p[i] >= 0.5).astype(int), gate_mean=g[i])))
    f = f'{PRED}/{model}/{model}_random_seed{seed}.csv.gz'
    pd.concat(parts).to_csv(f + '.tmp', index=False, compression='gzip')
    os.replace(f + '.tmp', f)

y = df.label.values
for seed in range(5):
    split = make_split(seed).to_numpy()
    tr, va = np.where(split == 'train')[0], np.where(split == 'val')[0]

    # UnivFD
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(EMB[tr], y[tr])
    joblib.dump(clf, f'{MOD}/univfd/univfd_random_seed{seed}.joblib')
    save('univfd', seed, split, clf.predict_proba(EMB)[:, 1], np.full(len(df), np.nan))

    # proposed (gated)
    mu, sd = FA[0, tr].mean(0), FA[0, tr].std(0)
    sd[sd == 0] = 1
    FS = ((FA - mu) / sd).astype(np.float32)
    St, Ft = torch.tensor(SA[:, tr], device=dev), torch.tensor(FS[:, tr], device=dev)
    Sv, Fv = SA[vver[va], va], FS[vver[va], va]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    yt = torch.tensor(y[tr], dtype=torch.float32, device=dev)
    cell = df.label.iloc[tr].astype(str) + '_' + df.skin.iloc[tr]
    w = 1.0 / cell.map(cell.value_counts())
    sampler = WeightedRandomSampler(torch.tensor(w.values, dtype=torch.double),
                                    num_samples=len(tr), replacement=True,
                                    generator=torch.Generator().manual_seed(seed))
    m = Net().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    best, best_epoch, state = -1, 0, None
    for epoch in range(1, 51):
        m.train()
        order = torch.tensor(list(sampler), device=dev)
        ver = torch.tensor(rng.integers(0, 3, len(tr)), device=dev)
        for b in order.split(256):
            opt.zero_grad()
            logit, _ = m(St[ver[b], b], Ft[ver[b], b])
            lossf(logit, yt[b]).backward()
            opt.step()
        score = roc_auc_score(y[va], predict(m, Sv, Fv)[0])
        if score > best:
            best, best_epoch = score, epoch
            state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        elif epoch - best_epoch >= 5:
            break
    m.load_state_dict(state)
    torch.save(dict(state=state, mu=mu, sd=sd, best_val=best, best_epoch=best_epoch),
               f'{MOD}/gated/gated_random_seed{seed}.pt')
    save('gated', seed, split, *predict(m, SA[0], FS[0]))
    print('done seed', seed, '| best epoch', best_epoch, '| val AUROC', round(best, 4), flush=True)

rows = []
for model in ['gated', 'univfd']:
    for seed in range(5):
        t = pd.read_csv(f'{PRED}/{model}/{model}_random_seed{seed}.csv.gz')
        t = t[t.condition == 'test']
        a, b = t.y_true, t.y_pred
        rows.append(dict(model=model, seed=seed, n=len(t), acc=accuracy_score(a, b),
                         bal_acc=balanced_accuracy_score(a, b), auroc=roc_auc_score(a, t.prob_fake),
                         precision=precision_score(a, b), recall=recall_score(a, b),
                         f1=f1_score(a, b), mcc=matthews_corrcoef(a, b), fpr=b[a == 0].mean()))
r = pd.DataFrame(rows)
r.to_csv(f'{RES}/summary_fusion_univfd.csv', index=False)
print('\nRANDOM SPLIT, test')
print(r.round(4).to_string(index=False))
print('\nmean\n', r.groupby('model').mean().drop(columns='seed').round(4).to_string())
print('ALL DONE')
