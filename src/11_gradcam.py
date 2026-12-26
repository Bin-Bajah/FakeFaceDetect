"""Grad-CAM and Jaccard stability. Copy of the Colab cells used (26 Dec 2026),
joined into one file; this joined file has not been run. Colab, GPU, Drive mounted.
Needs results/gradcam/selection.csv."""
import os, shutil, zipfile, itertools
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as TF
import timm, open_clip, cv2, matplotlib.pyplot as plt
from scipy.fft import dctn
from scipy.stats import skew, kurtosis
from PIL import Image

D, W = '/content/drive/MyDrive', '/content/work'
OUT = f'{D}/results/gradcam'
sel = pd.read_csv(f'{OUT}/selection.csv', dtype={'image_id': str}).reset_index(drop=True)
shutil.copy(f'{D}/clip_input/clip_input.zip', '/content/c.zip')
with zipfile.ZipFile('/content/c.zip') as z:
    want, found = set(sel.path), 0
    for m in z.namelist():
        p = m.replace('\\', '/')
        if p in want:
            os.makedirs(os.path.dirname(f'{W}/{p}'), exist_ok=True)
            open(f'{W}/{p}', 'wb').write(z.read(m)); found += 1
    assert found == len(want)

SRM = [np.array([[0,0,0],[0,-1,1],[0,0,0]], np.float32),
       np.array([[0,0,0],[1,-2,1],[0,0,0]], np.float32),
       np.array([[-1,2,-2,2,-1],[2,-6,8,-6,2],[-2,8,-12,8,-2],
                 [2,-6,8,-6,2],[-1,2,-2,2,-1]], np.float32) / 12]
def frequency_features(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    P = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2)
    yy, xx = np.indices(P.shape)
    r = np.hypot(yy - 128, xx - 128).astype(int)
    radial = (np.bincount(r.ravel(), P.ravel()) / np.bincount(r.ravel()))[:128]
    blocks = g.reshape(32, 8, 32, 8).transpose(0, 2, 1, 3)
    dct = np.log1p(np.abs(dctn(blocks, axes=(2, 3), norm='ortho')).mean(axis=(0, 1))).ravel()
    srm = []
    for k in SRM:
        res = cv2.filter2D(g, -1, k).ravel()
        srm += [np.abs(res).mean(), res.std(), skew(res), kurtosis(res)]
    return np.concatenate([radial, dct, srm]).astype(np.float32)
freq = {i: frequency_features(f'{W}/{p}') for i, p in zip(sel.image_id, sel.path)}

clip, _, prep = open_clip.create_model_and_transforms('ViT-L-14-quickgelu', pretrained='openai')
clip = clip.float().cuda().eval().requires_grad_(False)
blocks = clip.visual.transformer.resblocks
store = {}
def cls_hook(k):
    def h(m, i, o):
        x = o[0] if isinstance(o, tuple) else o
        store[k] = x[:, 0] if x.shape[1] == 257 else x[0]
    return h
def act_hook(m, i, o):
    o.retain_grad(); store['A'] = o
blocks[11].register_forward_hook(cls_hook('c12'))
blocks[15].register_forward_hook(cls_hook('c16'))
blocks[15].ln_1.register_forward_hook(act_hook)

class Net(nn.Module):
    def __init__(self, d=256, p=0.3):
        super().__init__()
        self.sem = nn.Sequential(nn.Linear(2048, d), nn.LayerNorm(d), nn.GELU())
        self.freq = nn.Sequential(nn.Linear(204, d), nn.LayerNorm(d), nn.GELU())
        self.gate = nn.Sequential(nn.Linear(2*d, d), nn.Sigmoid())
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(d, 128), nn.GELU(), nn.Dropout(p), nn.Linear(128, 1))
    def forward(self, s, f):
        s, f = self.sem(s), self.freq(f)
        g = self.gate(torch.cat([s, f], 1))
        return self.head(g*s + (1-g)*f).squeeze(1)

base = timm.create_model('legacy_xception', pretrained=True, num_classes=0)
xnet = nn.Sequential(base, nn.Linear(2048, 256), nn.ReLU(), nn.Dropout(0.3),
                     nn.Linear(256, 1), nn.Flatten(0)).cuda().eval()

def load(model, fold, seed):
    if model == 'gated':
        ck = torch.load(f'{D}/models/fusion_v2/gated_{fold}_seed{seed}.pt', map_location='cpu', weights_only=False)
        net = Net(); net.load_state_dict(ck['state'])
        return net.cuda().eval(), np.asarray(ck['mu']), np.asarray(ck['sd'])
    st = torch.load(f'{D}/models/{model}/{model}_{fold}_seed{seed}.pt', map_location='cpu', weights_only=False)
    assert not xnet.load_state_dict(st, strict=False).unexpected_keys
    return xnet, None, None

def run(model, rows, net, mu, sd):
    ims = [Image.open(f'{W}/{p}').convert('RGB') for p in rows.path]
    sign = torch.tensor(np.where(rows.prob_fake >= 0.5, 1.0, -1.0)).float().cuda()
    if model == 'gated':
        x = torch.stack([prep(i) for i in ims]).cuda().requires_grad_(True)
        clip.encode_image(x)
        s = TF.normalize(torch.cat([store['c12'], store['c16']], 1), dim=1)
        f = np.stack([(freq[i] - mu) / sd for i in rows.image_id]).astype(np.float32)
        logit = net(s, torch.tensor(f).cuda())
        A = store['A']
    else:
        x = np.stack([np.asarray(i.resize((299, 299), Image.BILINEAR)) for i in ims])
        x = (torch.tensor(x).permute(0, 3, 1, 2).float() / 255).cuda().requires_grad_(True)
        A = base.forward_features(x); A.retain_grad()
        logit = net[1:](base.global_pool(A))
    (sign * logit).sum().backward()
    if model == 'gated':
        a, g = A.detach(), A.grad
        if a.shape[1] != 257: a, g = a.permute(1, 0, 2), g.permute(1, 0, 2)
        cam = (a[:, 1:] * g[:, 1:].mean(1, keepdim=True)).sum(2).reshape(-1, 16, 16)
    else:
        cam = (A.detach() * A.grad.mean((2, 3), keepdim=True)).sum(1)
    cam = TF.interpolate(cam.relu()[:, None], (224, 224), mode='bilinear')[:, 0]
    return cam.cpu().numpy(), torch.sigmoid(logit).detach().cpu().numpy()

cams = np.zeros((len(sel), 5, 224, 224), np.float32)
diff = []
for (model, fold), rows in sel.groupby(['model', 'fold']):
    for seed in range(5):
        net, mu, sd = load(model, fold, seed)
        for k in range(0, len(rows), 16):
            b = rows.iloc[k:k+16]
            c, p = run(model, b, net, mu, sd)
            assert p.shape == (len(b),)
            cams[b.index, seed] = c
            if seed == 0: diff += list(np.abs(p - b.prob_fake.values))
        print('done', model, fold, seed, flush=True)
print(f'MATCH CHECK: mean diff {np.mean(diff):.5f} | max diff {np.max(diff):.5f}')
assert np.max(diff) < 0.05

def top(c):
    if c.max() <= 0: return None
    m = np.zeros(c.size, bool); m[np.argsort(c.ravel())[-c.size // 10:]] = True
    return m
J, empty = [], []
for i in range(len(sel)):
    ms = [top(cams[i, s]) for s in range(5)]
    empty.append(sum(m is None for m in ms))
    v = [(a & b).sum() / (a | b).sum() for a, b in itertools.combinations([m for m in ms if m is not None], 2)]
    J.append(np.mean(v) if v else np.nan)
sel['jaccard'], sel['empty_maps'] = J, empty
sel.to_csv(f'{OUT}/jaccard.csv', index=False)
t = sel.groupby(['model', 'group_type', 'group', 'outcome']).agg(
    n=('jaccard', 'count'), mean=('jaccard', 'mean'), std=('jaccard', 'std'), empty=('empty_maps', 'sum'))
t.to_csv(f'{OUT}/jaccard_summary.csv')
print(t.round(3).to_string())

for (model, kind), d in sel.groupby(['model', 'group_type']):
    groups = sorted(d.group.unique())
    fig, ax = plt.subplots(len(groups), 6, figsize=(15, 2.6 * len(groups)))
    for r, g in enumerate(groups):
        for j, o in enumerate(['correct', 'wrong']):
            x = d[(d.group == g) & (d.outcome == o)].head(3)
            for k in range(3):
                a = ax[r, 3*j + k]; a.axis('off')
                if k >= len(x): continue
                row = x.iloc[k]; c = cams[x.index[k], 0]
                a.imshow(Image.open(f'{W}/{row.path}').convert('RGB').resize((224, 224)))
                a.imshow(c / (c.max() + 1e-8), cmap='jet', alpha=0.4, vmin=0, vmax=1)
                a.set_title(f'{g} | {o} | true {row.y_true} | p={row.prob_fake:.2f}', fontsize=8)
    plt.tight_layout()
    plt.savefig(f'{OUT}/heatmaps_{model}_{kind}.png', dpi=150); plt.show()
print('ALL DONE')
