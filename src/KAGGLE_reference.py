# REFERENCE PROTOCOL: MobileNet on DeepDetect2025, Xception x3 on FF-GenAI, seeds 0-2
import os, time, random
import numpy as np, pandas as pd, torch, torch.nn as nn, timm
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from sklearn.metrics import (roc_auc_score, accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score, matthews_corrcoef)
assert torch.cuda.is_available(), 'No GPU: Settings > Accelerator > GPU T4'
OUT = '/kaggle/working/reference'
os.makedirs(OUT, exist_ok=True)

print('listing files')
rows = []
for root, _, files in os.walk('/kaggle/input'):
    parts = root.lower().split('/')
    cls = parts[-1]
    if cls not in ('real', 'fake'):
        continue
    data = 'deepdetect' if 'ddata' in parts else 'ffgenai' if 'ff-genai' in root.lower() else None
    if data is None:
        continue
    rows += [(data, f'{root}/{f}', int(cls == 'fake')) for f in files
             if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
allf = pd.DataFrame(rows, columns=['data', 'path', 'label']).sort_values('path')
print(allf.groupby(['data', 'label']).size())
assert allf.groupby(['data', 'label']).ngroups == 4, 'dataset or folder missing'

SUB = {d: pd.concat([g[g.label == c].sample(10000, random_state=123) for c in [0, 1]]).reset_index(drop=True)
       for d, g in allf.groupby('data')}

def make_split(df, seed):
    s = np.array(['test'] * len(df), dtype=object)
    rng = np.random.default_rng(seed)
    for c in [0, 1]:
        i = rng.permutation(np.where(df.label == c)[0])
        a, b = round(0.7 * len(i)), round(0.9 * len(i))
        s[i[:a]], s[i[a:b]] = 'train', 'val'
    return s

def load_images(df, size):
    A = np.zeros((len(df), size, size, 3), np.uint8)
    def one(i):
        im = Image.open(df.path[i]).convert('RGB')
        A[i] = np.asarray(im.resize((size, size), Image.BILINEAR))
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, range(len(df))))
    return A

def batch(X, i):
    return torch.from_numpy(X[i]).cuda().permute(0, 3, 1, 2).float() / 255

@torch.no_grad()
def predict(net, X, idx):
    net.eval()
    out = []
    for k in range(0, len(idx), 128):
        with torch.autocast('cuda'):
            y = net(batch(X, idx[k:k+128]))
        out.append(y.squeeze(1).float().cpu())
    return torch.cat(out)

FLOWS = {
    'low': ['conv1', 'bn1', 'conv2', 'bn2', 'block1', 'block2', 'block3'],
    'middle': [f'block{i}' for i in range(4, 12)],
    'high': ['block12', 'conv3', 'bn3', 'conv4', 'bn4'],
}

def build(model):
    name = 'mobilenetv1_100' if model == 'mobilenet' else 'legacy_xception'
    base = timm.create_model(name, pretrained=True, num_classes=0)
    flow = None
    if model != 'mobilenet':
        flow = FLOWS[model.split('_')[1]]
        assert set(flow) <= {n for n, _ in base.named_children()}
        for n, p in base.named_parameters():
            p.requires_grad = n.split('.')[0] in flow
    size = 224 if model == 'mobilenet' else 299
    with torch.no_grad():
        d = base.eval()(torch.zeros(1, 3, size, size)).shape[1]
    head = [nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 1)]
    return nn.Sequential(base, *head).cuda(), flow

lossf = nn.BCEWithLogitsLoss()
results = []
JOBS = [('deepdetect', 224, ['mobilenet']),
        ('ffgenai', 299, ['xception_low', 'xception_middle', 'xception_high'])]
for data, size, models in JOBS:
    df = SUB[data]
    print('loading', data, flush=True)
    X = load_images(df, size)
    y = df.label.values
    for seed in range(3):
        split = make_split(df, seed)
        tr, va, te = [np.where(split == c)[0] for c in ['train', 'val', 'test']]
        for MODEL in models:
            t0 = time.time()
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            net, flow = build(MODEL)
            opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-4)
            scaler = torch.amp.GradScaler('cuda')
            best, wait, state = 1e9, 0, None
            print('training', MODEL, 'seed', seed, flush=True)
            for e in range(1, 16):
                torch.manual_seed(seed * 1000 + e)
                order = tr[torch.randperm(len(tr)).numpy()]
                net.train()
                if flow is not None:
                    for n, m in net[0].named_children():
                        if n not in flow:
                            m.eval()
                for k in range(0, len(order), 32):
                    b = order[k:k+32]
                    target = torch.tensor(y[b], dtype=torch.float32).cuda()
                    opt.zero_grad()
                    with torch.autocast('cuda'):
                        loss = lossf(net(batch(X, b)).squeeze(1), target)
                    scaler.scale(loss).backward()
                    scaler.step(opt); scaler.update()
                v = lossf(predict(net, X, va), torch.tensor(y[va], dtype=torch.float32)).item()
                print(f'  epoch {e} | val {v:.4f}', flush=True)
                if v < best:
                    best, wait = v, 0
                    state = {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
                else:
                    wait += 1
                if wait >= 3:
                    break
            net.load_state_dict(state)
            prob = torch.sigmoid(predict(net, X, te)).numpy()
            pred = (prob >= 0.5).astype(int)
            a = y[te]
            pd.DataFrame(dict(image_id=df.path.values[te], model=MODEL, protocol='REFERENCE',
                              fold=data, seed=seed, condition='test', y_true=a, prob_fake=prob,
                              y_pred=pred, gate_mean=np.nan)
                         ).to_csv(f'{OUT}/{MODEL}_reference_seed{seed}.csv.gz', index=False, compression='gzip')
            results.append(dict(model=MODEL, data=data, seed=seed, n=len(te),
                                acc=accuracy_score(a, pred), bal_acc=balanced_accuracy_score(a, pred),
                                auroc=roc_auc_score(a, prob), precision=precision_score(a, pred),
                                recall=recall_score(a, pred), f1=f1_score(a, pred),
                                mcc=matthews_corrcoef(a, pred), fpr=pred[a == 0].mean()))
            pd.DataFrame(results).to_csv(f'{OUT}/summary_reference.csv', index=False)
            print(f'DONE {MODEL} seed {seed} | test acc {results[-1]["acc"]:.4f} '
                  f'| {(time.time() - t0) / 60:.1f} min', flush=True)
    del X

r = pd.DataFrame(results)
print('\nREFERENCE PROTOCOL, test')
print(r.round(4).to_string(index=False))
print('\nmean\n', r.drop(columns=['data', 'seed']).groupby('model').mean().round(4).to_string())
print('ALL DONE')
