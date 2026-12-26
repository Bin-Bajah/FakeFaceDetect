# RANDOM SPLIT CNNs: MobileNet + Xception low/middle/high, seeds 0-4
import os, time, random, shutil, zipfile
import numpy as np, pandas as pd, torch, torch.nn as nn, timm
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from sklearn.metrics import (roc_auc_score, accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score, matthews_corrcoef)
from google.colab import drive
assert torch.cuda.is_available(), 'No GPU: Runtime > Change runtime type > T4 GPU'
drive.mount('/content/drive')

D, W = '/content/drive/MyDrive', '/content/work'
SPL = f'{D}/results/random_split'
FLOWS = {
    'low': ['conv1', 'bn1', 'conv2', 'bn2', 'block1', 'block2', 'block3'],
    'middle': [f'block{i}' for i in range(4, 12)],
    'high': ['block12', 'conv3', 'bn3', 'conv4', 'bn4'],
}
MODELS = ['mobilenet', 'xception_low', 'xception_middle', 'xception_high']
RUNS = [(m, s) for s in range(5) for m in MODELS]

with zipfile.ZipFile(f'{D}/clip_input/clip_input.zip') as z:
    n = [x for x in z.namelist() if x.replace('\\', '/').endswith('outputs/pool/pool.csv')][0]
    pool = pd.read_csv(z.open(n), dtype={'image_id': str}, low_memory=False)
pool['path'] = pool.path.str.replace('\\', '/', regex=False)
pool = pool.sort_values('image_id').reset_index(drop=True)
assert len(pool) == 23964

splits = {}
for s in range(5):
    t = pd.read_csv(f'{SPL}/split_seed{s}.csv', dtype={'image_id': str}).set_index('image_id')
    splits[s] = pool.image_id.map(t.split)
    assert splits[s].notna().all()

need = sorted(set(pool.path))

def unzip():
    if all(os.path.exists(f'{W}/{p}') for p in need):
        return
    print('copying and unzipping')
    shutil.copy(f'{D}/clip_input/clip_input.zip', '/content/clip_input.zip')
    want = set(need)
    with zipfile.ZipFile('/content/clip_input.zip') as z:
        for m in z.namelist():
            p = m.replace('\\', '/')
            if p in want:
                os.makedirs(os.path.dirname(f'{W}/{p}'), exist_ok=True)
                with open(f'{W}/{p}', 'wb') as f:
                    f.write(z.read(m))
    os.remove('/content/clip_input.zip')
    assert all(os.path.exists(f'{W}/{p}') for p in need), 'images missing'

CACHE = {}
def images(size):
    if size not in CACHE:
        cache = f'/content/rs_cache_{size}.npy'
        if not os.path.exists(cache):
            unzip()
            print('resizing', len(need), 'images to', size)
            A = np.lib.format.open_memmap(cache + '.tmp', 'w+', np.uint8, (len(need), size, size, 3))
            def one(i):
                im = Image.open(f'{W}/{need[i]}').convert('RGB')
                A[i] = np.asarray(im.resize((size, size), Image.BILINEAR))
            with ThreadPoolExecutor(8) as ex:
                list(ex.map(one, range(len(need))))
            A.flush(); del A
            os.rename(cache + '.tmp', cache)
        CACHE[size] = np.load(cache, mmap_mode='r')
    return CACHE[size]
pos = {p: i for i, p in enumerate(need)}

def batch(X, paths):
    x = torch.from_numpy(np.array(X[[pos[p] for p in paths]]))
    return x.cuda().permute(0, 3, 1, 2).float() / 255

@torch.no_grad()
def predict(net, X, paths):
    net.eval()
    out = []
    for i in range(0, len(paths), 128):
        with torch.autocast('cuda'):
            y = net(batch(X, paths[i:i+128]))
        out.append(y.squeeze(1).float().cpu())
    return torch.cat(out)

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
    return nn.Sequential(base, *head).cuda(), flow, size

lossf = nn.BCEWithLogitsLoss()
for MODEL, seed in RUNS:
    name = f'{MODEL}_random_seed{seed}'
    pdir, mdir = f'{D}/predictions/random_split/{MODEL}', f'{D}/models/random_split/{MODEL}'
    os.makedirs(pdir, exist_ok=True); os.makedirs(mdir, exist_ok=True)
    out = f'{pdir}/{name}.csv.gz'
    if os.path.exists(out):
        print('skip', name); continue
    t0 = time.time()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    split = splits[seed]
    tr, va = pool[split == 'train'], pool[split == 'val']
    net, flow, size = build(MODEL)
    X = images(size)
    params = [p for p in net.parameters() if p.requires_grad]
    keys = [k for k in net.state_dict()
            if flow is None or not k.startswith('0.') or k.split('.')[1] in flow]
    part = lambda: {k: net.state_dict()[k].detach().cpu().clone() for k in keys}
    opt = torch.optim.Adam(params, lr=1e-4)
    scaler = torch.amp.GradScaler('cuda')
    s = dict(epoch=0, best=1e9, wait=0, best_epoch=0, best_state=None)
    ck = f'{mdir}/{name}.ckpt'
    if os.path.exists(ck):
        s = torch.load(ck, map_location='cpu', weights_only=False)
        net.load_state_dict(s.pop('model'), strict=False)
        opt.load_state_dict(s.pop('opt'))
        scaler.load_state_dict(s.pop('scaler'))
        print('resuming', name, 'after epoch', s['epoch'])
    print('training', name, '| train', len(tr), '| val', len(va), flush=True)

    while s['epoch'] < 15 and s['wait'] < 3:
        e, te = s['epoch'] + 1, time.time()
        torch.manual_seed(seed * 1000 + e)
        order = torch.randperm(len(tr)).numpy()
        net.train()
        if flow is not None:
            for n, m in net[0].named_children():
                if n not in flow:
                    m.eval()
        for i in range(0, len(order), 32):
            b = tr.iloc[order[i:i+32]]
            y = torch.tensor(b.label.values, dtype=torch.float32).cuda()
            opt.zero_grad()
            with torch.autocast('cuda'):
                loss = lossf(net(batch(X, b.path)).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        v = lossf(predict(net, X, list(va.path)),
                  torch.tensor(va.label.values, dtype=torch.float32)).item()
        s['epoch'] = e
        if v < s['best']:
            s.update(best=v, best_epoch=e, wait=0, best_state=part())
        else:
            s['wait'] += 1
        torch.save(dict(s, model=part(), opt=opt.state_dict(), scaler=scaler.state_dict()), ck + '.tmp')
        os.replace(ck + '.tmp', ck)
        print(f'  epoch {e} | val {v:.4f} | {time.time()-te:.0f} s', flush=True)

    net.load_state_dict(s['best_state'], strict=False)
    torch.save(s['best_state'], f'{mdir}/{name}.pt')
    g = pool[split != 'train']
    prob = torch.sigmoid(predict(net, X, list(g.path))).numpy()
    res = pd.DataFrame(dict(
        image_id=g.image_id.values, model=MODEL, protocol='RANDOM', fold='random_split',
        seed=seed, condition=split[split != 'train'].values, y_true=g.label.values,
        prob_fake=prob, y_pred=(prob >= 0.5).astype(int), gate_mean=np.nan))
    res.to_csv(out + '.tmp', index=False, compression='gzip')
    os.replace(out + '.tmp', out)
    if os.path.exists(ck):
        os.remove(ck)
    h = res[res.condition == 'test']
    print(f'DONE {name} | test acc {accuracy_score(h.y_true, h.y_pred):.4f} '
          f'| {(time.time() - t0) / 60:.1f} min', flush=True)

rows = []
for MODEL, seed in RUNS:
    t = pd.read_csv(f'{D}/predictions/random_split/{MODEL}/{MODEL}_random_seed{seed}.csv.gz')
    t = t[t.condition == 'test']
    a, b = t.y_true, t.y_pred
    rows.append(dict(model=MODEL, seed=seed, n=len(t), acc=accuracy_score(a, b),
                     bal_acc=balanced_accuracy_score(a, b), auroc=roc_auc_score(a, t.prob_fake),
                     precision=precision_score(a, b), recall=recall_score(a, b),
                     f1=f1_score(a, b), mcc=matthews_corrcoef(a, b), fpr=b[a == 0].mean()))
r = pd.DataFrame(rows)
r.to_csv(f'{SPL}/summary_cnn.csv', index=False)
print('\nRANDOM SPLIT, test')
print(r.round(4).to_string(index=False))
print('\nmean\n', r.groupby('model').mean().drop(columns='seed').round(4).to_string())
print('ALL DONE')
