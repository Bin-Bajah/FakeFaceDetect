import io, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd

FUSION = ['gated', 'clip_only', 'concat', 'freq_only', 'gated_noaug', 'gated_nobal']
files = {}
for z in (Path.home() / 'Downloads').glob('*.zip'):
    with zipfile.ZipFile(z) as f:
        for n in f.namelist():
            b = n.split('/')[-1]
            if not b.endswith('.csv.gz') or '_seed' not in b:
                continue
            fusion = z.name.startswith('fusion_v2') and b.startswith(tuple(m + '_' for m in FUSION))
            other = b.startswith(('mobilenet', 'xception_')) or 'univ' in b.lower()
            if fusion or other:
                files[b] = pd.read_csv(io.BytesIO(f.read(n)), compression='gzip', dtype={'image_id': str})
print('files:', len(files))
if len(files) != 220:
    sys.exit('STOP: expected 220 files. Nothing saved.')
d = pd.concat(files.values(), ignore_index=True)
d = d[d.protocol == 'LOGO']

man = pd.read_csv('outputs/manifest.csv', dtype={'image_id': str}, low_memory=False)
man = man.drop_duplicates('image_id').set_index('image_id')
CONDS = ['test_seen', 'test_unseen', 'jpeg_q90', 'jpeg_q70', 'jpeg_q50', 'jpeg_q30',
         'phone_before', 'phone_whatsapp', 'phone_telegram', 'external']
G = ['light', 'medium', 'dark']
ci = lambda a: np.percentile(a, [2.5, 97.5])
groups, sfgs, deltas = [], [], []
for model, dm in d.groupby('model'):
    print('working on', model, flush=True)
    for lab, col in [('ITA', 'skin_group'), ('MST', 'mst_group')]:
        boots, points = {}, {}
        for cond in CONDS:
            c = dm[dm.condition == cond]
            t = c[c.y_true == 0].pivot_table(index='image_id', columns=['fold', 'seed'], values='y_pred')
            assert t.shape[1] == 20 and not t.isna().any().any(), (model, cond)
            grp = man[col].reindex(t.index)
            fc = c[c.y_true == 1].copy()
            fc['g'] = man[col].reindex(fc.image_id).values
            rng = np.random.default_rng(123)
            run, boot, small = [], [], False
            for g in G:
                real = t[grp == g].values
                n = len(real)
                if n == 0:
                    continue
                b = rng.multinomial(n, np.full(n, 1 / n), size=1000) @ real / n
                run.append(real.mean(0)); boot.append(b); small = small or n < 100
                lo, hi = ci(b.mean(1))
                per = fc[fc.g == g].groupby(['fold', 'seed']).y_pred.agg(['size', 'mean'])
                low_fake = len(per) < 20 or per['size'].min() < 100
                groups.append(dict(model=model, labels=lab, condition=cond, group=g,
                    n_real=n, FPR=real.mean(), FPR_lo=lo, FPR_hi=hi,
                    n_fake_per_fold=per['size'].mean() if len(per) else 0,
                    FNR=1 - per['mean'].mean() if len(per) else np.nan,
                    FPR_unreliable=n < 100, FNR_unreliable=low_fake))
            if len(run) < 2:
                continue
            run, boot = np.array(run), np.array(boot)
            s = (run.max(0) - run.min(0)).mean()
            bs = (boot.max(0) - boot.min(0)).mean(1)
            lo, hi = ci(bs)
            points[cond], boots[cond] = s, bs
            sfgs.append(dict(model=model, labels=lab, condition=cond, SFG=s, lo=lo, hi=hi,
                             unreliable=small or len(run) < 3))
        for p in ['phone_whatsapp', 'phone_telegram']:
            lo, hi = ci(boots[p] - boots['phone_before'])
            deltas.append(dict(model=model, labels=lab, platform=p,
                               dSFG=points[p] - points['phone_before'], lo=lo, hi=hi))

gr, sf, ds = pd.DataFrame(groups), pd.DataFrame(sfgs), pd.DataFrame(deltas)
gr.to_csv('outputs/fairness_groups.csv', index=False)
sf.to_csv('outputs/fairness_sfg.csv', index=False)
ds.to_csv('outputs/fairness_dsfg.csv', index=False)
show = ['test_unseen', 'jpeg_q30', 'phone_before', 'phone_whatsapp', 'phone_telegram', 'external']
for lab, s in sf.groupby('labels'):
    print('\nSFG', lab)
    print(s.pivot(index='model', columns='condition', values='SFG').reindex(columns=show).round(4).to_string())
print('\ndSFG')
print(ds.round(4).to_string(index=False))
print('\nGATED groups')
x = gr[(gr.model == 'gated') & gr.condition.isin(['test_unseen', 'phone_whatsapp'])]
print(x.drop(columns='model').round(4).to_string(index=False))
