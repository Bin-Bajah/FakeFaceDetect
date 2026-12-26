import io, sys, zipfile
from pathlib import Path
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score, f1_score
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.contingency_tables import mcnemar

BASE = ['univfd', 'mobilenet', 'xception_low', 'xception_middle', 'xception_high']
files = {}
for z in (Path.home() / 'Downloads').glob('*.zip'):
    with zipfile.ZipFile(z) as f:
        for n in f.namelist():
            b = n.split('/')[-1]
            if not b.endswith('.csv.gz') or '_seed' not in b:
                continue
            gated = z.name.startswith('fusion_v2') and b.startswith('gated_') and not b.startswith(('gated_noaug', 'gated_nobal'))
            other = b.startswith(('mobilenet', 'xception_')) or 'univ' in b.lower()
            if gated or other:
                files[b] = pd.read_csv(io.BytesIO(f.read(n)), compression='gzip', dtype={'image_id': str})
print('files:', len(files))
if len(files) != 120:
    sys.exit('STOP: expected 120 files. Nothing saved.')
d = pd.concat(files.values(), ignore_index=True)
d = d[d.protocol == 'LOGO']

rows = []
for (m, fold, seed), g in d[d.condition == 'test_unseen'].groupby(['model', 'fold', 'seed']):
    rows.append(dict(model=m, fold=fold, seed=seed, AUROC=roc_auc_score(g.y_true, g.prob_fake),
                     F1=f1_score(g.y_true, g.y_pred)))
r = pd.DataFrame(rows)
w = []
for met in ['AUROC', 'F1']:
    t = r.pivot(index=['fold', 'seed'], columns='model', values=met)
    res = [wilcoxon(t['gated'], t[b]) for b in BASE]
    rej, adj, _, _ = multipletests([x.pvalue for x in res], alpha=0.05, method='holm')
    for b, x, a, s in zip(BASE, res, adj, rej):
        w.append(dict(metric=met, baseline=b, gated=t['gated'].mean(), other=t[b].mean(),
                      W=x.statistic, p=x.pvalue, p_holm=a, significant=s))
w = pd.DataFrame(w)

mc = []
for cond in ['test_unseen', 'phone_whatsapp']:
    part = []
    for fold in ['diffusion', 'faceswap', 'gan', 'reenact']:
        s = d[(d.condition == cond) & (d.fold == fold) & (d.seed == 0)]
        ok = s.assign(ok=s.y_pred == s.y_true).pivot(index='image_id', columns='model', values='ok')
        assert not ok.isna().any().any()
        ok = ok.astype(bool)
        for b in BASE:
            a, c = ok['gated'], ok[b]
            tab = [[(a & c).sum(), (a & ~c).sum()], [(~a & c).sum(), (~a & ~c).sum()]]
            x = mcnemar(tab, exact=False, correction=True)
            part.append(dict(condition=cond, fold=fold, baseline=b, n=len(ok), only_gated=tab[0][1],
                             only_other=tab[1][0], chi2=x.statistic, p=x.pvalue))
    part = pd.DataFrame(part)
    part['significant'], part['p_holm'], _, _ = multipletests(part.p, alpha=0.05, method='holm')
    mc.append(part)
mc = pd.concat(mc)
w.to_csv('outputs/stats_wilcoxon.csv', index=False)
mc.to_csv('outputs/stats_mcnemar.csv', index=False)
print(w.to_string(index=False, float_format=lambda v: f'{v:.5f}'))
print(mc.to_string(index=False, float_format=lambda v: f'{v:.5f}'))
