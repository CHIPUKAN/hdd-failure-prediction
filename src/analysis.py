# анализ результатов: метрики по группам дисков, заблаговременность, ложные тревоги, значимость для трансформера
import sys, json, os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

D = sys.argv[1]
df = pd.read_csv(D + '/hdd_dataset.csv')
te = (df.split == 'test').values
t = df[te].reset_index(drop=True)
y = t.target.values
P = {'Трансформер': np.load(D + '/pred_S_Трансформер,.npy'),
     'Персептрон 32-16': np.load(D + '/pred_X_Персептрон 1.npy')}
CONSUMER = ['ST4000DM000', 'ST8000DM002', 'ST500LM012 HN']
groups = {'все': np.ones(len(t), bool),
          'потребительские (ST8000DM002)': t.model.isin(CONSUMER).values,
          'серверные': ~t.model.isin(CONSUMER).values,
          'новая модель ST24000NM002H': (t.model == 'ST24000NM002H').values}
silent = (t[['reallocated', 'uncorrectable', 'pending', 'cmd_timeouts']].sum(1) == 0).values

out = {}
for name, p in P.items():
    q = (p > 0.5).astype(int)
    g = {}
    for gn, m in groups.items():
        yy, qq, pp = y[m], q[m], p[m]
        g[gn] = dict(n=int(m.sum()), acc=float((yy == qq).mean()), rec=float(qq[yy == 1].mean()),
                     fpr=float(qq[yy == 0].mean()), auc=float(roc_auc_score(yy, pp)) if len(set(yy)) > 1 else None)
    # заблаговременность: доля найденных отказов по числу дней до отказа
    lead = {int(k): float(q[(y == 1) & (t.k.values == k)].mean()) for k in range(1, 8)}
    # доля найденных отказов при заданной доле ложных тревог
    fpr_c, tpr_c, _ = roc_curve(y, p)
    at = {f: float(np.interp(f, fpr_c, tpr_c)) for f in [0.01, 0.02, 0.05]}
    sil = dict(rec_silent=float(q[(y == 1) & silent].mean()), rec_signal=float(q[(y == 1) & ~silent].mean()),
               share_silent=float(silent[y == 1].mean()))
    out[name] = dict(groups=g, lead=lead, recall_at_fpr=at, silent=sil)
json.dump(out, open(D + '/analysis.json', 'w'), ensure_ascii=False, indent=1)
for name, o in out.items():
    print('==', name)
    for gn, v in o['groups'].items():
        print(f"  {gn:32s} n={v['n']:5d} acc={v['acc']:.3f} rec={v['rec']:.3f} fpr={v['fpr']:.3f} auc={v['auc']}")
    print('  lead', {k: round(v, 3) for k, v in o['lead'].items()})
    print('  rec@fpr', {k: round(v, 3) for k, v in o['recall_at_fpr'].items()})
    print('  silent', {k: round(v, 3) for k, v in o['silent'].items()})
