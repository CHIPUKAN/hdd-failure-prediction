# сборка датасета: снимок и последовательность S.M.A.R.T. за 14 дней для отказавших и исправных дисков Seagate
import sys, glob
import numpy as np
import pandas as pd

SRC, OUT = sys.argv[1], sys.argv[2]
SEED = 42
WIN = 14        # длина последовательности, дней
HORIZON = 7     # отказ через 1-7 дней после последнего дня окна
SAFE = 30       # исправный диск работает еще минимум 30 дней после окна
MIN_FAILS = 150 # модель берем, если у нее не меньше 150 отказов
rng = np.random.default_rng(SEED)
files = sorted(glob.glob(SRC + '/*.parquet'))

# проход 1: сводка по дискам (модель, первый и последний день, день отказа)
agg = []
for f in files:
    d = pd.read_parquet(f, columns=['date', 'serial_number', 'model', 'failure'])
    g = d.groupby('serial_number').agg(model=('model', 'first'), first=('date', 'min'), last=('date', 'max'))
    fl = d[d.failure == 1].groupby('serial_number').date.min().rename('fail')
    agg.append(g.join(fl))
    print('проход 1', f[-22:], flush=True)
a = pd.concat(agg).reset_index()
s = a.groupby('serial_number').agg(model=('model', 'first'), first=('first', 'min'), last=('last', 'max'), fail=('fail', 'min'))
s.to_csv(OUT + '/drives.csv')
nf = s.dropna(subset=['fail']).groupby('model').size().sort_values(ascending=False)
print(nf.head(30))
models = list(nf[nf >= MIN_FAILS].index)
print('модели:', models)
s = s[s.model.isin(models)]

# точки привязки: последний день окна
pos = s.dropna(subset=['fail']).copy()
pos['k'] = rng.integers(1, HORIZON + 1, len(pos))
pos['anchor'] = pos.fail - pd.to_timedelta(pos.k, unit='D')
pos = pos[pos.anchor - pd.Timedelta(days=WIN - 1) >= pos['first']]
pos['target'] = 1
neg = s[s.fail.isna()].copy()
span = (neg['last'] - neg['first']).dt.days - SAFE - (WIN - 1)
neg = neg[span > 0]
off = (rng.random(len(neg)) * span[span > 0].values).astype(int)
neg['anchor'] = neg['first'] + pd.to_timedelta(WIN - 1 + off, unit='D')
neg['target'] = 0
neg['k'] = np.nan
cand = pd.concat([pos, neg])[['model', 'anchor', 'target', 'k']]
cand.to_csv(OUT + '/anchors_all.csv')
print(cand.groupby([cand.anchor.dt.year, 'target']).size().unstack())
