# проход 2: выбираем примеры, достаем окна S.M.A.R.T. за 14 дней, чистим и сохраняем снимки и последовательности
import sys, glob
import numpy as np
import pandas as pd

SRC, OUT = sys.argv[1], sys.argv[2]
SEED = 42
WIN = 14
rng = np.random.default_rng(SEED)
FEATS = ['capacity_tb', 'power_on_khours', 'reallocated', 'uncorrectable', 'cmd_timeouts',
         'pending', 'temperature', 'power_cycles', 'load_cycles', 'emergency_retracts']

c = pd.read_csv(OUT + '/anchors_all.csv', parse_dates=['anchor'], index_col=0)
c['split'] = np.where(c.anchor.dt.year <= 2023, 'train', np.where(c.anchor.dt.year == 2024, 'val', 'test'))
# в каждой выборке все отказы и столько же случайных исправных (с запасом 1.3 на чистку)
parts = []
for sp, g in c.groupby('split'):
    p = g[g.target == 1]
    n = g[g.target == 0]
    parts += [p, n.sample(min(len(n), int(len(p) * 1.3)), random_state=SEED)]
sel = pd.concat(parts)
sel['start'] = sel.anchor - pd.Timedelta(days=WIN - 1)
print(sel.groupby(['split', 'target']).size().unstack(), flush=True)


def decode_188(v):
    # у Seagate в smart_188 упакованы три 16-битных счетчика, складываем их
    v = int(v)
    return (v & 0xFFFF) + ((v >> 16) & 0xFFFF) + ((v >> 32) & 0xFFFF)


key = sel[['start', 'anchor']]
rows = []
for f in sorted(glob.glob(SRC + '/*.parquet')):
    d = pd.read_parquet(f)
    d = d[d.serial_number.isin(key.index)]
    d = d.join(key, on='serial_number')
    d = d[(d.date >= d.start) & (d.date <= d.anchor)]
    rows.append(d.drop(columns=['start', 'anchor']))
    print('проход 2', f[-22:], len(d), flush=True)
r = pd.concat(rows, ignore_index=True)
r = r.dropna(subset=['smart_9_raw', 'smart_5_raw', 'smart_194_raw'])
f = pd.DataFrame({
    'serial_number': r.serial_number, 'date': r.date,
    'capacity_tb': (r.capacity_bytes / 1e12).round(0),
    'power_on_khours': r.smart_9_raw / 1000,
    'reallocated': r.smart_5_raw,
    'uncorrectable': r.smart_187_raw.fillna(0),
    'cmd_timeouts': r.smart_188_raw.fillna(0).map(decode_188),
    'pending': r.smart_197_raw.fillna(0),
    'temperature': r.smart_194_raw,
    'power_cycles': r.smart_12_raw.fillna(0),
    'load_cycles': r.smart_193_raw.fillna(0),
    'emergency_retracts': r.smart_192_raw.fillna(0),
})
f = f.sort_values(['serial_number', 'date']).drop_duplicates(['serial_number', 'date'])
# емкость бывает -1 в отдельные дни, берем самую частую по диску
f['capacity_tb'] = f.groupby('serial_number').capacity_tb.transform(lambda x: x[x > 0].mode().iloc[0] if (x > 0).any() else np.nan)

# собираем окна: 14 дней, пропущенные дни заполняем соседними значениями
seqs, snaps, keep = [], [], []
for sn, g in f.groupby('serial_number'):
    a = sel.loc[sn]
    days = pd.date_range(a.start, a.anchor)
    g = g.set_index('date').reindex(days)
    if g[FEATS[1]].notna().sum() < 10 or pd.isna(g[FEATS[1]].iloc[-1]):
        continue  # меньше 10 дней наблюдений или нет последнего дня
    g = g[FEATS].ffill().bfill()
    seqs.append(g.values.astype('float32'))
    snaps.append(g.iloc[-1].values)
    keep.append(sn)
X = np.stack(seqs)
snap = pd.DataFrame(snaps, columns=FEATS, index=pd.Index(keep, name='serial_number'))
snap = snap.join(sel[['model', 'anchor', 'target', 'k', 'split']])

# выбросы: физически невозможные значения
bad = ((snap.temperature < 10) | (snap.temperature > 70) | (snap.power_on_khours > 120) | snap.capacity_tb.isna()
       | (snap.load_cycles > 1e6) | (snap.emergency_retracts > 1e6))
print('невозможные значения:', int(bad.sum()))
snap, X = snap[~bad.values], X[~bad.values]

# окончательный баланс 1:1 в каждой выборке
idx = []
for sp, g in snap.reset_index().groupby('split'):
    p = g[g.target == 1]
    n = g[g.target == 0].sample(min(len(p), (g.target == 0).sum()), random_state=SEED)
    p = p.sample(len(n), random_state=SEED) if len(p) > len(n) else p
    idx += list(p.index) + list(n.index)
idx = sorted(idx)
snap = snap.reset_index().iloc[idx].reset_index(drop=True)
X = X[idx]
snap.to_csv(OUT + '/hdd_dataset.csv', index=False)
np.save(OUT + '/hdd_sequences.npy', X)
print(snap.groupby(['split', 'target']).size().unstack())
print(snap.groupby('model').target.agg(['size', 'sum']))
