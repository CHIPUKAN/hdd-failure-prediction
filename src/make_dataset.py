# сборка итогового датасета из выборки снимков SMART (raw_sample.csv)
import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

d = pd.read_csv('raw_sample.csv')
report = {'raw_rows': len(d), 'raw_pos': int(d.target.sum())}

# 1) пропуски: у части отказавших дисков в последние дни SMART не записан
d = d.dropna(subset=['smart_9_raw', 'smart_5_raw', 'smart_194_raw'])
report['after_nan'] = len(d)
d = d.drop_duplicates('serial_number')


def decode_188(v):
    # у Seagate в smart_188 упакованы три 16-битных счетчика тайм-аутов, складываем их
    v = int(v)
    return (v & 0xFFFF) + ((v >> 16) & 0xFFFF) + ((v >> 32) & 0xFFFF)


f = pd.DataFrame({
    'serial_number': d.serial_number, 'model': d.model, 'date': d.date,
    'capacity_tb': (d.capacity_bytes / 1e12).round(0),
    'power_on_khours': d.smart_9_raw / 1000,
    'reallocated': d.smart_5_raw,
    'uncorrectable': d.smart_187_raw,
    'cmd_timeouts': d.smart_188_raw.map(decode_188),
    'pending': d.smart_197_raw,
    'temperature': d.smart_194_raw,
    'power_cycles': d.smart_12_raw,
    'load_cycles': d.smart_193_raw,
    'emergency_retracts': d.smart_192_raw,
    'target': d.target.astype(int),
    'days_to_failure': d.days_to_failure,
})

# 2) выбросы: физически невозможные значения
bad = ((f.temperature < 10) | (f.temperature > 70) | (f.power_on_khours > 100) | (f.capacity_tb <= 0)
       | (f.load_cycles > 1e6) | (f.emergency_retracts > 1e6))  # десятки миллионов парковок - сбой счетчика
report['impossible'] = int(bad.sum())
f = f[~bad]
# число включений: длинный хвост из-за редких сбоев счетчика, обрезаем по 99-му перцентилю
cap = f.power_cycles.quantile(0.99)
report['power_cycles_cap'] = float(cap)
f['power_cycles'] = f.power_cycles.clip(upper=cap)

# 3) баланс классов: случайно оставляем столько же исправных, сколько отказавших
pos = f[f.target == 1]
neg = f[f.target == 0].sample(len(pos), random_state=SEED)
f = pd.concat([pos, neg]).sample(frac=1, random_state=SEED).reset_index(drop=True)
report['final'] = len(f); report['final_pos'] = int(f.target.sum())

# 4) разбиение 70/20/10 со стратификацией по классу
parts = []
for t, g in f.groupby('target'):
    idx = rng.permutation(len(g))
    n_tr, n_va = int(0.7 * len(g)), int(0.2 * len(g))
    s = np.array(['test'] * len(g), dtype=object)
    s[idx[:n_tr]] = 'train'; s[idx[n_tr:n_tr + n_va]] = 'val'
    parts.append(pd.Series(s, index=g.index))
f['split'] = pd.concat(parts)
f = f.sort_values('split', key=lambda s: s.map({'train': 0, 'val': 1, 'test': 2}), kind='stable').reset_index(drop=True)
print(report)
print(f.groupby(['split', 'target']).size().unstack())
f.to_csv('hdd_dataset.csv', index=False)
