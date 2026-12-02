"""Проход 2: выбираем снимки SMART для отказавших (за 1-7 дней до отказа) и исправных дисков Seagate."""
import sys, zipfile, glob
import numpy as np, pandas as pd, pyarrow.parquet as pq

SEED = 42
MODELS = ['ST12000NM0008', 'ST24000NM002H', 'ST8000NM0055', 'ST8000DM002',
          'ST12000NM001G', 'ST14000NM001G', 'ST16000NM001G']
HORIZON = 7          # положительный пример: снимок за 1..7 дней до отказа
SAFE_DAYS = 30       # отрицательный: диск не отказал минимум 30 дней после снимка
NEG_PER_POS = 1.6    # берем отрицательных с запасом, лишнее отрежем после чистки
RAW = ['smart_1_raw', 'smart_4_raw', 'smart_5_raw', 'smart_7_raw', 'smart_9_raw', 'smart_12_raw',
       'smart_187_raw', 'smart_188_raw', 'smart_190_raw', 'smart_192_raw', 'smart_193_raw', 'smart_194_raw',
       'smart_197_raw', 'smart_198_raw', 'smart_199_raw', 'smart_240_raw', 'smart_241_raw', 'smart_242_raw']
rng = np.random.default_rng(SEED)

fails = pd.read_csv('failures.csv', parse_dates=['date'])
fails = fails[fails.model.isin(MODELS)].drop_duplicates('serial_number', keep='first')
fails['k'] = rng.integers(1, HORIZON + 1, len(fails))
fails['snap'] = fails.date - pd.to_timedelta(fails.k, unit='D')

t = pq.read_table('pass1.parquet', columns=['date', 'serial_number', 'model'],
                  filters=[('model', 'in', MODELS)]).to_pandas()
t['date'] = pd.to_datetime(t.date)
first_date, last_date = t.date.min(), t.date.max()
fails = fails[fails.snap >= first_date]
failed_serials = set(pd.read_csv('failures.csv').serial_number)
healthy = t[~t.serial_number.isin(failed_serials) & (t.date <= last_date - pd.Timedelta(days=SAFE_DAYS))]
n_neg = int(len(fails) * NEG_PER_POS)
# по одному случайному снимку на диск
serials = rng.choice(healthy.serial_number.unique(), n_neg, replace=False)
hs = healthy[healthy.serial_number.isin(set(serials))]
hs = hs.sample(frac=1, random_state=SEED).drop_duplicates('serial_number')
del t, healthy

want = {}
for r in fails.itertuples():
    want.setdefault(r.snap.strftime('%Y-%m-%d'), {})[r.serial_number] = (1, r.k)
for r in hs.itertuples():
    want.setdefault(r.date.strftime('%Y-%m-%d'), {})[r.serial_number] = (0, -1)
print('positives', len(fails), 'negatives', len(hs), flush=True)

rows = []
for z in sorted(glob.glob('zips/*.zip')):
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            day = n.split('/')[-1].replace('.csv', '')
            if day not in want:
                continue
            d = pd.read_csv(zf.open(n), usecols=['date', 'serial_number', 'model', 'capacity_bytes'] + RAW,
                            dtype={'serial_number': str})
            w = want[day]
            d = d[d.serial_number.isin(w.keys())].copy()
            d['target'] = d.serial_number.map(lambda s: w[s][0])
            d['days_to_failure'] = d.serial_number.map(lambda s: w[s][1])
            rows.append(d)
    print(z, flush=True)
out = pd.concat(rows, ignore_index=True)
out.to_csv('raw_sample.csv', index=False)
print(out.shape, out.target.value_counts().to_dict())
