# скачивает квартальные архивы Backblaze, оставляет нужные столбцы по дискам Seagate и сохраняет в parquet
import sys, os, zipfile, subprocess
import pandas as pd

OUT = sys.argv[1]
URL = 'https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/'
COLS = ['date', 'serial_number', 'model', 'capacity_bytes', 'failure',
        'smart_5_raw', 'smart_9_raw', 'smart_12_raw', 'smart_187_raw', 'smart_188_raw',
        'smart_192_raw', 'smart_193_raw', 'smart_194_raw', 'smart_197_raw', 'smart_198_raw', 'smart_199_raw']
quarters = [f'data_Q{q}_{y}.zip' for y in range(2016, 2027) for q in range(1, 5)]
# несколько процессов: каждый берет свою часть кварталов
W, K = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (1, 0)
quarters = quarters[K::W]
for name in quarters:
    pq_path = f'{OUT}/{name[:-4]}.parquet'
    if os.path.exists(pq_path):
        continue
    z = f'{OUT}/{name}'
    r = subprocess.run(['curl', '-s', '-f', '-o', z, URL + name])
    if r.returncode != 0:
        print('нет архива', name, flush=True)
        continue
    parts = []
    with zipfile.ZipFile(z) as zf:
        for n in sorted(x for x in zf.namelist() if x.endswith('.csv') and '__MACOSX' not in x):
            with zf.open(n) as f:
                head = pd.read_csv(f, nrows=0).columns
            use = [c for c in COLS if c in head]
            with zf.open(n) as f:
                d = pd.read_csv(f, usecols=use, dtype={'serial_number': str, 'model': str})
            d = d[d.model.str.startswith('ST')]
            parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    for c in COLS[5:]:
        if c in df:
            df[c] = df[c].astype('float32')
    df['date'] = pd.to_datetime(df.date, format='mixed')
    df.to_parquet(pq_path, compression='zstd')
    os.remove(z)
    print(name, len(df), round(os.path.getsize(pq_path) / 1e6), 'MB', flush=True)
