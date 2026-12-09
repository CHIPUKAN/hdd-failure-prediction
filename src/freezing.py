# метод замораживания: три реальных диска тестового множества, меняется один параметр, остальные фиксированы
# готовит входной файл для Нейросимулятора и считает такие же кривые трансформером
import sys, os, json
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np, pandas as pd
from tensorflow import keras
from sklearn.preprocessing import MinMaxScaler

D = sys.argv[1]
df = pd.read_csv(D + '/hdd_dataset.csv')
S_raw = np.load(D + '/hdd_sequences.npy')
tr, te = (df.split == 'train').values, (df.split == 'test').values
LOG = [2, 3, 4, 5, 8, 9]
S = S_raw.copy()
S[:, :, LOG] = np.log10(1 + np.clip(S[:, :, LOG], 0, None))
cap = np.percentile(S[tr, -1, 7], 99)
S[:, :, 7] = np.minimum(S[:, :, 7], cap)
sc = MinMaxScaler().fit(S[tr].reshape(-1, 10))
def prep(seq):
    seq = seq.copy()
    seq[:, :, LOG] = np.log10(1 + np.clip(seq[:, :, LOG], 0, None))
    seq[:, :, 7] = np.minimum(seq[:, :, 7], cap)
    return np.clip(sc.transform(seq.reshape(-1, 10)).reshape(seq.shape), 0, 1.5).astype('float32')
m = keras.models.load_model(D + '/transformer.keras', compile=False)
p = np.load(D + '/pred_S_Трансформер,.npy')
t = df[te].reset_index(drop=True); St = S_raw[te]
err = t[['reallocated', 'uncorrectable', 'pending', 'cmd_timeouts']].sum(1)
rng = np.random.default_rng(1)
# исправный без ошибок с низким риском, пограничный, отказавший с ошибками поверхности
i_ok = rng.choice(np.where((t.target == 0) & (err == 0) & (p < 0.2) & (t.model == 'ST12000NM0008'))[0])
i_mid = int(np.argmin(np.abs(p - 0.5) + 10 * (err == 0)))
i_bad = rng.choice(np.where((t.target == 1) & (t.uncorrectable > 0) & (t.reallocated > 0) & (p > 0.9))[0])
base = {'исправный': i_ok, 'пограничный': i_mid}
for k, i in base.items():
    print(k, t.serial_number[i], t.model[i], round(float(p[i]), 3), t.loc[i, ['reallocated', 'uncorrectable', 'pending']].tolist())
GRID = [0, 1, 2, 3, 5, 10, 20, 50, 100, 300, 1000]
PAR = {'X4': 3, 'X3': 2, 'X6': 5}
rows, curves = [], {}
for bn, i in base.items():
    for pn, j in PAR.items():
        seqs = np.repeat(St[i:i + 1], len(GRID), 0).copy()
        last = seqs[:, -1, :].copy()
        for g, v in enumerate(GRID):
            seqs[g, :, j] = v                      # значение держим одинаковым все 14 дней
            last[g, j] = v
        curves[f'{bn}|{pn}'] = m.predict(prep(seqs), verbose=0).ravel().tolist()
        for g in range(len(GRID)):
            x = last[g].astype(float).copy()
            x[LOG] = np.log10(1 + x[LOG]); x[7] = min(x[7], cap)
            rows.append([round(v, 4) for v in x] + [0])
cols = [f'X{c + 1}' for c in range(10)] + ['D1']
pd.DataFrame(rows, columns=cols).to_excel(D + '/nsim_freezing_input.xlsx', index=False)
json.dump(dict(grid=GRID, base={k: str(t.serial_number[i]) for k, i in base.items()}, transformer=curves),
          open(D + '/freezing.json', 'w'), ensure_ascii=False, indent=1)
print(len(rows))
