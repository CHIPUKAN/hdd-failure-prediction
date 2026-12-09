# значимость входов трансформера методом перестановки (рост ошибки при перемешивании признака по дискам)
import sys, os, json
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np, pandas as pd
from tensorflow import keras
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import log_loss

D = sys.argv[1]
df = pd.read_csv(D + '/hdd_dataset.csv')
S = np.load(D + '/hdd_sequences.npy').copy()
tr, te = (df.split == 'train').values, (df.split == 'test').values
y = df.target.values
LOG = [2, 3, 4, 5, 8, 9]
S[:, :, LOG] = np.log10(1 + np.clip(S[:, :, LOG], 0, None))
cap = np.percentile(S[tr, -1, 7], 99)
S[:, :, 7] = np.minimum(S[:, :, 7], cap)
sc = MinMaxScaler().fit(S[tr].reshape(-1, 10))
S = np.clip(sc.transform(S.reshape(-1, 10)).reshape(S.shape), 0, 1.5).astype('float32')
m = keras.models.load_model(D + '/transformer.keras', compile=False)
St, yt = S[te], y[te]
base = log_loss(yt, np.clip(m.predict(St, verbose=0).ravel(), 1e-6, 1 - 1e-6))
rng = np.random.default_rng(0)
imp = []
for j in range(10):
    r = []
    for _ in range(3):
        Z = St.copy(); Z[:, :, j] = Z[rng.permutation(len(Z)), :, j]   # перемешиваем всю последовательность признака
        r.append(log_loss(yt, np.clip(m.predict(Z, verbose=0).ravel(), 1e-6, 1 - 1e-6)) - base)
    imp.append(max(np.mean(r), 0))
imp = np.array(imp) / sum(imp) * 100
print(np.round(imp, 1).tolist())
json.dump([float(v) for v in imp], open(D + '/importance_transformer.json', 'w'))
