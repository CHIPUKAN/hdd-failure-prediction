# эксперименты: персептроны и трансформер на последовательностях; 5 запусков
import sys, json, time, os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np, pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score

D = sys.argv[1]
SEEDS = [42, 1, 2, 3, 4]
df = pd.read_csv(D + '/hdd_dataset.csv')
S = np.load(D + '/hdd_sequences.npy')
FEATS = ['capacity_tb', 'power_on_khours', 'reallocated', 'uncorrectable', 'cmd_timeouts',
         'pending', 'temperature', 'power_cycles', 'load_cycles', 'emergency_retracts']
LOG = [2, 3, 4, 5, 8, 9]  # счетчики переводим в lg(1 + x)
va, te = (df.split == 'val').values, (df.split == 'test').values
tr = (df.split == 'train').values
y = df.target.values.astype('float32')

S = S.copy()
S[:, :, LOG] = np.log10(1 + np.clip(S[:, :, LOG], 0, None))
cap = np.percentile(S[tr, -1, 7], 99)          # число включений обрезаем по 99-му перцентилю
S[:, :, 7] = np.minimum(S[:, :, 7], cap)
sc = MinMaxScaler().fit(S[tr].reshape(-1, 10))
S = np.clip(sc.transform(S.reshape(-1, 10)).reshape(S.shape), 0, 1.5).astype('float32')
X = S[:, -1, :]                                  # снимок за последний день


def mlp(n_in, hidden, act):
    m = keras.Sequential([layers.Input((n_in,))] + [layers.Dense(h, activation=act) for h in hidden]
                         + [layers.Dense(1, activation='sigmoid')])
    return m


def transformer(T=14, F=10, d=32, heads=4, blocks=2):
    inp = layers.Input((T, F))
    x = layers.Dense(d)(inp)                                     # проекция признаков дня в вектор размера d
    pos = layers.Embedding(T, d)(tf.range(T))                    # обучаемое позиционное кодирование
    x = x + pos
    for _ in range(blocks):
        a = layers.MultiHeadAttention(heads, d // heads, dropout=0.1)(x, x)   # самовнимание по дням
        x = layers.LayerNormalization()(x + a)
        f = layers.Dense(2 * d, activation='relu')(x)
        f = layers.Dense(d)(layers.Dropout(0.1)(f))
        x = layers.LayerNormalization()(x + f)
    x = layers.GlobalAveragePooling1D()(x)
    out = layers.Dense(1, activation='sigmoid')(x)
    return keras.Model(inp, out)


def fit(model, Xtr, Xva):
    model.compile(keras.optimizers.Adam(1e-3), 'binary_crossentropy')
    es = keras.callbacks.EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
    h = model.fit(Xtr, y[tr], validation_data=(Xva, y[va]), epochs=300, batch_size=256, callbacks=[es], verbose=0)
    return min(h.history['val_loss']), h.history


def row(p):
    q = (p > 0.5).astype(int); yt = y[te]
    fpr = ((q == 1) & (yt == 0)).sum() / (yt == 0).sum()
    return dict(ACC=accuracy_score(yt, q), Prec=precision_score(yt, q), Rec=recall_score(yt, q),
                AUC=roc_auc_score(yt, p), FPR=fpr, MAE=np.mean(np.abs(yt - p)) * 100)


MODELS = {
    'Персептрон 10-5-1 (сигмоида)': ('X', lambda s: mlp(10, [5], 'sigmoid')),
    'Персептрон 10-32-16-1 (ReLU)': ('X', lambda s: mlp(10, [32, 16], 'relu')),
    'Трансформер, 14 дней': ('S', lambda s: transformer()),
}
DATA = {'X': X, 'S': S}
# результаты дописываются по одному запуску, чтобы прерванный расчет можно было продолжить
RUNS = D + '/results_runs.csv'
done = set(map(tuple, pd.read_csv(RUNS)[['model', 'seed']].values)) if os.path.exists(RUNS) else set()
def save(r):
    pd.DataFrame([r]).to_csv(RUNS, mode='a', header=not os.path.exists(RUNS), index=False)
res = []
for name, (k, make) in MODELS.items():
    for s in SEEDS:
        if (name, s) in done:
            continue
        keras.utils.set_random_seed(s)
        m = make(s); t0 = time.time()
        vl, h = fit(m, DATA[k][tr], DATA[k][va])
        p = m.predict(DATA[k][te], verbose=0).ravel()
        save(dict(model=name, seed=s, val_loss=vl, params=m.count_params(), sec=time.time() - t0, **row(p)))
        if s == 42:
            np.save(f'{D}/pred_{k}_{name[:12]}.npy', p)
            json.dump({kk: [float(v) for v in vv] for kk, vv in h.items()}, open(f'{D}/hist_{name[:12]}.json', 'w'))
            if name.startswith('Трансформер'):
                m.save(D + '/transformer.keras')
        print(name, s, flush=True)
r = pd.read_csv(RUNS)
summ = r.groupby('model', sort=False).agg(['mean', 'std']).round(4)
print(summ.to_string())
