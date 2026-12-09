import json, sys

cells = []


def md(s):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n')})


def code(s):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                  'source': s.strip('\n')})


md(r'''
# **Гладких Кирилл Вадимович** РИС-24-2
''')

md(r'''
## Нейросетевое прогнозирование отказов жестких дисков по показателям S.M.A.R.T.

Тема основана на главе 7 книги "Пермская научная школа искусственного интеллекта и ее инновационные проекты" (диагностика неисправностей сложных технических устройств). Сложное техническое устройство в работе - жесткий диск. Каждый диск записывает показатели самодиагностики S.M.A.R.T.: сколько секторов пришлось заменить, сколько было неисправимых ошибок, сколько часов он проработал и т.д. По этим показателям нейросеть должна определить, откажет ли диск в ближайшие 7 дней.

Данные: открытая статистика компании Backblaze за 2016-2026 годы, 12 моделей дисков Seagate, у которых было не менее 150 отказов, в том числе массовые настольные (ST4000DM000, ST8000DM002) и ноутбучные (ST500LM012). Для отказавшего диска взят снимок S.M.A.R.T. в случайный день из 7 последних перед отказом, для исправного - в случайный день, после которого диск проработал не менее 30 дней. Для каждого примера сохранена также история показателей за 14 дней до этого дня. Сборка датасета из исходных файлов Backblaze выполнена скриптами `src/` в репозитории.

Разбиение по времени: обучение 2016-2023, валидация 2024, тест 2025-2026. Так модель проверяется в условиях реального применения: она обучена на прошлом и предсказывает будущее.

В ноутбуке: разведочный анализ, предобработка, сравнение персептронов и трансформера (5 запусков каждой модели), анализ ошибок, значимость признаков, метод замораживания и сравнение с программой Нейросимулятор 5.
''')

md(r'''
## импорт библиотек
''')

code(r'''
# импортируем все необходимые библиотеки
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' # убираем служебные сообщения TensorFlow

import numpy as np # для работы с массивами
import pandas as pd # для таблиц
import matplotlib.pyplot as plt # для графиков
import time # для измерения времени обучения

import tensorflow as tf # для построения нейронных сетей
from tensorflow import keras # API Keras
from tensorflow.keras import layers # слои нейросети

from sklearn.preprocessing import MinMaxScaler # для масштабирования признаков в [0, 1]
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score, roc_curve, log_loss # метрики

# настройки отображения графиков
plt.rcParams['figure.dpi'] = 100
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.figsize'] = (12, 5)

# цветовая схема для графиков
COLOR_OK   = '#2E86AB' # синий   - исправные диски
COLOR_FAIL = '#E63946' # красный - отказавшие диски
COLOR_LINE = '#2A9D8F' # зеленый - линии моделей
COLOR_GRID = '#E0E0E0' # цвет сетки

# сиды для 5 запусков каждой модели (первый используется для графиков)
SEEDS = [42, 1, 2, 3, 4]
keras.utils.set_random_seed(SEEDS[0]) # фиксирует сразу random, numpy и tensorflow

# папка для сохранения рисунков
FIG_DIR = 'figures'
os.makedirs(FIG_DIR, exist_ok=True)

print('TensorFlow', tf.__version__)
''')

md(r'''
## 1) Загрузка набора данных
''')

code(r'''
# таблица снимков и массив историй за 14 дней лежат в папке data репозитория
DATA_PATH = 'data/hdd_dataset.csv'
SEQ_PATH  = 'data/hdd_sequences.npy'
BASE_URL  = '__BASE_URL__'

df = pd.read_csv(DATA_PATH if os.path.exists(DATA_PATH) else BASE_URL + DATA_PATH)
if not os.path.exists(SEQ_PATH): # в Colab скачиваем массив историй с GitHub
    import urllib.request
    os.makedirs('data', exist_ok=True)
    urllib.request.urlretrieve(BASE_URL + SEQ_PATH, SEQ_PATH)
SEQ = np.load(SEQ_PATH) # форма (примеры, 14 дней, 10 признаков), последний день совпадает со снимком

# входные признаки (в таком же порядке они идут в Excel для Нейросимулятора)
FEATURES = {
    'capacity_tb':        'X1 Емкость диска, ТБ',
    'power_on_khours':    'X2 Время работы, тыс. ч',
    'reallocated':        'X3 Переназначенные сектора',
    'uncorrectable':      'X4 Неисправимые ошибки',
    'cmd_timeouts':       'X5 Тайм-ауты команд',
    'pending':            'X6 Нестабильные сектора',
    'temperature':        'X7 Температура, C',
    'power_cycles':       'X8 Число включений',
    'load_cycles':        'X9 Циклы парковки головок',
    'emergency_retracts': 'X10 Аварийные парковки',
}
TARGET = 'target' # 1 - диск откажет в ближайшие 7 дней, 0 - исправен

print(f'Форма таблицы: {df.shape}, форма историй: {SEQ.shape}')
print(df.groupby(['split', TARGET]).size().unstack().rename(columns={0: 'исправен', 1: 'отказ'}))
df.head()
''')

md(r'''
Описание признаков (номер атрибута S.M.A.R.T. в скобках):

| Признак | Что означает |
|---|---|
| X1 Емкость, ТБ | объем диска (0,5-24 ТБ), косвенно задает модель |
| X2 Время работы (9) | сколько тысяч часов диск проработал |
| X3 Переназначенные сектора (5) | сколько поврежденных секторов диск уже заменил резервными |
| X4 Неисправимые ошибки (187) | сколько раз данные не удалось прочитать даже с коррекцией ошибок |
| X5 Тайм-ауты команд (188) | сколько команд диск не успел выполнить вовремя |
| X6 Нестабильные сектора (197) | сектора, которые читаются с трудом и ждут замены |
| X7 Температура (194) | температура диска в момент снимка |
| X8 Число включений (12) | сколько раз диск включали |
| X9 Циклы парковки (193) | сколько раз головки уводились в зону парковки |
| X10 Аварийные парковки (192) | парковки головок при внезапном отключении питания |

Выход D: 1 - диск откажет в ближайшие 7 дней, 0 - исправен.
''')

md(r'''
## 2) Разведочный анализ данных
''')

code(r'''
# число примеров по моделям дисков и годам разбиения
tab = df.groupby(['model', 'split']).size().unstack(fill_value=0)[['train', 'val', 'test']]
tab['отказов'] = df[df[TARGET] == 1].groupby('model').size()
print('Примеры по моделям дисков')
print('=' * 60)
print(tab.to_string())
''')

code(r'''
# доля дисков с ненулевым счетчиком ошибок в каждом классе
share = df.groupby(TARGET)[list(FEATURES)].apply(lambda g: (g > 0).mean() * 100).T
share.columns = ['исправные, %', 'отказавшие, %']
share.index = [FEATURES[c] for c in share.index]
print('Доля дисков с ненулевым значением признака')
print('=' * 70)
print(share.round(1).to_string())

ERR_COLS = ['reallocated', 'uncorrectable', 'pending', 'cmd_timeouts']
silent = (df.loc[df[TARGET] == 1, ERR_COLS].sum(axis=1) == 0).mean() * 100
print(f'\nОтказавших дисков без единой ошибки в S.M.A.R.T.: {silent:.1f}%')
''')

md(r'''
#### График распределения счетчиков ошибок по классам
''')

code(r'''
# гистограммы счетчиков ошибок поверхности у исправных и отказавших дисков (логарифмическая шкала)
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, col in zip(axes, ['uncorrectable', 'reallocated', 'pending']):
    bins = np.logspace(0, np.log10(df[col].max() + 1), 30) # логарифмические интервалы
    ax.hist(df.loc[df[TARGET] == 0, col] + 1, bins=bins, alpha=0.6, color=COLOR_OK, label='исправен')
    ax.hist(df.loc[df[TARGET] == 1, col] + 1, bins=bins, alpha=0.6, color=COLOR_FAIL, label='отказ')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_title(FEATURES[col], fontweight='bold', pad=15)
    ax.set_xlabel('значение + 1')
    ax.grid(True, alpha=0.3, linestyle='--', color=COLOR_GRID)
axes[0].legend()
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig_distributions.png', dpi=150)
plt.show()
''')

md(r'''
Главное различие классов видно в счетчиках ошибок поверхности (X3, X4, X6). При этом примерно у четверти отказавших дисков все счетчики ошибок нулевые: такие диски отказывают из-за электроники или механики, и по S.M.A.R.T. их отказ не виден. Это ограничивает максимально достижимую точность любой модели.
''')

md(r'''
## 3) Предобработка данных
''')

code(r'''
# маски разбиения по времени
tr = (df.split == 'train').values # 2016-2023
va = (df.split == 'val').values   # 2024
te = (df.split == 'test').values  # 2025-2026
y  = df[TARGET].values.astype('float32')

# счетчики с длинным хвостом переводим в lg(1 + x): X3, X4, X5, X6, X9, X10
LOG = [2, 3, 4, 5, 8, 9]
S = SEQ.copy()
S[:, :, LOG] = np.log10(1 + np.clip(S[:, :, LOG], 0, None))
cap = np.percentile(S[tr, -1, 7], 99) # число включений обрезаем по 99-му перцентилю обучающего множества
S[:, :, 7] = np.minimum(S[:, :, 7], cap)

# масштабирование в [0, 1] по обучающему множеству
scaler = MinMaxScaler().fit(S[tr].reshape(-1, 10))
S = np.clip(scaler.transform(S.reshape(-1, 10)).reshape(S.shape), 0, 1.5).astype('float32')

X = S[:, -1, :] # снимок за последний день (вход персептрона)
DATA = {'X': X, 'S': S}

print(f'Обучение: {tr.sum()}, валидация: {va.sum()}, тест: {te.sum()}')
print(f'Вход персептрона: {X.shape[1]}, трансформера: {S.shape[1:]}')
''')

md(r'''
## 4) Модели

Сравниваются:
- персептроны с сигмоидной и ReLU активацией (вход - снимок за последний день);
- трансформер: получает 14 суточных векторов X1-X10, механизм самовнимания (2 блока по 4 "головы") определяет, какие дни истории важны, затем выход усредняется по дням и подается на сигмоидный нейрон.
''')

code(r'''
# персептрон с заданными скрытыми слоями
def mlp(n_in, hidden, act):
    # создает полносвязную сеть с сигмоидным выходом
    return keras.Sequential([layers.Input((n_in,))] + [layers.Dense(h, activation=act) for h in hidden]
                            + [layers.Dense(1, activation='sigmoid')])


# трансформер для истории показателей
def transformer(T=14, F=10, d=32, heads=4, blocks=2):
    # собирает кодировщик трансформера с усреднением по дням
    inp = layers.Input((T, F))
    x = layers.Dense(d)(inp)                         # проекция признаков дня в вектор размера d
    x = x + layers.Embedding(T, d)(tf.range(T))      # обучаемое позиционное кодирование (номер дня)
    for _ in range(blocks):
        a = layers.MultiHeadAttention(heads, d // heads, dropout=0.1)(x, x) # самовнимание по дням
        x = layers.LayerNormalization()(x + a)       # остаточная связь и нормализация
        f = layers.Dense(2 * d, activation='relu')(x)
        f = layers.Dense(d)(layers.Dropout(0.1)(f))  # полносвязный блок
        x = layers.LayerNormalization()(x + f)
    x = layers.GlobalAveragePooling1D()(x)           # усреднение по 14 дням
    return keras.Model(inp, layers.Dense(1, activation='sigmoid')(x))


MODELS = {
    'Персептрон 10-5-1 (сигмоида)':     ('X',  lambda s: mlp(10, [5], 'sigmoid')),
    'Персептрон 10-32-16-1 (ReLU)':     ('X',  lambda s: mlp(10, [32, 16], 'relu')),
    'Трансформер, 14 дней':             ('S',  lambda s: transformer()),
}
transformer().summary()
''')

md(r'''
## 5) Обучение и тестирование
''')

code(r'''
# метрики на тестовом множестве
def metrics(p):
    # считает точность, долю найденных отказов, долю ложных тревог, AUC и среднюю ошибку
    q, yt = (p > 0.5).astype(int), y[te]
    return dict(ACC=accuracy_score(yt, q), Rec=recall_score(yt, q),
                FPR=((q == 1) & (yt == 0)).sum() / (yt == 0).sum(),
                AUC=roc_auc_score(yt, p), MAE=np.mean(np.abs(yt - p)) * 100)


runs, preds, hists, models = [], {}, {}, {}
for name, (k, make) in MODELS.items():
    for s in SEEDS:
        keras.utils.set_random_seed(s)
        m = make(s)
        m.compile(keras.optimizers.Adam(1e-3), 'binary_crossentropy')
        es = keras.callbacks.EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
        t0 = time.time()
        h = m.fit(DATA[k][tr], y[tr], validation_data=(DATA[k][va], y[va]), epochs=300, batch_size=256,
                  callbacks=[es], verbose=0)
        p = m.predict(DATA[k][te], verbose=0).ravel()
        runs.append(dict(model=name, seed=s, val_loss=min(h.history['val_loss']), sec=time.time() - t0, **metrics(p)))
        if s == SEEDS[0]: # прогнозы и кривые первого запуска сохраняем для графиков
            preds[name], hists[name], models[name] = p, h.history, m
    print(f'{name:36s} готово')

runs = pd.DataFrame(runs)
''')

code(r'''
# итоговая таблица: среднее и разброс по 5 запускам
summ = runs.groupby('model', sort=False).agg(['mean', 'std'])
print(f"{'Модель':36s} {'Ош. валид.':>10s} {'Точность':>14s} {'Найдено':>8s} {'Лож. трев.':>10s} {'AUC':>14s}")
print('=' * 98)
for name, r in summ.iterrows():
    print(f"{name:36s} {r[('val_loss', 'mean')]:10.3f} {r[('ACC', 'mean')]:8.3f}+-{r[('ACC', 'std')]:.3f} "
          f"{r[('Rec', 'mean')]:8.3f} {r[('FPR', 'mean')]:10.3f} {r[('AUC', 'mean')]:8.3f}+-{r[('AUC', 'std')]:.3f}")
runs.to_csv('results/keras_runs.csv', index=False) if os.path.isdir('results') else None
''')

md(r'''
#### График обучения моделей
''')

code(r'''
# кривые ошибки на валидирующем множестве (первый запуск каждой сети)
fig, ax = plt.subplots(figsize=(12, 5))
for name, h in hists.items():
    ax.plot(h['val_loss'], label=name)
ax.set_yscale('log')
ax.set_xlabel('Эпоха'); ax.set_ylabel('Перекрестная энтропия (валидация)')
ax.set_title('Ошибка на валидирующем множестве', fontweight='bold', pad=15)
ax.grid(True, alpha=0.3, linestyle='--', color=COLOR_GRID)
ax.legend()
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig_learning_curves.png', dpi=150)
plt.show()
''')

md(r'''
#### График ROC-кривых
''')

code(r'''
# ROC-кривые: доля найденных отказов в зависимости от доли ложных тревог
fig, ax = plt.subplots(figsize=(7, 6))
for name in ['Персептрон 10-5-1 (сигмоида)', 'Персептрон 10-32-16-1 (ReLU)', 'Трансформер, 14 дней']:
    f, t, _ = roc_curve(y[te], preds[name])
    ax.plot(f, t, label=f'{name} (AUC {roc_auc_score(y[te], preds[name]):.3f})')
ax.plot([0, 1], [0, 1], color='gray', ls='--')
ax.set_xlabel('Доля ложных тревог'); ax.set_ylabel('Доля найденных отказов')
ax.set_title('ROC-кривые на тестовом множестве', fontweight='bold', pad=15)
ax.grid(True, alpha=0.3, linestyle='--', color=COLOR_GRID)
ax.legend(loc='lower right')
plt.tight_layout()
plt.show()
''')

md(r'''
## 6) Анализ ошибок
''')

code(r'''
# где ошибается трансформер: "молчащие" отказы, новая модель диска, потребительские диски
t  = df[te].reset_index(drop=True)
p  = preds['Трансформер, 14 дней']
q  = (p > 0.5).astype(int)
yt = t[TARGET].values
quiet = (t[ERR_COLS].sum(axis=1) == 0).values # все счетчики ошибок нулевые

print(f'Доля "молчащих" среди отказов теста: {quiet[yt == 1].mean() * 100:.1f}%')
print(f'Найдено отказов с ошибками в S.M.A.R.T.: {q[(yt == 1) & ~quiet].mean() * 100:.1f}%')
print(f'Найдено "молчащих" отказов:              {q[(yt == 1) & quiet].mean() * 100:.1f}%')
print()
groups = {'все диски теста': np.ones(len(t), bool),
          'новая модель ST24000NM002H': (t.model == 'ST24000NM002H').values,
          'остальные модели': (t.model != 'ST24000NM002H').values,
          'потребительские ST8000DM002': (t.model == 'ST8000DM002').values}
print(f"{'Группа':30s} {'Примеров':>8s} {'Найдено':>8s} {'Лож. трев.':>10s} {'AUC':>6s}")
print('-' * 66)
for g, msk in groups.items():
    print(f'{g:30s} {msk.sum():8d} {q[msk & (yt == 1)].mean():8.3f} {q[msk & (yt == 0)].mean():10.3f} '
          f'{roc_auc_score(yt[msk], p[msk]):6.3f}')
print()
for d in range(1, 8): # заблаговременность: сколько дней до отказа
    print(f'за {d} дн. до отказа найдено {q[(yt == 1) & (t.k.values == d)].mean() * 100:.0f}%')
f, tpr, _ = roc_curve(yt, p)
print(f'\nПри 1% ложных тревог найдено {np.interp(0.01, f, tpr) * 100:.0f}% отказов')
''')

md(r'''
## 7) Значимость признаков
''')

code(r'''
# значимость входов трансформера методом перестановки: насколько растет ошибка, если перемешать признак между дисками
m_tr = models['Трансформер, 14 дней']
St, yt_ = S[te], y[te]
base = log_loss(yt_, np.clip(m_tr.predict(St, verbose=0).ravel(), 1e-6, 1 - 1e-6))
rng = np.random.default_rng(0)
imp = []
for j in range(10):
    r = []
    for _ in range(3):
        Z = St.copy()
        Z[:, :, j] = Z[rng.permutation(len(Z)), :, j] # перемешиваем всю историю признака
        r.append(log_loss(yt_, np.clip(m_tr.predict(Z, verbose=0).ravel(), 1e-6, 1 - 1e-6)) - base)
    imp.append(max(np.mean(r), 0))
importance = pd.Series(np.array(imp) / sum(imp) * 100, index=[f'X{i + 1}' for i in range(10)])

# значимость из Нейросимулятора 5 (сеть 10-10-1)
NSIM_SIGNIF = __NSIM_SIGNIF__
ns = pd.Series(NSIM_SIGNIF, index=importance.index)
ns = ns / ns.sum() * 100

fig, ax = plt.subplots(figsize=(12, 4))
xx = np.arange(10)
ax.bar(xx - 0.2, ns, 0.4, color=COLOR_OK, label='Нейросимулятор 5, 10-10-1')
ax.bar(xx + 0.2, importance, 0.4, color=COLOR_FAIL, label='Трансформер (Keras)')
ax.set_xticks(xx, importance.index); ax.set_ylabel('Значимость, %')
ax.set_title('Значимость входных параметров', fontweight='bold', pad=15)
ax.grid(True, axis='y', alpha=0.3, linestyle='--', color=COLOR_GRID)
ax.legend()
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig_importance.png', dpi=150)
plt.show()
print(pd.DataFrame({'Нейросимулятор, %': ns.round(1), 'Трансформер, %': importance.round(1)}).to_string())
''')

md(r'''
## 8) Метод замораживания
''')

code(r'''
# берем два реальных диска ST12000NM0008 из теста: исправный без ошибок и "пограничный" (риск около 0,5)
err = t[ERR_COLS].sum(axis=1).values
rng = np.random.default_rng(1)
i_ok  = rng.choice(np.where((yt == 0) & (err == 0) & (p < 0.2) & (t.model == 'ST12000NM0008'))[0])
i_mid = int(np.argmin(np.abs(p - 0.5) + 10 * (err == 0)))
BASES = {'исправный': i_ok, 'пограничный': i_mid}
for b, i in BASES.items():
    print(f'{b:12s} {t.serial_number[i]} {t.model[i]} риск {p[i]:.2f}')

GRID = [0, 1, 2, 3, 5, 10, 20, 50, 100, 300, 1000] # значения изменяемого счетчика
PARS = {'X4 Неисправимые ошибки': 3, 'X3 Переназначенные сектора': 2, 'X6 Нестабильные сектора': 5}
S_raw = SEQ[te]


def prep(seq):
    # та же предобработка, что и для обучающих данных
    seq = seq.copy()
    seq[:, :, LOG] = np.log10(1 + np.clip(seq[:, :, LOG], 0, None))
    seq[:, :, 7] = np.minimum(seq[:, :, 7], cap)
    return np.clip(scaler.transform(seq.reshape(-1, 10)).reshape(seq.shape), 0, 1.5).astype('float32')


fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
for ax, (pn, j) in zip(axes, PARS.items()):
    for (b, i), col in zip(BASES.items(), [COLOR_OK, COLOR_FAIL]):
        seqs = np.repeat(S_raw[i:i + 1], len(GRID), 0).copy()
        for g, v in enumerate(GRID):
            seqs[g, :, j] = v # значение держим одинаковым все 14 дней, остальные параметры заморожены
        ax.plot(np.log10(1 + np.array(GRID)), m_tr.predict(prep(seqs), verbose=0).ravel(), 'o-', color=col, label=f'{b} диск')
    ax.axhline(0.5, color='gray', ls='--', lw=0.8)
    ticks = [0, 1, 3, 10, 30, 100, 1000]
    ax.set_xticks(np.log10(1 + np.array(ticks)), ticks)
    ax.set_title(pn, fontweight='bold', pad=15); ax.set_xlabel('значение счетчика')
    ax.grid(True, alpha=0.3, linestyle='--', color=COLOR_GRID)
axes[0].set_ylabel('Вероятность отказа'); axes[0].legend()
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/fig_freezing.png', dpi=150)
plt.show()
''')

md(r'''
## 9) Сравнение с Нейросимулятором 5
''')

code(r'''
# результаты Нейросимулятора 5 (сеть 10-10-1, сигмоида, Rprop, 1000 итераций)
# обучение на случайной выборке 6000 примеров, валидация 1500, тест - полное тестовое множество
NSIM = __NSIM__
print('Нейросимулятор 5')
print('=' * 50)
for k, v in NSIM.items():
    print(f'{k:35s} {v}')
tr_row = summ.loc['Трансформер, 14 дней']
print(f"\nТрансформер (Keras): точность {tr_row[('ACC', 'mean')]:.3f}, найдено {tr_row[('Rec', 'mean')]:.3f}, "
      f"ложные тревоги {tr_row[('FPR', 'mean')]:.3f}, AUC {tr_row[('AUC', 'mean')]:.3f}")
''')

md(r'''
## 10) Выводы
''')

code(r'''
best = summ[('AUC', 'mean')].idxmax()
r_tr = summ.loc['Трансформер, 14 дней']
conclusions = f"""Выводы по работе
1. Датасет: {len(df)} примеров по 12 моделям Seagate за 2016-2026 гг., разбиение по времени
   (обучение 2016-2023, валидация 2024, тест 2025-2026).
2. Точность всех моделей на тесте {summ[('ACC', 'mean')].min():.3f}-{summ[('ACC', 'mean')].max():.3f}: зависимость отказа от
   счетчиков ошибок близка к монотонной, и сложные сети почти не выигрывают в точности.
3. Трансформер, учитывающий историю за 14 дней, находит {r_tr[('Rec', 'mean')] * 100:.0f}% отказов при
   {r_tr[('FPR', 'mean')] * 100:.0f}% ложных тревог и ранжирует диски по риску лучше персептронов
   (AUC {r_tr[('AUC', 'mean')]:.3f}).
4. Самые значимые признаки у обеих сетей - счетчики ошибок поверхности X4, X3, X6.
5. У {silent:.0f}% отказавших дисков все счетчики ошибок нулевые: такие отказы S.M.A.R.T. не предупреждает.
"""
print(conclusions)
''')

md(r'''
## По результатам работы.

Построена нейросетевая система ранней диагностики отказов жестких дисков по 10 показателям S.M.A.R.T. на данных Backblaze 2016-2026 гг., включая потребительские модели дисков. Проверка выполнена на будущем периоде (2025-2026), то есть так, как модель применялась бы на практике.

Все нейросети, обученные в Нейросимуляторе 5 и Keras, правильно классифицируют около 84% дисков. Трансформер, который смотрит на историю показателей за 14 дней, лучше остальных сетей ранжирует диски по риску, но в точности почти не выигрывает: главный сигнал отказа - появление ошибок поверхности - виден уже в снимке за один день.

Предел точности задают "молчащие" отказы: примерно у четверти отказавших дисков счетчики ошибок нулевые, и их отказ вызван электроникой или механикой. Отказы с ненулевыми счетчиками трансформер находит почти всегда. Метод замораживания показал, что риск отказа растет уже с первыми ошибками поверхности, поэтому найденные пороги следует считать ориентировочными.
''')


def clean(t):
    # требования оформления: без кавычек-елочек, буквы е с точками и длинных тире
    for a, b in [('\u00ab', '"'), ('\u00bb', '"'), ('\u0451', '\u0435'), ('\u0401', '\u0415'), ('\u2014', '-'), ('\u2013', '-')]:
        t = t.replace(a, b)
    return t


base_url = sys.argv[2] if len(sys.argv) > 2 else 'https://raw.githubusercontent.com/CHIPUKAN/hdd-failure-prediction/main/'
NSIM_DEFAULT = """{
    'Ошибка на валидации (квадр.), %': '8.57',
    'Точность на тесте': '0.844',
    'Найдено отказов': '0.747',
    'Ложные тревоги': '0.060',
    'AUC': '0.845',
    'Средняя ошибка на тесте, %': '19.67',
    'Совпадение прогнозов с трансформером': '99%',
}"""
nsim = sys.argv[3] if len(sys.argv) > 3 else NSIM_DEFAULT
signif = sys.argv[4] if len(sys.argv) > 4 else '[0.0207, 0.0068, 0.293, 0.3025, 0.032, 0.3043, 0.0022, 0.03, 0.0039, 0.0046]'
for c in cells:
    c['source'] = clean(c['source'].replace('__BASE_URL__', base_url).replace('__NSIM__', nsim)
                        .replace('__NSIM_SIGNIF__', signif))
nb = {'cells': cells, 'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                                   'language_info': {'name': 'python'}, 'colab': {'provenance': []}},
      'nbformat': 4, 'nbformat_minor': 5}
json.dump(nb, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
print('cells:', len(cells))
