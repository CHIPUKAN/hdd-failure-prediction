# Excel-файл для Нейросимулятора 5: снимок за последний день окна
# из-за ограничений программы обучение и валидация - случайная стратифицированная подвыборка, тест - полностью
import sys
import numpy as np
import pandas as pd

D = sys.argv[1]
SEED = 42
df = pd.read_csv(D + '/hdd_dataset.csv')
cap = df.loc[df.split == 'train', 'power_cycles'].quantile(0.99)
df['power_cycles'] = df.power_cycles.clip(upper=cap) # число включений обрезаем по 99-му перцентилю
LOG = ['reallocated', 'uncorrectable', 'cmd_timeouts', 'pending', 'load_cycles', 'emergency_retracts']
COLS = [('capacity_tb', 'X1 Емкость ТБ'), ('power_on_khours', 'X2 Время работы тыс ч'),
        ('reallocated', 'X3 lg Переназнач сектора'), ('uncorrectable', 'X4 lg Неиспр ошибки'),
        ('cmd_timeouts', 'X5 lg Тайм-ауты'), ('pending', 'X6 lg Нестаб сектора'),
        ('temperature', 'X7 Температура'), ('power_cycles', 'X8 Число включений'),
        ('load_cycles', 'X9 lg Циклы парковки'), ('emergency_retracts', 'X10 lg Авар парковки')]
N = {'train': 3000, 'val': 750}  # примеров каждого класса
parts = []
for sp in ['train', 'val', 'test']:
    g = df[df.split == sp]
    if sp in N:
        g = pd.concat([g[g.target == t].sample(N[sp], random_state=SEED) for t in (0, 1)]).sample(frac=1, random_state=SEED)
    parts.append(g)
sub = pd.concat(parts)
out = pd.DataFrame()
for c, name in COLS:
    v = sub[c].astype(float)
    out[name] = np.round(np.log10(1 + v), 4) if c in LOG else np.round(v, 3)
out['D Отказ'] = sub.target.values
with pd.ExcelWriter(D + '/hdd_dataset_neurosimulator.xlsx') as w:
    out.to_excel(w, sheet_name='Все данные', index=False)
    for s, name in [('train', 'Обучение'), ('val', 'Валидация'), ('test', 'Тест')]:
        out[(sub.split == s).values].to_excel(w, sheet_name=name, index=False)
    sub.to_excel(w, sheet_name='Исходные значения', index=False)
sub[['serial_number', 'split']].to_csv(D + '/nsim_rows.csv', index=False)
print(out.shape, sub.split.value_counts().to_dict())
