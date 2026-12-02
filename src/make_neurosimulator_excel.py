# готовит Excel-файл для программы Нейросимулятор 5 из data/hdd_dataset.csv
import numpy as np
import pandas as pd

df = pd.read_csv('data/hdd_dataset.csv')
LOG = ['reallocated', 'uncorrectable', 'cmd_timeouts', 'pending', 'load_cycles', 'emergency_retracts']
COLS = [('capacity_tb', 'X1 Емкость ТБ'), ('power_on_khours', 'X2 Время работы тыс ч'),
        ('reallocated', 'X3 lg Переназнач сектора'), ('uncorrectable', 'X4 lg Неиспр ошибки'),
        ('cmd_timeouts', 'X5 lg Тайм-ауты'), ('pending', 'X6 lg Нестаб сектора'),
        ('temperature', 'X7 Температура'), ('power_cycles', 'X8 Число включений'),
        ('load_cycles', 'X9 lg Циклы парковки'), ('emergency_retracts', 'X10 lg Авар парковки')]

out = pd.DataFrame()
for c, name in COLS:
    v = df[c].astype(float)
    out[name] = np.round(np.log10(1 + v), 4) if c in LOG else np.round(v, 3) # счетчики в логарифмической шкале
out['D Отказ'] = df['target']
split = df['split']

desc = pd.DataFrame({'Столбец': [n for _, n in COLS] + ['D Отказ'],
                     'Смысл': ['емкость диска, ТБ', 'время работы (SMART 9), тыс. часов',
                               'lg(1 + число переназначенных секторов, SMART 5)', 'lg(1 + неисправимые ошибки, SMART 187)',
                               'lg(1 + тайм-ауты команд, SMART 188)', 'lg(1 + нестабильные сектора, SMART 197)',
                               'температура, C (SMART 194)', 'число включений (SMART 12)',
                               'lg(1 + циклы парковки головок, SMART 193)', 'lg(1 + аварийные парковки, SMART 192)',
                               '1 - диск откажет в ближайшие 7 дней, 0 - исправен']})
info = pd.DataFrame({'Пояснение': [
    'Лист "Все данные": 2516 строк, сначала 1760 обучающих, затем 502 валидационных, затем 254 тестовых (70/20/10).',
    'Листы "Обучение", "Валидация", "Тест" - те же строки по отдельности.',
    'Лист "Исходные значения" - значения счетчиков без логарифма (для построения графиков замораживания).',
    'lg - десятичный логарифм. Пример: 0 ошибок - 0, 9 ошибок - 1, 99 ошибок - 2, 999 ошибок - 3.',
    'Источник: Backblaze Drive Stats, октябрь 2025 - сентябрь 2026, диски Seagate 7 моделей.']})

with pd.ExcelWriter('data/hdd_dataset_neurosimulator.xlsx') as w:
    out.to_excel(w, sheet_name='Все данные', index=False)
    for s, name in [('train', 'Обучение'), ('val', 'Валидация'), ('test', 'Тест')]:
        out[split == s].to_excel(w, sheet_name=name, index=False)
    desc.to_excel(w, sheet_name='Описание столбцов', index=False)
    info.to_excel(w, sheet_name='Пояснения', index=False)
    raw = df[[c for c, _ in COLS] + ['target', 'split', 'model', 'serial_number', 'date', 'days_to_failure']]
    raw.to_excel(w, sheet_name='Исходные значения', index=False)
print(out.shape, split.value_counts().to_dict())
