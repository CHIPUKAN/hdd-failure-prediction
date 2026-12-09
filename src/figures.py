# рисунки для статьи: размер задан в сантиметрах под ширину страницы, шрифт 9 пт
import sys, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D, F, U = sys.argv[1], sys.argv[2], sys.argv[3]   # данные, папка рисунков, файлы Нейросимулятора
CM = 1 / 2.54
BLUE, ORANGE, INK, GRID = '#257de0', '#f47230', '#191919', '#e7e7e7'
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 9, 'axes.titlesize': 9,
                     'axes.labelsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
                     'axes.edgecolor': '#c2c2c2', 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.6,
                     'savefig.dpi': 300, 'legend.frameon': False})
what = sys.argv[4:] or ['1', '2', '3', '4']


def save(fig, name):
    fig.savefig(f'{F}/{name}.png', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


if '1' in what:   # график обучения из Нейросимулятора
    c = pd.read_excel(U + '/nsim_train_curve.xlsx', header=None)
    fig, ax = plt.subplots(figsize=(16 * CM, 3.7 * CM))
    ax.plot(c[0], c[1], color=ORANGE, label='Ошибка обучения')
    ax.plot(c[0], c[2], color=BLUE, ls='--', label='Ошибка на валидирующем множестве')
    ax.set_xlim(0, 1000); ax.set_ylim(6, 28)
    ax.set_xlabel('Итерация'); ax.set_ylabel('Кв. ошибка, %')
    ax.legend(loc='upper right')
    save(fig, 'fig1_nsim_train')

NAMES = ['X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X7', 'X8', 'X9', 'X10']
if '3' in what:   # значимость: Нейросимулятор и трансформер
    ns = pd.read_excel(U + '/nsim_significance.xlsx', header=None)[0].values
    ns = ns / ns.sum() * 100
    tr = np.array(json.load(open(D + '/importance_transformer.json')))
    fig, ax = plt.subplots(figsize=(16 * CM, 3.9 * CM))
    x = np.arange(10); w = 0.38
    b1 = ax.bar(x - w / 2 - 0.01, ns, w, color=BLUE, label='Нейросимулятор 5, сеть 10-10-1')
    b2 = ax.bar(x + w / 2 + 0.01, tr, w, color=ORANGE, hatch='////', edgecolor='white', linewidth=0, label='Трансформер (Keras)')
    for bars in (b1, b2):
        for r in bars:
            if r.get_height() >= 10:
                ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1, f'{r.get_height():.0f}', ha='center', va='bottom', color=INK)
    ax.set_xticks(x, NAMES); ax.set_ylabel('Значимость, %'); ax.set_ylim(0, 62)
    ax.grid(axis='x', visible=False)
    ax.legend(loc='upper right')
    save(fig, 'fig3_significance')

if '4' in what:   # замораживание: точки - Нейросимулятор, линии - трансформер
    fz = json.load(open(D + '/freezing.json'))
    g = np.array(fz['grid']); xg = np.log10(1 + g)
    ny = pd.read_excel(U + '/nsim_freezing_results.xlsx')['Y1'].values.reshape(2, 3, len(g))
    PAR = [('X4', 'Неисправимые ошибки X4'), ('X3', 'Переназначенные сектора X3'), ('X6', 'Нестабильные сектора X6')]
    BASES = [('исправный', 'исправный диск', BLUE, 'o', '-'), ('пограничный', 'пограничный диск', ORANGE, 's', '--')]
    fig, axs = plt.subplots(1, 3, figsize=(16 * CM, 4.6 * CM), sharey=True)
    for j, (pk, title) in enumerate(PAR):
        ax = axs[j]
        for b, (bk, bl, col, mk, ls) in enumerate(BASES):
            ax.plot(xg, fz['transformer'][f'{bk}|{pk}'], color=col, ls=ls, label=f'Трансформер, {bl}')
            ax.plot(xg, ny[b, j], mk, color=col, ms=4.5, mfc='white', mew=1.3, ls='none', label=f'Нейросимулятор, {bl}')
        ax.axhline(0.5, color='#c2c2c2', lw=0.8)
        t = [0, 1, 3, 10, 30, 100, 1000]
        ax.set_xticks(np.log10(1 + np.array(t)), [str(v) for v in t])
        ax.set_title(title); ax.set_xlabel('Значение счетчика')
        ax.set_ylim(0, 1.02)
    axs[0].set_ylabel('Вероятность отказа')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.2), columnspacing=1.2, handlelength=2)
    fig.tight_layout(w_pad=0.6)
    save(fig, 'fig4_freezing')

if '2' in what:   # факт и прогноз Нейросимулятора на первых 50 тестовых примерах
    t = pd.read_excel(U + '/nsim_test_predictions.xlsx').head(50)
    fig, ax = plt.subplots(figsize=(16 * CM, 3.7 * CM))
    x = np.arange(1, 51); w = 0.4
    ax.bar(x - w / 2 - 0.02, t.D1, w, color=BLUE, label='Фактический выход D')
    ax.bar(x + w / 2 + 0.02, t.Y1, w, color=ORANGE, label='Прогноз сети Y')
    ax.axhline(0.5, color='#666666', lw=0.8, ls='--')
    ax.set_xlim(0.3, 50.7); ax.set_ylim(0, 1.18)
    ax.set_xticks([1, 10, 20, 30, 40, 50]); ax.set_xlabel('Номер тестового примера')
    ax.set_ylabel('Выход')
    ax.grid(axis='x', visible=False)
    ax.legend(loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.2))
    save(fig, 'fig2_nsim_test')
