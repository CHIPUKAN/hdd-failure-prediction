# расчет выхода сети Нейросимулятора 5 на полном тестовом множестве по весам из файла проекта .np4
# порядок весов и масштабирование проверены по 835 строкам, выгруженным из самой программы (расхождение 0)
import re, sys
import numpy as np, pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

NP4, XLSX, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(NP4, encoding='utf-8-sig').read()
inc = re.findall(r'<InC C="([^"]+)" D="([^"]+)"', s)
C = np.array([float(a) for a, b in inc])                 # масштабирование входов: x * D - C
D = np.array([float(b) for a, b in inc])
w = np.array([float(v) for v in re.findall(r'Value="([^"]+)"', s[s.find('<TrainStatus'):])])
wo, wh = w[:11], w[11:].reshape(10, 11)                 # сначала веса выходного нейрона, затем скрытого слоя (смещение последним)
T = pd.read_excel(XLSX, 'Тест')
X, y = T.iloc[:, :10].values.astype(float), T.iloc[:, 10].values
p = expit(expit((X * D - C) @ wh[:, :10].T + wh[:, 10]) @ wo[:10] + wo[10])
q = (p > 0.5).astype(int)
print(f'n={len(y)} ACC={(q == y).mean():.4f} Rec={q[y == 1].mean():.4f} FPR={q[y == 0].mean():.4f} '
      f'AUC={roc_auc_score(y, p):.4f} MAE={np.abs(y - p).mean() * 100:.2f}%')
out = pd.DataFrame(X, columns=[f'X{i}' for i in range(1, 11)])
out['D1'], out['Y1'] = y, p.round(4)
out['E1'] = np.abs(out.D1 - out.Y1).round(4)
out.to_excel(OUT, index=False)
