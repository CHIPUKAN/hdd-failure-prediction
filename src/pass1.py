"""Проход 1: по всем дневным файлам собираем (date, serial, model, failure) и сводку по моделям."""
import sys, zipfile, io, glob
import pandas as pd

zips = sorted(glob.glob(sys.argv[1] + "/*.zip"))
out = []
for z in zips:
    with zipfile.ZipFile(z) as zf:
        names = sorted(n for n in zf.namelist() if n.endswith(".csv") and "__MACOSX" not in n)
        for n in names:
            with zf.open(n) as f:
                d = pd.read_csv(f, usecols=["date", "serial_number", "model", "failure", "capacity_bytes"],
                                dtype={"serial_number": str, "model": str})
            out.append(d)
        print(z, len(names), flush=True)
df = pd.concat(out, ignore_index=True)
df.to_parquet(sys.argv[2])
print(df.shape)
fails = df[df.failure == 1]
print("failures:", len(fails))
print(fails.model.value_counts().head(20))
days = df.groupby("model").size()
print((fails.model.value_counts() / days * 365 * 100).dropna().sort_values(ascending=False).head(20))
