"""Независимая сверка всех результатов непосредственно с входными данными."""
import csv,json
from pathlib import Path
import numpy as np
from main import check
ROOT=Path(__file__).resolve().parent
c=json.loads((ROOT/'config.json').read_text());d=json.loads((ROOT/'data.json').read_text());check(c,d)
rows=list(csv.DictReader((ROOT/'results/runs.csv').open(encoding='utf-8-sig')));sol=json.loads((ROOT/'results/solutions.json').read_text());summary=json.loads((ROOT/'results/summary.json').read_text())
assert len(rows)==80 and len(sol)==80
for row in rows:
 ids=set(sol[f"{row['method']}/{row['seed']}"])
 assert all(0<=i<30 for i in ids)
 assert sum(d['costs'][i] for i in ids)<=d['budget']
 assert sum(d['days'][i] for i in ids)<=d['deadline']
 assert all(b not in ids or a in ids for a,b in d['dependencies'])
 assert sum(d['values'][i] for i in ids)==int(row['best'])
 assert int(row['evaluations'])==c['budget']
for m in set(r['method'] for r in rows):
 values=np.array([float(r['best']) for r in rows if r['method']==m]);s=summary[m]
 for k,v in dict(best=values.max(),mean=values.mean(),median=np.median(values),std=values.std(ddof=1),worst=values.min()).items():assert np.isclose(s[k],v)
print('PASS: все 80 наборов, бюджеты и сводная статистика.')
