"""Повторная симуляция, независимое доминирование и интегральная сверка HV."""
import csv,json
from pathlib import Path
import numpy as np
from main import simulate,check
ROOT=Path(__file__).resolve().parent
c=json.loads((ROOT/'config.json').read_text());check(c)
runs=list(csv.DictReader((ROOT/'results/runs.csv').open(encoding='utf-8-sig')));fronts=list(csv.DictReader((ROOT/'results/fronts.csv').open(encoding='utf-8-sig')));sol=json.loads((ROOT/'results/solutions.json').read_text())
assert len(runs)==40
for r in runs:
 x=np.array(sol[f"{r['method']}/{r['seed']}"]);assert np.all((x>=0)&(x<=5));f=simulate(x,c)
 saved=np.array([[float(z['energy']),float(z['discomfort'])] for z in fronts if z['method']==r['method'] and z['seed']==r['seed']]);assert np.allclose(f,saved)
 for i,point in enumerate(f):assert not any(np.all(other<=point) and np.any(other<point) for j,other in enumerate(f) if i!=j)
 # Площадь интегрируется по вертикальным полосам объединения прямоугольников.
 xx=sorted(set(f[:,0])|{float(c['reference'][0])});area=0
 for left,right in zip(xx[:-1],xx[1:]):
  y=float(f[f[:,0]<=left,1].min());area+=(right-left)*max(0,c['reference'][1]-y)
 hv=area/np.prod(c['reference']);assert np.isclose(hv,float(r['hypervolume']),rtol=1e-12)
 assert int(r['evaluations'])==c['budget']
print('PASS: все 40 фронтов, повторные симуляции, недоминирование и HV.')

summary=json.loads((ROOT/'results/summary.json').read_text())
for m in ['NSGA2','Weighted']:
 values=np.array([float(r['hypervolume']) for r in runs if r['method']==m])
 for k,v in dict(best=values.max(),mean=values.mean(),median=np.median(values),std=values.std(ddof=1),worst=values.min()).items():assert np.isclose(summary[m][k],v)
print('PASS: агрегаты HV сверены с CSV.')
