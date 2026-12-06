"""Парный процентильный bootstrap разностей по seed; анализ без нового отбора."""
from pathlib import Path
import argparse,csv,json
import numpy as np
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--results',default='results');args=ap.parse_args();p=Path(__file__).resolve().parent/args.results
 rows=list(csv.DictReader((p/'runs.csv').open(encoding='utf-8-sig')));rng=np.random.default_rng(20261206);result={}
 for other in ['ES','Random']:
  item={}
  for metric in ['validation_accuracy','test_accuracy']:
   a={int(r['seed']):float(r[metric]) for r in rows if r['method']=='GA'};b={int(r['seed']):float(r[metric]) for r in rows if r['method']==other};seeds=sorted(set(a)&set(b));diff=np.array([a[s]-b[s] for s in seeds]);boot=diff[rng.integers(0,len(diff),(5000,len(diff)))].mean(1)
   item[metric]=dict(mean_difference=float(diff.mean()),ci95_percentile=np.quantile(boot,[.025,.975]).tolist(),wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()))
  result[other]=item
 (p/'comparison.json').write_text(json.dumps(result,indent=2));print('Сохранён comparison.json')
