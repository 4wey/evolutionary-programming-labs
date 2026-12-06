"""Проверки градиента конечными разностями и сверка всех отобранных моделей."""
from pathlib import Path
import csv,json
import numpy as np
from main import load_data,check,fit,predict,scores,decode
ROOT=Path(__file__).resolve().parent
c=json.loads((ROOT/'config.json').read_text());data,scaler=load_data();check(c,data)
# Независимая численная производная функции BCE + L2 для шага обучения.
g=[2,1,0,0,1];hp=decode(g);tiny=(data['train'][0][:8],data['train'][1][:8]);rng=np.random.default_rng(c['model_seed']);h=c['hidden']
initial=[rng.normal(size=(4,h))*hp['init_scale']/2,np.zeros(h),rng.normal(size=h)*hp['init_scale']/np.sqrt(h),np.array(0.)]
trained=fit(g,tiny,dict(c,steps=1));x,y=tiny

def loss(params):
 w1,b1,w2,b2=params;z=np.tanh(x@w1+b1)@w2+b2
 return float(np.mean(np.logaddexp(0,z)-y*z)+hp['l2']/2*((w1*w1).sum()+(w2*w2).sum()))
for k,index in [(0,(0,0)),(1,(2,)),(2,(3,)),(3,())]:
 plus=[v.copy() for v in initial];minus=[v.copy() for v in initial];eps=1e-6;plus[k][index]+=eps;minus[k][index]-=eps
 numerical=(loss(plus)-loss(minus))/(2*eps);actual=(initial[k][index]-np.asarray(trained[k])[index])/hp['learning_rate']
 assert np.isclose(numerical,actual,atol=1e-7,rtol=1e-5),(k,numerical,actual)
rows=list(csv.DictReader((ROOT/'results/runs.csv').open(encoding='utf-8-sig')));frozen=json.loads((ROOT/'results/selection_frozen.json').read_text());assert len(rows)==90
for r in rows:
 g=frozen[f"{r['method']}/{r['seed']}"];model=fit(g,data['train'],c);s=scores(data['test'][1],predict(model,data['test'][0],decode(g)['activation']))
 assert np.isclose(s['accuracy'],float(r['test_accuracy']))
 assert np.isclose(s['balanced_accuracy'],float(r['test_balanced_accuracy']))
 assert sum(s[k] for k in ['tn','fp','fn','tp'])==len(data['test'][1])
 assert int(r['evaluations'])==c['budget'] and int(r['training_steps'])==c['budget']*c['steps']
selected=json.loads((ROOT/'results/selected.json').read_text());model=np.load(ROOT/'results/selected_model.npz');params=[model[k] for k in ['w1','b1','w2','b2']]
s=scores(data['test'][1],predict(params,data['test'][0],selected['hyperparameters']['activation']));assert np.isclose(s['accuracy'],selected['metrics']['test_accuracy'])
print('PASS: градиент, 90 замороженных решений, тестовые метрики и сохранённая модель.')

summary=json.loads((ROOT/'results/summary.json').read_text())
for m in ['GA','ES','Random']:
 for metric in ['validation_accuracy','test_accuracy','test_balanced_accuracy']:
  values=np.array([float(r[metric]) for r in rows if r['method']==m])
  for k,v in dict(best=values.max(),mean=values.mean(),median=np.median(values),std=values.std(ddof=1),worst=values.min()).items():assert np.isclose(summary[m][metric][k],v)
print('PASS: агрегаты трёх метрик сверены с CSV.')
