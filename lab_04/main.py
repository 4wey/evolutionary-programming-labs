"""Бюджетная настройка MLP: собственные GA, дискретная ES и backprop NumPy."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
SPACE={'learning_rate':[.01,.03,.1,.3,1.0], 'l2':[0.,.001,.01,.1], 'momentum':[0.,.5,.9], 'activation':['tanh','relu'], 'init_scale':[.2,.7,1.5]}
KEYS=list(SPACE);LIMITS=np.array([len(v) for v in SPACE.values()])

def write_csv(path,rows):
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def make_data(c):
    rng=np.random.default_rng(c['data_seed']);n=c['samples']
    x=np.c_[rng.uniform(-2,2,(n,2)),rng.normal(0,1,(n,2))]
    y=(x[:,0]*x[:,1]+.6*np.sin(2*x[:,0])+rng.normal(0,.18,n)>0).astype(int)
    split=np.empty(n,dtype='U5')
    for k in [0,1]:
        ids=np.flatnonzero(y==k);rng.shuffle(ids);a=int(.6*len(ids));b=int(.8*len(ids));split[ids[:a]]='train';split[ids[a:b]]='valid';split[ids[b:]]='test'
    write_csv(ROOT/'data.csv',[dict(id=i,split=split[i],x1=x[i,0],x2=x[i,1],x3=x[i,2],x4=x[i,3],label=int(y[i])) for i in range(n)])

def load_data():
    rows=list(csv.DictReader((ROOT/'data.csv').open(encoding='utf-8-sig')))
    x=np.array([[float(r[f'x{i}']) for i in range(1,5)] for r in rows]);y=np.array([int(r['label']) for r in rows]);splits=np.array([r['split'] for r in rows])
    mean=x[splits=='train'].mean(0);std=x[splits=='train'].std(0);x=(x-mean)/std
    return {s:(x[splits==s],y[splits==s]) for s in ['train','valid','test']},dict(mean=mean.tolist(),std=std.tolist())

def decode(g):return {k:SPACE[k][int(i)] for k,i in zip(KEYS,g)}
def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-40,40)))

def fit(g,train,c):
    hp=decode(g);x,y=train;y=y.astype(float);rng=np.random.default_rng(c['model_seed']);h=c['hidden']
    w1=rng.normal(size=(4,h))*hp['init_scale']/2;b1=np.zeros(h)
    w2=rng.normal(size=h)*hp['init_scale']/np.sqrt(h);b2=0.
    v1=np.zeros_like(w1);vb1=np.zeros_like(b1);v2=np.zeros_like(w2);vb2=0.
    for _ in range(c['steps']):
        z=x@w1+b1;a=np.tanh(z) if hp['activation']=='tanh' else np.maximum(0,z)
        pred=sigmoid(a@w2+b2);delta=(pred-y)/len(y)
        ga=delta[:,None]*w2[None,:]*(1-a*a if hp['activation']=='tanh' else z>0)
        dw2=a.T@delta+hp['l2']*w2;db2=delta.sum()
        dw1=x.T@ga+hp['l2']*w1;db1=ga.sum(0)
        m=hp['momentum'];lr=hp['learning_rate']
        v1=m*v1+dw1;vb1=m*vb1+db1;v2=m*v2+dw2;vb2=m*vb2+db2
        w1-=lr*v1;b1-=lr*vb1;w2-=lr*v2;b2-=lr*vb2
    assert all(np.isfinite(v).all() for v in [w1,b1,w2,np.array(b2)])
    return w1,b1,w2,float(b2)

def predict(model,x,activation):
    w1,b1,w2,b2=model;z=x@w1+b1;a=np.tanh(z) if activation=='tanh' else np.maximum(0,z)
    return (sigmoid(a@w2+b2)>=.5).astype(int)

def scores(y,p):
    return dict(accuracy=float(np.mean(y==p)),balanced_accuracy=float(np.mean([np.mean(p[y==k]==k) for k in [0,1]])),tn=int(np.sum((y==0)&(p==0))),fp=int(np.sum((y==0)&(p==1))),fn=int(np.sum((y==1)&(p==0))),tp=int(np.sum((y==1)&(p==1))))

def mutate(g,rng):
    mask=rng.random(g.shape)<1/len(KEYS)
    for row in mask:
        if not row.any():row[rng.integers(len(KEYS))]=True
    step=rng.integers(1,LIMITS,size=g.shape)
    return np.where(mask,(g+step)%LIMITS,g)

def optimize(c,train,valid,method,seed):
    rng=np.random.default_rng(seed);n=c['population'];pop=rng.integers(0,LIMITS,(n,len(KEYS)))
    used=0;best=-1.;bestg=None;history=[];evaluations=[];t=time.perf_counter()
    def assess(genomes):
        nonlocal used,best,bestg
        values=[]
        for g in genomes:
            model=fit(g,train,c);val=scores(valid[1],predict(model,valid[0],decode(g)['activation']))['accuracy'];values.append(val);used+=1
            evaluations.append(dict(evaluation=used,validation_accuracy=val,**{k:int(i) for k,i in zip(KEYS,g)}))
            if val>best:best=val;bestg=g.copy()
            history.append(dict(evaluations=used,best=best))
        return np.array(values)
    values=assess(pop)
    while used<c['budget']:
        if method=='Random':child=rng.integers(0,LIMITS,(n,len(KEYS)))
        elif method=='GA':
            cand=rng.integers(n,size=(2,n,3));ids=cand[np.arange(2)[:,None],np.arange(n)[None,:],np.argmax(values[cand],axis=2)]
            child=np.where(rng.random((n,len(KEYS)))<.5,pop[ids[0]],pop[ids[1]])
            no_cross=rng.random(n)>=.9;child[no_cross]=pop[ids[0]][no_cross];child=mutate(child,rng)
        else:child=mutate(pop[rng.integers(n,size=n)].copy(),rng)
        cf=assess(child)
        if method=='GA':
            elite=np.argsort(-values,kind='stable')[:2];pool=np.vstack((pop[elite],child));ff=np.r_[values[elite],cf];ids=np.argsort(-ff,kind='stable')[:n];pop,values=pool[ids],ff[ids]
        elif method=='ES':
            pool=np.vstack((pop,child));ff=np.r_[values,cf];ids=np.argsort(-ff,kind='stable')[:n];pop,values=pool[ids],ff[ids]
    assert used==c['budget']
    return dict(method=method,seed=seed,validation_accuracy=best,seconds=time.perf_counter()-t,evaluations=used,training_steps=used*c['steps']),bestg,history,evaluations

def check(c,data):
    assert set(LIMITS)=={2,3,4,5}
    rng=np.random.default_rng(42);g=rng.integers(0,LIMITS,(100,5));m=mutate(g,rng)
    assert np.all((m>=0)&(m<LIMITS)) and np.all(np.any(g!=m,axis=1))
    tiny=dict(c,budget=24,population=12);a=optimize(tiny,data['train'],data['valid'],'GA',11);b=optimize(tiny,data['train'],data['valid'],'GA',11)
    assert np.array_equal(a[1],b[1]) and a[2:]==b[2:]
    assert np.isclose(scores(np.array([0,0,1,1]),np.array([0,1,0,1]))['balanced_accuracy'],.5)
    assert sum(len(v[1]) for v in data.values())==c['samples']
    print('Проверены генотипы, мутация, метрики, разбиение, бюджет и воспроизводимость.')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--check',action='store_true');ap.add_argument('--out',default='results');ap.add_argument('--seed',type=int);args=ap.parse_args()
    c=json.loads((ROOT/'config.json').read_text())
    if not (ROOT/'data.csv').exists():make_data(c)
    data,scaler=load_data()
    if args.check:check(c,data);return
    out=ROOT/args.out;out.mkdir(parents=True,exist_ok=True);rows=[];solutions={};hist=[];evals=[];summary={}
    # Фаза 1: test не передаётся в функции оптимизации, решения всех методов фиксируются.
    for method in ['GA','ES','Random']:
        for seed in ([args.seed] if args.seed is not None else c['seeds']):
            row,g,h,e=optimize(c,data['train'],data['valid'],method,seed);rows.append(row);solutions[f'{method}/{seed}']=g.tolist();hist.extend(dict(method=method,seed=seed,**r) for r in h);evals.extend(dict(method=method,seed=seed,**r) for r in e)
        print(method,'поиск завершён',flush=True)
    (out/'selection_frozen.json').write_text(json.dumps(solutions,indent=2))
    # Фаза 2: раскрываем тест только после замораживания всех выбранных генотипов.
    for row in rows:
        g=solutions[f"{row['method']}/{row['seed']}"];model=fit(g,data['train'],c);s=scores(data['test'][1],predict(model,data['test'][0],decode(g)['activation']))
        row.update({f'test_{k}':v for k,v in s.items()})
    for method in ['GA','ES','Random']:
        ss=[r for r in rows if r['method']==method];item={}
        for metric in ['validation_accuracy','test_accuracy','test_balanced_accuracy']:
            vals=np.array([r[metric] for r in ss]);item[metric]=dict(best=float(vals.max()),mean=float(vals.mean()),median=float(np.median(vals)),std=float(vals.std(ddof=1)) if len(vals)>1 else 0,worst=float(vals.min()))
        item['seconds']=float(np.mean([r['seconds'] for r in ss]));summary[method]=item;print(method,item,flush=True)
    majority=int(data['train'][1].mean()>=.5);baseline={'Majority':scores(data['test'][1],np.full(len(data['test'][1]),majority))}
    # Логистическая регрессия без скрытого слоя: собственный градиентный спуск.
    x,y=data['train'];w=np.zeros(x.shape[1]);b=0.
    for _ in range(c['steps']):
        e=sigmoid(x@w+b)-y;w-=.1*x.T@e/len(y);b-=.1*e.mean()
    baseline['Logistic']=scores(data['test'][1],(sigmoid(data['test'][0]@w+b)>=.5).astype(int))
    chosen=max([r for r in rows if r['method']=='GA'],key=lambda r:r['validation_accuracy'])
    g=solutions[f"GA/{chosen['seed']}"];model=fit(g,data['train'],c)
    np.savez(out/'selected_model.npz',w1=model[0],b1=model[1],w2=model[2],b2=model[3],mean=scaler['mean'],std=scaler['std'])
    selection=dict(method='GA',seed=chosen['seed'],genome=g,hyperparameters=decode(g),rule='Первый GA-запуск с максимальным validation accuracy; test не используется',metrics=chosen)
    for name,obj in [('summary.json',summary),('baseline.json',baseline),('selected.json',selection),('scaler.json',scaler),('experiment_config.json',c)]: (out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    write_csv(out/'runs.csv',rows);write_csv(out/'history.csv',hist);write_csv(out/'evaluations.csv',evals)
if __name__=='__main__':main()
