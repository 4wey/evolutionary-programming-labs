"""Выбор функций продукта: двуресурсный рюкзак с DAG зависимостей."""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
NAMES=['Авторизация','Профили','Каталог','Поиск','Заказы','Оплата','Уведомления','Отзывы','Избранное','Корзина','Скидки','Аналитика','Экспорт','Импорт','Чат','Поддержка','Роли','Аудит','API','Интеграции','Резервирование','Мобильный интерфейс','Локализация','Рекомендации','Подписки','Счета','Доставка','Отслеживание','Промокоды','Панель администратора']

def write_csv(path,rows):
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def make_data(c):
    rng=np.random.default_rng(c['data_seed']);n=30
    costs=rng.integers(8,36,n); days=rng.integers(2,13,n); values=rng.integers(15,91,n)
    deps=[]
    for j in range(4,n):
        if rng.random()<0.65:
            for i in rng.choice(j,size=int(rng.integers(1,3)),replace=False):deps.append([int(i),j])
    budget=int(costs.sum()*0.38);deadline=int(days.sum()*0.38)
    d=dict(costs=costs.tolist(),days=days.tolist(),values=values.tolist(),dependencies=deps,budget=budget,deadline=deadline,names=NAMES,seed=c['data_seed'])
    (ROOT/'data.json').write_text(json.dumps(d,ensure_ascii=False,indent=2))
    write_csv(ROOT/'features.csv',[dict(id=i+1,name=NAMES[i],cost=int(costs[i]),days=int(days[i]),value=int(values[i]),requires=';'.join(str(a+1) for a,b in deps if b==i)) for i in range(n)])
    return d

def arrays(d):
    cost=np.array(d['costs']);days=np.array(d['days']);value=np.array(d['values']);n=len(cost)
    closure=np.eye(n,dtype=bool)
    # Рёбра от меньшего номера к большему: замыкание в топологическом порядке.
    for a,b in d['dependencies']:closure[b,a]=True
    for j in range(n):
        for i in range(j):
            if closure[j,i]:closure[j]|=closure[i]
    return cost,days,value,closure

def evaluate(x,d):
    cost,days,value,_=arrays(d)
    violations=(max(0,int(x@cost)-d['budget'])+max(0,int(x@days)-d['deadline'])+
                sum(bool(x[b] and not x[a]) for a,b in d['dependencies']))
    return int(x@value),int(x@cost),int(x@days),violations

def repair(x,d,a):
    cost,days,value,closure=a
    x=np.any(closure[x],axis=0) if x.any() else x.copy()
    while x@cost>d['budget'] or x@days>d['deadline']:
        ids=np.flatnonzero(x)
        # Удаляем функцию с минимальной удельной ценностью вместе с зависимыми.
        ratio=value[ids]/(cost[ids]/d['budget']+days[ids]/d['deadline'])
        k=ids[np.argmin(ratio)]
        x[closure[:,k]]=False
    return x

def metrics(pop,d,a):
    cost,days,value,_=a
    prices=pop@cost; durations=pop@days; val=pop@value
    v=np.maximum(0,prices-d['budget'])+np.maximum(0,durations-d['deadline'])
    for i,j in d['dependencies']:v+=(pop[:,j]&~pop[:,i])
    return val,prices,durations,v

def run(c,d,method,seed):
    rng=np.random.default_rng(seed);a=arrays(d);n=len(a[0]);p=c['population'];used=0;generation=0
    best=-1;bx=np.zeros(n,dtype=bool);history=[];feasible_count=0;start=time.perf_counter()
    penalty=2*sum(d['values'])
    def assess(pop):
        nonlocal used,best,bx,feasible_count
        if method!='penalty_bit':pop=np.array([repair(x,d,a) for x in pop])
        val,_,_,v=metrics(pop,d,a);used+=len(pop);feasible_count+=int((v==0).sum())
        ids=np.flatnonzero(v==0)
        if len(ids):
            idx=ids[np.argmax(val[ids])]
            if val[idx]>best:best=int(val[idx]);bx=pop[idx].copy()
        history.append(dict(generation=generation,evaluations=used,best=best,feasible_fraction=feasible_count/used))
        return pop,val-penalty*v
    pop=rng.random((p,n))<0.35;pop[0]=False
    pop,fitness=assess(pop)
    while used<c['budget']:
        generation+=1;k=min(p,c['budget']-used)
        if method=='random_repair':children=rng.random((k,n))<0.35
        else:
            cand=rng.integers(0,p,(2,k,3));ids=cand[np.arange(2)[:,None],np.arange(k)[None,:],np.argmax(fitness[cand],axis=2)]
            aa,bb=pop[ids[0]],pop[ids[1]]
            children=np.where(rng.random((k,n))<0.5,aa,bb)
            no_cross=rng.random(k)>=c['crossover_probability'];children[no_cross]=aa[no_cross]
            if method=='repair_bundle':
                for x in children:
                    j=rng.integers(n)
                    if x[j]:x[a[3][:,j]]=False
                    else:x|=a[3][j]
            else:children^=rng.random((k,n))<1/n
        children,scores=assess(children)
        if method!='random_repair':
            elite=np.argsort(fitness)[-2:];pool=np.vstack((pop[elite],children));fs=np.r_[fitness[elite],scores]
            ids=np.argsort(fs)[-p:];pop,fitness=pool[ids],fs[ids]
    assert used==c['budget'] and evaluate(bx,d)[3]==0
    assert all(history[i]['best']<=history[i+1]['best'] for i in range(len(history)-1))
    return dict(seed=seed,method=method,best=best,seconds=time.perf_counter()-start,evaluations=used,feasible_fraction=feasible_count/used),bx,history

def upper_bound(d):
    # Дробный рюкзак только с бюджетом: снятие срока и зависимостей даёт верхнюю границу.
    c=np.array(d['costs']);v=np.array(d['values']);left=d['budget'];ans=0.
    for i in np.argsort(-v/c):
        take=min(1.,left/c[i]);ans+=take*v[i];left-=take*c[i]
        if left<=0:break
    return float(ans)

def check(c,d):
    a=arrays(d);rng=np.random.default_rng(42)
    for _ in range(200):assert evaluate(repair(rng.random(30)<.5,d,a),d)[3]==0
    empty=np.zeros(30,dtype=bool);single=empty.copy();single[0]=True
    invalid=empty.copy();invalid[d['dependencies'][0][1]]=True
    assert evaluate(empty,d)[3]==0 and evaluate(single,d)[3]==0
    assert evaluate(invalid,d)[3]>0 and evaluate(np.ones(30,dtype=bool),d)[3]>0
    small=dict(c,budget=180,population=60)
    r1,x1,h1=run(small,d,'repair_bit',11);r2,x2,h2=run(small,d,'repair_bit',11)
    assert r1['best']==r2['best'] and np.array_equal(x1,x2) and h1==h2
    print('Проверены ремонт, допустимые/недопустимые примеры, бюджет и воспроизводимость.')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--check',action='store_true');ap.add_argument('--out',default='results');ap.add_argument('--seed',type=int);args=ap.parse_args()
    c=json.loads((ROOT/'config.json').read_text());d=json.loads((ROOT/'data.json').read_text()) if (ROOT/'data.json').exists() else make_data(c)
    if args.check:check(c,d);return
    out=ROOT/args.out;out.mkdir(exist_ok=True,parents=True);rows=[];hist=[];solutions={};summary={}
    for method in ['repair_bit','penalty_bit','repair_bundle','random_repair']:
        ms=[]
        for seed in ([args.seed] if args.seed is not None else c['seeds']):
            row,x,h=run(c,d,method,seed);rows.append(row);ms.append(row);solutions[f'{method}/{seed}']=np.flatnonzero(x).tolist()
            hist += [dict(method=method,seed=seed,**r) for r in h]
        vals=np.array([r['best'] for r in ms]);summary[method]={k:float(v) for k,v in dict(best=vals.max(),mean=vals.mean(),median=np.median(vals),std=vals.std(ddof=1) if len(vals)>1 else 0,worst=vals.min(),seconds=np.mean([r['seconds'] for r in ms]),feasible=np.mean([r['feasible_fraction'] for r in ms])).items()}
        print(method,summary[method],flush=True)
    summary['upper_bound']=upper_bound(d)
    write_csv(out/'runs.csv',rows);write_csv(out/'history.csv',hist)
    for name,obj in [('summary.json',summary),('solutions.json',solutions),('experiment_config.json',c)]: (out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    bestrow=max(rows,key=lambda r:r['best']);ids=solutions[f"{bestrow['method']}/{bestrow['seed']}"]
    write_csv(out/'best_features.csv',[dict(id=i+1,name=d['names'][i],cost=d['costs'][i],days=d['days'][i],value=d['values'][i]) for i in ids])
if __name__=='__main__':main()
