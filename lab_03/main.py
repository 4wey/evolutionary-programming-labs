"""NSGA-II и взвешенная сумма для суточного управления отоплением."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def write_csv(path,rows):
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def simulate(x,c,trajectory=False):
    x=np.atleast_2d(x);power=np.repeat(x,4,axis=1);temp=np.full(len(x),c['initial_temperature'],dtype=float);ts=[]
    for t,outside in enumerate(c['outside']):
        temp=temp+c['loss']*(outside-temp)+c['heating_gain']*power[:,t]
        ts.append(temp.copy())
    ts=np.array(ts).T;occ=np.array(c['occupied'],dtype=bool)
    f=np.c_[power.sum(1),np.abs(ts[:,occ]-c['comfort']).mean(1)]
    return (f,ts,power) if trajectory else f

def sorting(f):
    # dom[i,j] означает: i доминирует j. Полностью собственная сортировка.
    dom=np.all(f[:,None,:]<=f[None,:,:],axis=2)&np.any(f[:,None,:]<f[None,:,:],axis=2)
    count=dom.sum(0).astype(int);fronts=[];current=np.flatnonzero(count==0);rank=np.empty(len(f),int);level=0
    while len(current):
        fronts.append(current);rank[current]=level;count[current]=-1
        count-=dom[current].sum(0);current=np.flatnonzero(count==0);level+=1
    assert sum(map(len,fronts))==len(f)
    return fronts,rank

def crowding(f,fronts):
    distance=np.zeros(len(f))
    for ids in fronts:
        if len(ids)<=2:distance[ids]=np.inf;continue
        for k in range(f.shape[1]):
            ordered=ids[np.argsort(f[ids,k],kind='stable')];span=f[ordered[-1],k]-f[ordered[0],k]
            if span<=0:continue
            distance[ordered[[0,-1]]]=np.inf
            distance[ordered[1:-1]]+=(f[ordered[2:],k]-f[ordered[:-2],k])/span
    return distance

def select(x,f,n):
    fronts,rank=sorting(f);dist=crowding(f,fronts);keep=[]
    for ids in fronts:
        ids=ids[np.argsort(-dist[ids],kind='stable')];keep.extend(ids[:n-len(keep)])
        if len(keep)==n:break
    keep=np.array(keep,dtype=int)
    return x[keep],f[keep]

def nondominated(f):
    return sorting(f)[0][0]

def hypervolume(f,ref):
    f=np.asarray(f);f=f[np.all(f<ref,axis=1)]
    if len(f)==0:return 0.
    f=f[nondominated(f)];f=f[np.argsort(f[:,0])];top=ref[1];area=0.
    for e,dev in f:
        if dev<top:area+=(ref[0]-e)*(top-dev);top=dev
    return float(area/np.prod(ref))

def vary(a,b,rng,c):
    span=np.abs(a-b);child=rng.uniform(np.minimum(a,b)-.25*span,np.maximum(a,b)+.25*span)
    no_cross=rng.random(len(a))>=.9;child[no_cross]=a[no_cross]
    child+=(rng.random(child.shape)<1/6)*rng.normal(0,.35,child.shape)
    return np.clip(child,0,c['max_power'])

def nsga(c,seed):
    rng=np.random.default_rng(seed);n=c['population'];x=rng.uniform(0,c['max_power'],(n,6));f=simulate(x,c);used=n;hist=[]
    def record():hist.append(dict(evaluations=used,hypervolume=hypervolume(f,c['reference'])))
    record()
    while used<c['budget']:
        fronts,rank=sorting(f);dist=crowding(f,fronts)
        cand=rng.integers(n,size=(2,n,2));chosen=np.empty((2,n),int)
        for k in range(2):
            aa,bb=cand[k].T;take=(rank[aa]<rank[bb])|((rank[aa]==rank[bb])&(dist[aa]>=dist[bb]));chosen[k]=np.where(take,aa,bb)
        children=vary(x[chosen[0]],x[chosen[1]],rng,c);cf=simulate(children,c);used+=len(children)
        x,f=select(np.vstack((x,children)),np.vstack((f,cf)),n);record()
    assert used==c['budget']
    ids=nondominated(f);return x[ids],f[ids],hist

def weighted(c,seed):
    # Три независимых скалярных ГА по 1620 оценок; суммарно 4860.
    xs=[];fs=[];trajectories=[]
    for wi,weight in enumerate(c['weights']):
        rng=np.random.default_rng(np.random.SeedSequence([seed,wi]));n=c['weighted_population'];limit=c['budget']//len(c['weights'])
        x=rng.uniform(0,c['max_power'],(n,6));f=simulate(x,c);used=n;history=[]
        while True:
            score=weight*f[:,0]/c['reference'][0]+(1-weight)*f[:,1]/c['reference'][1]
            history.append((used,x.copy(),f.copy()))
            if used==limit:break
            cand=rng.integers(n,size=(2,n,3));ids=cand[np.arange(2)[:,None],np.arange(n)[None,:],np.argmin(score[cand],axis=2)]
            child=vary(x[ids[0]],x[ids[1]],rng,c);cf=simulate(child,c);used+=n
            pool=np.vstack((x[np.argsort(score)[:2]],child));pf=np.vstack((f[np.argsort(score)[:2]],cf))
            ss=weight*pf[:,0]/c['reference'][0]+(1-weight)*pf[:,1]/c['reference'][1];keep=np.argsort(ss)[:n];x,f=pool[keep],pf[keep]
        xs.append(x);fs.append(f);trajectories.append(history)
    # Каждая точка кривой учитывает затраты всех трёх скаляризаций.
    hist=[]
    for t in range(len(trajectories[0])):
        ff=np.vstack([h[t][2] for h in trajectories]);used=sum(h[t][0] for h in trajectories)
        hist.append(dict(evaluations=used,hypervolume=hypervolume(ff,c['reference'])))
    x=np.vstack(xs);f=np.vstack(fs);ids=nondominated(f)
    assert hist[-1]['evaluations']==c['budget']
    return x[ids],f[ids],hist

def check(c):
    f=np.array([[1,4],[2,2],[4,1],[3,3],[2,2]])
    fronts,rank=sorting(f);assert set(fronts[0])=={0,1,2,4} and rank[3]==1
    assert np.isclose(hypervolume(np.array([[1,3],[3,1]]),[5,5]),12/25)
    assert np.isclose(hypervolume(np.array([[1,3],[1,3],[3,1]]),[5,5]),12/25)
    _,t,p=simulate(np.zeros((1,6)),c,True)
    assert np.isclose(t[0,0],c['initial_temperature']+c['loss']*(c['outside'][0]-c['initial_temperature']))
    small=dict(c,budget=180,population=30);a=nsga(small,11);b=nsga(small,11)
    assert np.array_equal(a[0],b[0]) and a[2]==b[2]
    assert np.all((a[0]>=0)&(a[0]<=c['max_power']))
    print('Проверены доминирование, дубликаты, гиперобъём, модель и воспроизводимость.')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--check',action='store_true');ap.add_argument('--out',default='results');ap.add_argument('--seed',type=int);args=ap.parse_args()
    c=json.loads((ROOT/'config.json').read_text())
    if args.check:check(c);return
    out=ROOT/args.out;out.mkdir(exist_ok=True,parents=True);rows=[];history=[];frontrows=[];solutions={};summary={}
    for method,fun in [('NSGA2',nsga),('Weighted',weighted)]:
        ms=[]
        for seed in ([args.seed] if args.seed is not None else c['seeds']):
            t=time.perf_counter();x,f,h=fun(c,seed);hv=hypervolume(f,c['reference'])
            row=dict(method=method,seed=seed,hypervolume=hv,front_size=len(np.unique(f,axis=0)),seconds=time.perf_counter()-t,evaluations=c['budget']);rows.append(row);ms.append(row)
            history.extend(dict(method=method,seed=seed,**r) for r in h)
            solutions[f'{method}/{seed}']=x.tolist()
            frontrows.extend(dict(method=method,seed=seed,index=i,energy=float(ff[0]),discomfort=float(ff[1]),**{f'power_{j+1}':float(xx[j]) for j in range(6)}) for i,(xx,ff) in enumerate(zip(x,f)))
        v=np.array([r['hypervolume'] for r in ms]);summary[method]=dict(best=float(v.max()),mean=float(v.mean()),median=float(np.median(v)),std=float(v.std(ddof=1)) if len(v)>1 else 0,worst=float(v.min()),seconds=float(np.mean([r['seconds'] for r in ms])),front_size=float(np.mean([r['front_size'] for r in ms])))
        print(method,summary[method],flush=True)
    # Репрезентативный запуск - ближайший к медиане HV, а не самый удачный.
    r=min([r for r in rows if r['method']=='NSGA2'],key=lambda r:abs(r['hypervolume']-summary['NSGA2']['median']))
    x=np.array(solutions[f"NSGA2/{r['seed']}"]);f=simulate(x,c)
    norm=(f-f.min(0))/np.maximum(np.ptp(f,axis=0),1e-12)
    ids=[int(np.argmin(f[:,0])),int(np.argmin(np.linalg.norm(norm,axis=1))),int(np.argmin(f[:,1]))]
    rep=[];traces=[]
    for name,i in zip(['economy','balanced','comfort'],ids):
        ff,ts,power=simulate(x[i],c,True)
        rep.append(dict(name=name,seed=r['seed'],energy=float(ff[0,0]),discomfort=float(ff[0,1]),power=x[i].tolist()))
        traces += [dict(name=name,hour=t,outside=c['outside'][t],temperature=float(ts[0,t]),power=float(power[0,t]),occupied=c['occupied'][t]) for t in range(24)]
    write_csv(out/'runs.csv',rows);write_csv(out/'history.csv',history);write_csv(out/'fronts.csv',frontrows);write_csv(out/'temperature.csv',traces)
    for name,obj in [('summary.json',summary),('solutions.json',solutions),('representatives.json',rep),('experiment_config.json',c)]: (out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
