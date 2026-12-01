"""Train a video classification head on frozen PE features, then validate fusion."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import weighted_fusion as W
import residual_fusion as R

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'results/ensemble/feature_head/PLAN.md'
FUSION=ROOT/'service/app/fusion.json'
ALPHAS=(10.,100.,1000.)
MEMBERS=(*W.MEMBERS,'pe_head')


def fit_combiner(X,y,weights,C):
    """Same L2 objective as W.fit_logistic; tolerate floating-point loss plateaus."""
    X=W.finite_array(X,'combiner features',ndim=2)
    A=np.column_stack([X,np.ones(len(X))]);reg=np.r_[np.full(X.shape[1],1/C),0.]
    beta=np.zeros(A.shape[1])
    def loss(b):
        z=A@b
        return float(weights@(np.logaddexp(0,z)-y*z)+0.5*np.dot(reg,b*b))
    for _ in range(200):
        p=W.sigmoid(A@beta);g=A.T@(weights*(p-y))+reg*beta
        if np.max(np.abs(g))<1e-6:return beta[:-1],float(beta[-1])
        h=(A.T*(weights*p*(1-p)))@A+np.diag(reg)
        direction=np.linalg.solve(h,g);old=loss(beta);step=1.
        for _ in range(40):
            trial=beta-step*direction
            if loss(trial)<=old-1e-4*step*float(g@direction):break
            step*=0.5
        else:
            if np.max(np.abs(g))<1e-5:return beta[:-1],float(beta[-1])
            raise RuntimeError('combiner line search failed')
        if np.max(np.abs(trial-beta))<1e-12 and np.max(np.abs(g))<1e-5:
            return beta[:-1],float(beta[-1])
        beta=trial
    raise RuntimeError('combiner did not converge')


def embeddings(path, allowed):
    out={}
    with np.load(path) as z:
        keys,starts,feats=z['keys'],z['start'],z['feats']
        for i,key in enumerate(keys):
            vid,cond,face=str(key).split('|')
            if vid not in allowed:
                continue
            f=feats[starts[i]:starts[i+1]].astype(float)
            if len(f)==0 or f.shape[1]!=1024 or not np.isfinite(f).all():
                raise ValueError('invalid cached PE features')
            out[(vid,cond,int(face))]=f.mean(0)
    return out


def train_head(X,y,weights,alpha):
    X=W.finite_array(X,'training features',ndim=2)
    y=W.finite_array(y,'training labels',ndim=1)
    weights=W.finite_array(weights,'training weights',ndim=1)
    if len(X)!=len(y) or len(y)!=len(weights) or set(y)!={0,1} or (weights<=0).any() or alpha<=0:
        raise ValueError('invalid head training data')
    mean=X.mean(0);scale=np.maximum(X.std(0),1e-6)
    A=np.column_stack([(X-mean)/scale,np.ones(len(X))])
    reg=np.r_[np.full(X.shape[1],alpha),0.]
    coef=np.linalg.solve((A.T*weights)@A+np.diag(reg),A.T@(weights*(2*y-1)))
    W.finite_array(coef,'trained head coefficients',ndim=1)
    return dict(mean=mean.tolist(),scale=scale.tolist(),coef=coef[:-1].tolist(),intercept=float(coef[-1]),alpha=alpha)


def apply_head(head,X):
    X=W.finite_array(X,'head input',ndim=2)
    mean=np.asarray(head['mean']);scale=np.asarray(head['scale']);coef=np.asarray(head['coef'])
    if X.shape[1]!=len(coef) or mean.shape!=coef.shape or scale.shape!=coef.shape or (scale<=0).any():
        raise ValueError('invalid head feature dimensions/scale')
    return W.finite_array(((X-mean)/scale)@coef+head['intercept'],'head response',ndim=1)


def snapshot(data):
    paths=[FUSION,FUSION.parent/'model.json',PLAN,Path(__file__),Path(W.__file__),Path(R.__file__)]
    paths += [data/'new'/n for n in ('sets.csv','sets_gated.csv','sets_more.csv')]
    paths += [data/'ens'/n for n in ('dfd_val_old.jsonl','valdmg_dfd.npz','gend_pe_new.npz',
                                   'gend_peft_new.npz','valdmg_pe.npz','valdmg_peft.npz')]
    return {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def select(data,output):
    if (output/'selection.json').exists(): raise FileExistsError('selection already frozen')
    before=snapshot(data)
    live=json.loads(FUSION.read_text(encoding='utf-8'));meta=W.metadata(data)
    allowed={v for v,r in meta.items() if r['set']=='train' and r['source']!='dfdc'}
    train_emb=embeddings(data/'ens/gend_pe_new.npz',allowed)
    ids=sorted(v for v in allowed if (v,'clean',0) in train_emb)
    if len(ids)<100: raise ValueError('insufficient allowed training videos')
    TX=np.stack([train_emb[(v,'clean',0)] for v in ids])
    ty=np.array([meta[v]['label'] for v in ids]);ts=np.array([meta[v]['source'] for v in ids])
    tw=W.sample_weights(ty,ts,np.full(len(ids),'clean'))
    heads={a:train_head(TX,ty,tw,a) for a in ALPHAS}
    print('Trained three heads on',len(ids),'videos; DFDC excluded',flush=True)
    X,y,src,cond,vids,missing=W.validation_rows(data,live)
    keep=~np.isin(src,['synth','dfdc'])
    X,y,src,cond,vids=[v[keep] for v in (X,y,src,cond,vids)]
    if set(ids)&set(vids): raise ValueError('train/validation overlap')
    ve=embeddings(data/'ens/gend_pe_new.npz',set(vids))
    ve.update(embeddings(data/'ens/valdmg_pe.npz',set(vids)))
    VX=np.stack([ve[(v,c,0)] for v,c in zip(vids,cond)])
    folds=R.folds_by_video(vids)
    baseline=np.empty(len(y));options=[]
    for f in range(5):
        tr,te=folds!=f,folds==f
        w,b=fit_combiner(X[tr],y[tr],W.sample_weights(y[tr],src[tr],cond[tr]),1)
        baseline[te]=X[te]@w+b
    base=W.statistics(y,baseline,src,cond)
    for alpha,head in heads.items():
        Z=np.column_stack([X,apply_head(head,VX)])
        for C in (0.1,1.):
            oof=np.empty(len(y))
            for f in range(5):
                tr,te=folds!=f,folds==f
                w,b=fit_combiner(Z[tr],y[tr],W.sample_weights(y[tr],src[tr],cond[tr]),C)
                oof[te]=Z[te]@w+b
            cv=W.statistics(y,oof,src,cond)
            gates=dict(improves_bacc=cv['bacc']>=base['bacc']+0.005,
                       retains_recall=cv['caught']>=base['caught']-0.01,
                       no_more_ffpp_false_alarms=cv['ffpp_clean_false_alarm']<=base['ffpp_clean_false_alarm'])
            rec=dict(id=f'alpha{alpha:g}_C{C:g}',alpha=alpha,C=C,cv=cv,gates=gates,eligible=all(gates.values()))
            options.append(rec)
            print(rec['id'],{k:v for k,v in cv.items() if k!='per_source'},gates,flush=True)
    eligible=[r for r in options if r['eligible']]
    chosen=max(eligible,key=lambda r:(round(r['cv']['bacc'],3),r['alpha'],-r['C'])) if eligible else None
    model=None
    if chosen:
        head=heads[chosen['alpha']];Z=np.column_stack([X,apply_head(head,VX)])
        w,b=fit_combiner(Z,y,W.sample_weights(y,src,cond),chosen['C'])
        model=dict(members=list(MEMBERS),coef=w.tolist(),intercept=b,head=head)
    if snapshot(data)!=before: raise RuntimeError('inputs changed during training/selection')
    R.write(output/'selection.json',dict(protocol=str(PLAN.relative_to(ROOT)),training_videos=len(ids),
            training_ids=ids,validation_videos=len(set(vids)),rows=len(y),excluded_incomplete=missing,
            video_folds={str(v):int(f) for v,f in zip(vids,folds)},baseline=base,options=options,
            chosen=chosen['id'] if chosen else None,model=model,snapshot=before))
    # Preserve every trained head, even if rejected; these are project-owned tiny linear readouts.
    R.write(output/'heads.json',{str(a):h for a,h in heads.items()})
    print('FROZEN CHOICE',chosen['id'] if chosen else None,flush=True)


def table(new,rep,meta,repmeta,model,members):
    import data as Dt
    def video(scores,vid,cond):
        fs=[f for f in range(3) if all((vid,cond,f) in scores[m] for m in members)]
        if not fs:return None
        X=np.array([[scores[m][(vid,cond,f)] for m in members] for f in fs])
        return float((X@np.asarray(model['coef'])+model['intercept']).max())
    groups={}
    for v,r in meta.items():
        if r['set'] in ('test','test_open'):
            s=video(new,v,'clean')
            if s is not None: groups.setdefault(Dt.group(r),[]).append((r['label'],s))
    for c in ('clean','GB_5','VC_5'):
        for v,(lab,meth) in repmeta.items():
            s=video(rep,v,c)
            if s is None:continue
            g=Dt.rep_group(v,meth);groups.setdefault(f'{g}:{c}',[]).append((lab,s))
            if g=='ffpp' and lab==0:groups.setdefault(f'fsh:{c}',[]).append((lab,s))
    out={k:R.metrics(v) for k,v in groups.items()}
    for g in ('ffpp','fsh','dfdc'):
        out[g]={m:float(np.mean([out[f'{g}:{c}'][m] for c in ('clean','GB_5','VC_5')])) for m in ('bacc','caught','false_alarm')}
    out['mean_new_bacc']=float(np.mean([out[g]['bacc'] for g in ('celebdf','social','mavos','mavos_open')]))
    return out


def test(data,output):
    selection=json.loads((output/'selection.json').read_text(encoding='utf-8'))
    if selection['snapshot']!=snapshot(data): raise ValueError('inputs changed after selection')
    if not selection['chosen']:
        print('No eligible candidate; test data not evaluated.');return
    if (output/'test.json').exists():raise FileExistsError('test results already frozen')
    import data as Dt
    Dt.D=data
    live=json.loads(FUSION.read_text(encoding='utf-8'));meta=W.metadata(data)
    allowed={v for v,r in meta.items() if r['set'] in ('test','test_open')}
    new=W.load_new(data,allowed,live);dfd,repmeta=Dt.dfd_rep()
    rep={'dfd':{k:float(W.logit(p)) for k,p in dfd.items()}}
    for raw,tag in (('pe_ft','peft'),('pe','pe')):
        rep.update(W.gend_scores(data/'ens'/f'gend_{tag}_rep.npz',set(repmeta),raw,live))
    head=selection['model']['head'];coverage={}
    for name,scores,path,allowed_ids in [('new',new,data/'ens/gend_pe_new.npz',allowed),('reported',rep,data/'ens/gend_pe_rep.npz',set(repmeta))]:
        e=embeddings(path,allowed_ids);keys=sorted(e)
        responses=apply_head(head,np.stack([e[k] for k in keys]))
        scores['pe_head']=dict(zip(keys,map(float,responses)))
        common=set.intersection(*(set(scores[m]) for m in MEMBERS))
        union=set.union(*(set(scores[m]) for m in MEMBERS))
        if common!=union:raise ValueError('incomplete candidate/baseline coverage')
        coverage[name]=dict(videos=len({k[0] for k in common}),faces=len(common))
    b=table(new,rep,meta,repmeta,live,W.MEMBERS)
    c=table(new,rep,meta,repmeta,selection['model'],MEMBERS)
    gates=dict(newer_mean_improves=c['mean_new_bacc']>b['mean_new_bacc'],ffpp_no_loss=c['ffpp']['bacc']>=b['ffpp']['bacc'],
               dfdc_retained=c['dfdc']['bacc']>=b['dfdc']['bacc']-0.02,faceshifter_retained=c['fsh']['bacc']>=b['fsh']['bacc']-0.02,
               sf_retained=c['sf']['caught']>=b['sf']['caught']-0.02,synth_retained=c['synth']['caught']>=b['synth']['caught']-0.02,
               no_more_ffpp_false_alarms=c['ffpp:clean']['false_alarm']<=b['ffpp:clean']['false_alarm'])
    R.write(output/'test.json',dict(chosen=selection['chosen'],coverage=coverage,baseline=b,candidate=c,gates=gates,metrics_pass=all(gates.values())))
    print(json.dumps(dict(gates=gates,metrics_pass=all(gates.values())),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('select','test'))
    p.add_argument('--data-root',type=Path,default=Path('D:/dfd-data'));p.add_argument('--output',type=Path,default=PLAN.parent)
    a=p.parse_args();(select if a.command=='select' else test)(a.data_root,a.output)
