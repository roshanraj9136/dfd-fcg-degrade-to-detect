"""Small GPU-trained nonlinear head on frozen train-only PE video features."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import feature_head as H
import weighted_fusion as W
import residual_fusion as R

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'results/ensemble/mlp_head/PLAN.md'
FUSION=ROOT/'service/app/fusion.json'


def apply_head(h,X):
    X=W.finite_array(X,'MLP input',ndim=2)
    z=(X-np.asarray(h['mean']))/np.asarray(h['scale'])
    hidden=np.maximum(z@np.asarray(h['w1']).T+np.asarray(h['b1']),0)
    return W.finite_array(hidden@np.asarray(h['w2']).ravel()+h['b2'],'MLP logit',ndim=1)


def train_heads(X,y,weights,device='cuda'):
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    mean=X.mean(0);scale=np.maximum(X.std(0),1e-6)
    tx=torch.tensor((X-mean)/scale,dtype=torch.float32,device=device)
    ty=torch.tensor(y,dtype=torch.float32,device=device)
    tw=torch.tensor(weights,dtype=torch.float32,device=device)
    heads,logs={},[]
    for width in (32,64):
        torch.manual_seed(0)
        model=torch.nn.Sequential(torch.nn.Linear(X.shape[1],width),torch.nn.ReLU(),
                                  torch.nn.Dropout(0.25),torch.nn.Linear(width,1)).to(device)
        params=list(model.parameters());velocity=[torch.zeros_like(p) for p in params]
        for step in range(1,501):
            logits=model(tx).ravel()
            ce=(torch.nn.functional.binary_cross_entropy_with_logits(logits,ty,reduction='none')*tw).mean()
            loss=ce+0.0005*sum((p*p).sum() for p in params if p.ndim==2)
            if not torch.isfinite(loss):raise RuntimeError('nonfinite head loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
            lr=0.005+0.045*0.5*(1+math.cos(math.pi*(step-1)/499))
            with torch.no_grad():
                for p,v in zip(params,velocity):
                    v.mul_(0.9).add_(p.grad);p.add_(v,alpha=-lr);p.grad=None
            if step%50==0:
                record=dict(width=width,step=step,ce=float(ce),loss=float(loss),lr=lr)
                logs.append(record);print('TRAIN',record,flush=True)
            if step in (200,500):
                h=dict(width=width,step=step,mean=mean.tolist(),scale=scale.tolist(),
                       w1=model[0].weight.detach().cpu().tolist(),b1=model[0].bias.detach().cpu().tolist(),
                       w2=model[3].weight.detach().cpu().tolist(),b2=float(model[3].bias.detach().cpu()[0]))
                model.eval()
                with torch.no_grad():expected=model(tx[:32]).ravel().cpu().numpy()
                actual=apply_head(h,X[:32]);error=float(np.max(np.abs(expected-actual)))
                if error>1e-4:raise RuntimeError(f'head export parity failed: {error}')
                h['export_max_abs_error']=error;heads[f'width{width}_step{step}']=h
                model.train()
        del model,params,velocity
    return heads,logs


def snapshot(data):
    out=H.snapshot(data)
    for p in (PLAN,Path(__file__)):
        out[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def select(data,output,artifacts,device):
    if (output/'selection.json').exists() or artifacts.exists():raise FileExistsError('use fresh experiment output/artifacts')
    before=snapshot(data);live=json.loads(FUSION.read_text(encoding='utf-8'));meta=W.metadata(data)
    allowed={v for v,r in meta.items() if r['set']=='train' and r['source']!='dfdc'}
    e=H.embeddings(data/'ens/gend_pe_new.npz',allowed);ids=sorted(v for v in allowed if (v,'clean',0) in e)
    TX=np.stack([e[(v,'clean',0)] for v in ids]);ty=np.array([meta[v]['label'] for v in ids]);ts=np.array([meta[v]['source'] for v in ids])
    tw=W.sample_weights(ty,ts,np.full(len(ids),'clean'))
    heads,logs=train_heads(TX,ty,tw,device)
    R.write(artifacts,heads)
    X,y,src,cond,vids,missing=W.validation_rows(data,live);keep=~np.isin(src,['synth','dfdc'])
    X,y,src,cond,vids=[v[keep] for v in (X,y,src,cond,vids)]
    if set(ids)&set(vids):raise ValueError('train/validation overlap')
    ve=H.embeddings(data/'ens/gend_pe_new.npz',set(vids));ve.update(H.embeddings(data/'ens/valdmg_pe.npz',set(vids)))
    VX=np.stack([ve[(v,c,0)] for v,c in zip(vids,cond)]);folds=R.folds_by_video(vids)
    baseline=np.empty(len(y));options=[]
    for f in range(5):
        tr,te=folds!=f,folds==f
        w,b=H.fit_combiner(X[tr],y[tr],W.sample_weights(y[tr],src[tr],cond[tr]),1)
        baseline[te]=X[te]@w+b
    base=W.statistics(y,baseline,src,cond)
    for key,head in heads.items():
        Z=np.column_stack([X,apply_head(head,VX)])
        for C in (0.1,1.):
            oof=np.empty(len(y))
            for f in range(5):
                tr,te=folds!=f,folds==f
                w,b=H.fit_combiner(Z[tr],y[tr],W.sample_weights(y[tr],src[tr],cond[tr]),C)
                oof[te]=Z[te]@w+b
            cv=W.statistics(y,oof,src,cond)
            gates=dict(improves_bacc=cv['bacc']>=base['bacc']+0.005,retains_recall=cv['caught']>=base['caught']-0.01,
                       no_more_ffpp_false_alarms=cv['ffpp_clean_false_alarm']<=base['ffpp_clean_false_alarm'])
            rec=dict(id=f'{key}_C{C:g}',head=key,width=head['width'],step=head['step'],C=C,cv=cv,gates=gates,eligible=all(gates.values()))
            options.append(rec);print(rec['id'],{k:v for k,v in cv.items() if k!='per_source'},gates,flush=True)
    eligible=[r for r in options if r['eligible']]
    chosen=max(eligible,key=lambda r:(round(r['cv']['bacc'],3),-r['width'],-r['step'],-r['C'])) if eligible else None
    model=None
    if chosen:
        head=heads[chosen['head']];Z=np.column_stack([X,apply_head(head,VX)])
        w,b=H.fit_combiner(Z,y,W.sample_weights(y,src,cond),chosen['C'])
        model=dict(members=list(H.MEMBERS),coef=w.tolist(),intercept=b,head=head)
    if snapshot(data)!=before:raise RuntimeError('inputs changed during training/selection')
    R.write(output/'selection.json',dict(protocol=str(PLAN.relative_to(ROOT)),training_videos=len(ids),training_ids=ids,
            validation_videos=len(set(vids)),rows=len(y),excluded_incomplete=missing,training_log=logs,
            video_folds={str(v):int(f) for v,f in zip(vids,folds)},baseline=base,options=options,
            chosen=chosen['id'] if chosen else None,model=model,snapshot=before,
            head_artifact=dict(path=str(artifacts),sha256=hashlib.sha256(artifacts.read_bytes()).hexdigest()),
            export_parity={k:h['export_max_abs_error'] for k,h in heads.items()}))
    print('FROZEN CHOICE',chosen['id'] if chosen else None,flush=True)


def test(data,output):
    selection=json.loads((output/'selection.json').read_text(encoding='utf-8'))
    if selection['snapshot']!=snapshot(data):raise ValueError('inputs changed after selection')
    if not selection['chosen']:
        print('No eligible candidate; test data not evaluated.');return
    if (output/'test.json').exists():raise FileExistsError('test results already frozen')
    import data as Dt
    Dt.D=data;live=json.loads(FUSION.read_text(encoding='utf-8'));meta=W.metadata(data)
    allowed={v for v,r in meta.items() if r['set'] in ('test','test_open')}
    new=W.load_new(data,allowed,live);dfd,repmeta=Dt.dfd_rep();rep={'dfd':{k:float(W.logit(p)) for k,p in dfd.items()}}
    for raw,tag in (('pe_ft','peft'),('pe','pe')):rep.update(W.gend_scores(data/'ens'/f'gend_{tag}_rep.npz',set(repmeta),raw,live))
    head=selection['model']['head'];coverage={}
    for name,scores,path,a in [('new',new,data/'ens/gend_pe_new.npz',allowed),('reported',rep,data/'ens/gend_pe_rep.npz',set(repmeta))]:
        e=H.embeddings(path,a);keys=sorted(e);response=apply_head(head,np.stack([e[k] for k in keys]))
        scores['pe_head']=dict(zip(keys,map(float,response)))
        common=set.intersection(*(set(scores[m]) for m in H.MEMBERS));union=set.union(*(set(scores[m]) for m in H.MEMBERS))
        if common!=union:raise ValueError('incomplete candidate/baseline coverage')
        coverage[name]=dict(videos=len({k[0] for k in common}),faces=len(common))
    b=H.table(new,rep,meta,repmeta,live,W.MEMBERS);c=H.table(new,rep,meta,repmeta,selection['model'],H.MEMBERS)
    gates=dict(newer_mean_improves=c['mean_new_bacc']>b['mean_new_bacc'],ffpp_no_loss=c['ffpp']['bacc']>=b['ffpp']['bacc'],
               dfdc_retained=c['dfdc']['bacc']>=b['dfdc']['bacc']-0.02,faceshifter_retained=c['fsh']['bacc']>=b['fsh']['bacc']-0.02,
               sf_retained=c['sf']['caught']>=b['sf']['caught']-0.02,synth_retained=c['synth']['caught']>=b['synth']['caught']-0.02,
               no_more_ffpp_false_alarms=c['ffpp:clean']['false_alarm']<=b['ffpp:clean']['false_alarm'])
    R.write(output/'test.json',dict(chosen=selection['chosen'],coverage=coverage,baseline=b,candidate=c,gates=gates,metrics_pass=all(gates.values())))
    print(json.dumps(dict(gates=gates,metrics_pass=all(gates.values())),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('select','test'))
    p.add_argument('--data-root',type=Path,default=Path('D:/dfd-data'));p.add_argument('--output',type=Path,default=PLAN.parent)
    p.add_argument('--artifacts',type=Path,default=Path('D:/dfd-data/ens/mlp_head_v1/heads.json'))
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    a=p.parse_args()
    if a.command=='select':select(a.data_root,a.output,a.artifacts,a.device)
    else:test(a.data_root,a.output)
