import io
import json
import time
from pathlib import Path
import joblib
import numpy as np
from . import data,research,store
from .config import Train


def bootstrap_mae(err, block, seed):
    rng=np.random.default_rng(seed)
    n=len(err)
    block=min(block,n)
    means=[]
    for _ in range(300):
        start=rng.integers(0,n-block+1,size=int(np.ceil(n/block)))
        means.append(err[(start[:,None]+np.arange(block)).ravel()[:n]].mean())
    return np.quantile(means,[.025,.975]).tolist()


def fit(job,config, log=lambda *a:None, boundary=lambda:None):
    c=Train.model_validate(config)
    m=data.manifest(c.dataset)
    bars=data.bars(c.dataset)
    sample=research.prepare(bars,m["step"],c.horizons,c.window,c.fold)
    dest=store.RUNS/store.safe_id(job)
    dest.mkdir(parents=True,exist_ok=True)
    store.save(dest/"config.json",c.model_dump())
    meta=dict(features=research.FEATURES,mean=sample.mean.tolist(),scale=sample.scale.tolist(),
              bounds=sample.bounds,sizes={k:len(v) for k,v in sample.splits.items()},
              dataset=m["id"],sha=m["derived_sha256"],schema=1,threshold_bps=1,window=c.window)
    store.save(dest/"preprocess.json",meta)
    start=time.monotonic()
    if c.model.startswith("HALL"):
        from .neural import train_net,predict_net
        model,hardware=train_net(c,sample,dest,log,boundary)
        def predict(ix):
            return predict_net(model,sample.x,ix,c.window,c.batch)
    else:
        if c.model=="LightGBM":
            from .trees import fit_trees
            model=fit_trees(c,sample)
        else:
            model=research.linear_fit(sample,c.model)
        buffer=io.BytesIO()
        joblib.dump(model,buffer)
        store.atomic(dest/"baseline.joblib",buffer.getvalue())
        hardware={"device":"cpu","parameters":None}
        def predict(ix):
            return research.linear_predict(model,sample.x[ix])
    boundary()
    cal=sample.splits["calibration"]
    ev=sample.splits["evaluation"]
    cal_out=predict(cal)
    ts=time.monotonic()
    outputs=predict(ev)
    predict_ms=(time.monotonic()-ts)*1000/len(ev)
    stats={}
    forecasts=[]
    temperatures=[]
    for j,h in enumerate(c.horizons):
        pred,logits,q=outputs[j]
        temp=research.temperature(cal_out[j][1],research.classes(sample.y[cal,j]))
        temperatures.append(temp)
        raw=research.softmax(logits.astype(float))
        p=research.softmax(logits.astype(float)/temp)
        actual=sample.y[ev,j]
        metric=research.metrics(actual,pred,p,q)
        labels=research.classes(sample.y[sample.splits["train"],j])
        majority=int(np.argmax(np.bincount(labels,minlength=3)))
        metric.update(majority_accuracy=float((research.classes(actual)==majority).mean()),
                      mae_difference_ci95=bootstrap_mae(abs(pred-actual)-abs(actual),max(8,sample.offsets[j]),c.seed))
        stats[str(h)]=metric
        for k,idx in enumerate(ev):
            forecasts.append(dict(index=int(idx),origin=bars["available_at"][idx],horizon=h,
                 outcome_at=bars["available_at"][idx+sample.offsets[j]],prediction=float(pred[k]),
                 actual=float(actual[k]),q=q[k].astype(float).tolist(),prob=p[k].tolist(),raw_prob=raw[k].tolist()))
    store.save(dest/"forecast.json",forecasts)
    card=dict(id=job,kind="train",created=time.time(),config=c.model_dump(),dataset=m,
              split="evaluation",preprocessing=meta,temperature=temperatures,metrics=stats,
              hardware=hardware,inference_ms_per_window=predict_ms,session_seconds=time.monotonic()-start,
              status="candidate",holdout="locked")
    store.save(dest/"report.json",card)
    log("metrics",stats)
    return {"run":job,"dataset":m["id"],"metrics":{h:{"mae_bps":v["mae_bps"],"n":v["n"]} for h,v in stats.items()}}

