"""Synthetic engineering execution; never a research experiment or paper result."""
from pathlib import Path
import contextlib,json,io
import numpy as np,pandas as pd,torch

def run(root,component_configuration):
    root=Path(root)
    marker=root/'SYNTHETIC_ENGINEERING_FIXTURE.json'
    if marker.exists():raise FileExistsError('Use a new synthetic smoke workspace.')
    marker.write_text(json.dumps({'synthetic_only':True,'paper_result':False,'seed':17},indent=2))
    t=np.arange(720);split=np.repeat(['train','validation','test'],240)
    voltage=13.7+.05*np.sin(t/80);current=np.where((t//80)%2, -.3,.3)
    x=np.c_[voltage,current,np.zeros(len(t))];train=np.flatnonzero(split=='train');mu=x[train].mean(0);sd=x[train].std(0);safe=np.where(sd<1e-12,1.,sd)
    processed=root/'data/processed';processed.mkdir(parents=True,exist_ok=True)
    norm=dict(mean=mu.tolist(),std_safe=safe.tolist(),std_original=sd.tolist(),P_ref_W=float(np.median(abs(voltage[train]*current[train]))))
    np.savez_compressed(processed/'glazkov.npz',time=t*2,voltage=voltage,current=current,rpm=x[:,2],segment_id=t//240)
    (processed/'glazkov_normalization.json').write_text(json.dumps(norm))
    seg=pd.DataFrame([dict(segment_id=k,split=sp,row_first_0=k*240,row_last_0=(k+1)*240-1,n=240,cycle=k+1,type=1) for k,sp in enumerate(['train','validation','test'])])
    seg.to_csv(processed/'glazkov_segments.csv',index=False)
    from . import research_engine as engine
    reports=[]
    log=io.StringIO()
    with contextlib.redirect_stdout(log):
        for kind in ['LSTM','PhysLSTM','AdaPALM','AdaPALM_PowerRef']:
            result=engine.fit('glazkov',kind,0,smoke=True);reports.append(dict(family='fixed',model=kind,training=result))
    d=engine.Data('glazkov');m=engine.make_model(d,'AdaPALM',0)
    m.load_state_dict(torch.load(root/'runs/smoke/glazkov/AdaPALM/seed_0/checkpoint.pt',map_location='cpu'))
    origins=d.origins('test',60)[:3];history,drivers=engine.predictor_arrays(d,origins,8);prediction=engine.predict(m,history,drivers,8)
    target=d.raw['voltage'][origins[:,None]+np.arange(1,9)]
    from .metrics import response_metrics,electrical_metrics
    metrics=response_metrics(target,prediction)
    pd.DataFrame(dict(step=np.tile(np.arange(1,9),3),truth=target.ravel(),predicted=prediction.ravel(),current=d.raw['current'][origins[:,None]+np.arange(1,9)].ravel())).to_csv(root/'synthetic_predictions.csv',index=False)
    # Three-output synthetic dataset uses the original measured-response architecture.
    six=np.c_[voltage,25+.2*np.sin(t/110),26+.1*np.cos(t/100),current,1+.1*np.sin(t/100),1.1+.1*np.cos(t/100)]
    mn=six[train].mean(0);st=six[train].std(0);st=np.where(st<1e-12,1.,st)
    np.savez_compressed(processed/'montiel2025.npz',x=six,time=t,experiment=t//240+1,split=split,segment_id=t//240,mean=mn,std=st,pref=np.median(abs(six[train,0]*six[train,3])))
    pd.DataFrame([dict(segment_id=k,first=k*240,last=(k+1)*240-1,n=240,experiment=k+1,split=sp) for k,sp in enumerate(['train','validation','test'])]).to_csv(processed/'montiel2025_segments.csv',index=False)
    from . import external_engine as external
    with contextlib.redirect_stdout(log):
        for kind in ['LSTM','PhysLSTM','AdaPALM']:
            result=external.train(kind,0,smoke=True);reports.append(dict(family='multivariable',model=kind,training=result))
    # Component path preserves complete allocated state but counts active graph parameters separately.
    from . import component_engine as component
    component.ROOT=root
    raw=dict(time=t,voltage=1.4+.01*np.sin(t/80),current=current,rpm=np.full(720,37.),segment_id=t//240)
    for k,sp in enumerate(['train','validation','test']):
        raw['windows_'+sp]=np.arange(k*240,(k+1)*240-60,dtype=np.int64)
        raw['origins_'+sp]=np.arange(k*240+59,(k+1)*240-120,dtype=np.int64)
    np.savez_compressed(processed/'data.npz',**raw)
    xx=np.c_[raw['voltage'],raw['current'],raw['rpm']];smu=xx[:240].mean(0);ssd=xx[:240].std(0);ssd=np.where(ssd<1e-12,1.,ssd)
    sn=dict(mean=smu.tolist(),std_safe=ssd.tolist(),P_ref_W=float(np.median(abs(raw['voltage'][:240]*current[:240]))))
    (root/'configs/normalization.json').write_text(json.dumps(sn))
    logpath=root/'synthetic_reference_training_log.csv';pd.DataFrame({'epoch':[16,17],'lambda_adaptive':[.4,.6]}).to_csv(logpath,index=False)
    from .experiments import train_component
    c=dict(component_configuration)
    with contextlib.redirect_stdout(log):
        for kind in ['AdaPALM','IdentityFiLM','NoResidualFeatureStream','FixedWeight','ConstantFusionGate']:
            _,_,meta=train_component(root,c,kind,0,logpath if kind=='FixedWeight' else None,smoke=True)
            reports.append(dict(family='component',model=kind,training=meta))
    from .baselines import reduced_native,hydraulic_predict
    assert np.isfinite(reduced_native([1.35,.1,1],1.4,.3,[1,3,10])[0]).all()
    assert np.isfinite(hydraulic_predict([15,30],dict(Rh_Pa_s_m3=1e8,a_Pa_s_m3=1e8,b_Pa_s2_m6=1e12))['quadratic']).all()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots();ax.plot(target[0],label='synthetic reference');ax.plot(prediction[0],label='synthetic model');ax.set_title('Synthetic engineering smoke test');ax.set_xlabel('Forecast step');ax.set_ylabel('Synthetic voltage (V)');ax.legend();fig.savefig(root/'synthetic_smoke.png');plt.close(fig)
    (root/'engineering_training.log').write_text(log.getvalue(),encoding='utf-8')
    result=dict(status='PASS',synthetic_only=True,paper_result=False,small_training_runs=len(reports),research_training=0,research_inference=0,research_parameter_fitting=0,synthetic_prediction_pairs=24,metrics=metrics,electrical=electrical_metrics(d.raw['current'][origins[:,None]+np.arange(1,9)],prediction),runs=reports)
    (root/'SMOKE_REPORT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result
