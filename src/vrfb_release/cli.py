"""Explicit command-line entry points; no experiment runs at import time."""
from pathlib import Path
import argparse,json,sys

def parser():
    p=argparse.ArgumentParser(description='Ada-PALM research code. Real data and frozen weights are not bundled.')
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('smoke',help='Run a small synthetic engineering chain, not a paper experiment.');q.add_argument('--workspace',required=True,type=Path);q.add_argument('--components',required=True,type=Path)
    q=sub.add_parser('metrics',help='Evaluate one response from saved prediction/reference pairs, without a model.');q.add_argument('--input',required=True,type=Path);q.add_argument('--output',required=True,type=Path);q.add_argument('--truth-column',default='truth');q.add_argument('--prediction-column',default='predicted');q.add_argument('--current-column');q.add_argument('--step-column');q.add_argument('--seed-column')
    q=sub.add_parser('prepare',help='Prepare user-obtained native source data into a new workspace.');q.add_argument('--dataset',choices=['glazkov','self','montiel','sandia'],required=True);q.add_argument('--input',type=Path,required=True);q.add_argument('--workspace',required=True,type=Path);q.add_argument('--components',type=Path);q.add_argument('--manifest',type=Path)
    q=sub.add_parser('train',help='Run the original fixed-duration or measured-temperature training entry.');q.add_argument('--dataset',choices=['self','glazkov','montiel','sandia'],required=True);q.add_argument('--model',choices=['LSTM','PhysLSTM','AdaPALM','AdaPALM_PowerRef'],required=True);q.add_argument('--seed',type=int,choices=[0,42,123],required=True);q.add_argument('--workspace',type=Path,required=True)
    q=sub.add_parser('evaluate',help='Run registered recursive forecasting on user-authorized prepared data.');q.add_argument('--dataset',choices=['self','glazkov','montiel'],required=True);q.add_argument('--model',choices=['LSTM','PhysLSTM','AdaPALM','AdaPALM_PowerRef','Persistence'],required=True);q.add_argument('--seed',type=int,default=0);q.add_argument('--split',choices=['train','test'],default='test');q.add_argument('--workspace',type=Path,required=True)
    q=sub.add_parser('train-component',help='Train a registered controlled component configuration.');q.add_argument('--variant',choices=['AdaPALM','IdentityFiLM','NoResidualFeatureStream','FixedWeight','ConstantFusionGate'],required=True);q.add_argument('--configuration',type=Path,required=True);q.add_argument('--seed',type=int,choices=[0,42,123],required=True);q.add_argument('--reference-training-log',type=Path);q.add_argument('--workspace',type=Path,required=True)
    q=sub.add_parser('train-sensitivity',help='Train one of the seven frozen weighting configurations.');q.add_argument('--configuration',type=Path,required=True);q.add_argument('--configuration-id',required=True);q.add_argument('--seed',type=int,choices=[0,42,123],required=True);q.add_argument('--workspace',type=Path,required=True)
    for command in ['evaluate-component','evaluate-sensitivity']:
        q=sub.add_parser(command,help='Evaluate a completed local component or sensitivity run.');q.add_argument('--configuration',type=Path,required=True);q.add_argument('--seed',type=int,choices=[0,42,123],required=True);q.add_argument('--workspace',type=Path,required=True)
        if command=='evaluate-component':q.add_argument('--variant',choices=['AdaPALM','IdentityFiLM','NoResidualFeatureStream','FixedWeight','ConstantFusionGate'],required=True)
        else:q.add_argument('--configuration-id',required=True)
    return p

def main(argv=None):
    p=parser();a=p.parse_args(argv)
    try:
        if a.command=='metrics':
            import pandas as pd
            from .metrics import response_metrics,electrical_metrics
            df=pd.read_csv(a.input);keys=[k for k in [a.seed_column,a.step_column] if k]
            groups=df.groupby(keys[0] if len(keys)==1 else keys,dropna=False,sort=False) if keys else [((),df)];out=[]
            for key,g in groups:
                key=(key,) if len(keys)==1 else key
                row=dict(zip(keys,key));row.update(response_metrics(g[a.truth_column],g[a.prediction_column]))
                if a.current_column:row.update(electrical_metrics(g[a.current_column],g[a.prediction_column]))
                out.append(row)
            if a.output.exists():raise FileExistsError('Existing metric output is preserved.')
            a.output.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(out).to_csv(a.output,index=False);print(json.dumps({'rows':len(out),'output':str(a.output)}));return 0
        from .paths import configure
        root=configure(a.workspace)
        if a.command=='smoke':
            from .smoke import run
            result=run(root,json.loads(a.components.read_text()));print(json.dumps({k:v for k,v in result.items() if k!='runs'}));return 0
        if a.command=='prepare':
            from .preprocessing import prepare_glazkov,prepare_self,prepare_montiel,prepare_sandia
            if a.dataset=='glazkov':result=prepare_glazkov(a.input,root)
            elif a.dataset=='self':result=prepare_self(a.input,root)
            elif a.dataset=='montiel':
                if a.manifest is None:raise ValueError('Montiel preparation requires the source-manifest JSON.')
                result=prepare_montiel(a.input,root,a.manifest)
            else:
                if a.components is None:raise ValueError('Sandia preparation requires the common component configuration.')
                result=prepare_sandia(a.input,root,json.loads(a.components.read_text()))
            protocol=root/'configs'/('EXTERNAL_FROZEN_PROTOCOL.yaml' if a.dataset=='montiel' else 'FROZEN_PROTOCOL.yaml')
            previous=json.loads(protocol.read_text(encoding='utf-8')) if protocol.exists() else {'software':'adapalm-vrfb-research','version':'1.0.0','prepared_datasets':{}}
            previous['prepared_datasets'][a.dataset]=result
            protocol.write_text(json.dumps(previous,indent=2),encoding='utf-8')
            print(json.dumps(result));return 0
        if a.command=='train':
            if a.dataset=='montiel':
                if a.model=='AdaPALM_PowerRef':raise ValueError('PowerRef was not evaluated on Montiel.')
                from .external_engine import train
                result=train(a.model,a.seed)
            elif a.dataset=='sandia':
                if a.model!='AdaPALM':raise ValueError('Sandia neural experiments use AdaPALM only.')
                from .sandia import train
                result=train(root,a.seed)
            else:
                from .research_engine import fit
                result=fit(a.dataset,a.model,a.seed)
            print(json.dumps(result));return 0
        if a.command=='evaluate':
            a.seed=-1 if a.model=='Persistence' else a.seed
            if a.model!='Persistence' and a.seed not in [0,42,123]:raise ValueError('Registered neural seeds are 0,42,123; persistence is deterministic.')
            if a.dataset=='montiel':
                if a.model=='AdaPALM_PowerRef' or a.split!='test':raise ValueError('Montiel registered evaluation is test-only without PowerRef.')
                from .evaluate_external_stream import run
                result=run(a.model,a.seed)
            else:
                from .evaluate_stream import run
                result=run(a.dataset,a.model,a.seed,a.split)
            print(json.dumps(result));return 0
        c=json.loads(a.configuration.read_text())
        if a.command in ['evaluate-component','evaluate-sensitivity']:
            import torch
            from . import component_engine as engine
            from . import variants
            variant=a.variant if a.command=='evaluate-component' else a.configuration_id
            folder=root/'runs'/('components' if a.command=='evaluate-component' else 'sensitivity')/variant/f'seed_{a.seed}'
            if (folder/'metrics.json').exists():raise FileExistsError('Existing evaluation is preserved.')
            d=engine.Data(c);cls=getattr(variants,variant,engine.AdaPALM)
            m=cls(c,d.n);m.load_state_dict(torch.load(folder/'checkpoint.pt',map_location='cpu'))
            meta=json.loads((folder/'train_meta.json').read_text(encoding='utf-8'))
            print(json.dumps(engine.evaluate(m,d,meta,folder,c)));return 0
        if a.command=='train-component':
            from .experiments import train_component
            _,_,result=train_component(root,c,a.variant,a.seed,a.reference_training_log)
        else:
            from . import component_engine as engine
            matches=[v[1:] for v in c['main_parameter_grid'] if v[0]==a.configuration_id]
            if len(matches)!=1:raise ValueError('Unknown sensitivity configuration ID.')
            folder=root/'runs/sensitivity'/a.configuration_id/f'seed_{a.seed}'
            if folder.exists():raise FileExistsError('Existing run is preserved.')
            _,_,result=engine.train(c,matches[0],a.seed,folder)
        print(json.dumps(result));return 0
    except (ValueError,FileNotFoundError,FileExistsError) as e:p.error(str(e))

if __name__=='__main__':raise SystemExit(main())
