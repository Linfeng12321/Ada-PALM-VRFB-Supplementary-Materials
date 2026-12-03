"""Explicit wrappers for existing component training and failure-case selection."""
from pathlib import Path
import json
import numpy as np,pandas as pd

def fixed_target_from_training_log(path):
    a=pd.read_csv(path);a=a[a.epoch>15]
    if len(a)==0 or not np.isfinite(a.lambda_adaptive).all():raise ValueError('Require the corresponding reference training log after epoch 15.')
    return float(a.lambda_adaptive.median())

def train_component(root,configuration,variant,seed,reference_training_log=None,smoke=False):
    from . import component_engine as engine
    from .variants import IdentityFiLM,NoResidualFeatureStream,ConstantFusionGate
    c=dict(configuration);engine.ROOT=Path(root)
    registry={'AdaPALM':engine.AdaPALM,'IdentityFiLM':IdentityFiLM,'NoResidualFeatureStream':NoResidualFeatureStream,'ConstantFusionGate':ConstantFusionGate,'FixedWeight':engine.AdaPALM}
    if variant not in registry:raise ValueError('Unknown component configuration.')
    params=[.5,.2,1.]
    if variant=='FixedWeight':
        if reference_training_log is None:raise ValueError('FixedWeight requires the matched reference training log, never a test metric.')
        params=[fixed_target_from_training_log(reference_training_log),0.,1.]
    folder=Path(root)/'runs/components'/variant/f'seed_{seed}'
    if folder.exists():raise FileExistsError('Existing runs are preserved.')
    original=engine.AdaPALM
    try:
        engine.AdaPALM=registry[variant]
        return engine.train(c,params,seed,folder,smoke)
    finally:engine.AdaPALM=original

def select_failure_origin(origin_ids,rmse,discharge_mask):
    ids=np.asarray(origin_ids);values=np.asarray(rmse,float);mask=np.asarray(discharge_mask,bool)
    if ids.shape!=values.shape or mask.shape!=ids.shape or not np.isfinite(values[mask]).all() or not mask.any():raise ValueError('Require aligned finite discharge trajectory scores.')
    ix=np.flatnonzero(mask);target=np.percentile(values[ix],90) if len(ix)>=30 else values[ix].max()
    order=np.lexsort((ids[ix],np.abs(values[ix]-target)))
    return int(ids[ix[order[0]]])
