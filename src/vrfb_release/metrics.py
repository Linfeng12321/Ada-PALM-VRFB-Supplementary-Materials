"""Independent centered-sum evaluation of one measured response at a time."""
import numpy as np

def response_metrics(truth,predicted):
    y=np.asarray(truth,dtype=np.float64);p=np.asarray(predicted,dtype=np.float64)
    if y.shape!=p.shape or y.size==0 or not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError('Truth and predictions must be finite, nonempty and identically shaped.')
    e=p-y;sse=float(np.square(e).sum());sst=float(np.square(y-y.mean()).sum())
    return dict(N=y.size,MAE=float(np.abs(e).mean()),RMSE=float(np.sqrt(sse/y.size)),R2=1-sse/sst if sst>0 else None,SSE=sse,SST=sst)

def electrical_metrics(current,predicted_voltage,epsilon_W=1e-12):
    i=np.asarray(current,dtype=np.float64);v=np.asarray(predicted_voltage,dtype=np.float64)
    if i.shape!=v.shape or i.size==0 or not (np.isfinite(i).all() and np.isfinite(v).all()) or epsilon_W<=0:
        raise ValueError('Require matching finite voltage/current arrays and positive epsilon in W.')
    power=i*v;m=float(np.abs(power).mean());sd=float(power.std(ddof=0));d=sd/(m+epsilon_W)
    return dict(N=power.size,Lbal_W=m,power_mean_W=float(power.mean()),power_population_SD_W=sd,Dbal=d,Cphys=1/(1+d))

def stepwise(truth,predicted):
    y=np.asarray(truth);p=np.asarray(predicted)
    if y.ndim!=2 or y.shape!=p.shape:raise ValueError('Expected origin by forecast-step arrays for one response.')
    return [dict(step=h+1,**response_metrics(y[:,h],p[:,h])) for h in range(y.shape[1])]

def cumulative(truth,predicted):
    y=np.asarray(truth);p=np.asarray(predicted)
    if y.ndim!=2 or y.shape!=p.shape:raise ValueError('Expected matching origin by step arrays.')
    return [dict(step=h,**response_metrics(y[:,:h],p[:,:h])) for h in range(1,y.shape[1]+1)]

def power_increment_error(reference_power,predicted_power,measured_origin_power):
    ref=np.asarray(reference_power,dtype=float);pred=np.asarray(predicted_power,dtype=float)
    if ref.ndim!=1 or ref.shape!=pred.shape:raise ValueError('Use one shared-origin trajectory, never concatenate unrelated origins.')
    return response_metrics(np.diff(np.r_[measured_origin_power,ref]),np.diff(np.r_[measured_origin_power,pred]))

def current_groups(current):
    i=np.asarray(current,float)
    return {'charge':i>1e-8,'discharge':i< -1e-8,'near_zero':np.abs(i)<=1e-8}

def seed_summary(values):
    a=np.asarray(values,dtype=float)
    if a.ndim!=1 or len(a)==0 or not np.isfinite(a).all():raise ValueError('Supply one finite metric per completed seed.')
    return dict(n_runs=len(a),mean=float(a.mean()),sample_SD=float(a.std(ddof=1)) if len(a)>1 else None)

def environmental_bound(G,delta_T,delta_G,delta_delta_T):
    """Exact finite-perturbation bound; not a statistical confidence interval."""
    return abs(delta_T)*abs(delta_G)+abs(G)*abs(delta_delta_T)+abs(delta_G)*abs(delta_delta_T)
