"""Reduced electrical state and independent steady hydraulic models."""
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import least_squares,nnls

RG=8.31446261815324
F=96485.33212

def reduced_fixed(theta,origin_ids,horizon_steps,voltage,current,dt_s,series_cells=1,temperature_K=298.15,return_states=False):
    """Previous-step current drives each target. Measured V initializes only the origin."""
    v=np.asarray(voltage);I=np.asarray(current);orig=np.asarray(origin_ids,dtype=np.int64)
    if horizon_steps<1 or dt_s<=0 or series_cells<1 or temperature_K<=0 or theta[2]<=0:raise ValueError('Invalid physical model settings.')
    a=series_cells*2*RG*temperature_K/F
    E0,res,cap=theta;ids=orig[:,None]+np.arange(horizon_steps);drv=I[ids]
    initial=expit((v[orig]-I[orig]*res-E0)/a)
    q=np.cumsum(drv*dt_s/3600,axis=1);states=initial[:,None]+q/cap
    clipped=np.clip(states,.001,.999);prediction=E0+a*logit(clipped)+drv*res
    return (prediction,states,initial) if return_states else prediction

def reduced_native(theta,origin_voltage,origin_current,elapsed_s,temperature_K=298.15):
    elapsed=np.asarray(elapsed_s,dtype=float)
    if theta[2]<=0 or np.any(elapsed<0) or temperature_K<=0:raise ValueError('Invalid capacity, time or temperature.')
    alpha=2*RG*temperature_K/F;e,r,c=theta
    u=expit((origin_voltage-origin_current*r-e)/alpha)+origin_current*elapsed/(3600*c)
    return e+alpha*logit(np.clip(u,.001,.999))+origin_current*r,u

def calibrate_fixed(raw,segments,dataset):
    """Original single-start train-only 60 s calibration protocol; caller decides whether to execute a fit."""
    if dataset not in ['self','glazkov']:raise ValueError('Only the registered fixed-duration datasets are applicable.')
    N=1 if dataset=='self' else 10;dt=1 if dataset=='self' else 2;W=60//dt;Hfit=60//dt
    v=np.asarray(raw['voltage']);I=np.asarray(raw['current'])
    trainrows=np.concatenate([np.arange(s.row_first_0,s.row_last_0+1) for s in segments.itertuples() if s.split=='train'])
    fit=np.concatenate([np.arange(s.row_first_0+W-1,s.row_last_0-Hfit+1) for s in segments.itertuples() if s.split=='train' and s.n>=W+Hfit])[::60]
    nz=np.abs(I[trainrows]);nz=nz[nz>1e-8];rmax=max(.1,float(np.ptp(v[trainrows])/np.median(nz)))
    charges=np.array([np.abs(I[s.row_first_0:s.row_last_0+1]).sum()*dt/3600 for s in segments.itertuples() if s.split=='train']);charges=charges[charges>1e-8]
    C0=float(np.median(charges));bounds=([.8*N,0,max(1e-7,.05*C0)],[1.8*N,rmax,max(1e-5,50*charges.max())]);x0=np.array([1.35*N,min(.1*N,rmax/2),C0])
    truth=v[fit[:,None]+np.arange(1,Hfit+1)]
    def residual(theta):return (reduced_fixed(theta,fit,Hfit,v,I,dt,N)-truth).ravel()
    opt=least_squares(residual,x0,bounds=bounds,method='trf',loss='linear',x_scale='jac',max_nfev=200)
    return dict(parameters=opt.x.tolist(),nfev=opt.nfev,success=bool(opt.success),message=str(opt.message),active_bounds=opt.active_mask.tolist(),jacobian_rank=int(np.linalg.matrix_rank(opt.jac)),fit_origins=len(fit),fit_pairs=truth.size,initial_guess=x0.tolist(),bounds=bounds)

def calibrate_native(observations):
    """Use C/10 only, four future native steps per calibration origin, with no test selection."""
    train=observations[observations.split=='calibration'];cap=train.groupby('trace').capacity_Ah.agg(lambda v:float(np.ptp(v)))
    nz=train.current_causal_A.abs().dropna();rmax=max(.1,float(np.ptp(train.voltage_V)/nz.median()))
    bounds=([.8,0,.05*cap.median()],[1.8,rmax,50*cap.max()]);x0=[1.35,.1,float(cap.median())];jobs=[]
    for _,g in train.groupby('trace'):
        g=g.reset_index(drop=True)
        for k in range(1,len(g)-4):jobs.append((g.voltage_V[k],g.current_causal_A[k],g.elapsed_s.iloc[k+1:k+5].values-g.elapsed_s[k],g.voltage_V.iloc[k+1:k+5].values))
    def residual(theta):return np.concatenate([reduced_native(theta,v,i,t)[0]-y for v,i,t,y in jobs])
    opt=least_squares(residual,x0,bounds=bounds,method='trf',loss='linear',x_scale='jac',max_nfev=200)
    return dict(parameters=opt.x.tolist(),nfev=opt.nfev,success=bool(opt.success),active_bounds=opt.active_mask.tolist(),fit_origins=len(jobs),fit_pairs=len(opt.fun),bounds=bounds,initial_guess=x0)

def hydraulic_split(flow_mL_min):
    q=np.asarray(flow_mL_min,dtype=float)
    if q.size==0 or not np.isfinite(q).all() or np.any(q<=0):raise ValueError('Require finite positive flow rates.')
    unique=sorted(set(q));return np.array(['calibration' if unique.index(v)%2==0 else 'test' for v in q])

def hydraulic_measurements(workbook):
    """Read the original pressure block; this has no dynamic pressure time axis."""
    import openpyxl,pandas as pd
    wb=openpyxl.load_workbook(workbook,read_only=True,data_only=True)
    rows=list(wb[' Pressure drop'].values);points=[]
    for col in [2,4,6,8,10,13,15,17,19,21,23,25,27,30,32]:
        area=900 if col<=10 else 1500;cr=50 if col==30 else 70 if col==32 else 35
        geometry=str(rows[5][col-1]).strip() if col<30 else 'THTC';group=f'{area}cm2_{geometry}_CR{cr}'
        for rn,row in enumerate(rows[7:],8):
            q,p=row[col-1],row[col]
            if isinstance(q,(int,float)) and isinstance(p,(int,float)):
                points.append(dict(configuration=group,area_cm2=area,compression_percent=cr,geometry=geometry,row_1=rn,q_column_1=col,p_column_1=col+1,Q_mL_min=float(q),Q_m3_s=float(q)/60e6,pressure_measured_Pa=float(p)))
    wb.close()
    return pd.DataFrame(points)

def hydraulic_fit(flow_mL_min,pressure_Pa):
    """Zero-intercept nonnegative linear and quadratic fits to calibration flow ranks only."""
    Q=np.asarray(flow_mL_min,float);y=np.asarray(pressure_Pa,float);split=hydraulic_split(Q)
    if y.shape!=Q.shape or not np.isfinite(y).all():raise ValueError('Require one measured pressure per flow value.')
    cal=split=='calibration';q=Q[cal]/60e6;yy=y[cal];rh=float(q@yy/(q@q))
    if rh<0:raise ValueError('Measured calibration does not support nonnegative linear resistance.')
    qc=Q[cal];scale=np.array([max(qc),max(qc)**2]);coef,_=nnls(np.column_stack([qc,qc**2])/scale,yy);ab=coef/scale
    return dict(Rh_Pa_s_m3=rh,a_Pa_s_m3=float(ab[0]*60e6),b_Pa_s2_m6=float(ab[1]*(60e6)**2))

def hydraulic_predict(flow_mL_min,parameters):
    q=np.asarray(flow_mL_min,float)/60e6
    return {'linear':parameters['Rh_Pa_s_m3']*q,'quadratic':parameters['a_Pa_s_m3']*q+parameters['b_Pa_s2_m6']*q*q}
