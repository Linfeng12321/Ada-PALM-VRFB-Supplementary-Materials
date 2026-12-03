import json,math
from pathlib import Path
import numpy as np,pytest,torch
from vrfb_release.metrics import response_metrics,electrical_metrics,stepwise,cumulative,seed_summary,current_groups,environmental_bound
from vrfb_release.baselines import reduced_fixed,reduced_native,hydraulic_split,hydraulic_predict

def test_hand_calculated_errors():
    r=response_metrics([1,2,4],[2,0,5])
    assert r['N']==3 and r['MAE']==pytest.approx(4/3)
    assert r['RMSE']==pytest.approx(math.sqrt(2)) and r['R2']==pytest.approx(-2/7)

def test_constant_reference_is_undefined():
    assert response_metrics([3,3],[2,4])['R2'] is None

@pytest.mark.parametrize('y,p', [([],[]),([1],[1,2]),([1,float('nan')],[1,1])])
def test_invalid_pairs_raise(y,p):
    with pytest.raises(ValueError):response_metrics(y,p)

def test_cumulative_squares_not_arithmetic_rmse_mean():
    y=np.array([[0,1],[2,3]],float);p=y+np.array([[0,2],[0,2]])
    s=stepwise(y,p);c=cumulative(y,p)[-1]
    assert c['RMSE']==pytest.approx(math.sqrt((s[0]['RMSE']**2+s[1]['RMSE']**2)/2))
    assert c['RMSE']!=pytest.approx(np.mean([r['RMSE'] for r in s]))

def test_seed_mean_and_sample_sd_not_pooled_rmse():
    r=seed_summary([1,2,3]);assert r['mean']==2 and r['sample_SD']==1
    assert seed_summary([1])['sample_SD'] is None
    assert r['mean']!=pytest.approx(math.sqrt(14/3))

def test_constant_nonzero_residual_scores_one():
    r=electrical_metrics([1,1],[3,3]);assert r['Cphys']==1 and r['Lbal_W']==3

def test_residual_sign_and_permutation():
    i=np.array([1,-1,0]);v=np.array([3,3,10]);r=electrical_metrics(i,v)
    assert r['Lbal_W']==2 and r['power_mean_W']==0
    assert r['Cphys']==pytest.approx(electrical_metrics(i[[2,0,1]],v[[2,0,1]])['Cphys'])
    g=current_groups([1e-7,-1e-7,1e-8,-1e-8,0]);assert g['near_zero'].tolist()==[False,False,True,True,True]

def test_finite_perturbation_includes_cross_term():
    bound=environmental_bound(2,-3,.5,.2);assert bound==pytest.approx(2)
    assert abs((2+.5)*(-3+.2)-2*(-3))<=bound

def test_zero_current_inverse_nernst():
    p=reduced_fixed([1.35,.1,1],[0],3,[1.4,1.2,1.1,1.0],[0,0,0,0],1)
    np.testing.assert_allclose(p,1.4,rtol=0,atol=1e-12)

def test_unclipped_charge_not_propagated_clip():
    p,u,_=reduced_fixed([1.35,0,.0001],[0],2,[1.35,0,0],[100,-100,0],1,return_states=True)
    assert u[0,0]>1 and u[0,1]==pytest.approx(.5)
    assert p[0,1]==pytest.approx(1.35)

def test_fixed_reduced_does_not_read_future_voltage():
    a=reduced_fixed([1.35,.1,1],[0],2,[1.4,1.2,1.3],[.2,.1,.2],1)
    b=reduced_fixed([1.35,.1,1],[0],2,[1.4,999,-999],[.2,.1,.2],1)
    np.testing.assert_array_equal(a,b)

def test_native_time_is_not_a_uniform_step():
    a=reduced_native([1.35,.1,1],1.4,.2,[1,2])[0]
    b=reduced_native([1.35,.1,1],1.4,.2,[1,20])[0]
    assert a[0]==b[0] and a[1]!=b[1]

def test_identical_flow_never_crosses_split():
    assert hydraulic_split([30,15,30,45,60]).tolist()==['test','calibration','test','calibration','test']
    r=hydraulic_predict([60],dict(Rh_Pa_s_m3=1e9,a_Pa_s_m3=1e9,b_Pa_s2_m6=1e12))
    assert r['linear'][0]==pytest.approx(1000) and r['quadratic'][0]==pytest.approx(1001)

def _configuration():
    return {'hidden':64},dict(mean=[1.4,.2,37],std_safe=[.1,.3,1],P_ref_W=1)

@pytest.mark.parametrize('name,expected',[('AdaPALM',26309),('IdentityFiLM',17861),('NoResidualFeatureStream',17729),('ConstantFusionGate',26305)])
def test_active_graph_parameter_counts(name,expected):
    from vrfb_release import component_engine as c
    from vrfb_release import variants
    cfg,n=_configuration();cls=c.AdaPALM if name=='AdaPALM' else getattr(variants,name)
    c.setup(0,1);m=cls(cfg,n);out,_=m(torch.randn(2,3,3))
    parameters=list(m.parameters());grads=torch.autograd.grad(out.sum(),parameters,allow_unused=True)
    assert sum(p.numel() for p,g in zip(parameters,grads) if g is not None)==expected
    assert sum(p.numel() for p in parameters)==26309

def test_exact_electrical_gradient_and_powerref():
    from vrfb_release.research_engine import loss_terms
    class Stub:
        pref=torch.tensor(2.)
        def physical_v(self,p):return p*.5+1
    m=Stub();p=torch.tensor([1.,2.],requires_grad=True);y=torch.tensor([.5,1.]);i=torch.tensor([2.,-3.])
    _,lp=loss_terms(m,p,y,i,'AdaPALM');g=torch.autograd.grad(lp,p)[0]
    manual=2*i*i*(p.detach()*.5+1)*.5/(2*4)
    torch.testing.assert_close(g,manual)
    _,pr=loss_terms(m,p,y,i,'AdaPALM_PowerRef')
    assert float(pr)==pytest.approx(float(torch.mean((i*(p-y)*.5/2)**2)))

def test_fusion_and_target_weights_are_distinct():
    from vrfb_release.component_engine import adaptive,ramp
    assert adaptive(.5,.2,1,None)==.5
    assert adaptive(.5,.2,1,100)==pytest.approx(.7)
    assert adaptive(.5,.2,1,-100)==pytest.approx(.3)
    cfg=dict(freeze_epochs=5,ramp_epochs=10)
    assert ramp(5,cfg)==0 and ramp(6,cfg)==.1 and ramp(15,cfg)==1

def test_query_grid_interface_has_no_future_responses():
    from vrfb_release.component_engine import AdaPALM,setup
    from vrfb_release.sandia import predict_query_grid
    cfg,n=_configuration();setup(0,1);m=AdaPALM(cfg,n)
    history=np.array([[1.4,.2,np.log1p(3)],[1.41,.2,np.log1p(2)]])
    a=predict_query_grid(m,history,[0,2,7,15],.2,n)
    assert a.shape==(3,) and np.isfinite(a).all()
    with pytest.raises(ValueError):predict_query_grid(m,history,[0,2,1],.2,n)

def test_fixed_target_uses_only_training_after_ramp(tmp_path):
    import pandas as pd
    from vrfb_release.experiments import fixed_target_from_training_log
    path=tmp_path/'training.csv';pd.DataFrame({'epoch':[1,15,16,17,18],'lambda_adaptive':[999,999,.3,.4,.7]}).to_csv(path,index=False)
    assert fixed_target_from_training_log(path)==.4

def test_glazkov_preparation_train_only_and_segments(tmp_path):
    from vrfb_release.preprocessing import prepare_glazkov
    source=tmp_path/'mmc2.txt';lines=[]
    for cycle in range(1,101):
        lines.extend([f'Cycle {cycle}','Step 1'])
        for k in range(12):lines.append(f'{2*k} {1 if cycle<=60 else 1000000} 0.2')
    source.write_text('\n'.join(lines));root=tmp_path/'prepared';prepare_glazkov(source,root)
    norm=json.loads((root/'data/processed/glazkov_normalization.json').read_text())
    assert norm['mean'][0]==1 and norm['std_safe'][0]==1
    import pandas as pd
    seg=pd.read_csv(root/'data/processed/glazkov_segments.csv')
    assert len(seg)==100 and seg.groupby('split').size().to_dict()=={'train':60,'validation':20,'test':20}
    with pytest.raises(FileExistsError):prepare_glazkov(source,root)

def test_recursive_predictor_does_not_consume_future_voltage():
    from vrfb_release.research_engine import AdaPALM,setup,predict,predictor_arrays
    from types import SimpleNamespace
    setup(0);norm=dict(mean=[1.,.2],std_safe=[.1,.3],P_ref_W=1.)
    x=np.c_[np.linspace(0,1,20),np.linspace(.1,.3,20)].astype('float32')
    d=SimpleNamespace(din=2,norm=norm,W=3,x=x)
    model=AdaPALM(d,0);history,drivers=predictor_arrays(d,np.array([4]),5)
    a=predict(model,history,drivers,5)
    d.x[5:,0]=999999
    history2,drivers2=predictor_arrays(d,np.array([4]),5)
    b=predict(model,history2,drivers2,5)
    np.testing.assert_array_equal(a,b)
