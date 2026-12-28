import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson
from forecast_engine import MODELS, build_inputs, predict, replay
from train_evaluate import train
import train_evaluate as pipeline

@pytest.fixture(scope='module')
def fitted(tmp_path_factory):
    # Small artificial fixture spanning the three official periods.
    parts = [pd.date_range(day, periods=240, freq='h') for day in ['2012-04-01','2012-06-01','2012-08-01']]
    t=parts[0].append(parts[1:]); rng=np.random.default_rng(42)
    d=pd.DataFrame({'timestamp':t,'hr':t.hour,'holiday':0,'workingday':(t.day_of_week<5).astype(int),'cnt':rng.poisson(30+2*t.hour),'temp':rng.uniform(.1,.9,len(t)),'hum':rng.uniform(.1,.9,len(t)),'windspeed':rng.uniform(.1,.9,len(t))})
    root=tmp_path_factory.mktemp('integration'); old=(pipeline.OUT,pipeline.SAVED)
    pipeline.OUT=root/'outputs'; pipeline.SAVED=root/'saved_models'
    try: bundle=train(d)
    finally: pipeline.OUT,pipeline.SAVED=old
    return d,bundle,root

@pytest.mark.parametrize('model',MODELS)
def test_replay_matches_saved_and_reload(fitted,model):
    d,b,root=fitted; t=pd.Timestamp('2012-08-02 08:00'); saved=pd.read_csv(root/'outputs'/'predictions.csv',parse_dates=['timestamp']); expected=saved[(saved.timestamp==t)&(saved.model==model)].iloc[0]
    restored=joblib.load(root/'saved_models'/'forecast_bundle.joblib'); _,p=replay(restored,model,d,t)
    for k in ['raw_mean','prediction','lower_80','upper_80','lower_95','upper_95']:
        np.testing.assert_allclose(p[k],expected[k],rtol=1e-7,atol=1e-7,equal_nan=True)

@pytest.mark.parametrize('model',MODELS)
def test_target_and_future_invariance(fitted,model):
    d,b,_=fitted; t=pd.Timestamp('2012-08-02 08:00'); a,p=replay(b,model,d,t); modified=d.copy(); modified.loc[modified.timestamp>=t,['cnt','temp','hum','windspeed']]=9999; c,q=replay(b,model,modified,t)
    pd.testing.assert_frame_equal(a,c); pd.testing.assert_series_equal(p,q)

def test_history_zero_and_eligible_change(fitted):
    d,b,_=fitted; t=pd.Timestamp('2012-08-02 08:00'); d=d.copy(); d.loc[d.timestamp.eq(t-pd.Timedelta(hours=1)),'cnt']=0; a,_=replay(b,'Ridge',d,t); assert a.iloc[0].lag_1==0; assert not a.iloc[0].lag_1_missing

def test_poisson_quantiles(fitted):
    d,b,_=fitted; _,p=replay(b,'Poisson',d,pd.Timestamp('2012-08-02 08:00')); assert p.lower_80==poisson.ppf(.1,p.raw_mean); assert p.upper_95==poisson.ppf(.975,p.raw_mean)

def test_selection_and_scores(fitted):
    d,b,root=fitted; v=pd.read_csv(root/'outputs'/'validation_results.csv'); chosen=v[v.selected & v.variant.eq('full')]; assert len(chosen)==5; assert b['config']['default']==chosen.loc[chosen.MAE.idxmin(),'model']; m=pd.read_csv(root/'outputs'/'metrics.csv'); assert m[m.period.eq('test')].n.nunique()==1; assert len(m)==10
