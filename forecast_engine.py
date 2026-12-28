"""Shared prediction path for offline evaluation and historical replay."""
import numpy as np
import pandas as pd
from scipy.stats import norm, poisson
from features import build_calendar_features, build_historical_features
from preprocessing import transform_features, training_medians, NUMERIC_COLUMNS

MODELS = ['Seasonal baseline', 'Ridge', 'Lasso', 'Poisson', 'Bayesian']


def build_inputs(data):
    return pd.concat([build_calendar_features(data), build_historical_features(data)], axis=1)


def predict(bundle, model, inputs):
    if model not in MODELS:
        raise ValueError('Unknown model')
    if model == 'Seasonal baseline':
        raw = bundle['models'][model].predict(inputs[['hour','workingday']].rename(columns={'hour':'hr'}))
    else:
        x = transform_features(bundle['preprocessor'], inputs).to_numpy()
        if model == 'Bayesian':
            phi = np.column_stack([np.ones(len(x)), x])
            m, s, noise = bundle['models'][model]
            raw = phi @ m
        else:
            raw = bundle['models'][model].predict(x)
    result = pd.DataFrame({'raw_mean': raw, 'prediction': np.maximum(raw, 0)}, index=inputs.index)
    if model == 'Bayesian':
        cv = np.maximum(np.einsum('ij,jk,ik->i', phi, s, phi), 0)
        result['noise_variance'] = noise
        result['coefficient_variance'] = cv
        result['predictive_variance'] = noise + cv
    for level in (80, 95):
        q = (1-level/100)/2
        for side, prob in [('lower',q),('upper',1-q)]:
            if model == 'Poisson': value = poisson.ppf(prob, raw)
            elif model == 'Bayesian': value = raw + norm.ppf(prob)*np.sqrt(noise+cv)
            else: value = np.nan
            result[f'{side}_{level}'] = value
    return result


def replay(bundle, model, data, timestamp):
    """Do not pass target count/weather or later rows to the input builder."""
    t = pd.Timestamp(timestamp)
    row = data.loc[data.timestamp.eq(t), ['timestamp','holiday','workingday']].copy()
    if len(row) != 1: raise ValueError('Select one observed timestamp')
    for col in ['cnt','temp','hum','windspeed']: row[col] = np.nan
    cols = ['timestamp','holiday','workingday','cnt','temp','hum','windspeed']
    past = data.loc[(data.timestamp < t) & (data.timestamp >= t-pd.Timedelta(hours=168)), cols]
    inputs = build_inputs(pd.concat([past,row],ignore_index=True)).iloc[[-1]]
    return inputs, predict(bundle,model,inputs).iloc[0]


def input_table(bundle, model, inputs, timestamp):
    t = pd.Timestamp(timestamp)
    medians = training_medians(bundle['preprocessor'])
    row = inputs.iloc[0]
    names = ['hour','workingday'] if model == 'Seasonal baseline' else ['hour','weekday','month','holiday','workingday']+NUMERIC_COLUMNS
    records = []
    for name in names:
        missing = bool(row.get(name+'_missing',False))
        source = str(row.get(name+'_source','Known calendar'))
        if name == 'rolling_mean_24': source = f'{t-pd.Timedelta(hours=24)} to {t-pd.Timedelta(hours=1)}'
        records.append({'Input':name,'Raw value':row[name], 'Source':source, 'Missing':missing,'Value used':medians[name] if missing else row[name]})
    return pd.DataFrame(records)
