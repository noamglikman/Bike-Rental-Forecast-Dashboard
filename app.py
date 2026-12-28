"""Historical forecast dashboard; no training occurs in this app."""
from pathlib import Path
import json
import altair as alt
import joblib
import pandas as pd
import streamlit as st
from data import add_timestamp, load_hourly_data
from forecast_engine import MODELS, replay, input_table

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'
st.set_page_config(page_title='Bike Rental Forecast Dashboard',page_icon='🚲',layout='wide')

st.markdown("""<style>
[data-testid="stMetric"] {border:1px solid #7890a044; padding: 14px; border-radius: 12px;}
[data-testid="stSidebar"] {border-right:1px solid #7890a044;}
.block-container {padding-top: 2rem; max-width: 1400px;}
</style>""", unsafe_allow_html=True)

COLORS = ['#64748b', '#2563eb', '#d97706', '#9333ea', '#059669']


def table(frame):
    # Display rounding only; downloads retain original precision.
    display = frame.copy()
    numeric = display.select_dtypes(include="number").columns
    display[numeric] = display[numeric].round(4)
    st.dataframe(display, hide_index=True)


def chart(obj):
    st.altair_chart(obj, use_container_width=True)


@st.cache_data
def load_data():
    return add_timestamp(load_hourly_data())

@st.cache_data
def read_csv(name):
    return pd.read_csv(OUT/name)

@st.cache_resource
def load_bundle():
    return joblib.load(ROOT/'saved_models'/'forecast_bundle.joblib')


def download(df,name):
    st.download_button('Download '+name,df.to_csv(index=False).encode('utf-8'),file_name=name,mime='text/csv')


def date_range(data,key):
    lo,hi=data.timestamp.min().date(),data.timestamp.max().date()
    dates=st.date_input('Date range',(lo,hi),min_value=lo,max_value=hi,key=key)
    if not isinstance(dates,(tuple,list)) or len(dates)!=2:
        st.info('Select both dates.'); st.stop()
    return pd.Timestamp(dates[0]),pd.Timestamp(dates[1])+pd.Timedelta(days=1)


def overview_page(data):
    st.title('Dataset Overview')
    st.caption('UCI Bike Sharing | Hourly system-wide counts | 2011–2012')
    a,b=date_range(data,'overview_dates'); d=data[(data.timestamp>=a)&(data.timestamp<b)]
    grid=pd.date_range(a,b-pd.Timedelta(hours=1),freq='h'); counts=d.set_index('timestamp').cnt.reindex(grid)
    st.subheader('Data summary')
    c=st.columns(3); c[0].metric('Observed hours',f'{len(d):,}'); c[1].metric('Missing hours',f'{counts.isna().sum():,}'); c[2].metric('Recorded rentals',f'{d.cnt.sum():,}')
    patterns, quality, distribution=st.tabs(['Demand patterns','Data quality','Count distribution'])
    with patterns:
        st.line_chart(counts.rename('Rentals/hour'))
        st.subheader('Hourly rental patterns')
        groups=d.groupby(['hr','workingday']).cnt.agg(['mean','count']).reset_index()
        g=groups.assign(Day=groups.workingday.map({0:'Non-working day',1:'Working day'}))
        chart(alt.Chart(g).mark_line(point=True).encode(x=alt.X('hr:Q',title='Hour of day'),y=alt.Y('mean:Q',title='Mean rentals/hour'),color='Day:N',tooltip=['hr','Day','mean','count']))
        table(groups)
    with quality:
        st.subheader('Data quality'); audit=read_csv('data_audit.csv'); table(audit); download(audit,'data_audit.csv')
        st.caption('Audit uses fixed full periods. Absent timestamps are not zero counts. Weather fields use normalized UCI units.')
        st.write('Missing timestamps in selected date range'); table(pd.DataFrame({'timestamp':counts[counts.isna()].index}))
        st.write('Observed rows in selected date range'); table(d[['timestamp','cnt','temp','hum','windspeed','holiday','workingday']])
    with distribution:
        st.subheader('Count distribution • full training vs validation'); h=read_csv('count_distribution.csv'); tv=(h.train_proportion-h.validation_proportion).abs().sum()/2
        st.metric('Binned total variation',f'{tv:.4f}'); st.caption(f'Training n={h.train_count.sum():,}; validation n={h.validation_count.sum():,}. Bins frozen from training quantiles.')
        long=h.melt(id_vars='bin',value_vars=['train_proportion','validation_proportion'],var_name='Period',value_name='Proportion')
        chart(alt.Chart(long).mark_bar().encode(x=alt.X('bin:N',sort=h.bin.tolist(),title='Rental count bin'),xOffset='Period:N',y=alt.Y('Proportion:Q',axis=alt.Axis(format='%')),color='Period:N',tooltip=['bin','Period','Proportion']))
        table(h); download(h,'count_distribution.csv')


def details(bundle,model,data,t,show_actual=False):
    inputs,p=replay(bundle,model,data,t)
    st.subheader('Prediction results'); st.caption(f'{model} • {t} • saved configuration: {bundle["config"]["settings"][model]}')
    st.metric('Predicted rentals',f'{p.prediction:.2f}'); st.caption(f'Raw model mean: {p.raw_mean:.6f}. Point scores use unrounded forecasts.')
    if pd.notna(p.lower_80):
        a,b=st.columns(2); a.metric('80% prediction interval',f'[{p.lower_80:.2f}, {p.upper_80:.2f}]'); b.metric('95% prediction interval',f'[{p.lower_95:.2f}, {p.upper_95:.2f}]')
    else: st.info('Prediction intervals unavailable for this model.')
    if model=='Bayesian':
        st.caption('Gaussian endpoints may be negative; point forecast is clipped at zero.')
        cols=st.columns(3)
        for c,k in zip(cols,['noise_variance','coefficient_variance','predictive_variance']): c.metric(k.replace('_',' ').title(),f'{p[k]:.3f}')
    st.subheader('Actual rental count')
    if show_actual:
        y=float(data.loc[data.timestamp.eq(t),'cnt'].iloc[0]); c=st.columns(3); c[0].metric('Actual',f'{y:g}'); c[1].metric('Signed error',f'{y-p.prediction:.2f}'); c[2].metric('Absolute error',f'{abs(y-p.prediction):.2f}')
    else:
        st.caption('Actual count is hidden. Press Reveal actual count to compare with the forecast.')
    # The actual count is accessed only after explicit reveal (or error inspection).
    points=[{'kind':'Forecast','value':float(p.prediction)}]
    if show_actual:
        points.append({'kind':'Actual','value':float(data.loc[data.timestamp.eq(t),'cnt'].iloc[0])})
    point_chart=alt.Chart(pd.DataFrame(points)).mark_point(filled=True,size=130).encode(x=alt.X('value:Q',title='Rentals/hour',scale=alt.Scale(zero=False)),y=alt.value(45),color=alt.Color('kind:N',scale=alt.Scale(domain=['Forecast','Actual'],range=['#2563eb','#059669'])),tooltip=['kind','value'])
    if pd.notna(p.lower_80):
        intervals=pd.DataFrame([{'level':'95%','lower':p.lower_95,'upper':p.upper_95},{'level':'80%','lower':p.lower_80,'upper':p.upper_80}])
        bands=alt.Chart(intervals).mark_rule().encode(x='lower:Q',x2='upper:Q',y=alt.value(45),size=alt.Size('level:N',scale=alt.Scale(domain=['80%','95%'],range=[12,4])),color=alt.value('#94a3b8'),tooltip=['level','lower','upper'])
        chart((bands+point_chart).properties(height=90))
    else:
        chart(point_chart.properties(height=90))
    st.subheader('Inputs used'); table(input_table(bundle,model,inputs,t)); st.caption('Weather inputs are normalized; missing numeric values use stored training medians.')
    if model!='Seasonal baseline':
        flags=[k for k in inputs.columns if k.endswith('_missing')]
        table(pd.DataFrame({'Missing-history flag':flags,'Value':[int(inputs.iloc[0][k]) for k in flags]}))
    return p


def forecast_page(data,bundle):
    st.title('Forecast'); st.caption('Historical replay • final test period • no retraining')
    st.subheader('Forecast settings'); test=data[data.timestamp.between('2012-08-01','2012-12-31 23:00:00')]
    day=st.date_input('Test date',test.timestamp.min().date(),min_value=test.timestamp.min().date(),max_value=test.timestamp.max().date()); hours=test.loc[test.timestamp.dt.date.eq(day),'timestamp'].tolist()
    if not hours:
        st.session_state['forecast_selection']=None; st.session_state['forecast_ready']=False; st.session_state['actual_revealed']=False
        st.warning('No observed hours on that date.'); return
    t=st.selectbox('Observed test hour',hours,format_func=lambda x:x.strftime('%H:%M')); model=st.selectbox('Model',MODELS,index=MODELS.index(bundle['config']['default']))
    key=(str(t),model)
    if st.session_state.get('forecast_selection')!=key:
        st.session_state['forecast_selection']=key; st.session_state['forecast_ready']=False; st.session_state['actual_revealed']=False
    if st.button('Forecast',type='primary'):
        st.session_state['forecast_ready']=True; st.session_state['actual_revealed']=False
    if st.session_state.get('forecast_ready'):
        revealed = st.session_state['actual_revealed']
        if st.button('Actual count revealed' if revealed else 'Reveal actual count', disabled=revealed):
            st.session_state['actual_revealed']=True
        if st.session_state['actual_revealed']:
            st.success('Actual count revealed. See the comparison below.')
        details(bundle,model,data,t,st.session_state['actual_revealed'])
    else:
        st.subheader('Prediction results'); st.info('Choose an observed hour and press Forecast.'); st.subheader('Actual rental count'); st.caption('Available after forecasting.')


def compare_models_page(bundle,pred):
    st.title('Compare Models'); st.caption('Full test scores • August–December 2012')
    metrics=read_csv('metrics.csv'); test=metrics[metrics.period.eq('test')].copy(); default=bundle['config']['default']
    chosen=test[test.model.eq(default)].iloc[0]; base=test[test.model.eq('Seasonal baseline')].iloc[0]
    c=st.columns(3); c[0].metric('Validation-selected default',default); c[1].metric('Default test MAE',f'{chosen.MAE:.2f}'); c[2].metric('MAE improvement vs baseline',f'{100*(1-chosen.MAE/base.MAE):.2f}%')
    scores, replay_tab, selection=st.tabs(['Model scores','Actual vs predicted','Validation selection'])
    with scores:
        st.subheader('Model performance'); st.caption('Fit time: selected candidate fit only, excluding preprocessing and search.')
        table(test.assign(Default=test.model.eq(default)))
        cols=st.columns(2)
        for col,metric in zip(cols,['MAE','RMSE']):
            with col:
                chart(alt.Chart(test).mark_bar().encode(x=alt.X(metric+':Q',title=metric+' (rentals/hour)'),y=alt.Y('model:N',sort='-x',title=None),color=alt.Color('model:N',scale=alt.Scale(domain=MODELS,range=COLORS),legend=None),tooltip=['model',metric,'n']))
        download(metrics,'metrics.csv')
        st.subheader('Poisson probability score'); p=test[test.model.eq('Poisson')].iloc[0]; st.metric('Mean negative log probability',f'{p.poisson_mean_nll:.4f}'); st.caption(f'{p.n} evaluated hours; natural logarithm, discrete count probability.')
    with replay_tab:
        st.subheader('Actual vs predicted'); model=st.selectbox('Plot model',MODELS,index=MODELS.index(default)); d=pred[(pred.period=='test')&(pred.model==model)]; a,b=date_range(d,'compare_dates'); d=d[(d.timestamp>=a)&(d.timestamp<b)]; st.caption(f'{model} • {a.date()} to {(b-pd.Timedelta(days=1)).date()}')
        if d.empty: st.info('No observed targets in this range.')
        else:
            long=d.melt(id_vars='timestamp',value_vars=['actual','prediction'],var_name='Series',value_name='Rentals')
            lines=alt.Chart(long).mark_line().encode(x=alt.X('timestamp:T',title='Timestamp'),y=alt.Y('Rentals:Q',title='Rentals/hour'),color=alt.Color('Series:N',scale=alt.Scale(domain=['actual','prediction'],range=['#059669','#2563eb'])),tooltip=['timestamp','Series','Rentals'])
            if model in ['Poisson','Bayesian']:
                band=alt.Chart(d).mark_area(opacity=.18,color='#64748b').encode(x='timestamp:T',y='lower_95:Q',y2='upper_95:Q'); chart((band+lines).interactive())
                st.caption('Shaded area: saved 95% prediction interval; original endpoints retained.')
            else: chart(lines.interactive())
        download(d,'displayed_forecasts.csv'); st.subheader('Prediction intervals'); st.caption('Coverage and mean width are shown in Inspect Model Behavior.')
    with selection:
        st.subheader('Validation selection'); st.success('Frozen default: '+default); v=read_csv('validation_results.csv'); table(v[v.selected & v.variant.eq('full')]); download(v,'validation_results.csv')
        st.caption('Default selection uses validation MAE, not final-test ranking.')


def model_behavior_page(data,bundle,pred):
    st.title('Inspect Model Behavior')
    st.caption('Saved experiments and diagnostics | No refitting in the dashboard')
    reg,hist,unc,errors,res=st.tabs(['Regularisation','History experiment','Interval coverage','Largest errors','Residuals'])
    v=read_csv('validation_results.csv')
    with reg:
        st.subheader('Regularisation'); l=v[v.model.eq('Lasso')].copy(); l['alpha']=l.settings.map(lambda x:json.loads(x)['alpha']); l=l.sort_values('alpha'); chosen=bundle['config']['settings']['Lasso']['alpha']; st.caption(f'Selected Lasso alpha: {chosen}; nonzero tolerance 1e-8')
        for metric,title in [('MAE','Validation MAE'),('nonzero','Nonzero coefficients')]:
            line=alt.Chart(l).mark_line(point=True).encode(x=alt.X('alpha:Q',scale=alt.Scale(type='log'),title='Alpha (log scale)'),y=alt.Y(metric+':Q',title=title),tooltip=['alpha',metric]); rule=alt.Chart(pd.DataFrame({'alpha':[chosen]})).mark_rule(color='#d97706',strokeDash=[5,3]).encode(x='alpha:Q'); chart(line+rule)
        table(l)
        st.subheader('Model coefficients'); c=read_csv('lasso_coefficients.csv'); alpha=st.selectbox('Lasso penalty',l.alpha.tolist(),index=l.alpha.tolist().index(chosen)); selected=c[c.alpha.eq(alpha)]; weights=selected[selected.feature.ne('(intercept)')]; st.write('Intercept:',float(selected.loc[selected.feature.eq('(intercept)'),'coefficient'].iloc[0])); top=weights.loc[weights.coefficient.abs().nlargest(15).index]
        chart(alt.Chart(top).mark_bar().encode(x='coefficient:Q',y=alt.Y('feature:N',sort='-x'),color=alt.condition('datum.coefficient >= 0',alt.value('#2563eb'),alt.value('#d97706')),tooltip=['feature','coefficient']))
        table(weights); st.dataframe(c.pivot(index='feature',columns='alpha',values='coefficient').round(4)); download(c,'lasso_coefficients.csv'); st.caption('Coefficient signs describe the encoded, scaled fit, not causal effects.')
    with hist:
        st.subheader('History experiment'); h=v[v.model.eq('Ridge')&v.selected]; table(h); delta=h.loc[h.variant.eq('calendar'),'MAE'].iloc[0]-h.loc[h.variant.eq('full'),'MAE'].iloc[0]; st.metric('Calendar-only MAE minus full-input MAE',f'{delta:.3f}'); chart(alt.Chart(h).mark_bar().encode(x='MAE:Q',y='variant:N',tooltip=['variant','MAE','n'])); st.caption('Calendar only: hour, weekday, month, holiday, workingday. Full: calendar plus count/weather history and flags. Both tuned on validation. This comparison does not isolate causal effects.')
    with unc:
        st.subheader('Interval coverage'); model=st.selectbox('Distribution model',['Poisson','Bayesian']); level=st.radio('Nominal level',[80,95],horizontal=True); all_q=read_csv('coverage.csv'); q=all_q[(all_q.model==model)&(all_q.level==level)].copy(); q['Observed coverage (%)']=q.coverage*100; q['Nominal (%)']=level
        overall=q[q.group.eq('overall')].iloc[0]; cols=st.columns(3); cols[0].metric('Observed coverage',f'{overall.coverage:.1%}'); cols[1].metric('Nominal coverage',f'{level}%'); cols[2].metric('Mean width (rentals)',f'{overall.mean_width:.2f}'); st.caption(f'Evaluated hours: {overall.n}'); table(q[q.group.eq('overall')].drop(columns='coverage'))
        hourly=q[q.group.eq('hour')].copy(); hourly['hour']=pd.to_numeric(hourly.value); bars=alt.Chart(hourly).mark_bar().encode(x='hour:O',y=alt.Y('Observed coverage (%):Q',scale=alt.Scale(domain=[0,100])),tooltip=['hour','Observed coverage (%)','mean_width','n']); rule=alt.Chart(pd.DataFrame({'nominal':[level]})).mark_rule(color='#d97706',strokeDash=[5,3]).encode(y='nominal:Q'); chart(bars+rule)
        st.write('By hour of day'); table(hourly.drop(columns=['coverage','hour'])); st.write('By workingday'); table(q[q.group.eq('workingday')].drop(columns='coverage')); download(all_q,'coverage.csv'); st.caption('Interpret observed coverage together with interval width and group sample size.')
    default=bundle['config']['default']; d=pred[(pred.period=='test')&(pred.model==default)]
    with errors:
        st.subheader('Prediction errors'); st.caption(f'Frozen default: {default} • full test period'); top=d.sort_values(['absolute_error','timestamp'],ascending=[False,True]).head(10); st.write('Largest errors'); table(top[['timestamp','model','actual','prediction','error','absolute_error']]); download(top,'largest_errors.csv'); t=st.selectbox('Inspect an error',top.timestamp.tolist()); details(bundle,default,data,t,True)
    with res:
        st.subheader('Residuals by hour'); residual=d.groupby('hour').error.agg(['mean','count']).reindex(range(24)); bars=alt.Chart(residual.reset_index()).mark_bar().encode(x='hour:O',y=alt.Y('mean:Q',title='Mean signed error'),color=alt.condition('datum.mean >= 0',alt.value('#2563eb'),alt.value('#d97706')),tooltip=['hour','mean','count']); zero=alt.Chart(pd.DataFrame({'zero':[0]})).mark_rule(color='#64748b').encode(y='zero:Q'); chart(bars+zero); table(residual.reset_index()); st.caption('Positive = underprediction; negative = overprediction.')

st.sidebar.title('🚲 Bike Rental Forecast')
page=st.sidebar.radio('Navigation',['Overview','Forecast','Compare Models','Inspect Model Behavior'])
st.sidebar.caption('Foundations of Data Science')
if not (ROOT/'saved_models'/'forecast_bundle.joblib').exists():
    st.title({'Overview':'Dataset Overview','Forecast':'Forecast','Compare Models':'Compare Models','Inspect Model Behavior':'Inspect Model Behavior'}[page]); st.warning('Generate fitted models and results first: python train_evaluate.py')
    if page=='Forecast': st.subheader('Prediction results'); st.subheader('Actual rental count')
    st.stop()
try:
    data=load_data(); bundle=load_bundle(); pred=read_csv('predictions.csv'); pred['timestamp']=pd.to_datetime(pred.timestamp)
    if page=='Overview': overview_page(data)
    elif page=='Forecast': forecast_page(data,bundle)
    elif page=='Compare Models': compare_models_page(bundle,pred)
    else: model_behavior_page(data,bundle,pred)
except (FileNotFoundError,ValueError,KeyError) as exc:
    st.error(f'Cannot load or replay saved results: {exc}. Regenerate with train_evaluate.py and restart the app.')
