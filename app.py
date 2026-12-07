from pathlib import Path
import hashlib
import json
import math
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / 'reports'
TEAL, ORANGE = '#48c5ad', '#f3a65e'
FEATURES = ['median_household_income', 'median_gross_rent', 'unemployment_pct', 'poverty_pct', 'bachelors_or_higher_pct', 'renter_occupied_pct', 'vacant_housing_pct']
LABELS = dict(zip(FEATURES, ['Median household income ($/year)', 'Median gross rent ($/month)', 'Unemployment (%)', 'Poverty (%)', 'Bachelor’s degree or higher (%)', 'Renter-occupied housing (%)', 'Vacant housing (%)']))
SCENARIOS = {'All usable tracts': 'all_usable', 'At least 100 eligible renters': 'at_least_100_renters'}

st.set_page_config(page_title='The Rent Divide | PA', layout='wide')
st.markdown('''<style>
.block-container {max-width:1200px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stMetric"] {background:#202a25;border:1px solid #34423c;border-radius:12px;padding:16px}
[data-testid="stSidebar"] {border-right:1px solid #34423c}
.hero {border-left:5px solid #48c5ad;padding:12px 22px;margin-bottom:24px;background:#202a25;border-radius:8px}
.hero h1 {font-size:2.5rem;margin:0;color:#f3f5f4}.hero p {color:#b4c5bb;margin:0}
.divide {padding:20px;border-radius:12px;margin-bottom:12px}.divide strong {font-size:2.5rem;display:block}.divide small {color:#e0e8e3}
.spectrum {height:14px;border-radius:10px;background:linear-gradient(90deg,#48c5ad,#c9cbb0,#f3a65e);position:relative;margin:20px 0 8px}
.marker {position:absolute;top:-6px;height:26px;width:3px;background:white}
</style>''', unsafe_allow_html=True)

@st.cache_data
def read_csv(path):
    return pd.read_csv(path)

@st.cache_resource
def load_model(path, expected_hash):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError('Model does not match the analysis manifest.')
    return joblib.load(path)

runs = sorted(p for p in REPORTS.glob('polarization_*') if (p/'analysis_manifest.json').exists())
if not runs:
    st.error('No polarization report found. Run src/analyze_polarization.py first.')
    st.stop()
analysis = runs[-1]
manifest = json.loads((analysis/'analysis_manifest.json').read_text())
training = REPORTS / manifest['training_run']
try:
    gaps = read_csv(analysis/'affordability_gaps.csv')
    scores = read_csv(training/'model_comparison.csv')
    train_manifest = json.loads((training/'manifest.json').read_text())
except (OSError, ValueError) as exc:
    st.error(f'Report files unavailable: {exc}')
    st.stop()

with st.sidebar:
    st.title('THE RENT DIVIDE')
    st.caption('PENNSYLVANIA / HOUSING RESEARCH')
    page = st.radio('Explore', ['Overview', 'Community Predictor', 'Polarization Analysis', 'Model Performance'])
    scenario = st.selectbox('Study population', list(SCENARIOS))
    st.divider()
    st.caption('Source: 2024 ACS five-year estimates. Census tract-level analysis.')
    st.caption('Research prototype • Not an individual housing assessment')
key = SCENARIOS[scenario]
g = gaps.loc[gaps.scenario == scenario].iloc[0]
metrics = scores.loc[scores.scenario == key].copy()
selected = metrics.loc[metrics.selected_by_cv == True].iloc[0]
model_path = training / f'{key}_selected_model.joblib'

def spectrum(value):
    position = max(0, min(100, float(value)))
    st.markdown(f'<div class="spectrum"><span class="marker" style="left:{position}%"></span></div>', unsafe_allow_html=True)
    st.caption('0% — Lower burden                                      Higher burden — 100%')

st.markdown('<div class="hero"><p>PENNSYLVANIA · HOUSING POLARIZATION</p><h1>Measuring the Divide in Housing Affordability</h1><p>Exploring the rental affordability divide through machine learning.</p></div>', unsafe_allow_html=True)
if page == 'Overview':
    a,b,c = st.columns(3)
    a.metric('Census tracts', f'{int(g.tracts):,}')
    b.metric('Counties', int(g.counties))
    c.metric('P90 − P10 gap', f'{g.p90_minus_p10_pp:.2f} pp')
    st.subheader('The affordability divide')
    a,b = st.columns(2)
    for col, label, value, bg, color in [(a,'LOWER BURDEN · 10TH PERCENTILE',g.p10_pct,'#1c3731',TEAL),(b,'HIGHER BURDEN · 90TH PERCENTILE',g.p90_pct,'#3c2b20',ORANGE)]:
        col.markdown(f'<div class="divide" style="background:{bg};color:{color}">{label}<strong>{value:.2f}%</strong><small>Tract-level rent burden percentile</small></div>', unsafe_allow_html=True)
    st.metric('Median tract rent burden', f'{g.median_pct:.2f}%')
    spectrum(g.median_pct)
    st.write('Rent burden is the share of cash-rent households with a computable rent-to-income ratio that spend at least 30% of income on gross rent. The percentile gap measures disparity, not proof of two distinct clusters.')
    st.metric('Eligible-household weighted rate', f'{g.eligible_household_weighted_rate_pct:.2f}%')
    st.image(str(analysis/'burden_distribution.png'), caption='Original research chart (both study populations)')
elif page == 'Community Predictor':
    st.subheader('Explore a community')
    left,right = st.columns([1,1])
    with left:
        with st.form('community'):
            values = [st.number_input(LABELS[FEATURES[0]], min_value=0, value=55000, step=1000), st.number_input(LABELS[FEATURES[1]], min_value=0, value=1200, step=50)]
            for feature, default in zip(FEATURES[2:], [6.,18.,30.,45.,8.]):
                values.append(st.slider(LABELS[feature], 0.,100.,default,step=0.5))
            submitted = st.form_submit_button('Analyze community', use_container_width=True)
    with right:
        st.subheader('Predicted rent burden')
        st.caption('Selected model: '+str(selected.model).replace('_',' ').title())
        if not model_path.exists():
            st.warning('Prediction unavailable: the trained model file is missing. Add the trusted matching file to the folder below.')
            st.code(str(model_path.relative_to(ROOT)))
        elif submitted:
            try:
                if train_manifest['features'] != FEATURES:
                    raise ValueError('Feature schema mismatch.')
                model = load_model(model_path, manifest['model_hashes'][key])
                prediction = float(model.predict(pd.DataFrame([values], columns=FEATURES))[0])
                if not math.isfinite(prediction):
                    raise ValueError('Non-finite prediction.')
                st.metric('Estimated rent-burdened households', f'{prediction:.2f}%')
                if 0 <= prediction <= 100:
                    spectrum(prediction)
                else:
                    st.warning('Prediction outside the valid percentage range; not clipped.')
                st.metric('Difference from median tract', f'{prediction-g.median_pct:+.2f} pp')
            except Exception as exc:
                st.error(f'Prediction failed: {exc}')
        else:
            st.info('Adjust the community characteristics and select Analyze community.')
        st.metric('Held-out test MAE', f'{selected.test_mae_pp:.2f} pp')
        st.caption('MAE is average absolute error, not a prediction interval. Inputs are hypothetical tract characteristics; extreme combinations may be unreliable.')
elif page == 'Polarization Analysis':
    st.subheader('What separates communities?')
    assoc = read_csv(analysis/'feature_associations.csv')
    assoc = assoc.loc[assoc.scenario == scenario].copy()
    assoc['Feature'] = assoc.feature.map(LABELS)
    feature = st.selectbox('Compare feature quartiles', assoc.Feature.tolist())
    row = assoc.loc[assoc.Feature == feature].iloc[0]
    a,b = st.columns(2)
    a.metric('Lowest feature quartile: median burden', f'{row.low_group_median_burden_pct:.2f}%')
    b.metric('Highest feature quartile: median burden', f'{row.high_group_median_burden_pct:.2f}%')
    st.caption(f'Spearman correlation: {row.spearman_rho:.3f}. Associations do not establish causation.')
    st.image(str(analysis/'feature_group_comparison.png'), caption='Original feature comparison (both study populations)')
    st.subheader('Permutation feature importance')
    imp = read_csv(analysis/'permutation_importance.csv')
    imp = imp.loc[imp.scenario == key].copy()
    imp['Feature'] = imp.feature.map(LABELS)
    st.bar_chart(imp.sort_values('mae_increase_mean_pp',ascending=False).set_index('Feature')['mae_increase_mean_pp'], color=TEAL)
    st.caption('Increase in held-out MAE after shuffling a feature, in percentage points. Larger values indicate greater model reliance, not causal effects.')
    with st.expander('Research interpretation'):
        st.markdown((analysis / 'interpretation.md').read_text(encoding='utf-8'))
else:
    st.subheader('How well do the models perform?')
    a,b,c = st.columns(3)
    a.metric('Selected model', str(selected.model).replace('_',' ').title())
    b.metric('Test MAE', f'{selected.test_mae_pp:.2f} pp')
    c.metric('Test R²', f'{selected.test_r2:.3f}')
    display = metrics[['model','cv_mae_pp','test_mae_pp','test_rmse_pp','test_r2','selected_by_cv']].copy()
    display.columns = ['Model','CV MAE (pp)','Test MAE (pp)','Test RMSE (pp)','Test R²','Selected by CV']
    display['Model'] = display.Model.str.replace('_',' ').str.title()
    st.dataframe(display.round(3), hide_index=True, use_container_width=True)
    st.bar_chart(display.set_index('Model')[['CV MAE (pp)','Test MAE (pp)']], color=[TEAL,ORANGE], stack=False, y_label='MAE (percentage points)')
    st.write('The selected model minimizes mean five-fold county-grouped cross-validation MAE. Held-out test scores were not used for selection. Lower MAE and RMSE are better; higher R² is better. Low R² indicates limited explanatory power.')
    predictions = read_csv(training/'test_predictions.csv')
    predictions = predictions.loc[(predictions.scenario == key) & (predictions.model == selected.model)]
    st.subheader('Actual vs. predicted rent burden')
    st.scatter_chart(predictions, x='rent_burden_pct', y='prediction', color=TEAL)
    st.caption('Each point represents a held-out census tract. Metrics are unweighted across tracts.')
    st.download_button('Download model comparison CSV', metrics.to_csv(index=False), 'model_comparison.csv', 'text/csv')
st.divider()
st.caption('The Rent Divide | 2024 ACS • Pennsylvania • Educational machine learning project. Survey uncertainty and spatial correlation remain limitations.')
