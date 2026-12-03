#!/usr/bin/env python3
"""TDS Version 4.6: causal rolling-temperature baseline and three forward models.

G1 Exponential Baseline Model (EBM):
    Raw_hat = B0 + D(t) * S0(t)
G2 Independent Thermal Offset Model (ITOM):
    Raw_hat = B0 + D(t) * S_beta(t) + beta * DeltaT(t)
G3 Attenuated Thermal Response Model (ATRM):
    Raw_hat = B0 + D(t) * [S_beta(t) + beta * DeltaT(t)]

S_beta(t) is obtained by subtracting beta*DeltaT from training True session medians,
PCHIP-interpolating the de-thermalized anchors, and holding endpoints constant.
DeltaT is Raw-paired Temp_C minus its trailing, past-only rolling mean (24 h primary).
The 12 h and 48 h windows are sensitivity checks.

No extra temperature clock lag is applied. Raw time is shifted by +42,604 s, retaining
V4.5's whole-logger alignment hypothesis for matching sparse True reference sessions.
Held-out True session IDs 4, 8, and 12 remain excluded from pseudo-truth anchors.
"""
from __future__ import annotations
import argparse, json, math, shutil, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

OFFSET_S = 42604.0
SESSION_GAP_S = 30.0
HOLDOUT_IDS = {4, 8, 12}
PRIMARY_WINDOW_HOURS = 24
WINDOWS_HOURS = [12, 24, 48]
BETA_GRID = [-30.0, -20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 13.3, 15.0, 20.0, 30.0]
ROBUST_F_SCALE = 3.0
MODELS = {
    'G1_exponential_baseline': 'Raw_hat = B0 + D(t) * S0(t)',
    'G2_independent_thermal_offset': 'Raw_hat = B0 + D(t) * S_beta(t) + beta * DeltaT(t)',
    'G3_attenuated_thermal_response': 'Raw_hat = B0 + D(t) * [S_beta(t) + beta * DeltaT(t)]',
}


def metrics(obs, pred):
    obs = np.asarray(obs, float); pred = np.asarray(pred, float)
    err = pred - obs; ae = np.abs(err)
    mse = float(np.mean(err**2)); rmse = float(np.sqrt(mse))
    sst = float(np.sum((obs - np.mean(obs))**2))
    return {
        'n': int(len(obs)), 'MAE': float(np.mean(ae)), 'MSE': mse, 'RMSE': rmse,
        'R2': float(1 - np.sum(err**2)/sst) if sst > 0 else float('nan'),
        'MAPE_pct': float(np.mean(ae/np.maximum(np.abs(obs), 1e-9))*100),
        'sMAPE_pct': float(np.mean(2*ae/np.maximum(np.abs(obs)+np.abs(pred),1e-9))*100),
        'Bias_pred_minus_obs': float(np.mean(err)),
        'Max_abs_error': float(np.max(ae)),
    }


def hampel_flags(y, window=11):
    s = pd.Series(np.asarray(y, float))
    med = s.rolling(window, center=True, min_periods=max(3, window//2)).median()
    absdev = (s-med).abs()
    mad = absdev.rolling(window, center=True, min_periods=max(3, window//2)).median()
    sigma = 1.4826 * mad.to_numpy()
    threshold = np.maximum(7.0, 5.0*np.nan_to_num(sigma, nan=0.0))
    return np.abs(np.asarray(y)-med.to_numpy()) > threshold


def get_sessions(ref):
    z = ref.sort_values('Total_Time_s').reset_index(drop=True)
    ts = z.Total_Time_s.to_numpy(float)
    starts = np.r_[0, np.where(np.diff(ts) > SESSION_GAP_S)[0]+1]
    ends = np.r_[starts[1:], len(z)]
    out=[]
    for sid,(a,b) in enumerate(zip(starts,ends),1):
        q=z.iloc[a:b]; y=q.TDS_Raw.to_numpy(float); temp=q.Temp_C.to_numpy(float)
        med=float(np.median(y))
        out.append({'session_id':sid,'start_s':float(q.Total_Time_s.min()),'end_s':float(q.Total_Time_s.max()),
                    'center_s':float(q.Total_Time_s.mean()),'n':int(len(q)),
                    'tds_median':med,'tds_mean':float(np.mean(y)),
                    'tds_MAD':float(np.median(np.abs(y-med))),
                    'tds_min':float(np.min(y)),'tds_max':float(np.max(y)),
                    'true_temp_median_C':float(np.median(temp))})
    return out


def trailing_mean(time_s, temp_c, hours):
    # A causal, time-based rolling mean: only current/past observations are used.
    ix = pd.to_timedelta(np.asarray(time_s, float), unit='s')
    s = pd.Series(np.asarray(temp_c, float), index=ix)
    return s.rolling(f'{hours}h', min_periods=1).mean().to_numpy(float)


def pchip_constant_ends(anchor_t, anchor_y, query_t):
    order=np.argsort(anchor_t); xa=np.asarray(anchor_t,float)[order]; ya=np.asarray(anchor_y,float)[order]
    f=PchipInterpolator(xa,ya,extrapolate=False)
    q=np.clip(np.asarray(query_t,float),xa[0],xa[-1])
    return np.asarray(f(q),float)


def build_components(t, temp, train_sessions, beta, window_h):
    temp_mean=trailing_mean(t,temp,window_h)
    dtemp=temp-temp_mean
    centers=np.array([s['center_s'] for s in train_sessions],float)
    true_med=np.array([s['tds_median'] for s in train_sessions],float)
    dtemp_anchor=np.interp(centers,t,dtemp)
    s_anchor=true_med-beta*dtemp_anchor
    S_beta=pchip_constant_ends(centers,s_anchor,t)
    W=beta*dtemp
    Y=S_beta+W
    # G1 intentionally uses unmodified true-anchor interpolation (beta=0).
    S0_anchor=true_med.copy()
    S0=pchip_constant_ends(centers,S0_anchor,t)
    return {'temp_mean':temp_mean,'dtemp':dtemp,'S_beta':S_beta,'W':W,'Y_beta':Y,
            'S0':S0,'anchor_dtemp':dtemp_anchor,'anchor_S_beta':s_anchor}


def model_signal(name, comps, beta):
    if name == 'G1_exponential_baseline':
        return comps['S0']
    if name == 'G2_independent_thermal_offset':
        return (comps['S_beta'], beta*comps['dtemp'])
    if name == 'G3_attenuated_thermal_response':
        return comps['S_beta'] + beta*comps['dtemp']
    raise ValueError(name)


def unpack_prediction(name, p, t_days, comps, beta):
    B0,Dinf,D0,tau=p[:4]
    D=Dinf+(D0-Dinf)*np.exp(-t_days/tau)
    if name=='G1_exponential_baseline':
        base=comps['S0']; thermal=np.zeros_like(base); pred=B0+D*base
    elif name=='G2_independent_thermal_offset':
        base=comps['S_beta']; thermal=beta*comps['dtemp']; pred=B0+D*base+thermal
    else:
        base=comps['S_beta']; thermal=D*beta*comps['dtemp']; pred=B0+D*base+thermal
    return pred,D,thermal


def fit_model(name, beta, comps, t_days, raw_y, mask=None):
    if mask is None: mask=np.ones(len(raw_y),dtype=bool)
    x0=[20.0,0.0,0.8,0.4]; lo=[-150.0,0.0,0.0,0.025]; hi=[150.0,2.0,3.0,30.0]
    def fn(p): return unpack_prediction(name,p,t_days[mask],{k:(v[mask] if isinstance(v,np.ndarray) and len(v)==len(raw_y) else v) for k,v in comps.items()},beta)[0]-raw_y[mask]
    res=least_squares(fn,x0,bounds=(lo,hi),loss='soft_l1',f_scale=ROBUST_F_SCALE,
                      max_nfev=50000,x_scale='jac')
    pred,D,thermal=unpack_prediction(name,res.x,t_days,comps,beta)
    pars={'B0':float(res.x[0]),'D_inf':float(res.x[1]),'D0_at_t0':float(res.x[2]),'tau_days':float(res.x[3])}
    if name!='G1_exponential_baseline': pars['beta_TDS_per_C']=float(beta)
    return {'params':pars,'pred':pred,'D':D,'thermal_component_raw':thermal,
            'residual':pred-raw_y,'metrics':metrics(raw_y[mask],pred[mask]),'success':bool(res.success)}


def cv_by_day(name,beta,comps,t_days,raw_y):
    days=np.floor(t_days).astype(int); cvpred=np.full(len(raw_y),np.nan); folds=[]
    for day in np.unique(days):
        te=days==day; tr=~te
        if te.sum()<25 or tr.sum()<300: continue
        f=fit_model(name,beta,comps,t_days,raw_y,tr)
        cvpred[te]=f['pred'][te]
        folds.append({'day_block':int(day),**metrics(raw_y[te],cvpred[te])})
    valid=np.isfinite(cvpred)
    return cvpred,metrics(raw_y[valid],cvpred[valid]),folds


def nested_day_block_cv(model_name, comps_by_beta, t_days, raw_y):
    """Outer day-block CV; choose beta using only the other day blocks (inner CV)."""
    day_id=np.floor(t_days).astype(int)
    outer_pred=np.full(len(raw_y),np.nan)
    fold_rows=[]
    beta_choices=[]
    for outer_day in np.unique(day_id):
        outer_test=(day_id==outer_day)
        outer_train=~outer_test
        inner_scores=[]
        for beta in BETA_GRID:
            comp=comps_by_beta[beta]
            inner_err=[]
            for inner_day in np.unique(day_id[outer_train]):
                inner_test=(day_id==inner_day)&outer_train
                inner_train=outer_train & (day_id!=inner_day)
                if inner_test.sum()<10 or inner_train.sum()<300:
                    continue
                fit=fit_model(model_name,beta,comp,t_days,raw_y,inner_train)
                inner_err.extend((fit['pred'][inner_test]-raw_y[inner_test]).tolist())
            if inner_err:
                inner_scores.append((float(np.sqrt(np.mean(np.square(inner_err)))),float(beta)))
        if not inner_scores:
            continue
        inner_scores.sort(key=lambda z:z[0])
        chosen_beta=inner_scores[0][1]
        final_fit=fit_model(model_name,chosen_beta,comps_by_beta[chosen_beta],t_days,raw_y,outer_train)
        outer_pred[outer_test]=final_fit['pred'][outer_test]
        m=metrics(raw_y[outer_test],outer_pred[outer_test])
        fold_rows.append({'outer_day_block':int(outer_day),'selected_beta':chosen_beta,**m})
        beta_choices.append(chosen_beta)
    valid=np.isfinite(outer_pred)
    return outer_pred,metrics(raw_y[valid],outer_pred[valid]),fold_rows,beta_choices


def anchor_cv(beta, train_sessions, time_s, dtemp, window_h):
    centers=np.array([s['center_s'] for s in train_sessions],float)
    vals=np.array([s['tds_median'] for s in train_sessions],float)
    dt_anchor=np.interp(centers,time_s,dtemp)
    err=[]
    # Interior-only leave-one-session-out; do not extrapolate session endpoints.
    for i in range(1,len(train_sessions)-1):
        keep=np.arange(len(train_sessions))!=i
        s_anchor=vals[keep]-beta*dt_anchor[keep]
        s_pred=float(pchip_constant_ends(centers[keep],s_anchor,[centers[i]])[0])
        pred=s_pred+beta*dt_anchor[i]
        err.append(pred-vals[i])
    e=np.asarray(err,float)
    return {'anchor_LOO_n':len(e),'anchor_LOO_MAE':float(np.mean(np.abs(e))),
            'anchor_LOO_RMSE':float(np.sqrt(np.mean(e**2)))}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw',default='/mnt/data/cela_data.csv')
    ap.add_argument('--true',default='/mnt/data/cela_true_data.csv')
    ap.add_argument('--out',default='/mnt/data/tds_v46_analysis')
    args=ap.parse_args()
    out=Path(args.out); figs=out/'figures'; figs.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(args.raw).dropna(subset=['Time_total','Temp_C','TDS_Raw']).copy()
    ref=pd.read_csv(args.true).dropna(subset=['Total_Time_s','Temp_C','TDS_Raw']).copy()
    raw['Global_Time_s']=raw.Time_total.astype(float)+OFFSET_S
    raw=raw.sort_values('Global_Time_s').reset_index(drop=True)
    ref=ref.sort_values('Total_Time_s').reset_index(drop=True)
    t=raw.Global_Time_s.to_numpy(float); td=t/86400.0
    y=raw.TDS_Raw.to_numpy(float); temp=raw.Temp_C.to_numpy(float)
    sessions=get_sessions(ref)
    matched=[s.copy() for s in sessions if t[0]<=s['center_s']<=t[-1]-300]
    for pos,s in enumerate(matched,1):
        s['matched_position']=pos; s['split']='test' if s['session_id'] in HOLDOUT_IDS else 'train'
        s['raw_temp_at_center_C']=float(np.interp(s['center_s'],t,temp))
    train=[s for s in matched if s['split']=='train']; test=[s for s in matched if s['split']=='test']
    if len(train)<6 or len(test)<2: raise RuntimeError('Reference-session split incomplete.')
    # Outlier flags are for diagnostics only. All points remain in robust primary fits.
    flags=hampel_flags(y)
    all_rows=[]; pseudo_rows=[]; held_rows=[]; caches={}; fold_rows=[]
    # Main 24 h window analysis.
    for beta in BETA_GRID:
        c=build_components(t,temp,train,beta,PRIMARY_WINDOW_HOURS)
        anchor=anchor_cv(beta,train,t,c['dtemp'],PRIMARY_WINDOW_HOURS)
        Y=c['Y_beta']
        # Pseudo-true heldout session predictions, with test True anchors excluded.
        hold_err=[]
        ca=np.array([s['center_s'] for s in train],float)
        sa=np.array([s['tds_median'] for s in train])-beta*c['anchor_dtemp']
        for s in test:
            dta=float(np.interp(s['center_s'],t,c['dtemp']))
            sp=float(pchip_constant_ends(ca,sa,[s['center_s']])[0])
            pp=sp+beta*dta; er=pp-s['tds_median']; hold_err.append(er)
            held_rows.append({'beta_TDS_per_C':beta,'session_id':s['session_id'],'reference_TDS_median':s['tds_median'],
                              'pseudo_TDS_predicted':pp,'error_pred_minus_reference':er,
                              'raw_temp_at_session_C':s['raw_temp_at_center_C'],'deltaT_at_session_C':dta})
        pseudo_rows.append({'beta_TDS_per_C':beta,'window_hours':PRIMARY_WINDOW_HOURS,
            'temperature_deviation_p95_abs_C':float(np.quantile(np.abs(c['dtemp']),.95)),
            'temperature_component_p95_abs_TDS':float(np.quantile(np.abs(c['W']),.95)),
            'pseudo_min':float(np.min(Y)),'pseudo_max':float(np.max(Y)),
            'pseudo_p2_5':float(np.quantile(Y,.025)),'pseudo_median':float(np.median(Y)),
            'pseudo_p97_5':float(np.quantile(Y,.975)),**anchor,
            'heldout_true_MAE_n3':float(np.mean(np.abs(hold_err))),
            'heldout_true_RMSE_n3':float(np.sqrt(np.mean(np.square(hold_err))))})
        for name in MODELS:
            # G1 has no temperature term; use beta=0 baseline exactly once.
            if name=='G1_exponential_baseline' and beta!=0: continue
            f=fit_model(name,beta,c,td,y)
            p_cv,m_cv,folds=cv_by_day(name,beta,c,td,y)
            caches[(beta,name)]={'components':c,'fit':f,'cvpred':p_cv,'cvmetrics':m_cv,'folds':folds}
            m_full=f['metrics']
            valid=np.isfinite(p_cv)
            m_cv_clean=metrics(y[valid & ~flags],p_cv[valid & ~flags])
            m_full_clean=metrics(y[~flags],f['pred'][~flags])
            all_rows.append({'beta_TDS_per_C':beta,'temperature_wave_p95_abs_TDS':float(np.quantile(np.abs(c['W']),.95)),
                'model':name,'n_parameters':len(f['params']),
                'full_MAE':m_full['MAE'],'full_MSE':m_full['MSE'],'full_RMSE':m_full['RMSE'],'full_R2':m_full['R2'],
                'CV_MAE':m_cv['MAE'],'CV_MSE':m_cv['MSE'],'CV_RMSE':m_cv['RMSE'],'CV_R2':m_cv['R2'],
                'full_RMSE_unflagged':m_full_clean['RMSE'],'CV_RMSE_unflagged':m_cv_clean['RMSE'],
                'CV_folds':len(folds),'parameters_json':json.dumps(f['params'],ensure_ascii=False)})
            for fr in folds: fold_rows.append({'beta_TDS_per_C':beta,'model':name,**fr})
    comp=pd.DataFrame(all_rows); pseudo_df=pd.DataFrame(pseudo_rows)
    comp.to_csv(out/'model_comparison_all_betas.csv',index=False)
    pseudo_df.to_csv(out/'pseudo_truth_temperature_sensitivity.csv',index=False)
    pd.DataFrame(held_rows).to_csv(out/'heldout_true_session_predictions.csv',index=False)
    pd.DataFrame(matched).to_csv(out/'matched_reference_sessions.csv',index=False)
    pd.DataFrame(sessions).to_csv(out/'all_true_sessions.csv',index=False)
    pd.DataFrame(fold_rows).to_csv(out/'day_block_cv_details.csv',index=False)

    # Nested time-block CV: beta is selected using only inner day blocks within each outer training fold.
    comps_by_beta={b:build_components(t,temp,train,b,PRIMARY_WINDOW_HOURS) for b in BETA_GRID}
    nested_rows=[]; nested_predictions=pd.DataFrame({'Global_Time_s':t,'Global_Time_days':td,'Observed_TDS_Raw':y})
    # G1 has no beta to tune; use ordinary leave-one-day-block-out predictions.
    g1cv, g1metrics, g1folds=cv_by_day('G1_exponential_baseline',0.0,comps_by_beta[0.0],td,y)
    nested_predictions['G1_exponential_baseline_nested_CV']=g1cv
    nested_rows.append({'model':'G1_exponential_baseline','outer_CV_RMSE':g1metrics['RMSE'],
                        'outer_CV_MAE':g1metrics['MAE'],'outer_CV_MSE':g1metrics['MSE'],
                        'outer_CV_R2':g1metrics['R2'],'outer_CV_MAPE_pct':g1metrics['MAPE_pct'],
                        'outer_CV_sMAPE_pct':g1metrics['sMAPE_pct'],
                        'beta_selection':'fixed beta=0','selected_beta_by_outer_fold':json.dumps([])})
    for name in ['G2_independent_thermal_offset','G3_attenuated_thermal_response']:
        npred,nmet,nfolds,bchoices=nested_day_block_cv(name,comps_by_beta,td,y)
        nested_predictions[name+'_nested_CV']=npred
        nested_rows.append({'model':name,'outer_CV_RMSE':nmet['RMSE'],'outer_CV_MAE':nmet['MAE'],
                            'outer_CV_MSE':nmet['MSE'],'outer_CV_R2':nmet['R2'],
                            'outer_CV_MAPE_pct':nmet['MAPE_pct'],'outer_CV_sMAPE_pct':nmet['sMAPE_pct'],
                            'beta_selection':'inner day-block CV within each outer fold',
                            'selected_beta_by_outer_fold':json.dumps(bchoices)})
        pd.DataFrame(nfolds).to_csv(out/(name+'_nested_outer_folds.csv'),index=False)
    pd.DataFrame(nested_rows).to_csv(out/'nested_time_block_CV_summary.csv',index=False)
    nested_predictions.to_csv(out/'nested_time_block_CV_predictions.csv',index=False)

    # Main beta selection is deliberately reported using separate criteria, not a forced single optimum.
    best_anchor=pseudo_df.loc[pseudo_df.anchor_LOO_MAE.idxmin()]
    best_hold=pseudo_df.loc[pseudo_df.heldout_true_MAE_n3.idxmin()]
    # For raw performance, compare the beta/model combination by blocked CV.
    raw_candidates=comp[comp.model!='G1_exponential_baseline'].sort_values('CV_RMSE')
    best_raw=raw_candidates.iloc[0]
    # k=0 base G1 is primary simple baseline.
    g1row=comp[comp.model=='G1_exponential_baseline'].iloc[0]
    beta_for_curves=-20.0
    # Main displayed comparison at beta=-20: G1 (beta=0 baseline) versus G2/G3 beta=-20.
    display_rows=comp[((comp.model=='G1_exponential_baseline') & (comp.beta_TDS_per_C==0)) |
                      ((comp.model!='G1_exponential_baseline') & (comp.beta_TDS_per_C==beta_for_curves))]
    display_rows.to_csv(out/'G1_G2_G3_primary_comparison.csv',index=False)
    # Best raw-CV variants and explicit parameter tables.
    chosen={('G1_exponential_baseline',0.0):caches[(0.0,'G1_exponential_baseline')]}
    for name in ['G2_independent_thermal_offset','G3_attenuated_thermal_response']:
        b=float(comp[comp.model==name].sort_values('CV_RMSE').iloc[0].beta_TDS_per_C)
        chosen[(name,b)]=caches[(b,name)]
    selected_summary=[]
    for (name,beta),entry in chosen.items():
        selected_summary.append({'model':name,'beta_TDS_per_C':beta,**entry['fit']['params'],
                                 'full_RMSE':entry['fit']['metrics']['RMSE'],
                                 'CV_RMSE':entry['cvmetrics']['RMSE'],'CV_R2':entry['cvmetrics']['R2']})
    pd.DataFrame(selected_summary).to_csv(out/'selected_model_parameters.csv',index=False)

    # Build comparison time series using G1 + each best-CV temp model.
    series=raw.copy(); series['Global_Time_days']=td
    # Add rolling temp columns for multiple windows.
    for w in WINDOWS_HOURS:
        cm=build_components(t,temp,train,0.0,w)
        series[f'Temp_trailing_mean_{w}h_C']=cm['temp_mean']
        series[f'DeltaT_{w}h_C']=cm['dtemp']
    series['Candidate_outlier_raw_TDS']=flags
    for (name,beta),entry in chosen.items():
        c=entry['components']; f=entry['fit']; cvp=entry['cvpred']
        prefix=name.replace('_','_')
        series[f'{prefix}_beta']=beta
        series[f'{prefix}_S_base']=c['S0'] if name=='G1_exponential_baseline' else c['S_beta']
        series[f'{prefix}_W_temperature']=beta*c['dtemp'] if name!='G1_exponential_baseline' else np.zeros(len(t))
        series[f'{prefix}_prediction_fit']=f['pred']
        series[f'{prefix}_prediction_day_CV']=cvp
        series[f'{prefix}_residual']=f['residual']
        series[f'{prefix}_gain_D']=f['D']
        series[f'{prefix}_thermal_component_raw']=f['thermal_component_raw']
    series.to_csv(out/'continuous_raw_forward_predictions.csv',index=False)

    # Export pseudo truth candidates for all beta values.
    pseries=raw[['Global_Time_s','Time_total','Temp_C','TDS_Raw']].copy()
    pseries['Temp_trailing_mean_24h_C']=build_components(t,temp,train,0,24)['temp_mean']
    pseries['DeltaT_24h_C']=build_components(t,temp,train,0,24)['dtemp']
    for beta in BETA_GRID:
        c=build_components(t,temp,train,beta,24)
        pseries[f'S_base_beta_{beta:g}']=c['S_beta']
        pseries[f'W_temp_beta_{beta:g}']=c['W']
        pseries[f'TDS_pseudo_beta_{beta:g}']=c['Y_beta']
    pseries.to_csv(out/'continuous_pseudo_truth_all_beta.csv',index=False)

    # Window sensitivity: apply beta options to G2/G3 with 12/24/48h past-only means.
    window_rows=[]; window_cache={}
    for w in WINDOWS_HOURS:
        for beta in [-20.0,0.0,5.0,13.3]:
            c=build_components(t,temp,train,beta,w)
            for name in ['G2_independent_thermal_offset','G3_attenuated_thermal_response']:
                f=fit_model(name,beta,c,td,y); cvp,mcv,folds=cv_by_day(name,beta,c,td,y)
                window_rows.append({'window_hours':w,'beta_TDS_per_C':beta,'model':name,
                    'temperature_deviation_p95_abs_C':float(np.quantile(np.abs(c['dtemp']),.95)),
                    'temperature_component_p95_abs_TDS':float(np.quantile(np.abs(beta*c['dtemp']),.95)),
                    'full_RMSE':f['metrics']['RMSE'],'full_R2':f['metrics']['R2'],
                    'CV_RMSE':mcv['RMSE'],'CV_R2':mcv['R2'],
                    'parameters_json':json.dumps(f['params'],ensure_ascii=False)})
                window_cache[(w,beta,name)]=(c,f,cvp,mcv)
    pd.DataFrame(window_rows).to_csv(out/'rolling_window_sensitivity.csv',index=False)

    # Held-out measured True diagnostics for the chosen model beta values.
    # Compare pseudo-truth prediction at holdout session centers across selected betas.
    held_pseudo=[]
    for beta in [0.0,-15.0,-20.0,-28.6]:
        c=build_components(t,temp,train,beta,24)
        centers=np.array([s['center_s'] for s in train]); s_anchor=np.array([s['tds_median'] for s in train])-beta*c['anchor_dtemp']
        for s in test:
            dtv=float(np.interp(s['center_s'],t,c['dtemp']))
            basev=float(pchip_constant_ends(centers,s_anchor,[s['center_s']])[0])
            predv=basev+beta*dtv
            held_pseudo.append({'beta_TDS_per_C':beta,'session_id':s['session_id'],'true_TDS_median':s['tds_median'],
                                'pseudo_TDS_predicted':predv,'error':predv-s['tds_median']})
    pd.DataFrame(held_pseudo).to_csv(out/'heldout_pseudo_truth_sensitivity.csv',index=False)

    # FIGURES
    # 1. Main Raw scatter and fitted curves: G1 vs best-CV G2/G3 beta values.
    fig,ax=plt.subplots(figsize=(12,5.6))
    ax.scatter(t,y,s=12,alpha=.55,label='Measured TDS_raw')
    colors=['#d95f02','#1b9e77','#7570b3']
    for color,((name,beta),entry) in zip(colors,chosen.items()):
        label={'G1_exponential_baseline':'G1: exponential baseline',
               'G2_independent_thermal_offset':f'G2: independent thermal term (β={beta:g})',
               'G3_attenuated_thermal_response':f'G3: attenuated thermal term (β={beta:g})'}[name]
        ax.plot(t,entry['fit']['pred'],lw=2,color=color,label=label)
    ax.set(xlabel='Global experiment time (s)',ylabel='TDS',title='V4.6: Raw scatter and True-derived forward models')
    ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(figs/'01_raw_scatter_with_true_derived_models.png',dpi=180); plt.close(fig)

    # 2. Pseudotruth curves beta 0,-15,-20,-28.6 and reference anchors.
    fig,ax=plt.subplots(figsize=(12,5.7))
    for beta in [0.0,-15.0,-20.0,-28.6]:
        c=build_components(t,temp,train,beta,24)
        ax.plot(t,c['Y_beta'],lw=1.65,label=f'Pseudo-truth β={beta:g}')
    for s in train: ax.scatter(s['center_s'],s['tds_median'],s=28,color='black',marker='o',zorder=4)
    for s in test: ax.scatter(s['center_s'],s['tds_median'],s=40,color='red',marker='x',zorder=5)
    ax.set(xlabel='Global experiment time (s)',ylabel='TDS',title='V4.6 pseudo-truth candidates (black=train, red=test)')
    ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(figs/'02_pseudotruth_candidates_and_reference.png',dpi=180); plt.close(fig)

    # 3. Raw temperature with its trailing mean and anomaly.
    c20=build_components(t,temp,train,-20,24)
    fig,axs=plt.subplots(2,1,figsize=(12,7),sharex=True)
    axs[0].plot(t,temp,lw=1.1,label='Raw-paired Temp_C')
    axs[0].plot(t,c20['temp_mean'],lw=2,label='Trailing 24 h mean (past-only)')
    axs[0].set_ylabel('Temperature (°C)'); axs[0].legend(); axs[0].grid(alpha=.25)
    axs[1].plot(t,c20['dtemp'],lw=1.1,label='Delta T = Temp - trailing mean')
    axs[1].axhline(0,color='black',lw=.8)
    axs[1].set(xlabel='Global experiment time (s)',ylabel='Temperature anomaly (°C)',title='Temperature deviation used by V4.6')
    axs[1].legend(); axs[1].grid(alpha=.25)
    fig.tight_layout(); fig.savefig(figs/'03_temperature_and_trailing_mean.png',dpi=180); plt.close(fig)

    # 4. Residuals for selected model comparison.
    fig,ax=plt.subplots(figsize=(12,5.2)); ax.axhline(0,color='black',lw=.8)
    for color,((name,beta),entry) in zip(colors,chosen.items()):
        ax.plot(t,entry['fit']['residual'],lw=1,alpha=.8,color=color,label=name.replace('_',' '))
    ax.set(xlabel='Global experiment time (s)',ylabel='Prediction − observed (TDS)',title='V4.6 in-sample residuals')
    ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(figs/'04_model_residuals.png',dpi=180); plt.close(fig)

    # 5. CV predicted vs observed for chosen variants.
    fig,ax=plt.subplots(figsize=(7,6.5))
    ax.scatter(y,chosen[('G1_exponential_baseline',0.0)]['cvpred'],s=14,alpha=.4,label='G1')
    ax.scatter(y,chosen[('G2_independent_thermal_offset',float(comp[comp.model=='G2_independent_thermal_offset'].sort_values('CV_RMSE').iloc[0].beta_TDS_per_C))]['cvpred'],s=14,alpha=.4,label='G2')
    ax.scatter(y,chosen[('G3_attenuated_thermal_response',float(comp[comp.model=='G3_attenuated_thermal_response'].sort_values('CV_RMSE').iloc[0].beta_TDS_per_C))]['cvpred'],s=14,alpha=.4,label='G3')
    lo=min(float(np.min(y)),float(np.nanmin([entry['cvpred'] for entry in chosen.values()]))); hi=max(float(np.max(y)),float(np.nanmax([entry['cvpred'] for entry in chosen.values()])))
    ax.plot([lo,hi],[lo,hi],'--',color='black',lw=1,label='Ideal y=x')
    ax.set(xlabel='Observed TDS_raw',ylabel='CV predicted TDS_raw',title='Time-block CV predictions vs observed')
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(figs/'05_cv_predicted_vs_observed.png',dpi=180); plt.close(fig)

    # 5b. Out-of-fold predictions across the complete Raw timeline.
    nested_csv=pd.read_csv(out/'nested_time_block_CV_predictions.csv')
    fig,ax=plt.subplots(figsize=(12,5.5))
    ax.scatter(t,y,s=10,alpha=.45,color='steelblue',label='Measured TDS_raw')
    for col,label,color in [
        ('G1_exponential_baseline_nested_CV','G1 nested CV','#d95f02'),
        ('G2_independent_thermal_offset_nested_CV','G2 nested CV','#1b9e77'),
        ('G3_attenuated_thermal_response_nested_CV','G3 nested CV','#7570b3')]:
        ax.plot(t,nested_csv[col],lw=1.5,label=label,color=color)
    ax.set(xlabel='Global experiment time (s)',ylabel='TDS',title='Out-of-fold predictions from nested time-block CV')
    ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(figs/'09_nested_CV_predictions_over_time.png',dpi=180); plt.close(fig)

    # 6. Effective thermal contribution G2 vs G3 at beta=-20.
    c20=build_components(t,temp,train,-20,24)
    fig,ax=plt.subplots(figsize=(12,5.2))
    for name,color in [('G2_independent_thermal_offset','#1b9e77'),('G3_attenuated_thermal_response','#7570b3')]:
        entry=caches[(-20.0,name)]
        ax.plot(t,entry['fit']['thermal_component_raw'],lw=1.5,color=color,label=name.replace('_',' '))
    ax.axhline(0,color='black',lw=.7); ax.set(xlabel='Global experiment time (s)',ylabel='Thermal contribution (TDS)',title='Thermal term reaching Raw: G2 vs G3 at β=-20')
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(figs/'06_thermal_component_g2_g3.png',dpi=180); plt.close(fig)

    # 7. CV RMSE vs beta.
    fig,ax=plt.subplots(figsize=(10,5.2))
    for name,color in zip(MODELS,['#d95f02','#1b9e77','#7570b3']):
        q=comp[comp.model==name].sort_values('beta_TDS_per_C')
        ax.plot(q.beta_TDS_per_C,q.CV_RMSE,marker='o',label=name.replace('_',' '),color=color)
    ax.set(xlabel='Temperature coefficient β (TDS/°C)',ylabel='Day-block CV RMSE',title='V4.6 CV performance across temperature coefficients')
    ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(figs/'07_cv_rmse_by_beta.png',dpi=180); plt.close(fig)

    # 8. Rolling-window sensitivity.
    wdf=pd.DataFrame(window_rows)
    fig,ax=plt.subplots(figsize=(9,5.2))
    for name,color in [('G2_independent_thermal_offset','#1b9e77'),('G3_attenuated_thermal_response','#7570b3')]:
        q=wdf[(wdf.model==name)&(wdf.beta_TDS_per_C==-20)].sort_values('window_hours')
        ax.plot(q.window_hours,q.CV_RMSE,marker='o',label=name.replace('_',' '),color=color)
    ax.set(xlabel='Trailing mean window (hours)',ylabel='Day-block CV RMSE',title='Moving-average window sensitivity (β=-20)')
    ax.set_xticks(WINDOWS_HOURS); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(figs/'08_window_sensitivity.png',dpi=180); plt.close(fig)

    # Model choice based on best CV beta, but preserve beta uncertainty separately.
    best_rows=[]
    for name in MODELS:
        q=comp[comp.model==name].sort_values('CV_RMSE')
        b=float(q.iloc[0].beta_TDS_per_C)
        best_rows.append({'model':name,'best_CV_beta':b,'best_CV_RMSE':float(q.iloc[0].CV_RMSE),
                          'best_CV_MAE':float(q.iloc[0].CV_MAE),'best_CV_R2':float(q.iloc[0].CV_R2),
                          'full_RMSE_at_best_CV_beta':float(q.iloc[0].full_RMSE),
                          'parameters_json':q.iloc[0].parameters_json})
    best_model_df=pd.DataFrame(best_rows); best_model_df.to_csv(out/'best_model_by_CV.csv',index=False)
    # Metrics summary for selected beta=-20 illustrative comparison.
    main_rows=[]
    for name in MODELS:
        beta=0.0 if name=='G1_exponential_baseline' else -20.0
        row=comp[(comp.model==name)&(comp.beta_TDS_per_C==beta)].iloc[0].to_dict()
        row['comparison_beta']=beta; main_rows.append(row)
    pd.DataFrame(main_rows).to_csv(out/'G1_G2_G3_primary_comparison.csv',index=False)

    summary={
        'raw_samples':len(raw),'true_samples':len(ref),'matched_sessions':len(matched),
        'training_sessions':len(train),'heldout_sessions':len(test),'heldout_session_ids':sorted(HOLDOUT_IDS),
        'raw_time_offset_s':OFFSET_S,'temperature_lag_hours':0,
        'temperature_deviation_definition':'Temp_C minus trailing time-based rolling mean using only current/past observations',
        'primary_rolling_window_hours':PRIMARY_WINDOW_HOURS,
        'temperature_deviation_p95_abs_C':float(np.quantile(np.abs(build_components(t,temp,train,0,24)['dtemp']),.95)),
        'outlier_candidates':int(flags.sum()),
        'best_pseudo_anchor_LOO_beta':float(best_anchor.beta_TDS_per_C),
        'best_pseudo_anchor_LOO_MAE':float(best_anchor.anchor_LOO_MAE),
        'best_heldout_true_beta':float(best_hold.beta_TDS_per_C),
        'best_heldout_true_MAE':float(best_hold.heldout_true_MAE_n3),
        'best_raw_CV_model':str(best_raw.model),'best_raw_CV_beta':float(best_raw.beta_TDS_per_C),
        'best_raw_CV_RMSE':float(best_raw.CV_RMSE),
        'models':MODELS,
        'nested_CV':nested_rows,
        'note':'Beta candidates and pseudo-truth are exploratory. The heldout True sample is only 3 sessions; Raw CV is conditional on the training-session pseudo-truth.'
    }
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')

    # Reports.
    comp_table=comp[(comp.beta_TDS_per_C.isin([0,-15,-20,-28.6]))][['beta_TDS_per_C','model','full_RMSE','full_R2','CV_RMSE','CV_R2','CV_RMSE_unflagged']].to_markdown(index=False,floatfmt='.3f')
    sens_table=pseudo_df[['beta_TDS_per_C','temperature_component_p95_abs_TDS','pseudo_min','pseudo_max','anchor_LOO_MAE','heldout_true_MAE_n3']].to_markdown(index=False,floatfmt='.3f')
    best_table=best_model_df.to_markdown(index=False,floatfmt='.3f')
    window_table=wdf.to_markdown(index=False,floatfmt='.3f')
    report=f'''# TDS Version 4.6 — Rolling-temperature deviation models

## Objective
Use the temperature series recorded alongside each Raw TDS sample to create a causal, time-varying temperature baseline, reconstruct continuous pseudo-True, and compare three forward models.

## Data and alignment
- Raw samples: {len(raw)}; True samples: {len(ref)}.
- Matched True sessions: {len(matched)}; training: {len(train)}; held out: {len(test)} (session IDs 4, 8, 12).
- Raw time offset: +{OFFSET_S:.0f} s, retained from V4.5 for pairing sparse True sessions; both TDS and Temp are shifted together. No extra temperature-only time lag is applied.
- The +42,604 s offset remains a prior alignment hypothesis and should be confirmed from logger metadata if available.

## Temperature baseline
- Primary mean: trailing 24-hour time-based rolling mean, using current and past temperatures only.
- `DeltaT(t) = Temp_C(t) - trailing_mean_24h(Temp_C)`.
- 95th percentile absolute temperature deviation: {summary['temperature_deviation_p95_abs_C']:.3f} °C.
- 12 h and 48 h windows are sensitivity checks.

## Pseudo-true construction
For each candidate beta:
1. At each training True session center, compute `S_i = median(TDS_true_i) - beta * DeltaT(t_i)`.
2. PCHIP-interpolate these de-tempered anchors to obtain `S_beta(t)`; outside anchor range, hold endpoint values constant.
3. Restore the continuous temperature component: `Y_pseudo(t) = S_beta(t) + beta * DeltaT(t)`.

The 3 held-out True sessions are not used as interpolation anchors.

## Model definitions
- **G1 — Exponential Baseline Model (EBM):** `Raw_hat = B0 + D(t)*S0(t)`, no explicit temperature term.
- **G2 — Independent Thermal Offset Model (ITOM):** `Raw_hat = B0 + D(t)*S_beta(t) + beta*DeltaT(t)`, the thermal deviation bypasses sensor-gain attenuation.
- **G3 — Attenuated Thermal Response Model (ATRM):** `Raw_hat = B0 + D(t)*(S_beta(t) + beta*DeltaT(t))`, the thermal deviation is attenuated by the same sensor gain.
- In every model, `D(t)=D_inf+(D0-D_inf)*exp(-t/tau_D)`.
- Robust soft-L1 fitting is used. All Raw points remain in the primary fit; local Hampel flags are reported for sensitivity only.

## Pseudo-truth temperature sensitivity
{sens_table}

LOO is calculated over 7 interior training sessions; held-out True metrics are based on 3 sessions only. These criteria can disagree and must not be treated as precise physical identification of beta.

## Forward-model performance
Selected coefficient scenarios:
{comp_table}

Best beta per model by Raw day-block CV (exploratory; beta selected from these same folds):
{best_table}

## Nested time-block CV (beta selected inside each outer training fold)
{pd.DataFrame(nested_rows).to_markdown(index=False,floatfmt='.3f')}

## Rolling-window sensitivity
{window_table}

## Key interpretation from V4.6
- Raw-only tuning suggests G2 with beta=+5 TDS/°C; nested outer CV gives RMSE **{nested_rows[1]['outer_CV_RMSE']:.3f}**, compared with **{nested_rows[0]['outer_CV_RMSE']:.3f}** for G1 and **{nested_rows[2]['outer_CV_RMSE']:.3f}** for G3.
- G2 selected beta values across outer folds are `{nested_rows[1]['selected_beta_by_outer_fold']}`; mostly +5, with 0 in two folds. This is more stable than selecting one beta on the full dataset, but the outer-fold sample is still only eight time blocks.
- The independent True-session check does **not** validate beta=+5: beta=+5 gives held-out True MAE **17.913**, versus **15.124** for beta=0; beta=-5 gives **12.168**. Thus the beta preferred by Raw prediction differs from the beta preferred by sparse True-session reconstruction.
- G3 selected beta=+30 on every outer fold, the upper edge of the tested grid. Its coefficient is therefore not identified by this search and its apparent optimum should not be interpreted as a measured thermal sensitivity.
- At beta=+5, G2's raw thermal term has p95 absolute amplitude about **4.805 TDS**. G3's best-beta (+30) thermal contribution after multiplication by D(t) is only about **1.208 TDS** p95 over the observed timeline.

## Interpretation
1. G1 is the temperature-free baseline. G2 allows temperature variation to affect Raw independently of sensor gain. G3 makes temperature-related variation part of the True-side signal subject to the same gain decay.
2. Compare G2 and G3 at matched beta values; do not compare a best-beta result with a different beta without noting that the coefficient was selected by CV.
3. If beta is nonzero, this means a temperature-associated signal is useful under the current reconstruction assumptions; it does not by itself prove direct thermal causation.
4. The moving mean is causal and uses only past/current Temp values, but its window is an analysis choice. Results are reported for 12/24/48 h.
5. The Raw time offset +42,604 s is inherited from V4.5. It aligns sparse True sessions under the previous temperature matching hypothesis; it is not independently verified clock metadata.
6. Three held-out True sessions are too few for a definitive coefficient estimate. Raw day-block CV is conditional on pseudo-True built from the nine training sessions.
7. Local outliers are not silently removed; robust loss is used and outlier-excluded metrics are also reported.

## Output files
- `G1_G2_G3_primary_comparison.csv`
- `model_comparison_all_betas.csv`
- `pseudo_truth_temperature_sensitivity.csv`
- `heldout_true_session_predictions.csv`
- `continuous_pseudo_truth_all_beta.csv`
- `continuous_raw_forward_predictions.csv`
- `rolling_window_sensitivity.csv`
- `day_block_cv_details.csv`
- `nested_time_block_CV_summary.csv`
- `nested_time_block_CV_predictions.csv`
- `figures/09_nested_CV_predictions_over_time.png`
- `figures/`
'''
    (out/'VERSION_4_6_REPORT.md').write_text(report,encoding='utf-8')
    jp=f'''# TDS Version 4.6 — 日本語まとめ

## 目的
Rawと同時記録された温度から過去24時間の移動平均を作り、`DeltaT = Temp_C - 過去24時間平均` を温度偏差として利用する。実測Trueの学習セッション中央値から `S_i = median(True_i) - beta*DeltaT(t_i)` を作り、PCHIP補間した基礎成分 `S_beta(t)` に連続温度成分 `beta*DeltaT(t)` を戻して擬似真値を構成する。

## 比較モデル
- G1（指数ベースラインモデル）：`Raw_hat = B0 + D(t)*S0(t)`
- G2（独立温度加算モデル）：`Raw_hat = B0 + D(t)*S_beta(t) + beta*DeltaT(t)`
- G3（減衰温度応答モデル）：`Raw_hat = B0 + D(t)*(S_beta(t) + beta*DeltaT(t))`

全モデルで `D(t)=D_inf+(D0-D_inf)*exp(-t/tau_D)`。RawとTempの時間軸は一緒に+42,604秒移動し、温度だけの追加時間ずれは0時間。

## 主な結果
{comp_table}

## 擬似真値の係数感度
{sens_table}

## ネスト型時間ブロックCV（係数選択と評価を分離）
{pd.DataFrame(nested_rows).to_markdown(index=False,floatfmt='.3f')}

## 移動平均窓の感度（12/24/48時間）
{window_table}

## ネスト型CVとTrue保留検証の食い違い
Raw予測のネスト型CVではG2の係数は各外側foldで {nested_rows[1]['selected_beta_by_outer_fold']} と選択され、外側CV RMSEは {nested_rows[1]['outer_CV_RMSE']:.3f} だった。一方、実測Trueの保留3セッションでは beta=+5 のMAEは17.913で、beta=0の15.124より悪く、beta=-5の12.168が最良だった。したがって、Raw予測の改善は温度係数の物理的妥当性やTrue再構成の改善を証明しない。G3はbeta=+30（探索範囲上限）が全foldで選ばれ、係数が探索範囲内で特定できていない。

## 注意点
- 温度偏差は未来の温度を使わない過去24時間の移動平均から算出。
- 学習用Trueは9セッション、独立テストTrueは3セッション（ID 4, 8, 12）。
- 温度係数betaは探索パラメータであり、物理定数として確定していない。
- Rawの時間オフセット+42,604秒はV4.5から引き継いだ仮説であり、ロガー記録での確認が望ましい。
- Rawの時間ブロックCVは、学習用Trueから構築した擬似真値に条件づけられた評価であり、独立True検証とは異なる。
'''
    (out/'VERSION_4_6_SUMMARY_JP.md').write_text(jp,encoding='utf-8')
    (out/'RUN_ME.md').write_text('''# Run TDS Version 4.6\n\n```bash\nconda create -n tds-v46 python=3.12 -y\nconda activate tds-v46\npip install numpy pandas scipy matplotlib tabulate\npython tds_v46_analysis.py --raw cela_data.csv --true cela_true_data.csv --out outputs\n```\n\nThe primary temperature baseline is the trailing 24-hour rolling mean; 12 h and 48 h are sensitivity checks.\n''',encoding='utf-8')
    if Path(args.raw).resolve() != (out/'cela_data.csv').resolve(): shutil.copy2(args.raw,out/'cela_data.csv')
    if Path(args.true).resolve() != (out/'cela_true_data.csv').resolve(): shutil.copy2(args.true,out/'cela_true_data.csv')
    if Path(__file__).resolve() != (out/'tds_v46_analysis.py').resolve(): shutil.copy2(Path(__file__),out/'tds_v46_analysis.py')
    zpath=Path('/mnt/data/tds_v46_analysis_package.zip')
    if zpath.exists(): zpath.unlink()
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.is_file(): z.write(p,Path('tds_v46_analysis')/p.relative_to(out))
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print('\nPRIMARY COMPARISON')
    print(pd.DataFrame(main_rows)[['model','comparison_beta','full_RMSE','full_R2','CV_RMSE','CV_R2']].to_string(index=False))
    print('\nBEST BETA BY MODEL')
    print(best_model_df.to_string(index=False))
    print('\nPSEUDO SENSITIVITY')
    print(pseudo_df.to_string(index=False))
    print('\nWINDOW SENSITIVITY')
    print(wdf.to_string(index=False))
    print('PACKAGE',zpath)

if __name__=='__main__': main()
