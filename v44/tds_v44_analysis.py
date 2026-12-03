#!/usr/bin/env python3
"""TDS Version 4.4: global timestamp sensitivity, temperature-aware pseudo-truth,
M1/M2 forward-model comparison, independent-session and blocked-time evaluation.

M1: Raw_hat = B0 + D(t) * (S(t) + W_T(t))
M2: Raw_hat = B0 + D(t) * S(t) + W_T(t)
D(t) = D_inf + (D0-D_inf)*exp(-t/tau_D)

The Raw TDS and Raw temperature series are shifted TOGETHER by one candidate
whole-dataset offset. No separate temperature lag is applied. Primary offset is
+42,604 s is the sign-consistent primary mapping; +7,396 s, +25,000 s, and +25,774.453 s are comparators.
Pseudo-truth temperature coefficients are exploratory scenarios, not measured
physical constants. The 9/3 reference-session split is maintained.
"""
from __future__ import annotations
import argparse, json, math, zipfile, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

OFFSETS = {
    7396.0: 'user-proposed arithmetic: 25,000 s minus 4.89 h (opposite sign to prior query shift)',
    25000.0: 'legacy approximate warm-up offset',
    25774.453: 'endpoint-alignment sensitivity comparator',
    42604.0: 'sign-consistent whole-series shift equivalent to prior T_raw(t - 4.89 h) query',
}
K_VALUES = (0.0, -10.0, -15.0, -20.0, -28.6)
HOLDOUT_SESSION_IDS = {4, 8, 12}  # fixed actual reference sessions across all time offsets
SESSION_GAP_S = 30.0
MIN_END_MARGIN_S = 300.0
ROBUST_F_SCALE = 3.0
PRIMARY_OFFSET = 42604.0  # sign-consistent mapping of prior T_raw(t - 4.89 h) query


def metrics(y, pred):
    y=np.asarray(y,float); pred=np.asarray(pred,float); e=pred-y
    sse=float(np.sum(e**2)); sst=float(np.sum((y-y.mean())**2)) if len(y)>1 else np.nan
    ae=np.abs(e); den=np.abs(y)+np.abs(pred)
    return {'n':int(len(y)), 'MAE':float(ae.mean()), 'MSE':float(np.mean(e**2)),
            'RMSE':float(np.sqrt(np.mean(e**2))), 'R2':float(1-sse/sst) if sst>0 else np.nan,
            'MAPE_pct':float(np.mean(ae/np.maximum(np.abs(y),1e-9))*100),
            'sMAPE_pct':float(np.mean(2*ae/np.maximum(den,1e-9))*100),
            'bias_pred_minus_obs':float(np.mean(e)), 'max_abs_error':float(np.max(ae))}


def sessions_from_reference(ref):
    z=ref.sort_values('Total_Time_s').reset_index(drop=True)
    tt=z.Total_Time_s.to_numpy(float)
    starts=np.r_[0,np.where(np.diff(tt)>SESSION_GAP_S)[0]+1]
    ends=np.r_[starts[1:],len(z)]
    ans=[]
    for sid,(a,b) in enumerate(zip(starts,ends),1):
        q=z.iloc[a:b]; yy=q.TDS_Raw.to_numpy(float); temp=q.Temp_C.to_numpy(float); med=float(np.median(yy))
        ans.append({'session_id':sid,'start_s':float(q.Total_Time_s.min()),'end_s':float(q.Total_Time_s.max()),
                    'center_s':float(q.Total_Time_s.mean()),'n':len(q),'tds_median':med,
                    'tds_mean':float(yy.mean()),'tds_MAD':float(np.median(np.abs(yy-med))),
                    'tds_min':float(yy.min()),'tds_max':float(yy.max()),
                    'temp_median_C':float(np.median(temp)),'temp_mean_C':float(temp.mean())})
    return ans


def daily_temp_periodic(t, temp):
    """Linear temp trend + 24h and 12h harmonics; return periodic part in °C."""
    x=(t-np.median(t))/86400.0
    cols=[np.ones_like(x),x]
    for h in (1,2):
        a=2*np.pi*h*t/86400.0; cols += [np.sin(a),np.cos(a)]
    X=np.column_stack(cols); coef=np.linalg.lstsq(X,temp,rcond=None)[0]
    periodic=X[:,2:]@coef[2:]
    periodic-=np.median(periodic)
    return periodic,coef,float(np.quantile(np.abs(periodic),.95))


def interp_pchip(x,y,xq):
    order=np.argsort(x); x=np.asarray(x,float)[order]; y=np.asarray(y,float)[order]
    return PchipInterpolator(x,y,extrapolate=False)(xq)


def build_pseudo(t, periodic_temp, train_sessions, k):
    centers=np.array([s['center_s'] for s in train_sessions],float)
    vals=np.array([s['tds_median'] for s in train_sessions],float)
    w=k*periodic_temp
    w_anchor=k*np.interp(centers,t,periodic_temp)
    s_anchor=vals-w_anchor
    s_base=interp_pchip(centers,s_anchor,np.clip(t,centers[0],centers[-1]))
    return np.asarray(s_base+w,float),np.asarray(s_base,float),np.asarray(w,float),s_anchor


def pseudo_loo(train_sessions,t,periodic_temp,k):
    centers=np.array([s['center_s'] for s in train_sessions],float)
    vals=np.array([s['tds_median'] for s in train_sessions],float)
    w_anchor=k*np.interp(centers,t,periodic_temp)
    errs=[]
    # Interior-only LOO avoids unsupported extrapolation at the two endpoints.
    for i in range(1,len(train_sessions)-1):
        keep=np.arange(len(train_sessions))!=i
        baseline=interp_pchip(centers[keep],vals[keep]-w_anchor[keep],np.array([centers[i]]))[0]
        pred=float(baseline+w_anchor[i]); errs.append(pred-vals[i])
    e=np.asarray(errs,float)
    ae=np.abs(e)
    return {'LOO_n':len(e),'LOO_MAE':float(ae.mean()),'LOO_RMSE':float(np.sqrt(np.mean(e**2))),
            'LOO_MAE_SE':float(np.std(ae,ddof=1)/np.sqrt(len(ae))) if len(ae)>1 else np.nan,
            'LOO_bias':float(e.mean())}


def hampel_flags(y, window=11):
    s=pd.Series(np.asarray(y,float))
    med=s.rolling(window,center=True,min_periods=5).median()
    dev=(s-med).abs(); mad=dev.rolling(window,center=True,min_periods=5).median()
    sig=1.4826*mad.to_numpy()
    return np.abs(np.asarray(y)-med.to_numpy())>np.maximum(7.0,5*np.nan_to_num(sig,nan=0.0))


def pred_model(model,p,t_days,S,W):
    B0,Dinf,D0,tau=p
    D=Dinf+(D0-Dinf)*np.exp(-t_days/tau)
    if model=='M1': yhat=B0+D*(S+W)
    elif model=='M2': yhat=B0+D*S+W
    else: raise ValueError(model)
    return yhat,D


def fit_model(model,t_days,S,W,y,mask=None):
    if mask is None: mask=np.ones(len(y),bool)
    x0=np.array([20.0,0.0,0.8,0.4]); lo=np.array([-150.0,0.0,0.0,0.025]); hi=np.array([150.0,2.0,3.0,30.0])
    def residual(p): return pred_model(model,p,t_days[mask],S[mask],W[mask])[0]-y[mask]
    fit=least_squares(residual,x0,bounds=(lo,hi),loss='soft_l1',f_scale=ROBUST_F_SCALE,max_nfev=100000,x_scale='jac')
    yp,D=pred_model(model,fit.x,t_days,S,W)
    pars={'B0':float(fit.x[0]),'D_inf':float(fit.x[1]),'D0_t0':float(fit.x[2]),'tau_days':float(fit.x[3]),
          'optimizer_success':bool(fit.success)}
    return {'params':pars,'pred':yp,'D':D,'residual':yp-y,'metrics':metrics(y[mask],yp[mask]),'vector':fit.x}


def day_cv(model,t_days,S,W,y):
    day=np.floor(t_days).astype(int); pcv=np.full(len(y),np.nan); rows=[]
    for d in np.unique(day):
        te=day==d; tr=~te
        if te.sum()<25 or tr.sum()<300: continue
        f=fit_model(model,t_days,S,W,y,tr); pcv[te]=f['pred'][te]
        rows.append({'day_block':int(d),**metrics(y[te],pcv[te])})
    ok=np.isfinite(pcv); return pcv,metrics(y[ok],pcv[ok]),rows


def evaluate_offset(offset, raw, sessions, outdir):
    df=raw.copy(); df['Global_Time_s']=df.Time_total.astype(float)+offset
    df=df.sort_values('Global_Time_s').reset_index(drop=True)
    t=df.Global_Time_s.to_numpy(float); td=t/86400; y=df.TDS_Raw.to_numpy(float); temp=df.Temp_C.to_numpy(float)
    matched=[s.copy() for s in sessions if t[0]<=s['center_s']<=t[-1]-MIN_END_MARGIN_S]
    for pos,s in enumerate(matched,1):
        s['matched_position']=pos
        s['split']='test' if s['session_id'] in HOLDOUT_SESSION_IDS else 'train'
    train=[s for s in matched if s['split']=='train']; test=[s for s in matched if s['split']=='test']
    if len(train)<6 or len(test)<2: raise RuntimeError(f'Offset {offset}: inadequate sessions train={len(train)}, test={len(test)}')
    periodic,coef,temp_p95=daily_temp_periodic(t,temp)
    records=[]; objects={}; pseudo_rows=[]; held_rows=[]
    for k in K_VALUES:
        Y,S,W,s_anchor=build_pseudo(t,periodic,train,k)
        loo=pseudo_loo(train,t,periodic,k)
        for model in ('M1','M2'):
            f=fit_model(model,td,S,W,y)
            pcv,cm,folds=day_cv(model,td,S,W,y)
            # session-level pseudo predictions use train anchors only; holdout true medians untouched
            hp=[]
            for s in test:
                center=s['center_s']; base=float(interp_pchip([x['center_s'] for x in train],s_anchor,np.array([center]))[0])
                wave=float(k*np.interp(center,t,periodic)); ps=base+wave
                hp.append(ps-s['tds_median'])
                held_rows.append({'offset_s':offset,'k_TDS_per_C':k,'model':model,'session_id':s['session_id'],
                                  'matched_position':s['matched_position'],'reference_TDS_median':s['tds_median'],
                                  'pseudo_TDS_prediction':ps,'pseudo_error_pred_minus_true':ps-s['tds_median'],
                                  'reference_Temp_C':s['temp_median_C'],
                                  'raw_Temp_same_global_time_C':float(np.interp(center,t,temp))})
            hmae=float(np.mean(np.abs(hp))); hrmse=float(np.sqrt(np.mean(np.square(hp))))
            records.append({'offset_s':offset,'offset_description':OFFSETS[offset],'k_TDS_per_C':k,
                            'wave_p95_abs_C':temp_p95,'pseudo_wave_p95_abs_TDS':abs(k)*temp_p95,
                            'pseudo_min':float(Y.min()),'pseudo_max':float(Y.max()),'pseudo_median':float(np.median(Y)),
                            **loo,'heldout_pseudo_MAE_n3':hmae,'heldout_pseudo_RMSE_n3':hrmse,
                            'model':model,'full_fit_MAE':f['metrics']['MAE'],'full_fit_RMSE':f['metrics']['RMSE'],
                            'full_fit_R2':f['metrics']['R2'],'CV_MAE':cm['MAE'],'CV_RMSE':cm['RMSE'],'CV_R2':cm['R2'],
                            **{f'param_{a}':b for a,b in f['params'].items() if a!='optimizer_success'}})
            objects[(k,model)]={'Y':Y,'S':S,'W':W,'fit':f,'cv_pred':pcv,'cv_metrics':cm,'folds':folds,
                                'train':train,'test':test,'sessions':matched,'periodic':periodic,'temp':temp,'t':t,'td':td,'raw':y,
                                's_anchor':s_anchor,'temp_p95':temp_p95}
    return df,pd.DataFrame(records),pd.DataFrame(held_rows),objects


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--raw',default='cela_data.csv'); ap.add_argument('--true',default='cela_true_data.csv'); ap.add_argument('--out',default='outputs'); args=ap.parse_args()
    out=Path(args.out); figs=out/'figures'; figs.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(args.raw).dropna(subset=['Time_total','Temp_C','TDS_Raw']).copy()
    true=pd.read_csv(args.true).dropna(subset=['Total_Time_s','Temp_C','TDS_Raw']).copy()
    sessions=sessions_from_reference(true)
    all_comp=[]; all_held=[]; all_objects={}; aligned_frames={}
    for offset in OFFSETS:
        df,comp,held,objs=evaluate_offset(offset,raw,sessions,out)
        all_comp.append(comp); all_held.append(held); all_objects[offset]=objs; aligned_frames[offset]=df
    comp=pd.concat(all_comp,ignore_index=True); comp.to_csv(out/'offset_k_model_comparison.csv',index=False)
    held=pd.concat(all_held,ignore_index=True); held.to_csv(out/'heldout_pseudo_truth_predictions.csv',index=False)
    # Time alignment diagnostics per matched reference session, all candidate offsets.
    align_rows=[]
    for off,objs in all_objects.items():
        one=objs[(K_VALUES[0],'M1')]
        for s in one['sessions']:
            rawtemp=float(np.interp(s['center_s'],one['t'],one['temp']))
            align_rows.append({'offset_s':off,'session_id':s['session_id'],'split':s['split'],
                               'true_temp_median_C':s['temp_median_C'],'raw_temp_same_global_time_C':rawtemp,
                               'temp_error_raw_minus_true_C':rawtemp-s['temp_median_C']})
    align=pd.DataFrame(align_rows); align.to_csv(out/'temperature_alignment_by_offset.csv',index=False)
    # Model and k are selected without access to held-out TDS: minimum train LOO, then 1SE prefers smaller |k|.
    primary=all_objects[PRIMARY_OFFSET]
    krows=comp[(comp.offset_s==PRIMARY_OFFSET)&(comp.model=='M1')].drop_duplicates('k_TDS_per_C').copy()
    best=krows.loc[krows.LOO_MAE.idxmin()]
    threshold=float(best.LOO_MAE+best.LOO_MAE_SE)
    eligible=krows[krows.LOO_MAE<=threshold].copy(); eligible['abs_k']=eligible.k_TDS_per_C.abs()
    # Keep both: the minimum-LOO coefficient is the exploratory temperature-wave candidate;
    # k=0 remains the conservative baseline because the 1-SE set also includes it.
    selected_k=float(best.k_TDS_per_C)
    modelrows=comp[(comp.offset_s==PRIMARY_OFFSET)&(comp.k_TDS_per_C==selected_k)].copy().sort_values('CV_RMSE')
    bestm=modelrows.iloc[0]
    selected_model=str(modelrows.iloc[0].model)
    chosen=primary[(selected_k,selected_model)]
    # Make per-model performance metrics including outlier-robust diagnostics.
    flags=pd.Series(chosen['raw']).rolling(11,center=True,min_periods=5).median().to_numpy()
    resid=np.abs(chosen['raw']-flags); mad=pd.Series(resid).rolling(11,center=True,min_periods=5).median().to_numpy()
    outflags=np.abs(chosen['raw']-flags)>np.maximum(7,5*1.4826*np.nan_to_num(mad,nan=0))
    final_rows=[]
    for mod in ('M1','M2'):
        f=primary[(selected_k,mod)]['fit']; pcv=primary[(selected_k,mod)]['cv_pred']; raw_y=chosen['raw']
        valid=np.isfinite(pcv)
        final_rows.append({'model':mod,'offset_s':PRIMARY_OFFSET,'k_TDS_per_C':selected_k,
                           'full_fit':json.dumps(f['metrics']),'time_block_CV':json.dumps(metrics(raw_y[valid],pcv[valid])),
                           'full_fit_RMSE_excl_flagged':metrics(raw_y[~outflags],f['pred'][~outflags])['RMSE'],
                           'CV_RMSE_excl_flagged':metrics(raw_y[valid & ~outflags],pcv[valid & ~outflags])['RMSE']})
    pd.DataFrame(final_rows).to_csv(out/'selected_k_M1_M2_final_metrics.csv',index=False)
    # Output selected curve and comparison overlay at primary offset and selected k.
    tt=chosen['t']; td=chosen['td']; yy=chosen['raw']; Y=chosen['Y']; S=chosen['S']; W=chosen['W']; temp=chosen['temp']; periodic=chosen['periodic']
    series=pd.DataFrame({'Global_Time_s':tt,'Global_Time_days':td,'TDS_Raw_measured':yy,'Temp_C_raw':temp,
                         'Temp_periodic_component_C':periodic,'TDS_pseudo_selected':Y,'S_nonwave_component':S,'W_temperature_component':W})
    for mod in ('M1','M2'):
        obj=primary[(selected_k,mod)]
        series[f'{mod}_prediction_in_sample']=obj['fit']['pred']
        series[f'{mod}_prediction_day_CV']=obj['cv_pred']
        series[f'{mod}_residual_in_sample']=obj['fit']['residual']
        series[f'{mod}_gain_D']=obj['fit']['D']
    series['candidate_local_outlier']=outflags
    series.to_csv(out/'continuous_predictions_selected_k.csv',index=False)
    # Save all pseudo curves for primary offset.
    ps=pd.DataFrame({'Global_Time_s':tt,'Global_Time_days':td,'Temp_C_raw':temp,'Temp_periodic_component_C':periodic})
    for k in K_VALUES:
        o=primary[(k,'M1')]; ps[f'Pseudo_truth_k_{k:g}']=o['Y']; ps[f'W_T_k_{k:g}']=o['W']; ps[f'S_k_{k:g}']=o['S']
    ps.to_csv(out/'continuous_pseudotruth_all_k.csv',index=False)
    # Pointwise prediction errors
    for mod in ('M1','M2'):
        obj=primary[(selected_k,mod)]; pred=obj['fit']['pred']; pcv=obj['cv_pred']
        series[f'{mod}_signed_percent_error_CV_pct']=(pcv-yy)/np.maximum(np.abs(yy),1e-9)*100
    series.to_csv(out/'continuous_predictions_selected_k.csv',index=False)
    # Figures
    def save(fig,name): fig.tight_layout(); fig.savefig(figs/name,dpi=180); plt.close(fig)
    # 1 Raw scatter with true-derived equations, M1/M2.
    fig,ax=plt.subplots(figsize=(13,5.8)); hours=tt/3600
    ax.scatter(hours,yy,s=12,alpha=.55,label='Measured TDS_raw',color='#334155')
    # k=0 is the conservative baseline; selected_k is the training-LOO-best wave candidate.
    base0=primary[(0.0,'M1')]
    ax.plot(hours,base0['fit']['pred'],lw=1.4,ls=':',color='black',label='M1 baseline (k=0)')
    for mod,color in [('M1','#D55E00'),('M2','#0072B2')]:
        obj=primary[(selected_k,mod)]
        ax.plot(hours,obj['fit']['pred'],lw=2,label=f'{mod} forward equation (k={selected_k:g})',color=color)
        ax.plot(hours,obj['cv_pred'],lw=1,ls='--',alpha=.8,label=f'{mod} day-block CV',color=color)
    ax.set(xlabel='Global elapsed time (hours)',ylabel='TDS',title='Measured TDS_raw vs true-derived forward-model predictions (+42,604 s)')
    ax.grid(alpha=.25); ax.legend(ncol=2,fontsize=8); save(fig,'01_raw_scatter_true_derived_equations.png')
    # 2 pseudo truth and observed sessions.
    fig,ax=plt.subplots(figsize=(12,5.8))
    for k in (0,-15,-20,-28.6): ax.plot(hours,primary[(k,'M1')]['Y'],lw=1.5,label=f'Pseudo-truth k={k:g}')
    tr=chosen['train']; te=chosen['test']
    for s in tr: ax.scatter(s['center_s']/3600,s['tds_median'],s=35,c='black',marker='o',label='Train true median' if s['matched_position']==1 else None,zorder=4)
    for s in te: ax.scatter(s['center_s']/3600,s['tds_median'],s=55,c='#CC3311',marker='x',label='Held-out true median' if s['matched_position']==3 else None,zorder=5)
    ax.set(xlabel='Global elapsed time (hours)',ylabel='TDS',title='Temperature-aware pseudo-truth candidates (+42,604 s)'); ax.grid(alpha=.25); ax.legend(ncol=2,fontsize=8); save(fig,'02_pseudotruth_and_true_sessions.png')
    # 3 residuals.
    fig,ax=plt.subplots(figsize=(13,4.8)); ax.axhline(0,color='black',lw=.8)
    for mod,color in [('M1','#D55E00'),('M2','#0072B2')]: ax.plot(hours,primary[(selected_k,mod)]['fit']['residual'],'.',ms=3,alpha=.5,label=mod,color=color)
    ax.set(xlabel='Global elapsed time (hours)',ylabel='Prediction − observed TDS',title='In-sample residuals (+42,604 s)'); ax.grid(alpha=.25); ax.legend(); save(fig,'03_residuals_M1_M2.png')
    # 4 CV scatter.
    fig,axs=plt.subplots(1,2,figsize=(11,5))
    for ax,mod,color in zip(axs,['M1','M2'],['#D55E00','#0072B2']):
        pcv=primary[(selected_k,mod)]['cv_pred']; ok=np.isfinite(pcv)
        ax.scatter(yy[ok],pcv[ok],s=12,alpha=.55,color=color)
        lo=min(yy[ok].min(),pcv[ok].min()); hi=max(yy[ok].max(),pcv[ok].max()); ax.plot([lo,hi],[lo,hi],'--',color='black')
        ax.set(xlabel='Observed Raw',ylabel='CV predicted Raw',title=f'{mod}: CV R²={metrics(yy[ok],pcv[ok])["R2"]:.3f}'); ax.grid(alpha=.25)
    save(fig,'04_CV_predicted_vs_observed_M1_M2.png')
    # 5 time-offset temperature and waveform comparison.
    fig,ax=plt.subplots(figsize=(11,5))
    for off,color in [(7396.0,'#D55E00'),(25000.0,'#0072B2'),(25774.453,'#009E73'),(42604.0,'#CC79A7')]:
        obj=all_objects[off][(selected_k,'M1')]
        ax.plot(obj['t']/3600,obj['periodic'],label=f'{off:g} s',alpha=.85,color=color)
    ax.set(xlabel='Global elapsed time (hours)',ylabel='Periodic temperature component (°C)',title='Whole-dataset time-offset effect on temperature phase'); ax.grid(alpha=.25); ax.legend(); save(fig,'05_time_offset_temperature_phase.png')
    # 6 gain and attenuated wave.
    fig,ax=plt.subplots(figsize=(10,5)); obj=primary[(selected_k,selected_model)]
    amp_in=np.abs(obj['fit']['D']*obj['W']); ax.plot(hours,obj['fit']['D'],label='Sensor gain D(t)'); ax.set_ylabel('Gain D(t)'); ax.set_xlabel('Global elapsed time (hours)'); ax.grid(alpha=.25)
    ax2=ax.twinx(); ax2.plot(hours,amp_in,ls='--',color='#0072B2',label='Attenuated wave |D(t)W_T(t)|'); ax2.set_ylabel('Temperature-wave contribution (TDS)')
    h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels(); ax.legend(h1+h2,l1+l2); ax.set_title(f'{selected_model}: gain decay and attenuated true-temperature wave'); save(fig,'06_gain_and_temperature_wave_attenuation.png')
    # 7 offset summary metrics.
    off_rows=[]
    for off in OFFSETS:
        q=comp[comp.offset_s==off]
        # summarize temperature correspondence and best training LOO coefficient
        oo=all_objects[off][(0.0,'M1')]; sess=oo['sessions']; trn=oo['train']; tst=oo['test']
        terr=[np.interp(s['center_s'],oo['t'],oo['temp'])-s['temp_median_C'] for s in sess]
        off_rows.append({'offset_s':off,'description':OFFSETS[off],'matched_sessions':len(sess),'train_sessions':len(trn),'test_sessions':len(tst),
                         'temperature_same_time_MAE_C':float(np.mean(np.abs(terr))),
                         'temperature_same_time_train_MAE_C':float(np.mean([abs(np.interp(s['center_s'],oo['t'],oo['temp'])-s['temp_median_C']) for s in trn])),
                         'temperature_same_time_test_MAE_C':float(np.mean([abs(np.interp(s['center_s'],oo['t'],oo['temp'])-s['temp_median_C']) for s in tst]))})
    off_df=pd.DataFrame(off_rows); off_df.to_csv(out/'time_offset_comparison.csv',index=False)
    # Metrics at selected k, all offsets and both models
    selected_metrics=comp[comp.k_TDS_per_C==selected_k][['offset_s','model','pseudo_wave_p95_abs_TDS','full_fit_MAE','full_fit_RMSE','full_fit_R2','CV_MAE','CV_RMSE','CV_R2','LOO_MAE','heldout_pseudo_MAE_n3']]
    selected_metrics.to_csv(out/'offset_model_metrics_selected_k.csv',index=False)
    # Summary and report
    report=[]
    report.append('# TDS Version 4.4 — time alignment and temperature-wave forward models\n')
    report.append('## Primary assumptions\n')
    report.append('- Primary whole-Raw time offset: **+42,604 s**; this is the sign-consistent whole-series equivalent of the earlier `T_raw(t - 4.89 h)` query when the prior +25,000 s coordinate is converted. The user-proposed +7,396 s is retained as an opposite-sign comparator. The same offset is applied to Raw TDS and Raw temperature; no separate temperature lag.\n')
    report.append('- Other offsets: +25,000 s; +25,774.453 s (common-endpoint assumption); +42,604 s (sign-consistent whole-series equivalent to the earlier `T_raw(t - 4.89 h)` query).\n')
    report.append('- Temperature component: Raw temperature trend removed; first 24 h and second 12 h harmonics retained.\n')
    report.append('- Pseudo-truth coefficient scenarios: '+', '.join(map(str,K_VALUES))+' TDS/°C. Values are exploratory, not independently measured.\n')
    report.append('- Actual reference sessions 4, 8, and 12 are held out at every offset; all other overlapping sessions are training. This keeps the test cases identical when the offset changes.\n')
    report.append('## Offset comparison\n')
    report.append(off_df.to_markdown(index=False,floatfmt='.3f'))
    report.append('\n## Pseudo-truth and M1/M2 model comparison\n')
    report.append(comp[(comp.offset_s==PRIMARY_OFFSET)][['k_TDS_per_C','pseudo_wave_p95_abs_TDS','model','LOO_MAE','heldout_pseudo_MAE_n3','full_fit_RMSE','full_fit_R2','CV_RMSE','CV_R2']].to_markdown(index=False,floatfmt='.3f'))
    report.append('\n## Selected coefficient (training-only rule)\n')
    report.append(f'- Best training LOO MAE coefficient: k={best.k_TDS_per_C:g}, MAE={best.LOO_MAE:.3f}.\n')
    report.append(f'- Minimum training LOO MAE coefficient: **k={selected_k:g}** (exploratory wave candidate). The one-SE threshold is {threshold:.3f}; k=0 is also inside that uncertainty band and remains the conservative baseline.\n')
    report.append('- This coefficient is selected without using held-out reference TDS values.\n')
    report.append('\n## M1/M2 metrics at selected k and primary offset\n')
    report.append(pd.DataFrame(final_rows).to_markdown(index=False))
    report.append('\n## Selected model parameters\n')
    report.append(json.dumps(chosen['fit']['params'],indent=2,ensure_ascii=False))
    report.append('\n## Figures\n')
    for fn in sorted(p.name for p in figs.glob('*.png')): report.append(f'- `{fn}`\n')
    report.append('\n## Interpretation limits\n')
    report.append('1. +7,396 s is the literal arithmetic requested earlier, but it moves the whole Raw series in the opposite direction from the previous `T_raw(t - 4.89 h)` temperature query. +42,604 s is the sign-consistent equivalent under the same coordinate convention. Neither is established by logger metadata.\n')
    report.append('2. The +25,774.453 s option assumes common final timestamps. It is a comparator, not necessarily the true clock offset.\n')
    report.append('3. Pseudo-truth is generated from sparse reference-session medians and a Raw-temperature harmonic. Generated points do not add independent ground-truth observations.\n')
    report.append('4. M1/M2 Raw metrics are conditional on the pseudo-truth construction. Raw CV tests time-block prediction, not independent physical truth accuracy.\n')
    report.append('5. Session holdout metrics assess pseudo-truth interpolation against measured reference medians; only 3 sessions are available.\n')
    report.append('6. The actual held-out reference session IDs are fixed at 4, 8, and 12 across offsets; the training session set can differ at the boundaries because the Raw coverage shifts.\n')
    report.append('7. A good forward fit does not prove an accurate inverse TDS calibration or prove biofouling as the unique cause.\n')
    (out/'VERSION_4_4_REPORT.md').write_text('\n'.join(report),encoding='utf-8')
    # tables for all data
    pd.DataFrame(final_rows).to_csv(out/'M1_M2_metrics_selected_k.csv',index=False)
    # save source + aligned raw metadata
    dfmain=aligned_frames[PRIMARY_OFFSET]; dfmain.to_csv(out/'raw_data_primary_offset.csv',index=False)
    summary={'primary_offset_s':PRIMARY_OFFSET,'offsets_compared':list(OFFSETS.keys()),'selected_k_TDS_per_C':selected_k,
             'selected_model_by_CV_simple_tie_rule':selected_model,'n_matched_sessions':len(chosen['sessions']),
             'n_train_sessions':len(chosen['train']),'n_test_sessions':len(chosen['test']),
             'selected_model_params':chosen['fit']['params'],'primary_k_rows':comp[comp.offset_s==PRIMARY_OFFSET].to_dict(orient='records'),
             'offset_comparison':off_rows}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    shutil.copy2(args.raw,out/'cela_data.csv'); shutil.copy2(args.true,out/'cela_true_data.csv'); shutil.copy2(Path(__file__),out/'tds_v44_analysis.py')
    zpath=out.parent/'tds_v44_analysis_package.zip'
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.is_file(): z.write(p,Path('tds_v44_analysis')/p.relative_to(out))
    print('selected k',selected_k,'model',selected_model)
    print(off_df.to_string(index=False))
    print(comp[comp.offset_s==PRIMARY_OFFSET][['k_TDS_per_C','model','LOO_MAE','heldout_pseudo_MAE_n3','full_fit_RMSE','CV_RMSE','CV_R2']].to_string(index=False))
    print('PACKAGE',zpath)

if __name__=='__main__': main()
