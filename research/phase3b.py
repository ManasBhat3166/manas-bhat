"""Contextual research screening; run from project root as research.phase3b."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from pvlib.solarposition import get_solarposition
from weather_qc.clock_refinement import refine_clock_correction
from weather_qc.sensor_checks import SENSORS


def distance(a,b):
    p,q=np.radians([a[0],b[0]]); dl=np.radians(b[1]-a[1])
    return 6371*2*np.arcsin(np.sqrt(np.clip(np.sin((q-p)/2)**2+np.cos(p)*np.cos(q)*np.sin(dl/2)**2,0,1)))


def daily(x, how='median', coverage=.75):
    r=x.resample('1D'); n=r.size(); v=getattr(r,how)()
    return v.where((n>0)&(r.count()>=coverage*n))


def main():
    p=argparse.ArgumentParser(); p.add_argument('pack',type=Path); p.add_argument('--phase2',type=Path,default=Path('outputs/phase2')); p.add_argument('--stage-a',type=Path,default=Path('research/local_outputs/phase3')); p.add_argument('--out',type=Path,default=Path('research/local_outputs/phase3b')); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    meta=pd.read_csv(a.pack/'stations.csv',dtype={'station_id':str}).set_index('station_id'); gps=pd.read_csv(a.phase2/'gps_summary.csv',dtype={'station_id':str}).set_index('station_id'); clocks=pd.read_csv(a.phase2/'clock_candidates.csv',dtype={'station_id':str}); flags=pd.read_csv(a.stage_a/'sensor_candidates.csv',dtype={'station_id':str}); audit=pd.read_csv(a.stage_a/'timeline_audit.csv',dtype={'station_id':str}).set_index('station_id')
    frames={}; clean={}; loc={}; elev={}; solar={}; notes=[]; results=[]; peers_log=[]; metrics=[]
    def emit(s,c,issue,start,end,evidence):
        results.append(dict(station_id=s,channel=c,start_utc=start,end_utc=end,issue=issue,evidence=evidence))
    for s,m in meta.iterrows():
        if s not in audit.index or audit.loc[s,'status']!='ready': notes.append(f'{s}: skipped unresolved timeline'); continue
        d=pd.read_csv(a.pack/'data'/f'{s}.csv'); d.timestamp_utc=pd.to_datetime(d.timestamp_utc,utc=True,errors='coerce'); seg=clocks[clocks.station_id.eq(s)]
        if len(seg)==1:
            d,e=refine_clock_correction(d,seg.iloc[0],float(m.logger_interval_min))
            if e is None: raise ValueError(f'{s}: clock unresolved')
        elif len(seg)>1: raise ValueError(f'{s}: multiple clock segments unsupported')
        d=d.drop_duplicates(subset=['timestamp_utc',*SENSORS]); t=d.timestamp_utc
        if t.isna().any() or t.duplicated().any() or not t.is_monotonic_increasing or len(d)!=audit.loc[s,'analysis_rows']: raise ValueError(f'{s}: Stage A timeline mismatch')
        d=d.set_index('timestamp_utc')[SENSORS].apply(pd.to_numeric,errors='coerce'); step=pd.Timedelta(minutes=float(m.logger_interval_min)); grid=pd.date_range(d.index.min(),d.index.max(),freq=step)
        if not d.index.isin(grid).all(): raise ValueError(f'{s}: off-grid records')
        frames[s]=d.reindex(grid); clean[s]=frames[s].copy()
        for f in flags[flags.station_id.eq(s)].itertuples():
            if f.channel in SENSORS: clean[s].loc[pd.Timestamp(f.start_utc):pd.Timestamp(f.end_utc),f.channel]=np.nan
        if s not in gps.index: notes.append(f'{s}: no GPS summary; spatial checks skipped'); continue
        g=gps.loc[s]; xy=(g.gps_median_lat,g.gps_median_lon)
        if g.valid_fixes<10 or not np.isfinite(xy).all() or not (-90<=xy[0]<=90 and -180<=xy[1]<=180): notes.append(f'{s}: insufficient GPS position'); continue
        loc[s]=xy; elev[s]=float(g.gps_median_elevation_m) if g.valid_gga>=10 and np.isfinite(g.gps_median_elevation_m) else float(m.elevation_m)
        if g.median_position_error_m>1000: notes.append(f'{s}: GPS/metadata discrepancy {g.median_position_error_m:.0f} m; GPS median used provisionally')
        solar[s]=get_solarposition(d.index-step/2,*xy,altitude=elev[s]).elevation.set_axis(d.index).reindex(grid)
    def reference(s,c,adjust=None):
        choices=sorted((distance(loc[s],loc[q]),q) for q in loc if q!=s and distance(loc[s],loc[q])<=150)[:4]
        series={}
        for km,q in choices:
            x=clean[q][c].reindex(clean[s].index)
            if adjust: x=adjust(x,q)
            series[q]=x; peers_log.append(dict(station_id=s,channel=c,peer=q,distance_km=round(km,2)))
        if not series: return pd.Series(np.nan,index=clean[s].index)
        z=pd.DataFrame(series); return z.median(axis=1).where(z.count(axis=1)>=2)
    def changes(s,c,x,minimum,issue,ratio=False):
        # Compare adjacent five-day windows, requiring four valid days each.
        x=x.dropna().sort_index(); best=None
        for t in x.index:
            l=x[(x.index>=t-pd.Timedelta(days=5))&(x.index<t)]; r=x[(x.index>=t)&(x.index<t+pd.Timedelta(days=5))]
            if min(len(l),len(r))<4: continue
            delta=r.median()-l.median(); noise=max((l-l.median()).abs().median(),(r-r.median()).abs().median())*1.4826
            if abs(delta)>=max(minimum,3*noise) and (best is None or abs(delta)>abs(best[0])): best=(delta,t,l.median(),r.median())
        if best:
            delta,t,l,r=best; after=x[x.index>=t]; before=x[x.index<t]; persistent=after.median()-before.median()
            if np.sign(persistent)==np.sign(delta) and abs(persistent)>=minimum*.75:
                ev=f'Five-day medians {l:.3f} to {r:.3f}; full-period change {persistent:.3f}'
                if ratio: ev+=f'; local ratio multiplier {np.exp(delta):.2f}'
                emit(s,c,issue,t,after.index.max()+pd.Timedelta(days=1)-pd.Timedelta(minutes=float(meta.loc[s,"logger_interval_min"])),ev+'; daily boundary approximate')
    for s in loc:
        d=clean[s]; raw=frames[s]; sun=solar[s]; day=sun>15; night=sun<-6
        # Approximate common-elevation pressure using scale height 8434 m.
        pr=reference(s,'pressure_hpa',lambda x,q:x*np.exp((elev[q]-elev[s])/8434)); pres=d.pressure_hpa-pr
        temp=d.temp_c-reference(s,'temp_c',lambda x,q:x-.0065*(elev[s]-elev[q])); wind=reference(s,'wind_kmh'); wr=np.log(d.wind_kmh.where(d.wind_kmh>=1)/wind.where(wind>=3)); rain=reference(s,'rain_mm'); rh=reference(s,'rh_pct')
        # Daily summaries preserve gaps; day/night denominators use eligible samples only.
        td=daily(temp[day]); tn=daily(temp[night]); contrast=td-tn
        pp=daily(pres); ww=daily(wr,coverage=.25)
        changes(s,'pressure_hpa',pp,2,'pressure_step_candidate'); changes(s,'temp_c',contrast,2,'daytime_bias_change_candidate'); changes(s,'wind_kmh',ww,np.log(1.5),'wind_scale_change_candidate',True)
        # Rain: compare daily totals only where paired coverage is adequate.
        paired=d.rain_mm.notna()&rain.notna(); rr=daily(d.rain_mm.where(paired),'sum'); rp=daily(rain.where(paired),'sum'); dry=(rp>=1)&(rr<=.2*rp)
        for t in dry[dry].index: emit(s,'rain_mm','peer_rain_deficit_candidate',t,t+pd.Timedelta(days=1)-pd.Timedelta(minutes=float(meta.loc[s,'logger_interval_min'])),f'Daily rain {rr[t]:.2f} mm vs peer median accumulation {rp[t]:.2f} mm; local weather possible')
        # Large rain pulses relative to peers, not an automatic exclusion.
        burst=(d.rain_mm>=5)&(rain.notna())&(d.rain_mm>5*rain.clip(lower=.2))
        for t in burst[burst].index: emit(s,'rain_mm','rain_pulse_candidate',t,t,f'{d.rain_mm[t]:.2f} mm vs peer median {rain[t]:.2f} mm')
        bad=night&(d.ghi_wm2>20)
        groups=(bad.ne(bad.shift())|d.index.to_series().diff().ne(pd.Timedelta(minutes=float(meta.loc[s,'logger_interval_min'])))).cumsum()
        for _,v in d.ghi_wm2[bad].groupby(groups[bad]): emit(s,'ghi_wm2','night_irradiance_candidate',v.index[0],v.index[-1],f'Sun below -6 degrees; maximum GHI {v.max():.1f} W/m2')
        for f in flags[(flags.station_id==s)&(flags.issue=='persistent_high_humidity_candidate')].itertuples():
            ix=raw.loc[pd.Timestamp(f.start_utc):pd.Timestamp(f.end_utc)].index; ix=ix[day.reindex(ix).fillna(False)]; residual=(raw.rh_pct-rh).reindex(ix).dropna()
            notes.append(f'{s}: humidity episode daylight paired samples={len(residual)}, median RH excess={residual.median():.2f} percentage points')
        # Circular peer direction diagnostic; do not infer a fault from terrain differences alone.
        rad=np.radians(d.wind_dir_deg); sin=reference(s,'wind_dir_deg',lambda x,q:np.sin(np.radians(x))); cos=reference(s,'wind_dir_deg',lambda x,q:np.cos(np.radians(x))); angle=np.arctan2(sin,cos); diff=np.abs(np.degrees(np.arctan2(np.sin(rad-angle),np.cos(rad-angle)))); diff=diff.where((d.wind_kmh>=3)&(np.hypot(sin,cos)>.5))
        for t in pp.index:
            metrics.append(dict(station_id=s,date=t,pressure_residual_hpa=pp.get(t),day_temp_residual_c=td.get(t),night_temp_residual_c=tn.get(t),day_night_contrast_c=contrast.get(t),wind_log_ratio=ww.get(t),rain_mm=rr.get(t),peer_rain_mm=rp.get(t),night_ghi_max=d.ghi_wm2.where(night).resample('1D').max().get(t),wind_direction_error_deg=daily(diff).get(t)))
        notes.append(f'{s}: median pressure residual {pres.median():.2f} hPa; nighttime GHI >20 count {bad.sum()}; missing grid slots {raw.isna().all(axis=1).sum()}')
    pd.DataFrame(results,columns=['station_id','channel','start_utc','end_utc','issue','evidence']).to_csv(a.out/'context_candidates.csv',index=False); pd.DataFrame(metrics).to_csv(a.out/'daily_context.csv',index=False); pd.DataFrame(peers_log).drop_duplicates().to_csv(a.out/'peer_selection.csv',index=False); (a.out/'stage_b_summary.txt').write_text('\n'.join(notes)+'\n\n'+pd.DataFrame(results).to_string(index=False),encoding='utf-8'); print('\n'.join(notes)); print(f'{len(results)} contextual candidates; outputs: {a.out}')

if __name__=='__main__': main()
