"""Research refinement; no raw files modified and no final flags emitted."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from pvlib.solarposition import get_solarposition
from weather_qc.clock_refinement import refine_clock_correction
from weather_qc.sensor_checks import SENSORS
from research.phase3b import distance


def mad(x):
    return 1.4826 * (x-x.median()).abs().median()


def step_fit(x, minimum, interval):
    """Robust single persistent step, with independent alternating-day estimates."""
    h=x.resample('1h').median().dropna()
    if len(h)<96: return None
    best=None
    # Search entire timeline, not a maintenance date or station-specific window.
    for t in h.index[::3]:
        l=h[h.index<t]; r=h[h.index>=t]
        if min(len(l),len(r))<48 or min(t-l.index[0],r.index[-1]-t)<pd.Timedelta(days=3): continue
        delta=r.median()-l.median()
        if abs(delta)<minimum: continue
        loss=(l-l.median()).abs().sum()+(r-r.median()).abs().sum()
        if best is None or loss<best[0]: best=(loss,t)
    if best is None: return None
    _,t=best
    # Refine near coarse boundary using original observations, fixed robust levels.
    l=x.loc[:t-pd.Timedelta(hours=12)].dropna(); r=x.loc[t+pd.Timedelta(hours=12):].dropna()
    if min(len(l),len(r))<24: return None
    a,b=l.median(),r.median(); z=x.loc[t-pd.Timedelta(hours=12):t+pd.Timedelta(hours=12)].dropna()
    if z.empty: return None
    costs=(z-a).abs().cumsum().shift(fill_value=0)+(z-b).abs()[::-1].cumsum()[::-1]
    t=costs.idxmin(); l=x[x.index<t].dropna(); r=x[x.index>=t].dropna()
    delta=r.median()-l.median(); noise=max(mad(l),mad(r)); estimates=[]
    for parity in (0,1):
        ll = l[l.index.day_of_year % 2 == parity]
        rr = r[r.index.day_of_year % 2 == parity]
        estimates.append(rr.median()-ll.median())
    daily=r.resample('1D').median().dropna(); persistence=float(((daily-l.median())*np.sign(delta)>=abs(delta)*.5).mean())
    stable=bool(np.isfinite(estimates).all() and abs(estimates[0]-estimates[1])<=max(minimum*.5,abs(delta)*.25))
    supported=bool(abs(delta)>=max(minimum,2*noise) and persistence>=.8 and stable)
    return dict(start_utc=t,end_utc=x.index[-1],delta=delta,noise=noise,split_a=estimates[0],split_b=estimates[1],persistence=persistence,supported=supported,boundary_resolution_minutes=interval)


def gps_positions(path):
    groups={'RMC':[],'GGA':[]}
    def coord(v,h):
        n=float(v); d=int(n//100); return (d+(n-100*d)/60)*(-1 if h in ('S','W') else 1)
    for line in path.read_text(encoding='utf-8').splitlines():
        try:
            sentence=line.split('$',1)[1]; body,check=sentence.split('*'); checksum=0
            for ch in body: checksum^=ord(ch)
            if checksum!=int(check,16): continue
            f=body.split(','); kind=f[0][-3:]
            if kind=='RMC' and f[2]=='A': xy=(coord(f[3],f[4]),coord(f[5],f[6]))
            elif kind=='GGA' and int(f[6])>0 and float(f[8])<=5: xy=(coord(f[2],f[3]),coord(f[4],f[5]))
            else: continue
            if abs(xy[0])<=90 and abs(xy[1])<=180: groups[kind].append(xy)
        except (ValueError,IndexError): continue
    return groups


def main():
    p=argparse.ArgumentParser(); p.add_argument('pack',type=Path); p.add_argument('--phase2',type=Path,default=Path('outputs/phase2')); p.add_argument('--stage-a',type=Path,default=Path('research/local_outputs/phase3')); p.add_argument('--stage-b',type=Path,default=Path('research/local_outputs/phase3b')); p.add_argument('--out',type=Path,default=Path('research/local_outputs/phase3c')); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    def read(path): return pd.read_csv(path,dtype={'station_id':str})
    meta=read(a.pack/'stations.csv').set_index('station_id'); gps=read(a.phase2/'gps_summary.csv').set_index('station_id'); clocks=read(a.phase2/'clock_candidates.csv'); audit=read(a.stage_a/'timeline_audit.csv').set_index('station_id'); flags=read(a.stage_a/'sensor_candidates.csv'); candidates=read(a.stage_b/'context_candidates.csv')
    raw={}; clean={}; loc={}; elev={}; sun={}; diagnostics=[]; results=[]; series=[]
    def emit(s, c, issue, status, start=None, end=None, **kw):
        start = kw.pop("start_utc", start)
        end = kw.pop("end_utc", end)

        results.append({
            "station_id": s,
            "channel": c,
            "issue": issue,
            "status": status,
            "start_utc": start,
            "end_utc": end,
            **kw
        })
    for s,m in meta.iterrows():
        if s not in audit.index or audit.loc[s,'status']!='ready': diagnostics.append(dict(station_id=s,check='timeline',status='skipped')); continue
        d=read(a.pack/'data'/f'{s}.csv'); d.timestamp_utc=pd.to_datetime(d.timestamp_utc,utc=True); original=d.timestamp_utc.copy(); seg=clocks[clocks.station_id.eq(s)]; interval=float(m.logger_interval_min); step=pd.Timedelta(minutes=interval)
        if len(seg)==1:
            d,e=refine_clock_correction(d,seg.iloc[0],interval)
            if e is None: raise ValueError(f'{s}: unresolved clock')
        elif len(seg)>1: raise ValueError(f'{s}: multiple clock segments unsupported')
        g=gps.loc[s] if s in gps.index else None
        path=a.pack/'gps'/f'{s}.nmea'; groups=gps_positions(path) if path.exists() else {'RMC':[],'GGA':[]}
        if min(map(len,groups.values()))>=10:
            r=np.median(groups['RMC'],axis=0); q=np.median(groups['GGA'],axis=0); agreement=distance(r,q)*1000; error=distance(r,(m.lat,m.lon))*1000
            spread=max(np.quantile([distance(r,v)*1000 for v in groups['RMC']],.95),np.quantile([distance(q,v)*1000 for v in groups['GGA']],.95))
            diagnostics.append(dict(station_id=s,check='gps_position',rmc_count=len(groups['RMC']),gga_count=len(groups['GGA']),agreement_m=agreement,spread_m=spread,metadata_error_m=error,gps_lat=r[0],gps_lon=r[1]))
            if agreement<=100 and spread<=100:
                loc[s]=tuple(r); elev[s]=float(g.gps_median_elevation_m) if g is not None and g.valid_gga>=10 and np.isfinite(g.gps_median_elevation_m) else float(m.elevation_m)
                if error>1000: emit(s,'metadata','location_discrepancy','supported_review',d.timestamp_utc.min(),d.timestamp_utc.max(),evidence=f'RMC/GGA agree within {agreement:.1f} m; metadata differs {error:.0f} m; verify station identity')
        if len(seg)==1 and s in loc:
            def night_count(t):
                elevation=get_solarposition(pd.DatetimeIndex(t)-step/2,*loc[s],altitude=elev[s]).elevation.to_numpy(); return int(((elevation<-6)&(d.ghi_wm2.to_numpy()>20)).sum())
            diagnostics.append(dict(station_id=s,check='clock_solar',before=night_count(original),after=night_count(d.timestamp_utc),correction_seconds=audit.loc[s,'correction_seconds']))
        d=d.drop_duplicates(subset=['timestamp_utc',*SENSORS]); t=d.timestamp_utc
        if t.duplicated().any() or not t.is_monotonic_increasing or len(d)!=audit.loc[s,'analysis_rows']: raise ValueError(f'{s}: timeline mismatch')
        d=d.set_index('timestamp_utc')[SENSORS].apply(pd.to_numeric,errors='coerce'); grid=pd.date_range(d.index.min(),d.index.max(),freq=step)
        if not d.index.isin(grid).all(): raise ValueError(f'{s}: off-grid data')
        raw[s]=d.reindex(grid); clean[s]=raw[s].copy()
        for f in flags[flags.station_id.eq(s)].itertuples():
            if f.channel in SENSORS: clean[s].loc[pd.Timestamp(f.start_utc):pd.Timestamp(f.end_utc),f.channel]=np.nan
        if s in loc: sun[s]=get_solarposition(grid-step/2,*loc[s],altitude=elev[s]).elevation.set_axis(grid)
    for s in loc:
        d=clean[s]; peers=sorted((distance(loc[s],loc[q]),q) for q in loc if q!=s and distance(loc[s],loc[q])<=150)[:4]; peers=[q for _,q in peers]
        def ref(c,adjust=None):
            z=pd.DataFrame({q:(adjust(q) if adjust else clean[q][c].reindex(d.index)) for q in peers},index=d.index); return z.median(axis=1).where(z.count(axis=1)>=2)
        def pressure(q):
            p=clean[q].pressure_hpa.reindex(d.index); tq=clean[q].temp_c.reindex(d.index); ts=d.temp_c; tk=((tq+ts)/2+273.15).where(lambda v:v>200); return p*np.exp(9.80665*(elev[q]-elev[s])/(287.05*tk))
        pres=d.pressure_hpa-ref('pressure_hpa',pressure); wind=ref('wind_kmh'); ratio=np.log(d.wind_kmh.where(d.wind_kmh>=1)/wind.where(wind>=3)); temp=d.temp_c-ref('temp_c',lambda q:clean[q].temp_c.reindex(d.index)-.0065*(elev[s]-elev[q])); rain=ref('rain_mm'); rh=ref('rh_pct')
        for c,x,threshold in [('pressure_hpa',pres,2),('wind_kmh',ratio,np.log(1.5))]:
            fit=step_fit(x,threshold,float(meta.loc[s,'logger_interval_min']))
            if fit:
                delta=fit['delta']; emit(s,c,'persistent_step','supported_review' if fit['supported'] else 'inconclusive',**fit,proposed_correction=(-delta if c=='pressure_hpa' else np.exp(-delta)),correction_method='add hPa' if c=='pressure_hpa' else 'multiply wind speed')
        # Compare daytime residual response to irradiance, controlling daily night baseline.
        night=temp.where(sun[s]<-6).resample('1D').median(); baseline=night.reindex(d.index.normalize()).set_axis(d.index); y=temp-baseline; daylight=(sun[s]>15)&(d.ghi_wm2>=100); pair=pd.DataFrame({'ghi':d.ghi_wm2,'residual':y}).loc[daylight].dropna(); daily_contrast=y.where(daylight).resample('1D').median(); fit=step_fit(y.where(daylight),2,float(meta.loc[s,'logger_interval_min']))
        if fit:
            after=pair[pair.index>=fit['start_utc']]; before=pair[pair.index<fit['start_utc']]; corr=lambda z:z.ghi.corr(z.residual,method='spearman') if len(z)>=30 else np.nan
            emit(s,'temp_c','daytime_bias','investigate',**fit,ghi_corr_before=corr(before),ghi_corr_after=corr(after),evidence='Association is not proof of radiation bias; no automatic correction')
        # Combine consecutive deficit days only when followed by an anomalous release.
        paired=d.rain_mm.notna()&rain.notna(); coverage=paired.resample('1D').mean(); rr=d.rain_mm.where(paired).resample('1D').sum(min_count=1); rp=rain.where(paired).resample('1D').sum(min_count=1); dry=(coverage>=.75)&(rp>=1)&(rr<=.2*rp); burst=(d.rain_mm>=5)&(rain<=.2); hits=d.index[burst.fillna(False)]; used=set(); step=pd.Timedelta(minutes=float(meta.loc[s,'logger_interval_min']))
        for _, block in pd.Series(hits,index=hits).groupby(pd.Series(hits,index=hits).diff().ne(step).cumsum()):
            start,end=block.iloc[0],block.iloc[-1]; day=start.normalize()-pd.Timedelta(days=1); days=[]
            while bool(dry.get(day,False)):
                days.append(day); day-=pd.Timedelta(days=1)
            if len(days)>=2 and rp.reindex(days).sum()>=5:
                used.update(days); emit(s,'rain_mm','blockage_release','supported_review',min(days),end,peer_deficit_mm=float((rp-rr).reindex(days).sum()),release_mm=float(d.rain_mm.loc[start:end].sum()),evidence='Consecutive peer deficits followed by isolated release; start is first detected deficit, not proven blockage onset')
            else: emit(s,'rain_mm','isolated_pulse','inconclusive',start,end)
        for day in dry[dry].index:
            if day not in used: emit(s,'rain_mm','isolated_deficit','inconclusive',day,day+pd.Timedelta(days=1)-step)
        for f in flags[(flags.station_id==s)&(flags.issue=='persistent_high_humidity_candidate')].itertuples():
            v=(raw[s].rh_pct-rh).where(sun[s]>15).loc[pd.Timestamp(f.start_utc):pd.Timestamp(f.end_utc)].dropna(); emit(s,'rh_pct','persistent_high_humidity','supported_review' if len(v)>=12 and v.median()>20 else 'inconclusive',f.start_utc,f.end_utc,paired_samples=len(v),median_excess=v.median())
        series.append(pd.DataFrame({'station_id':s,'timestamp_utc':d.index,'pressure_residual':pres.to_numpy(),'wind_log_ratio':ratio.to_numpy(),'temperature_residual':temp.to_numpy(),'ghi':d.ghi_wm2.to_numpy()}))
        diagnostics.append(dict(station_id=s,check='context',peer_count=len(peers),pressure_median=pres.median(),wind_pairs=ratio.count(),temperature_pairs=temp.count()))
    out=pd.DataFrame(results) if results else pd.DataFrame(columns=['station_id','channel','issue','status','start_utc','end_utc']); out.to_csv(a.out/'refined_candidates.csv',index=False); pd.DataFrame(diagnostics).to_csv(a.out/'validation_diagnostics.csv',index=False)
    if series: pd.concat(series,ignore_index=True).to_csv(a.out/'refinement_series.csv',index=False)
    summary=f'Stage B candidates: {len(candidates)}\nStage C candidates: {len(out)}\n\n'+out.to_string(index=False)+'\n\n'+pd.DataFrame(diagnostics).to_string(index=False); (a.out/'stage_c_summary.txt').write_text(summary,encoding='utf-8'); print(summary)

if __name__=='__main__': main()
