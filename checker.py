import numpy as np
import pandas as pd

SENSORS = ['temp_c','rh_pct','pressure_hpa','wind_kmh','wind_dir_deg','rain_mm','ghi_wm2']
# Broad screening bounds, not universal instrument specifications.
BOUNDS = {'temp_c':(-60,60),'rh_pct':(0,100),'pressure_hpa':(300,1100),'wind_kmh':(0,400),'wind_dir_deg':(0,360),'rain_mm':(0,np.inf),'ghi_wm2':(0,1600)}

def runs(mask, time, interval):
    group = (~mask | ~mask.shift(fill_value=False) | time.diff().ne(interval)).cumsum()
    for _, idx in mask[mask].groupby(group[mask]):
        yield idx.index

def inspect(station, frame, minutes):
    d = frame.sort_values('timestamp_utc').reset_index(drop=True)
    t = d.timestamp_utc
    step = pd.Timedelta(minutes=minutes)
    findings = []
    def emit(channel, issue, idx, evidence):
        findings.append(dict(station_id=station, channel=channel, start_utc=t.loc[idx[0]], end_utc=t.loc[idx[-1]], issue=issue, records=len(idx), evidence=evidence))
    for channel in SENSORS:
        x = pd.to_numeric(d[channel], errors='coerce')
        lo, hi = BOUNDS[channel]
        bad = x.lt(lo) | x.gt(hi) | ~np.isfinite(x)
        for idx in runs(bad,t,step):
            emit(channel,'range_screen',idx,f'Observed {x.loc[idx].min():g} to {x.loc[idx].max():g}; screening bounds {lo:g} to {hi:g}')
        if channel in ('temp_c','rh_pct','pressure_hpa'):
            group = (x.ne(x.shift()) | t.diff().ne(step)).cumsum()
            for _, block in x[~bad].groupby(group[~bad]):
                if len(block)*minutes >= 360:
                    emit(channel,'flatline_candidate',block.index,f'Constant {block.iloc[0]:g} for {len(block)} samples')
        if channel == 'temp_c':
            # Only compare adjacent observations on the expected time grid.
            prev, nxt = x.shift(), x.shift(-1)
            contiguous = t.diff().eq(step) & (t.shift(-1)-t).eq(step)
            residual = x - (prev+nxt)/2
            # Estimate robust scale from the station, with a practical floor.
            r = residual[contiguous & ~bad & ~bad.shift(fill_value=True) & ~bad.shift(-1,fill_value=True)].dropna()
            if len(r)>=20:
                mad = (r-r.median()).abs().median()
                threshold = max(5., 8*1.4826*mad)
                mask = contiguous & ~bad & (residual.abs()>threshold) & ((prev-nxt).abs()<threshold/2)
                for idx in runs(mask,t,step):
                    emit(channel,'isolated_spike_candidate',idx,f'Local residual up to {residual.loc[idx].abs().max():.2f} C; threshold {threshold:.2f} C')
        if channel == 'rh_pct':
            for idx in runs(x.ge(98),t,step):
                if len(idx)*minutes >= 720:
                    emit(channel,'persistent_high_humidity_candidate',idx,f'RH >=98% for {len(idx)} samples; compare daylight and peers')
    return findings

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
        ll=l[l.index.day_of_year%2==parity]; rr=r[r.index.day_of_year%2==parity]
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



import argparse
from pathlib import Path

def distance(a,b):
    a,b=np.radians(a),np.radians(b); v=np.sin((a[0]-b[0])/2)**2+np.cos(a[0])*np.cos(b[0])*np.sin((a[1]-b[1])/2)**2
    return 6371*2*np.arcsin(np.sqrt(np.clip(v,0,1)))

def solar(t,loc):
    # NOAA approximate solar geometry, adequate for conservative night screening.
    t=pd.DatetimeIndex(t); hour=t.hour+t.minute/60+t.second/3600
    g=2*np.pi/365*(t.day_of_year-1+(hour-12)/24)
    eq=229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))
    dec=.006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)-.002697*np.cos(3*g)+.00148*np.sin(3*g)
    lat=np.radians(loc[0]); ha=np.radians((hour*60+eq+4*loc[1])/4-180)
    return np.degrees(np.arcsin(np.clip(np.sin(lat)*np.sin(dec)+np.cos(lat)*np.cos(dec)*np.cos(ha),-1,1)))

def clock_offsets(path):
    rows=[]
    if not path.exists(): return rows
    for line in path.read_text().splitlines():
        try:
            prefix,sentence=line.split('$',1); body,check=sentence.split('*'); cs=0
            for ch in body: cs^=ord(ch)
            f=body.split(',')
            if cs!=int(check,16) or not f[0].endswith('RMC') or f[2]!='A': continue
            gps=pd.to_datetime(f[9]+f[1].split('.')[0],format='%d%m%y%H%M%S',utc=True)
            logger=pd.to_datetime(prefix.rstrip(', '),utc=True); rows.append((gps,(gps-logger).total_seconds()))
        except (ValueError,IndexError): continue
    return rows

def validate(x,alt,fit,minimum):
    # Fit on alternating days, score on the other days, then swap.
    t=fit['start_utc']; delta=fit['delta']; scores=[]
    for parity in (0,1):
        train=x[x.index.day_of_year%2==parity].dropna(); test=x[x.index.day_of_year%2!=parity].dropna()
        a=train[train.index<t]; b=train[train.index>=t]; l=test[test.index<t]; r=test[test.index>=t]
        if min(map(len,(a,b,l,r)))<24: return False,0
        change=b.median()-a.median(); base=l.median(); old=(r-base).abs().median(); new=(r-change-base).abs().median()
        scores.append(1-new/max(old,1e-9))
    a=alt[alt.index<t].dropna(); b=alt[alt.index>=t].dropna()
    if min(len(a),len(b))<48: return False,min(scores)
    other=b.median()-a.median()
    return bool(min(scores)>=.35 and abs(other-delta)<=max(minimum*.5,abs(delta)*.25)),min(scores)

def temporary_fits(x, minimum, interval):
    """Find bounded excursions with agreeing healthy bookends."""
    z=x.dropna()
    if z.empty or z.index[-1]-z.index[0]<pd.Timedelta(days=9): return []
    edge=pd.Timedelta(days=3)
    left=z[z.index<z.index[0]+edge]; right=z[z.index>z.index[-1]-edge]
    if min(len(left),len(right))<48: return []
    if abs(left.median()-right.median())>minimum/2: return []
    base=pd.concat([left,right]); level=base.median()
    threshold=max(minimum/2,3*mad(base))
    smooth=x.rolling('1h',center=True,min_periods=2).median()
    fits=[]
    for sign in (1,-1):
        mask=(sign*(smooth-level)>threshold).fillna(False)
        groups=mask.ne(mask.shift(fill_value=False)).cumsum()
        for _,block in mask[mask].groupby(groups[mask]):
            a,b=block.index[0],block.index[-1]
            if b-a<pd.Timedelta(days=3)-pd.Timedelta(minutes=interval): continue
            # Refine each boundary using unsmoothed observations nearby.
            near_a=z.loc[a-pd.Timedelta(hours=1):a+pd.Timedelta(hours=1)]
            near_b=z.loc[b-pd.Timedelta(hours=1):b+pd.Timedelta(hours=1)]
            aa=near_a[sign*(near_a-level)>threshold]; bb=near_b[sign*(near_b-level)>threshold]
            if aa.empty or bb.empty: continue
            a,b=aa.index[0],bb.index[-1]
            if a-z.index[0]<edge or z.index[-1]-b<edge: continue
            inside=z.loc[a:b]; delta=inside.median()-level
            if abs(delta)<max(minimum,2*mad(inside),2*mad(base)): continue
            if (sign*(inside-level)>threshold).mean()<.8: continue
            fits.append(dict(start_utc=a,end_utc=b,delta=delta,supported=True,temporary=True))
    return sorted(fits,key=lambda f:f['start_utc'])


def validate_temporary(x,alt,fit,minimum):
    a,b=fit['start_utc'],fit['end_utc']; edge=pd.Timedelta(days=3)
    def split(v):
        baseline=v[((v.index>=a-edge)&(v.index<a))|((v.index>b)&(v.index<=b+edge))].dropna()
        return baseline,v.loc[a:b].dropna()
    base,inside=split(x); scores=[]; estimates=[]
    for parity in (0,1):
        l=base[base.index.day_of_year%2==parity]; r=inside[inside.index.day_of_year%2==parity]
        ll=base[base.index.day_of_year%2!=parity]; rr=inside[inside.index.day_of_year%2!=parity]
        if min(map(len,(l,r,ll,rr)))<24: return False,0
        delta=r.median()-l.median(); estimates.append(delta)
        old=(rr-ll.median()).abs().median(); new=(rr-delta-ll.median()).abs().median()
        scores.append(1-new/max(old,1e-9))
    l,r=split(alt)
    if min(len(l),len(r))<48: return False,min(scores)
    delta=fit['delta']; tolerance=max(minimum*.5,abs(delta)*.25)
    return bool(min(scores)>=.35 and all(abs(v-delta)<=tolerance for v in [*estimates,r.median()-l.median()])),min(scores)


def main():
    p=argparse.ArgumentParser(); p.add_argument('pack',type=Path); args=p.parse_args(); pack=args.pack
    meta=pd.read_csv(pack/'stations.csv',dtype={'station_id':str}).set_index('station_id'); flags=[]; raw={}; clean={}; loc={}; elev={}; steps={}; candidates={}; suns={}
    def emit(s,c,a,b,issue,action,note):
        flags.append(dict(station_id=s,channel=c,start_utc=pd.Timestamp(a).strftime('%Y-%m-%d %H:%M'),end_utc=pd.Timestamp(b).strftime('%Y-%m-%d %H:%M'),issue=issue,action=action,note=note))
    for s,m in meta.iterrows():
        step=steps[s]=pd.Timedelta(minutes=float(m.logger_interval_min)); d=pd.read_csv(pack/'data'/f'{s}.csv'); d.timestamp_utc=pd.to_datetime(d.timestamp_utc,utc=True); d[SENSORS]=d[SENSORS].apply(pd.to_numeric,errors='coerce'); path=pack/'gps'/f'{s}.nmea'; groups=gps_positions(path) if path.exists() else {'RMC':[],'GGA':[]}; loc[s]=(float(m.lat),float(m.lon)); elev[s]=float(m.elevation_m)
        if min(map(len,groups.values()))>=10:
            r,q=[np.median(groups[k],axis=0) for k in ('RMC','GGA')]; spread=max(np.quantile([distance(r,v) for v in groups['RMC']],.95),np.quantile([distance(q,v) for v in groups['GGA']],.95)); err=distance(r,loc[s]); agreement=distance(r,q)
            if spread<=.1 and agreement<=.1:
                loc[s]=tuple(r)
                if err>1: emit(s,'metadata',d.timestamp_utc.min(),d.timestamp_utc.max(),'location discrepancy','exclude',f'GPS sentence medians agree within {agreement*1000:.1f} m but differ from metadata by {err:.2f} km; withhold listed coordinates until identity is verified.')
        t=d.timestamp_utc.copy(); offsets=clock_offsets(path); off=pd.DataFrame(offsets,columns=['gps','offset']); corrected=False
        if len(off):
            off['group']=(off.offset.diff().abs().gt(60)).cumsum(); segments=[g for _,g in off.groupby('group') if len(g)>=5 and abs(g.offset.median())>60]
            if len(segments)==1:
                g=segments[0]; target=g.offset.median(); dif=t.diff().dt.total_seconds(); shift=step.total_seconds()-dif; hits=np.flatnonzero((shift-target).abs().le(60)&((t+pd.to_timedelta(shift,unit='s'))<=g.gps.iloc[0])&((t+pd.to_timedelta(shift,unit='s'))>=g.gps.iloc[0]-pd.Timedelta(hours=2)))
                if len(hits)==1:
                    i=hits[0]; seconds=shift.iloc[i]; trial=t.copy(); trial.iloc[i:]+=pd.Timedelta(seconds=seconds); dif2=trial.diff().dropna().dt.total_seconds(); before=((solar(t-step/2,loc[s])<-6)&(d.ghi_wm2>20)).sum(); after=((solar(trial-step/2,loc[s])<-6)&(d.ghi_wm2>20)).sum()
                    if trial.is_monotonic_increasing and not trial.duplicated().any() and (dif2%step.total_seconds()==0).all() and after<=before:
                        d.timestamp_utc=trial; corrected=True; emit(s,'all',trial.iloc[i],trial.iloc[-1],'clock reset','correct',f'GPS and sampling discontinuity support adding {seconds:g} seconds to original rows from recorded {t.iloc[i]:%Y-%m-%d %H:%M} onward in file order; nighttime irradiance violations change from {before} to {after}.')
            if segments and not corrected:
                emit(s,'all',t.min(),t.max(),'unresolved clock offset','exclude','Persistent GPS clock disagreement could not be mapped safely to original rows.'); continue
        dup=d.duplicated(['timestamp_utc',*SENSORS]);
        for idx in runs(dup,d.timestamp_utc,step): emit(s,'all',d.timestamp_utc.loc[idx[0]],d.timestamp_utc.loc[idx[-1]],'duplicate observations','correct','Identical timestamp and sensor values recur; retain the first copy only.')
        d=d.loc[~dup].copy(); conflict=d.timestamp_utc.duplicated(keep=False)
        for ts in d.loc[conflict,'timestamp_utc'].unique(): emit(s,'all',ts,ts,'conflicting timestamps','exclude','Multiple different observations share this timestamp and cannot be assigned reliably.')
        d=d.loc[~conflict].sort_values('timestamp_utc');
        if d.empty: continue
        grid=pd.date_range(d.timestamp_utc.min(),d.timestamp_utc.max(),freq=step); offgrid=~d.timestamp_utc.isin(grid)
        for ts in d.loc[offgrid,'timestamp_utc']: emit(s,'all',ts,ts,'off-grid timestamp','exclude','Observation does not match the declared sampling grid.')
        d=d.loc[~offgrid]; missing=pd.Series(~grid.isin(d.timestamp_utc)); times=pd.Series(grid)
        for idx in runs(missing,times,step): emit(s,'all',times.iloc[idx[0]],times.iloc[idx[-1]],'missing observations','exclude',f'{len(idx)} expected observations are absent; leave missing rather than interpolate.')
        f=inspect(s,d,float(m.logger_interval_min)); candidates[s]=f; raw[s]=d.set_index('timestamp_utc')[SENSORS].reindex(grid); clean[s]=raw[s].copy(); suns[s]=pd.Series(solar(grid-step/2,loc[s]),index=grid)
        for v in f:
            if v['issue']!='persistent_high_humidity_candidate': clean[s].loc[v['start_utc']:v['end_utc'],v['channel']]=np.nan
    for s,d in clean.items():
        peers=[q for _,q in sorted((distance(loc[s],loc[q]),q) for q in clean if q!=s and distance(loc[s],loc[q])<=150)[:4]]
        def ref(c,adjust=None,subset=None):
            z=pd.DataFrame({q:adjust(q) if adjust else clean[q][c].reindex(d.index) for q in (peers if subset is None else subset)},index=d.index); return z.median(axis=1).where(z.count(axis=1)>=2)
        def pressure(q):
            tk=(clean[q].temp_c.reindex(d.index)+d.temp_c)/2+273.15
            return clean[q].pressure_hpa.reindex(d.index)*np.exp(9.80665*(elev[q]-elev[s])/(287.05*tk.where(tk>200)))
        def windratio(subset=None): return np.log(d.wind_kmh.where(d.wind_kmh>=1)/ref('wind_kmh',subset=subset).where(lambda x:x>=3))
        for c,x,minimum in [('pressure_hpa',d.pressure_hpa-ref('pressure_hpa',pressure),2),('wind_kmh',windratio(),np.log(1.5))]:
            fit=step_fit(x,minimum,steps[s].total_seconds()/60)
            fits=[fit] if fit and fit['supported'] else temporary_fits(x,minimum,steps[s].total_seconds()/60)
            alt=d.pressure_hpa-ref('pressure_hpa',pressure,peers[1:]) if c=='pressure_hpa' else windratio(peers[1:])
            for fit in fits:
                temporary=fit.get('temporary',False)
                ok,score=(validate_temporary if temporary else validate)(x,alt,fit,minimum)
                if temporary and not ok: continue
                delta=fit['delta']; method=f'subtract {delta:.3f} hPa' if c=='pressure_hpa' else f'multiply by {np.exp(-delta):.3f}'
                emit(s,c,fit['start_utc'],fit['end_utc'],'temporary calibration shift' if temporary else 'persistent calibration shift','correct' if ok else 'exclude',f'Peer residual shift {delta:.3f} with alternating-day held-out error improvement {score:.0%}; '+(f'estimated correction: {method}.' if ok else 'correction lacks independent peer or held-out support.'))
        rain=ref('rain_mm'); paired=d.rain_mm.notna()&rain.notna(); rr=d.rain_mm.where(paired).resample('1D').sum(min_count=1); rp=rain.where(paired).resample('1D').sum(min_count=1); dry=(paired.resample('1D').mean()>=.75)&(rp>=1)&(rr<=.2*rp); burst=(d.rain_mm>=5)&(rain<=.2); hits=d.index[burst.fillna(False)]; used=set()
        for _,block in pd.Series(hits,index=hits).groupby(pd.Series(hits,index=hits).diff().ne(steps[s]).cumsum()):
            a,b=block.iloc[0],block.iloc[-1]; day=a.normalize()-pd.Timedelta(days=1); days=[]
            while bool(dry.get(day,False)): days.append(day); day-=pd.Timedelta(days=1)
            if len(days)>=2 and rp.reindex(days).sum()>=5 and not used.intersection(days):
                used.update(days); emit(s,'rain_mm',min(days),b,'rain blockage and release','exclude',f'Consecutive peer deficits total {(rp-rr).reindex(days).sum():.1f} mm before an isolated {d.rain_mm.loc[a:b].sum():.1f} mm release; onset is approximate and rainfall cannot be redistributed reliably.')
        rh=ref('rh_pct'); supported=[]
        for f in candidates[s]:
            if f['issue']=='persistent_high_humidity_candidate':
                v=(raw[s].rh_pct-rh).where(suns[s]>15).loc[f['start_utc']:f['end_utc']].dropna()
                if len(v)>=12 and v.median()>20:
                    supported.append(f); emit(s,'rh_pct',f['start_utc'],f['end_utc'],'persistent humidity anomaly','exclude',f'Humidity stays near saturation for {f["records"]} samples and exceeds peers by median {v.median():.1f} percentage points across {len(v)} daylight pairs.')
        for f in candidates[s]:
            if f['issue']=='persistent_high_humidity_candidate': continue
            if f['channel']=='rh_pct' and any(g['start_utc']<=f['start_utc'] and g['end_utc']>=f['end_utc'] for g in supported): continue
            if f['issue']=='flatline_candidate':
                peer=ref(f['channel']).loc[f['start_utc']:f['end_utc']].dropna(); threshold={'temp_c':2,'rh_pct':10,'pressure_hpa':2}[f['channel']]
                if len(peer)<12 or peer.quantile(.9)-peer.quantile(.1)<threshold: continue
            emit(s,f['channel'],f['start_utc'],f['end_utc'],f['issue'].replace('_',' '),'exclude',f['evidence']+'.')
        night=(suns[s]<-6)&(d.ghi_wm2>20); times=pd.Series(d.index); mask=night.reset_index(drop=True)
        for idx in runs(mask,times,steps[s]):
            if len(idx)>=2: emit(s,'ghi_wm2',times.iloc[idx[0]],times.iloc[idx[-1]],'nighttime irradiance','exclude','Significant irradiance persists while the Sun is below minus six degrees.')
    cols=['station_id','channel','start_utc','end_utc','issue','action','note']; out=pd.DataFrame(flags,columns=cols).drop_duplicates().sort_values(['station_id','start_utc','channel','issue']); out.to_csv('flags.csv',index=False); print(f'Wrote {len(out)} flags to {Path("flags.csv").resolve()}')

if __name__=='__main__': main()
