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
