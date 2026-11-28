"""Exploratory analysis only: preserves source data and makes no fault decisions."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Save plots without blocking execution on Windows.
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

SENSORS = ['temp_c', 'rh_pct', 'pressure_hpa', 'wind_kmh',
           'wind_dir_deg', 'rain_mm', 'ghi_wm2']
LABELS = ['Temperature (°C)', 'Humidity (%)', 'Station pressure (hPa)',
          'Wind speed (km/h)', 'Wind direction (°)', 'Rain (mm/interval)',
          'Solar irradiance (W/m²)']
ROOT = Path(__file__).resolve().parent
if ROOT.name == 'research':
    ROOT = ROOT.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', nargs='?', type=Path,
                        default=ROOT / 'datasets' / 'ridgeline_data_pack')
    args = parser.parse_args()
    pack = args.dataset
    out = ROOT / 'research' / 'local_outputs'
    plots = ROOT / 'research' / 'plots'
    out.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    report = []

    def table(name, data):
        data.to_csv(out / f'{name}.csv')
        text = f'\n--- {name} ---\n{data.to_string()}'
        report.append(text)
        print(text)

    def save(name):
        plt.tight_layout()
        plt.savefig(plots / f'{name}.png', dpi=140, bbox_inches='tight')
        plt.close()

    for name in ['README.md', 'maintenance_log.md']:
        text = (pack / name).read_text(encoding='utf-8')
        report.append(f'\n--- {name} ---\n{text}')
        print(text)
    stations = pd.read_csv(pack / 'stations.csv', dtype={'station_id': str})
    table('station_metadata', stations)
    table('metadata_missing', stations.isna().sum().to_frame('missing'))
    if stations.station_id.duplicated().any():
        raise ValueError('Duplicate station IDs in metadata')
    intervals = stations.set_index('station_id').logger_interval_min
    frames = []
    for file in sorted((pack / 'data').glob('*.csv')):
        df = pd.read_csv(file)
        required = ['timestamp_utc'] + SENSORS
        if not set(required).issubset(df.columns):
            raise ValueError(f'Missing required columns in {file.name}')
        df = df[required].copy()
        df['station_id'] = file.stem
        df['source_row'] = np.arange(1, len(df) + 1)
        frames.append(df)
    if not frames:
        raise ValueError('No weather CSV files found')
    raw = pd.concat(frames, ignore_index=True)
    weather = raw.copy()
    weather['timestamp_utc'] = pd.to_datetime(raw.timestamp_utc, errors='coerce', utc=True)
    for sensor in SENSORS:
        weather[sensor] = pd.to_numeric(raw[sensor], errors='coerce')
    print('Original combined shape:', raw.shape)
    report.append(f'Original combined shape: {raw.shape}')
    table('raw_missing', raw.groupby('station_id')[['timestamp_utc'] + SENSORS].agg(lambda x: x.isna().sum()))
    table('parse_errors', (raw.notna() & weather.isna()).groupby(raw.station_id).sum())
    missing = weather.groupby('station_id')[SENSORS].agg(lambda x: x.isna().sum())
    table('missing_by_station', missing)
    valid = weather.dropna(subset=['timestamp_utc'])
    duplicates, coverage, progression, runs, variability, gaps = [], [], [], [], [], []
    for sid, group in weather.groupby('station_id'):
        interval = int(intervals.loc[sid])
        if interval <= 0:
            raise ValueError(f'Invalid interval for {sid}')
        g = group.sort_values('source_row')
        v = g.dropna(subset=['timestamp_utc'])
        keys = ['timestamp_utc'] + SENSORS
        unique = v.drop_duplicates(keys)
        duplicates.append(dict(station_id=sid, total_rows=len(g),
            repeated_timestamps=int(v.timestamp_utc.duplicated().sum()),
            exact_duplicates=int(v.duplicated(keys).sum()),
            conflicting_timestamps=int(unique.groupby('timestamp_utc').size().gt(1).sum())))
        observed = pd.DatetimeIndex(v.timestamp_utc.unique()).sort_values()
        if len(observed):
            expected = pd.date_range(observed.min(), observed.max(), freq=f'{interval}min')
            absent = expected.difference(observed)
            gaps.extend({'station_id': sid, 'timestamp_utc': t} for t in absent)
            coverage.append(dict(station_id=sid, first_timestamp=observed.min(),
                last_timestamp=observed.max(), unique_timestamps=len(observed),
                expected_within_span=len(expected), missing_grid_slots=len(absent),
                off_grid_timestamps=len(observed.difference(expected)),
                grid_coverage_pct=100*len(expected.intersection(observed))/len(expected)))
        dt = g.timestamp_utc.diff().dt.total_seconds()/60
        progression.append(dict(station_id=sid, backward_jumps=int((dt<0).sum()),
            zero_intervals=int((dt==0).sum()), normal_intervals=int((dt==interval).sum()),
            forward_gaps=int((dt>interval).sum()), short_intervals=int(((dt>0)&(dt<interval)).sum())))
        for sensor in SENSORS:
            x = g[sensor]
            counts = x.value_counts()
            variability.append(dict(station_id=sid, sensor=sensor, unique_values=x.nunique(),
                std=x.std(), most_common_value=counts.index[0] if len(counts) else np.nan,
                most_common_pct=100*counts.iloc[0]/x.count() if len(counts) else np.nan))
            run_id = (x.ne(x.shift()) | dt.ne(interval) | x.isna()).cumsum()
            r = g.assign(run_id=run_id).dropna(subset=[sensor, 'timestamp_utc']).groupby('run_id').agg(
                value=(sensor,'first'), start=('timestamp_utc','first'), end=('timestamp_utc','last'), records=(sensor,'size'))
            if not r.empty:
                longest = r.loc[r.records.idxmax()]
                runs.append(dict(station_id=sid, sensor=sensor, **longest.to_dict(),
                                 duration_hours=longest.records*interval/60))
    dup = pd.DataFrame(duplicates).set_index('station_id')
    table('duplicate_summary', dup)
    table('coverage_summary', pd.DataFrame(coverage).set_index('station_id').round(2))
    table('timestamp_progression', pd.DataFrame(progression).set_index('station_id'))
    pd.DataFrame(gaps, columns=['station_id','timestamp_utc']).to_csv(out/'missing_grid_slots.csv', index=False)
    valid[valid.duplicated(['station_id','timestamp_utc'], keep=False)].to_csv(out/'duplicate_rows.csv', index=False)
    table('sensor_statistics', weather.groupby('station_id')[SENSORS].agg(['min','max','mean','median','std']).round(2))
    table('overall_statistics', weather[SENSORS].describe().T.round(2))
    table('sensor_variability', pd.DataFrame(variability).round(2))
    table('constant_runs', pd.DataFrame(runs).sort_values('duration_hours', ascending=False).round(2))

    stations.plot.bar(x='station_id', y='elevation_m', legend=False, figsize=(10,4))
    plt.ylabel('Elevation (m)'); plt.title('Station elevation'); save('station_elevation')
    plt.figure(figsize=(8,6))
    plt.scatter(stations.lon, stations.lat, c=stations.elevation_m)
    for row in stations.itertuples():
        plt.annotate(row.station_id, (row.lon,row.lat), xytext=(5,5), textcoords='offset points')
    plt.colorbar(label='Elevation (m)'); plt.xlabel('Longitude'); plt.ylabel('Latitude'); save('station_locations')
    plt.figure(figsize=(10,4)); plt.imshow(missing, aspect='auto', vmin=0, vmax=max(1,missing.to_numpy().max()))
    plt.xticks(range(len(SENSORS)), SENSORS, rotation=35, ha='right'); plt.yticks(range(len(missing)), missing.index)
    plt.colorbar(label='Missing values'); save('missing_values')
    dup[['repeated_timestamps','exact_duplicates']].plot.bar(figsize=(10,4)); plt.ylabel('Additional records'); save('duplicate_records')
    daily = valid.assign(day=valid.timestamp_utc.dt.floor('D')).groupby(['day','station_id']).timestamp_utc.nunique().unstack()
    daily = daily.reindex(pd.date_range(daily.index.min(),daily.index.max(),freq='D')).fillna(0)
    daily_pct = daily.div(1440 / intervals.reindex(daily.columns), axis=1)*100
    daily.to_csv(out/'daily_unique_timestamps.csv')
    plt.figure(figsize=(15,5)); plt.imshow(daily_pct.T, aspect='auto', vmin=0,vmax=100)
    ticks = np.arange(0,len(daily),3)
    plt.xticks(ticks,daily.index[ticks].strftime('%d %b'),rotation=45); plt.yticks(range(len(daily.columns)),daily.columns)
    plt.colorbar(label='Unique timestamps / expected full day (%)'); plt.title('Recorded daily availability (before clock validation)'); save('daily_availability')
    ids = sorted(weather.station_id.unique())
    for sensor,label in zip(SENSORS,LABELS):
        fig, axes = plt.subplots(len(ids),1,figsize=(14,2*len(ids)),sharex=True,sharey=True,squeeze=False)
        for ax,sid in zip(axes[:,0],ids):
            g = valid[valid.station_id==sid]
            ax.scatter(g.timestamp_utc,g[sensor],s=2,alpha=.7); ax.set_ylabel(sid); ax.grid(alpha=.25)
        axes[-1,0].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
        axes[-1,0].set_xlabel('Recorded UTC timestamp'); fig.suptitle(label); save(f'timeseries_{sensor}')
    selected = [s for s in SENSORS if s!='wind_dir_deg']
    for kind in ['boxplots','histograms']:
        fig,axes=plt.subplots(3,2,figsize=(13,12))
        for ax,s in zip(axes.flat,selected):
            if kind=='boxplots':
                weather.boxplot(column=s,by='station_id',ax=ax,grid=False)
            else:
                ax.hist(weather[s].dropna(),bins=50)
            ax.set_title(s)
        fig.suptitle('Sensor '+kind); save('sensor_'+kind)
    fig,axes=plt.subplots(int(np.ceil(len(ids)/2)),2,figsize=(13,4*int(np.ceil(len(ids)/2))),squeeze=False)
    for ax,sid in zip(axes.flat,ids):
        corr=weather.loc[weather.station_id==sid,selected].corr(method='spearman')
        corr.to_csv(out/f'correlation_{sid}.csv')
        ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_title(sid)
        ax.set_xticks(range(len(selected)),selected,rotation=45,ha='right'); ax.set_yticks(range(len(selected)),selected)
        for i in range(len(selected)):
            for j in range(len(selected)):
                ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8)
    for ax in list(axes.flat)[len(ids):]: ax.set_visible(False)
    save('sensor_correlations')
    gps=[]
    for file in sorted((pack/'gps').glob('*.nmea')):
        lines=file.read_text(encoding='utf-8').splitlines()
        gps.append(dict(station_id=file.stem,total_lines=len(lines),nonempty_lines=sum(bool(l.strip()) for l in lines),
                        rmc_sentences=sum('$GPRMC' in l for l in lines),gga_sentences=sum('$GPGGA' in l for l in lines)))
    table('gps_summary',pd.DataFrame(gps))
    report.append('\nLimitations: recorded timestamps are not validated; within-span gaps omit boundary gaps; daily availability assumes full days; parsed duplicate equality is not byte equality; constant runs and correlations are descriptive, not fault decisions. GPS counts do not validate fixes or checksums.')
    (out/'eda_summary.txt').write_text('\n'.join(report),encoding='utf-8')
    print(f'\nEDA complete. Tables: {out}\nPlots: {plots}')


if __name__ == '__main__':
    main()
