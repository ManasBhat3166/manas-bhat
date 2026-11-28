"""Independent synthetic regression tests; run from project root."""
import argparse, csv, json, re, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd

COLS='station_id,channel,start_utc,end_utc,issue,action,note'.split(',')

def sentence(body):
    cs=0
    for c in body: cs ^= ord(c)
    return f'${body}*{cs:02X}'

def coord(x):
    x=abs(x); d=int(x); return f'{d:02d}{(x-d)*60:07.4f}'

def make_pack(root, case):
    (root/'data').mkdir(parents=True); (root/'gps').mkdir()
    rng=np.random.default_rng(731); t=pd.date_range('2024-08-03',periods=24*144,freq='10min',tz='UTC'); n=len(t); k=np.arange(n); cut=12*144+37; end=n-1
    ids=['ALPHA','BRAVO','CHARLIE','DELTA','ECHO'] if case!='few_peers' else ['ALPHA','BRAVO']
    day=(k%144)/144; sun=np.maximum(0,np.cos(2*np.pi*(day-.5))); temp=17+7*np.cos(2*np.pi*(day-.62))+2*np.sin(k/210); wind=15+4*np.sin(k/53)+2*np.cos(k/17); pressure=920+4*np.sin(k/180)+2*np.cos(k/70)
    truth=[]; meta=[]
    def expected(s,c,a,b,issue,action='exclude',factor=None): truth.append(dict(station_id=s,channel=c,start=t[a],end=t[b],issue=issue,action=action,factor=factor))
    for i,s in enumerate(ids):
        lat=35+i*.015; lon=0+i*.015; z=800+i*35 if i!=4 else 2000
        tt=temp-.0065*(z-800)+rng.normal(0,.25,n); pp=pressure*np.exp(9.80665*(800-z)/(287.05*((tt+temp)/2+273.15)))+rng.normal(0,.12,n)
        d=pd.DataFrame(dict(timestamp_utc=t,temp_c=tt,rh_pct=55-15*sun+rng.normal(0,1,n),pressure_hpa=pp,wind_kmh=wind*(1+i*.015)+rng.normal(0,.25,n),wind_dir_deg=(180+25*np.sin(k/90)+rng.normal(0,2,n))%360,rain_mm=np.where((k%700)<8,.2,0),ghi_wm2=700*sun))
        # Conservative solar envelope: zero outside local daylight, independent of checker.
        d.loc[(day<.25)|(day>.75),'ghi_wm2']=0
        if i==0:
            if case=='spike': d.loc[cut,'temp_c']=90; expected(s,'temp_c',cut,cut,'range screen')
            if case=='flatline': d.loc[cut:cut+143,'temp_c']=12; expected(s,'temp_c',cut,cut+143,'flatline candidate')
            if case=='humidity': d.loc[cut:cut+143,'rh_pct']=105; expected(s,'rh_pct',cut,cut+143,'humidity')
            if case in ('pressure','few_peers','multiple_steps'):
                d.loc[cut:,'pressure_hpa']+=7
                if case=='multiple_steps':
                    stop=cut+4*144; d.loc[stop:,'pressure_hpa']-=7; expected(s,'pressure_hpa',cut,stop-1,'calibration shift','correct',7)
                elif case=='pressure': expected(s,'pressure_hpa',cut,end,'calibration shift','correct',7)
            if case=='wind': d.loc[cut:,'wind_kmh']*=.4; expected(s,'wind_kmh',cut,end,'calibration shift','correct',2.5)
            if case=='clock': d.loc[cut:,'timestamp_utc']-=pd.Timedelta(hours=4); expected(s,'all',cut,end,'clock reset','correct',14400)
            if case=='gap': d=d.drop(index=range(cut,cut+18)); expected(s,'all',cut,cut+17,'missing observations')
            if case=='duplicate': d=pd.concat([d,d.iloc[cut:cut+12]],ignore_index=True); expected(s,'all',cut,cut+11,'duplicate observations','correct')
        d.timestamp_utc=d.timestamp_utc.dt.strftime('%Y-%m-%d %H:%M:%S'); d.to_csv(root/'data'/f'{s}.csv',index=False)
        meta.append(dict(station_id=s,name=s,lat=lat,lon=lon,elevation_m=z,installed='2024-01-01',logger_interval_min=10))
        lines=[]
        for j in range(0,n,6):
            gps=t[j]; logger=gps-pd.Timedelta(hours=4) if case=='clock' and i==0 and j>=cut else gps
            prefix=logger.strftime('%Y-%m-%d %H:%M:%S')+','; hh=gps.strftime('%H%M%S'); xy=f'{coord(lat)},N,{coord(lon)},E'
            lines.append(prefix+sentence(f'GPRMC,{hh},A,{xy},0.0,0.0,{gps:%d%m%y},,,A'))
            lines.append(prefix+sentence(f'GPGGA,{hh},{xy},1,08,1.0,{z},M,0,M,,'))
        (root/'gps'/f'{s}.nmea').write_text('\n'.join(lines)+'\n')
    pd.DataFrame(meta).to_csv(root/'stations.csv',index=False); (root/'maintenance_log.md').write_text('# Synthetic test: no maintenance evidence\n'); (root/'README.md').write_text('Synthetic weather data; 10-minute UTC observations.\n')
    return truth

def evaluate(flags,truth):
    used=set(); details=[]
    for e in truth:
        options=[]
        for j,f in flags.iterrows():
            if j in used or f.station_id!=e['station_id'] or f.channel!=e['channel']: continue
            if e['issue'] not in f.issue and not(e['issue']=='humidity' and 'range screen' in f.issue): continue
            a,b=pd.to_datetime(f.start_utc,utc=True),pd.to_datetime(f.end_utc,utc=True); step=pd.Timedelta(minutes=10)
            overlap=max(pd.Timedelta(0),min(b,e['end'])-max(a,e['start'])+step); union=max(b,e['end'])-min(a,e['start'])+step
            if overlap>pd.Timedelta(0): options.append((overlap/union,j,a,b))
        if not options: details.append(dict(issue=e['issue'],matched=False,passed=False)); continue
        iou,j,a,b=max(options); used.add(j); f=flags.loc[j]; error=None
        if e['factor'] is not None:
            pattern = {
                'clock reset': r'adding (-?\d+(?:\.\d+)?) seconds',
                'calibration shift': r'(?:subtract |multiply by )(-?\d+(?:\.\d+)?)'
            }[e['issue']]

            m = re.search(pattern, f.note)

            error = (
                abs(float(m.group(1)) - e['factor']) / abs(e['factor'])
                if m else None
            )
        boundary=abs((a-e['start']).total_seconds())/60; end_error=abs((b-e['end']).total_seconds())/60
        details.append(dict(issue=e['issue'],matched=True,iou=float(iou),start_error_minutes=boundary,end_error_minutes=end_error,action=f.action,relative_correction_error=error,passed=bool(iou>=.8 and boundary<=60 and end_error<=60 and f.action==e['action'] and (e['factor'] is None or error is not None and error<=.15))))
    return details,len(flags)-len(used)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checker',default='checker.py'); p.add_argument('--out',default='research/local_outputs/phase5a'); p.add_argument('--case',action='append'); args=p.parse_args(); checker=Path(args.checker).resolve(); out=Path(args.out).resolve(); out.mkdir(parents=True,exist_ok=True)
    cases=args.case or ['healthy','spike','flatline','humidity','pressure','wind','clock','gap','duplicate','few_peers','multiple_steps']; rows=[]; all_details={}
    for case in cases:
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp); pack=work/'pack'; truth=make_pack(pack,case); proc=subprocess.run([sys.executable,str(checker),str(pack)],cwd=work,capture_output=True,text=True,timeout=180)
            (out/f'{case}.log').write_text(proc.stdout+proc.stderr,encoding='utf-8'); row=dict(case=case,expected=len(truth),flags=0,matched=0,false_positive=0,passed=False)
            if proc.returncode==0 and (work/'flags.csv').exists():
                flags=pd.read_csv(work/'flags.csv',dtype=str,keep_default_na=False); flags.to_csv(out/f'{case}_flags.csv',index=False)
                schema=list(flags.columns)==COLS and flags.action.isin(['correct','exclude','keep']).all() and all(flags[c].str.fullmatch(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}').all() for c in ['start_utc','end_utc']) and (flags.start_utc<=flags.end_utc).all()
                if schema:
                    details,fp=evaluate(flags,truth); all_details[case]=details; row.update(flags=len(flags),matched=sum(x['matched'] for x in details),false_positive=fp,passed=bool(all(x['passed'] for x in details) and fp==0))
                else: row['error']='invalid schema'
            else: row['error']='checker failed; see log'
            rows.append(row); print(case, 'PASS' if row['passed'] else 'FAIL',flush=True)
    pd.DataFrame(rows).to_csv(out/'test_summary.csv',index=False); (out/'test_details.json').write_text(json.dumps(all_details,indent=2)); print(pd.DataFrame(rows).to_string(index=False))
    return 0 if all(r['passed'] for r in rows) else 1

if __name__=='__main__': sys.exit(main())
