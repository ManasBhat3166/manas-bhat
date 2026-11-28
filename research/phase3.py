import argparse
from pathlib import Path
import pandas as pd
from weather_qc.clock_refinement import refine_clock_correction
from weather_qc.sensor_checks import inspect, SENSORS

def main():
    p=argparse.ArgumentParser()
    p.add_argument('pack',type=Path)
    p.add_argument('clock_candidates',type=Path)
    p.add_argument('--out',type=Path,default=Path('research/local_outputs/phase3'))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    meta=pd.read_csv(args.pack/'stations.csv',dtype={'station_id':str})
    gps=pd.read_csv(args.clock_candidates,dtype={'station_id':str})
    findings=[]; audit=[]
    for row in meta.itertuples(index=False):
        sid=row.station_id; minutes=float(row.logger_interval_min)
        if minutes<=0: raise ValueError('Invalid sampling interval')
        raw=pd.read_csv(args.pack/'data'/f'{sid}.csv')
        d=raw.copy(); d['timestamp_utc']=pd.to_datetime(d.timestamp_utc,utc=True,errors='coerce')
        segments=gps[gps.station_id.eq(sid)]
        evidence=None
        if len(segments)==1:
            d,evidence=refine_clock_correction(d,segments.iloc[0],minutes)
        if len(segments) and evidence is None:
            audit.append(dict(station_id=sid,status='unresolved_clock',raw_rows=len(raw)))
            continue
        # Drop identical copies only after clock validation.
        before=len(d); d=d.drop_duplicates(subset=['timestamp_utc',*SENSORS])
        if d.timestamp_utc.isna().any() or d.timestamp_utc.duplicated().any() or not d.timestamp_utc.is_monotonic_increasing:
            audit.append(dict(station_id=sid,status='unresolved_timeline',raw_rows=len(raw)))
            continue
        audit.append(dict(station_id=sid,status='ready',raw_rows=len(raw),analysis_rows=len(d),duplicates_removed=before-len(d),correction_seconds=evidence['refined_correction_seconds'] if evidence else 0,affected_records=evidence['affected_records'] if evidence else 0))
        findings.extend(inspect(sid,d,minutes))
    a=pd.DataFrame(audit); f=pd.DataFrame(findings,columns=['station_id','channel','start_utc','end_utc','issue','records','evidence'])
    a.to_csv(args.out/'timeline_audit.csv',index=False); f.to_csv(args.out/'sensor_candidates.csv',index=False)
    summary=a.to_string(index=False)+'\n\n'+f.to_string(index=False)
    (args.out/'phase3_summary.txt').write_text(summary,encoding='utf-8'); print(summary)
if __name__=='__main__': main()
