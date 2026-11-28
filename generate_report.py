"""Generate the Ridgeline coordinator report from the final checker CSV.
Usage: python generate_report.py --flags flags.csv --output report.pdf
Dependency: pip install reportlab
"""
import argparse
import csv
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.pdfgen.canvas import Canvas

# EDIT THESE TWO VALUES YOURSELF, THEN RUN THE SCRIPT AGAIN.
TECHNICIAN_STATION = "S05"
TECHNICIAN_DECISION = "I would first verify the station's actual location because its GPS coordinates differ from the registered location by 20.45 km. I would then check the humidity sensor against a reference instrument. These problems cannot be reliably resolved through software alone, making a physical visit valuable."
# Network scope is known from the assignment pack, not from flags.csv.
STATIONS = tuple(f'S{i:02d}' for i in range(1, 9))
PERIOD = '1 March - 11 April 2025'
TEAL = colors.HexColor('#175B60')
INK = colors.HexColor('#20343B')
GREEN = colors.HexColor('#398C80')
AMBER = colors.HexColor('#C48735')
PALE = colors.HexColor('#EDF4F3')
GRAY = colors.HexColor('#52656B')
W = A4[0] - 64


def load_flags(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['station_id','channel','start_utc','end_utc','issue','action','note']:
            raise ValueError('Unexpected flags.csv schema')
        rows = list(reader)
    for r in rows:
        if r['station_id'] not in STATIONS or r['action'] not in ('correct','exclude','keep'):
            raise ValueError('Unexpected station or action')
        a,b = (datetime.strptime(r[k], '%Y-%m-%d %H:%M') for k in ('start_utc','end_utc'))
        if a > b or not r['note']:
            raise ValueError('Invalid flag interval or evidence')
    return rows


def period(r):
    a,b = (datetime.strptime(r[k], '%Y-%m-%d %H:%M') for k in ('start_utc','end_utc'))
    fmt = lambda d: f'{d.day} {d:%b %H:%M}'
    return fmt(a) if a == b else f'{fmt(a)} - {fmt(b)}'


def match(note, pattern):
    m = re.search(pattern, note)
    if not m:
        raise ValueError(f'Unexpected checker evidence: {note}')
    return m.groups()


def describe(r):
    n, issue, ch = r['note'], r['issue'], r['channel']
    if issue == 'persistent calibration shift' and ch == 'pressure_hpa':
        v, = match(n, r'subtract ([\d.]+) hPa')
        return f'Subtract {v} hPa from pressure (estimated).'
    if issue == 'persistent calibration shift' and ch == 'wind_kmh':
        v, = match(n, r'multiply by (\d+(?:\.\d+)?)')
        return f'Multiply wind speed by {v} (estimated).'
    if issue == 'range screen' and ch == 'temp_c':
        v, = match(n, r'Observed ([-\d.]+) to')
        return f'Leave out abnormal temperature ({v} C).'
    if issue == 'isolated spike candidate':
        return 'Leave out isolated temperature spike.'
    if issue == 'flatline candidate':
        v,k = match(n, r'Constant ([-\d.]+) for (\d+) samples')
        return f'Leave out {k} identical temperature readings at {v} C.'
    if issue == 'rain blockage and release':
        a,b = match(n, r'deficits total ([\d.]+) mm before an isolated ([\d.]+) mm release')
        return f'Leave out rainfall: {a} mm less than nearby stations, then {b} mm released; timing uncertain.'
    if issue == 'location discrepancy':
        v, = match(n, r'differ from metadata by ([\d.]+) km')
        return f'Withhold listed location: GPS differs by {v} km.'
    if issue == 'persistent humidity anomaly':
        a,b = match(n, r'for (\d+) samples and exceeds peers by median ([\d.]+) percentage points')
        return f'Leave out humidity: {a} readings near saturation, {b} percentage points above nearby stations (median).'
    if issue == 'clock reset':
        a,b,c,d = match(n, r'adding (\d+) seconds to original rows from recorded (\d{4}-\d{2}-\d{2} \d{2}:\d{2}) onward.*change from (\d+) to (\d+)')
        return f'Add {int(a)/3600:g} hours to original rows from {b} onward in file order; nighttime sunlight errors {c} to {d}.'
    if issue == 'missing observations':
        v, = match(n, r'(\d+) expected observations')
        return f'Leave {v} missing readings blank.'
    if issue == 'duplicate observations':
        return 'Keep only the first copy of repeated readings.'
    return f'{r["action"].capitalize()} {ch}: {n}'


class OnePageCanvas(Canvas):
    def showPage(self):
        if self.getPageNumber() > 1:
            raise ValueError('Report exceeds one page; shorten the technician decision or review input.')
        super().showPage()


def generate(rows, output):
    counts = Counter(r['action'] for r in rows)
    affected = len({r['station_id'] for r in rows})
    styles = {k: ParagraphStyle(k, fontName='Helvetica', fontSize=s, leading=l, textColor=INK) for k,s,l in [('body',9,12),('small',8,10.3),('title',23,27),('section',12,15),('metric',23,25)]}
    def p(t, style='body'):
        return Paragraph(t, styles[style])
    story = [p('<font color="#175B60"><b>RIDGELINE WEATHER NETWORK / COORDINATOR BRIEFING</b></font>','small'), Spacer(1,5), p('<b>What can we trust this spring?</b>','title'), p(PERIOD+' | All times UTC','small'), Spacer(1,9)]
    metrics = [(f'{affected}/{len(STATIONS)}','Stations affected'),(len(rows),'Flagged problems'),(counts['correct'],'Correct'),(counts['exclude'],'Exclude')]
    t = Table([[p(f'<font color="#175B60"><b>{v}</b></font>','metric') for v,_ in metrics],[p(k,'small') for _,k in metrics]], colWidths=[W/4]*4)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),PALE),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,0),7),('BOTTOMPADDING',(0,1),(-1,1),8)]))
    story += [t,Spacer(1,8),p('<b>Use the network, but not the raw files unchanged.</b> Apply the listed corrections, leave unreliable readings out, and use other readings provisionally.'),Spacer(1,7)]
    d=Drawing(W,49)
    total=max(1,len(rows)); x=0
    for action,col in [('correct',GREEN),('exclude',AMBER),('keep',GRAY)]:
        width=W*counts[action]/total
        if width: d.add(Rect(x,30,width,10,fillColor=col,strokeColor=None))
        x+=width
    d.add(String(0,16,f'{counts["correct"]} correct',fontSize=9,fillColor=GREEN))
    d.add(String(110,16,f'{counts["exclude"]} exclude',fontSize=9,fillColor=AMBER))
    d.add(String(220,16,f'{counts["keep"]} keep',fontSize=9,fillColor=GRAY))
    d.add(String(0,3,'Counts represent flagged problems, not individual readings or severity.',fontSize=8,fillColor=GRAY))
    story += [d,p('<b>Station-by-station guidance</b>','section'),Spacer(1,4)]
    data=[[p('<b>Station</b>','small'),p('<b>Flags</b>','small'),p('<b>What to do for the spring summary</b>','small')]]
    for s in STATIONS:
        rr=[r for r in rows if r['station_id']==s]
        cc=Counter(r['action'] for r in rr)
        # Group isolated spikes and range screens, retaining each exact time.
        parts=[]
        for issue in dict.fromkeys(r['issue'] for r in rr):
            group=[r for r in rr if r['issue']==issue]
            if issue in ('isolated spike candidate','range screen') and len(group)>1 and len({describe(r) for r in group})==1:
                parts.append(escape(describe(group[0]))+' <font color="#52656B">('+ '; '.join(period(r) for r in group)+')</font>')
            else:
                for r in group:
                    parts.append(escape(describe(r))+' <font color="#52656B">('+period(r)+')</font>')
        bar=Drawing(48,22)
        xx=0
        for a,col in [('correct',GREEN),('exclude',AMBER),('keep',GRAY)]:
            ww=46*cc[a]/max(1,max(Counter(r['station_id'] for r in rows).values(),default=1))
            if ww: bar.add(Rect(xx,3,ww,6,fillColor=col,strokeColor=None))
            xx+=ww
        bar.add(String(0,13,str(len(rr)),fontSize=9,fillColor=INK))
        data.append([p(f'<b>{s}</b>'),bar,p('<br/>'.join(parts) if parts else 'No detected problem; use provisionally.','small')])
    t=Table(data,colWidths=[48,58,W-106]); t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),PALE),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F5F8F8')]),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,0),(-1,0),.7,TEAL)]))
    story += [t,Spacer(1,9)]
    decision=escape(TECHNICIAN_DECISION.strip()) or '________________________________________________________________<br/>________________________________________________________________'
    station=escape(TECHNICIAN_STATION.strip()) or '________________'
    visit=Table([[p('<b>One technician / One hour next week</b>','section')],[p(f'<b>Chosen station:</b> {station}')],[p(f'<b>First task and reason:</b> {decision}')]],colWidths=[W])
    visit.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),PALE),('BOX',(0,0),(-1,-1),.6,TEAL),('LEFTPADDING',(0,0),(-1,-1),9),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
    story += [visit,Spacer(1,7),p('Unflagged data are not guaranteed fault-free. Pressure and wind corrections are estimates, not reference-instrument calibrations. Source: final checker flags.csv.','small')]
    tmp=output.with_suffix('.tmp.pdf')
    try:
        doc=SimpleDocTemplate(str(tmp),pagesize=A4,leftMargin=26,rightMargin=26,topMargin=26,bottomMargin=26,title='Ridgeline Weather Network - Spring report')
        doc.build(story,canvasmaker=OnePageCanvas)
        tmp.replace(output)
    finally:
        if tmp.exists(): tmp.unlink()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flags',type=Path,default=Path('flags.csv'))
    parser.add_argument('--output',type=Path,default=Path('report.pdf'))
    args=parser.parse_args()
    rows=load_flags(args.flags)
    generate(rows,args.output)
    print(f'Created {args.output}: {len(rows)} flags; {dict(Counter(r["action"] for r in rows))}')
