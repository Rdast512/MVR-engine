# Mean of lab CSV metrics per config and case (jitter-off bias rows merged with their config).
# Usage: python -I tools/lab_table.py build/cafe-release/logs/lab/<plan>.csv std,flicker,rises,riseSize
import csv, collections, statistics as st, sys
rows=list(csv.DictReader(open(sys.argv[1],encoding='utf-8')))
metrics=sys.argv[2].split(',')
def norm(c): return c.replace(' frame.jitter=off','').replace('di=shipped gi=shipped frame=shipped','BASE').replace('di=tuned gi=shipped frame=shipped','T').replace('frame.','f.')
cfgs=[]
for r in rows:
    n=norm(r['config'])
    if n not in cfgs: cfgs.append(n)
cases=[]
for r in rows:
    if r['case'] not in cases: cases.append(r['case'])
def f(x):
    try: return float(x)
    except: return None
data=collections.defaultdict(list)
for r in rows: data[(norm(r['config']),r['case'])].append(r)
for metric in metrics:
    print(f'\n== {metric}')
    print(f"{'config':40s}"+''.join(f'{c.split(".")[0][:2]+"."+c.split(".")[1][:8]:>12s}' for c in cases))
    for c in cfgs:
        out=[]
        for case in cases:
            v=[f(r[metric]) for r in data[(c,case)] if f(r[metric]) is not None]
            out.append(f'{st.mean(v):12.3f}' if v else f"{'-':>12s}")
        print(f'{c[:40]:40s}'+''.join(out))
