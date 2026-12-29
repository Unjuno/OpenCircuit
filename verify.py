"""Standard-library checks on published records; run from anywhere."""
import csv, json, ast
from pathlib import Path
root = Path(__file__).resolve().parent / 'experiments'
for f in root.rglob('*.py'):
    ast.parse(f.read_text(), filename=str(f))
for f in root.rglob('*.jsonl'):
    for line in f.read_text().splitlines():
        json.loads(line)
for f in root.rglob('*.csv'):
    with f.open(newline='') as stream:
        data = list(csv.reader(stream))
    assert len(data)>1 and all(len(row)==len(data[0]) for row in data), f
    if f.parent.name=='01':
        assert len(data)==145
for task in ['digits','sum']:
    with (root/'10'/f'{task}_policies.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==150
    for r in rows:
        assert int(r['correct'])-int(r['base'])==int(r['rescue'])-int(r['harm'])
    net=[r for r in rows if r['mode']=='local_both' and r['policy']=='net']
    assert len(set(r['seed'] for r in net))==10
    totals=[sum(int(r[k]) for r in net) for k in ['n','correct','base','rescue','harm']]
    assert totals==([7500,6228,5870,460,102] if task=='sum' else [2700,2139,2142,25,28])
    print(task,totals)
print('Record checks passed')
