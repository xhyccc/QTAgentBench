"""Derive the nested screen from frozen records. Optional --scan checks local copies."""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

from figures import read
from screen_audit import PATTERN

codes = {r['id']:r for r in csv.DictReader(open('data/agent_codes.psv'),delimiter='|')}
parent = {r['id']:r for r in read('evidence')}
extra = {r['id']:r for r in read('recovered')}
history = {r['id']:r for r in read('team_history')}
records = {r['id']:r for r in read('screening')}
reject = {
    '87':'Market sequence model, not an LLM action loop',
    '133':'LLM task benchmark without qualifying trading workflow',
    '147':'News dataset and prediction',
    '157':'LLM features rather than delegated action',
    '180':'Human recommendation benchmark',
    '181':'Forecasting with event inputs',
    '183':'LOB diagnostics rather than an LLM policy',
    '204':'Strategy code generation, not a demonstrated iterative strategy agent',
    '208':'Text-paired data resource',
    '210':'Multimodal forecasting',
    '238':'Position paper without an evaluated agent',
    '242':'Return forecasting',
    '251':'Reasoned sequence forecast, followed by portfolio construction',
    '257':'GFlowNet policy, LLM comparator only'}
assert not parent.keys() & extra.keys()
assert not codes.keys() & reject.keys()
screen, rows = [], []
for i in sorted(parent.keys() | extra.keys(),key=int):
    hit = i in codes or i in reject
    if '--scan' in sys.argv:
        path = Path(sys.argv[-1])/('text' if i in parent else 'supplement')/(i+'.txt')
        text = ' '.join(' '.join(path.read_text().split('\f')[:4]).split())
        assert bool(re.search(PATTERN,text,re.I)) == hit, i
    r = records[i]
    screen.append(dict(id=i,title=r['title'],pool='parent' if i in parent else 'recovery',
                       lexical_hit=int(hit),decision='include' if i in codes else reject.get(i,'No early LLM marker')))
    if i not in codes:
        continue
    details = parent.get(i,{})
    rows.append({**codes[i], 'year':r['year'],'venue':r['venue'],'title':r['title'],'record':r['url'],
                 'copy':details['copy'] if details else extra[i]['url'],
                 'team':details['team'] if details else {'249':'UX','255':'CU'}[i],
                 'history':history[i]['history'] if details else ('Prior finance' if i=='255' else 'Unresolved'),
                 'anchor':history[i]['source'] if details else (records['172']['url'] if i=='255' else ''),
                 'artifact_page':details.get('checked_page','')})
assert len(screen)==93 and len(rows)==len(codes)==15 and sum(r['lexical_hit'] for r in screen)==29
for name,values in [('agent_screen',screen),('agent_evidence',rows)]:
    with open(f'data/{name}.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=values[0].keys())
        w.writeheader()
        w.writerows(values)
for field in ['role','endpoint','step','form','year','venue','history','team']:
    print(field,dict(Counter(r[field] for r in rows)))
with open('generated/agent_rows.tex','w') as f:
    for r in rows:
        f.write(r['short']+r'~\cite{p'+r['id']+'} & '+r['venue']+' '+r['year'][-2:]+' & '+
                ' & '.join(r[k] for k in ['step','team','form','endpoint','pages'])+r' \\'+'\n')
