"""Offline history coding. A report is negative only if every author is covered."""
import csv
from collections import Counter
from pathlib import Path
from history_search import data, reports, norm, names, write


def read(name):
    with (data/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


bylines=read('bylines')
matches=read('prior_hits')
counts=read('prior_counts')
assert all(r['complete']=='1' for r in counts)
prior={(r['year'],r['author_id']):r['prior_count'] for r in counts}
prior.update({(r['year'],r['author_id']):r['count'] for r in read('negative_checks')})
checks={(r['id'],r['name']):r for r in read('profile_checks') if r['prior_title']}
# One topical anchor per report, selected after inspecting titles and linkage.
# Keep uncertain homonyms and purely corporate-name matches out of both groups.
anchors=dict(x.split(':') for x in """
23:7133210754 31:7133210754 33:2915043312 54:4385767666 66:2047726268
77:2536099191 78:4405828000 108:3121164281 122:2952277250 127:2915043312
139:4205372916 140:4293039033 141:3126162951 142:2768801879 150:7133210754
152:7133210754 153:3200523081 155:4283380329 156:4283380329 158:7133250040
161:7133250040 162:4224996103 164:4302307947 165:2891155381 176:3087587740
178:4404782487 180:4385572697 181:2566694438 183:4388994363 185:4388282470
186:4206743074 187:4403582379 190:4403577789 193:4391093095 194:4306316902
197:7133210754 204:4396723154 205:7133210754 207:4281393001 208:4416232964
213:4401110533 218:4412448493 221:4396723154 222:4401863645 227:4416232566
229:4416232539 239:4403577789 244:4404351509 251:4386435775 260:4401863645
266:4400799750
""".split())

authors,teams=[],[]
for r in reports:
    i=r['id']
    people=[b for b in bylines if b['id']==i]
    assert [p['name'] for p in people]==names(r)
    members=[]
    for p in people:
        key=(p['year'],p['author_id'])
        n=prior.get(key,'')
        hits=[m for m in matches if (m['year'],m['author_id'])==key
              and m['prior_work']!=p['focal_work'] and norm(m['title'])!=norm(r['title'])]
        assert all(int(m['prior_year'])<int(r['year']) for m in hits)
        support=next((m for m in hits if m['prior_work']=='https://openalex.org/W'+anchors.get(i,'')),None)
        check=checks.get((i,p['name']))
        if check:
            assert int(check['year'])<int(r['year'])
            status,title,source='prior finance',check['prior_title'],check['publication_list']
        elif support:
            status,title,source='prior finance',support['title'],support['prior_work']
        else:
            title=source=''
            if hits:
                status='unadjudicated hits'
            elif p['author_id'] and len(p['name'].split())>=2 and n and int(n)>0:
                status='no finance found'
            else:
                status='insufficient history'
        members.append({**p,'prior_count_if_available':n,'finance_candidates':len(hits),
                        'status':status,'anchor':title,'source':source})
    authors.extend(members)
    positive=[a for a in members if a['status']=='prior finance']
    if i in anchors:
        assert positive,i
    negatives=sum(a['status']=='no finance found' for a in members)
    group='Prior finance' if positive else 'Pure tech proxy' if negatives==len(members) else 'Unresolved'
    teams.append(dict(id=i,year=r['year'],title=r['title'],affiliation_set=r['team'],
        history=group,step=r['step'],evaluation=r['eval'],authors=len(members),
        linked=sum(bool(a['author_id']) for a in members),negative_searches=negatives,
        anchor_author=positive[0]['name'] if positive else '',
        anchor_title=positive[0]['anchor'] if positive else '',source=positive[0]['source'] if positive else ''))

write('author_history.csv',authors)
write('team_history.csv',teams)
assert len(teams)==85 and len(authors)==489
rows=[]
for g in ['Pure tech proxy','Prior finance','Unresolved']:
    subset=[r for r in teams if r['history']==g]
    summary={'group':g,'n':len(subset),**Counter({s:sum(r['step']==s for r in subset) for s in 'DSPREVO'}),
             'forecast_only':sum(r['evaluation']=='F' for r in subset)}
    rows.append(summary)
    print(summary)
write('history_topic.csv',rows)
Path('generated/history_topic.tex').write_text(''.join(' & '.join(map(str,row.values()))+r' \\'+'\n' for row in rows))
print('Pure tech:',[(r['id'],r['evaluation']) for r in teams if r['history']=='Pure tech proxy'])
for code in ['C','U']:
    print(code,Counter(r['history'] for r in teams if r['affiliation_set']==code))
