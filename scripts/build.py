"""Offline audit, evidence tables and BibTeX, tied to the frozen hits.csv."""
import csv
import re
import json
from pathlib import Path
from collections import Counter

if __package__:
    from .bibliographic_checks import checked_rows
else:
    from bibliographic_checks import checked_rows

data = Path('data')
gen = Path('generated')
gen.mkdir(exist_ok=True)


def read(name):
    with (data/name).open() as f:
        return list(csv.DictReader(f, delimiter='|' if name.endswith('psv') else ','))


def save(name, rows):
    with (data/name).open('w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


hits = dict(enumerate(read('hits.csv'),1))
tries = read('retrieval.csv')
sought = {int(r['id']) for r in tries}
texts = {int(r['id']):r for r in tries if r['sha256']}
codes = read('codes.psv')
included = {int(r['id']):r for r in codes}
excluded = {
    40:'Version uncertain: changed FETILDA title and author list, p1',
    51:'Version uncertain: changed RAGIC title and model designation, p1',
    167:'Doctoral consortium rather than research paper, p1',
    170:'Fund sales and merchandise volume, not trading, p8',
    175:'Financial NLP; stock selection proposed rather than evaluated, p9',
    203:'General finance reasoning and integrity, no clear trading endpoint, p3',
    216:'Bank customer event prediction rather than traded assets, p6',
    248:'Fraud, earnings and industry tasks, p4'}
assert len(hits)==sum(int(row['hits']) for row in read('queries.csv'))==266
assert len({re.sub('[^a-z0-9]','',r['title'].lower()) for r in hits.values()})==len(hits)
dois=[r['doi'].lower() for r in hits.values() if r['doi']]
assert len(set(dois))==len(dois)
assert len(included)==len(codes) and not included.keys() & excluded.keys()
assert included.keys() | excluded.keys() == texts.keys()
assert (len(sought),len(texts),len(included))==(148,93,85)
print('Records, sought, unavailable, assessed, excluded, included:',
      len(hits),len(sought),len(sought-texts.keys()),len(texts),len(excluded),len(codes))

def reject(i):
    if i in [7,10,11,55,57,72,101,129,151,171,198]:
        return 'Abstract, workshop or event'
    if i in [9,15,17,19,21,46,65,73,76,80,85,86,89,96,102,106,111,117,119,121,
             125,126,128,132,143,145,146,154,163,166,174,179,191,192,209,211,214,
             215,243,253,254,258,264]:
        return 'No direct tradable target evident (e.g. credit, fraud, QA, finance event)'
    return 'Nonfinancial task, other market design or lexical false positive'


screen, evidence = [], []
iclr = {195:'Junjie Li; Yang Liu; Weiqing Liu; Shikai Fang; Lewen Wang; Chang Xu; Jiang Bian',
        251:'Kelvin J.L. Koa; Jan Chen; Yunshan Ma; Huanhuan Zheng; Tat-Seng Chua',
        252:'Zifan Song; Kaitao Song; Guosheng Hu; Ding Qi; Junyao Gao; Xiaohua Wang; Dongsheng Li; Cairong Zhao'}
checked = {int(r['id']):r['url'] for r in read('resource_checks.csv') if r['status']=='200'}
for i,h in hits.items():
    stage = ('screen-out' if i not in sought else 'not retrieved' if i not in texts
             else 'text excluded' if i in excluded else 'included')
    screen.append(dict(id=i,year=h['year'],venue=h['venue'],title=h['title'],url=h['url'],
                       status=stage,reason=reject(i) if i not in sought else excluded.get(i,'')))
    if i not in included:
        continue
    c,t = included[i],texts[i]
    assert all(0 < int(p) <= int(t['pages']) for p in c['pages'].split(','))
    assert set(c['team'])<=set('CFNTUQX') and c['step'] in 'DSPREVO'
    assert c['eval'] in 'NFOBXILA' and c['form'] in 'MPGHTRS'
    evidence.append({**screen[-1],**c,'authors':iclr.get(i,h['authors'] or t['authors']),
        'copy':t['attempt'],'version':'author' if 'arxiv.org' in t['attempt'] else 'proceedings',
        'checked_page':checked.get(i,''),'live_status':{225:'simulated funds',252:'live claim, funding unclear',
            66:'explicit real account'}.get(i,'not established'),
        'live_performance':{252:'annual rate, Sharpe, drawdown',66:'relative return'}.get(i,'not established'),
        'net_cash_pnl':'not established','production_operations':'not established',
        'incident_remedy_retest':'not established','human_review':'pending'})
save('screening.csv',screen)
save('evidence.csv',evidence)
assert all(r['authors'] for r in evidence)
assert len(checked)==13 and set(checked)<=included.keys()
steps = dict(zip('DSPREVO',['Data','Signal','Portfolio','Risk','Execution','Validation','Operations']))
def group(r):
    t = r['team']
    if set(t)&set('FQ'):
        return 'Finance-linked'
    if 'T' in t:
        return 'Tech, no F/Q'
    if t=='C':
        return 'Computing only'
    if set(t)<=set('CN'):
        return 'Other known academic'
    return 'Unresolved remainder'


def table(filename,groups,columns,key):
    rows=[]
    for label, subset in list(groups.items())+[('Total',evidence)]:
        vals = Counter(r[key] for r in subset)
        assert sum(vals[k] for k in columns)==len(subset)
        rows.append([label,len(subset)]+[vals[k] for k in columns])
    out = [' & '.join(map(str,row))+r' \\' for row in rows]
    out.insert(-1,r'\midrule')
    (gen/(filename+'.tex')).write_text('\n'.join(out)+'\n')
    with (data/(filename+'.csv')).open('w',newline='') as f:
        csv.writer(f).writerows([['group','n',*columns]]+rows)


by_step = {v:[r for r in evidence if r['step']==k] for k,v in steps.items()}
by_team = {g:[r for r in evidence if group(r)==g] for g in sorted(set(map(group,evidence)))}
table('topic_eval',by_step,'NFOBXILA','eval')
table('topic_form',by_step,'MPGHTRS','form')
table('team_topic',by_team,steps,'step')
table('team_eval',by_team,'NFOBXILA','eval')
table('team_sets',{s:[r for r in evidence if r['team']==s] for s in sorted({r['team'] for r in evidence})},steps,'step')
table('versions',{s:[r for r in evidence if r['version']==s] for s in ('author','proceedings')},'NFOBXILA','eval')
save('coverage.csv',[dict(venue=v,**{s:sum(r['venue']==v and r['status']==s for r in screen)
    for s in ['included','text excluded','not retrieved','screen-out']})
    for v in 'AAAI IJCAI AIJ JAIR NeurIPS ICML ICLR JMLR KDD TKDE TKDD JASA JRSSB Biometrika AoS'.split()])

def tex(s):
    s = re.sub(r'<[^>]+>', '', str(s)).replace('{','').replace('}','')
    return re.sub(r'([&%#_$])',r'\\\1',s).replace('ł',r'{\l}').replace('Ł',r'{\L}')


def entry(style,key,fields):
    return '@'+style+'{'+key+',\n'+',\n'.join('  '+k+' = {'+
        (str(v) if k in ('url','doi') else tex(v))+'}' for k,v in fields.items())+'\n}\n'


bib = [entry('article',k,v) for k,v in json.loads((data/'guidelines.json').read_text()).items()]
metadata = checked_rows()
journals = {'AoS':'The Annals of Statistics','JASA':'Journal of the American Statistical Association',
            'TKDE':'IEEE Transactions on Knowledge and Data Engineering'}
for r in evidence:
    v,i = r['venue'],int(r['id'])
    authors = r['authors'].split(';') if ';' in r['authors'] else r['authors'].split(',')
    if v=='NeurIPS':
        authors=r['authors'].split(';')
    fields = dict(author=' and '.join(a.strip() for a in authors),title=r['title'],year=r['year'])
    if v in journals:
        fields['journal']=journals[v]
    else:
        fields['booktitle']={'NeurIPS':'Advances in Neural Information Processing Systems',
            'ICML':'Proceedings of the International Conference on Machine Learning',
            'ICLR':'International Conference on Learning Representations',
            'KDD':'ACM SIGKDD Conference on Knowledge Discovery and Data Mining',
            'IJCAI':'Proceedings of the International Joint Conference on Artificial Intelligence',
            'AAAI':'Proceedings of the AAAI Conference on Artificial Intelligence'}[v]
    if hits[i]['doi']:
        fields['doi']=hits[i]['doi']
    else:
        fields['url']=r['url']
    style = 'article' if v in journals else 'inproceedings'
    record = metadata.get(i)
    if record and record['title_match'] in ('exact', 'whitespace_only'):
        # This overlay affects the cited version only. Never rewrite screening or author-history data.
        if record['doi']:
            fields['doi'] = record['doi']
            fields.pop('url', None)
        if v == 'AAAI':
            style = 'article'
            fields['journal'] = fields.pop('booktitle')
            fields['author'] = ' and '.join(record['source_authors'].split('; '))
        elif style == 'inproceedings' and record['container']:
            fields['booktitle'] = record['container']
        if v == 'TKDE' and record['volume'] and record['year']:
            fields['year'] = record['year']
        for field in ('volume', 'number', 'pages', 'publisher'):
            if record[field] and not (field == 'publisher' and style == 'article'):
                fields[field] = record[field]
    bib.append(entry(style,'p'+str(i),fields))
Path('corpus.bib').write_text('\n'.join(bib))
