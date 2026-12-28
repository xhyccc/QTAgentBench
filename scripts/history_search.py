"""Resolve authors through their focal work, never by a person-name search alone."""
import csv
import datetime
import json
import re
import subprocess
import time
import unicodedata
from pathlib import Path
from urllib.parse import urlencode

data = Path('data')
reports = list(csv.DictReader((data/'evidence.csv').open()))
hits = list(csv.DictReader((data/'hits.csv').open()))
log = []
finance = ('finance|financial|fintech|stock market|stock return|stock movement|stock price|'
           'stock prediction|stock selection|stock forecasting|stock ranking|asset pricing|'
           'asset allocation|market making|market microstructure|limit order|order book|'
           'return forecasting|investment|hedging|arbitrage|portfolio selection|portfolio optimization|'
           'portfolio management|credit risk|credit scoring|banking|cryptocurrency|bitcoin|'
           'algorithmic trading|quantitative trading|high frequency trading|trade execution|'
           'equity market|option pricing|volatility forecasting|alpha mining|factor investing|'
           'default prediction|bond market|mutual fund|exchange rate|securities market')


def write(name, rows):
    with (data/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def norm(s):
    return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',s.lower().replace('ł','l')))


def names(r):
    if r['venue']=='NeurIPS':
        return [' '.join(reversed(a.strip().split(', '))) for a in r['authors'].split(';')]
    return [a.strip() for a in re.split(r';| , |,\s+',r['authors'])]


def batches(items,n):
    for j in range(0,len(items),n):
        yield items[j:j+n]


def get(label,**params):
    time.sleep(1)
    url='https://api.openalex.org/works?'+urlencode(params)
    raw=subprocess.check_output(['curl','-fsSL','--max-time','55',url])
    obj=json.loads(raw)
    rows=obj['group_by'] if 'group_by' in params else obj['results']
    log.append(dict(date=datetime.date.today(),purpose=label,total=obj['meta']['count'],
                    returned=len(rows),url=url))
    write('history_queries.csv',log)
    print(label,len(rows),obj['meta']['count'],flush=True)
    return rows, obj['meta']['count']


def resolve():
    byline=[]
    for batch in batches(reports,10):
        phrases=['"'+ ' '.join(re.findall('[A-Za-z0-9]+',r['title'])[:9])+'"' for r in batch]
        works,_=get('focal',filter='title.search:'+' OR '.join(phrases),
                    select='id,doi,title,publication_year,authorships,type',per_page=60)
        for r in batch:
            doi=hits[int(r['id'])-1]['doi']
            candidates=[]
            for w in works:
                same_doi=bool(doi) and (w['doi'] or '').lower()=='https://doi.org/'+doi.lower()
                common={norm(a['author']['display_name']) for a in w['authorships']} & set(map(norm,names(r)))
                if same_doi or (norm(w['title'])==norm(r['title']) and len(common)>=min(2,len(names(r)))):
                    candidates.append((same_doi,w['type']!='preprint',len(common),w))
            best=max(candidates,key=lambda c:c[:3])[-1] if candidates else None
            for author in names(r):
                linked=[a for a in best['authorships'] if norm(a['author']['display_name'])==norm(author)] if best else []
                aid=linked[0]['author']['id'] if len(linked)==1 else ''
                byline.append(dict(id=r['id'],year=r['year'],name=author,
                                   focal_work=best['id'] if best else '',author_id=aid or ''))
    write('bylines.csv',byline)
    return byline


def search(byline):
    published='type:article|conference-paper|book-chapter'
    term=' OR '.join('"'+x+'"' for x in finance.split('|'))
    groups=[]
    evidence=[]
    for year in sorted({r['year'] for r in byline}):
        ids=sorted({r['author_id'].split('/')[-1] for r in byline if r['year']==year and r['author_id']})
        for batch in batches(ids,65):
            base='author.id:'+'|'.join(batch)+',to_publication_date:'+str(int(year)-1)+'-12-31,'+published
            prior,_=get('prior counts '+year,filter=base,group_by='author.id',per_page=200)
            totals={g['key'].split('/')[-1]:g['count'] for g in prior}
            matched=[]
            for page in range(1,6):
                rows,total=get('finance '+year,filter=base+',title.search:'+term,
                               select='id,title,doi,publication_year,authorships',per_page=100,
                               sort='publication_date:asc',page=page)
                matched.extend(rows)
                if len(matched)>=total:
                    break
            if len({w['id'] for w in matched}) != total:
                raise ValueError('Finance lookup incomplete or overlapping: '+year)
            for aid in batch:
                groups.append(dict(year=year,author_id='https://openalex.org/'+aid,
                    prior_count=totals.get(aid,''),complete=int(len(matched)==total)))
            for m in matched:
                for a in m['authorships']:
                    aid=a['author']['id'] or ''
                    if aid.split('/')[-1] in batch:
                        evidence.append(dict(year=year,author_id=aid,prior_work=m['id'],
                            prior_year=m['publication_year'],title=m['title'],doi=m['doi'] or '',
                            coauthors='; '.join(j['author']['display_name'] for j in m['authorships'] if j!=a),
                            units='; '.join(k['display_name'] for k in a['institutions'])))
    write('prior_counts.csv',groups)
    write('prior_hits.csv',evidence)


if __name__=='__main__':
    import sys
    if '--resume' in sys.argv:
        log.extend(row for row in csv.DictReader((data/'history_queries.csv').open()) if row['purpose']=='focal')
        search(list(csv.DictReader((data/'bylines.csv').open())))
    else:
        search(resolve())
