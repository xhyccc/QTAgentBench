"""Supplemental journal and conference searches. Save a new snapshot, never re-key the core."""
import csv
import hashlib
import html
import json
import re
import sys
import time
from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

import requests


JOURNALS = {
    'S33323087':'Management Science', 'S125775545':'Operations Research',
    'S165318533':'INFORMS Journal on Computing', 'S55826652':'Mathematics of Operations Research',
    'S202812398':'Information Systems Research', 'S163534328':'Marketing Science',
    'S81410195':'Manufacturing & Service Operations Management', 'S2764807039':'Service Science',
    'S140455145':'INFORMS Journal on Applied Analytics', 'S33235364':'Decision Analysis',
    'S4210183760':'Strategy Science', 'S30698027':'IEEE Transactions on Knowledge and Data Engineering',
    'S2729999759':'Transactions of the Association for Computational Linguistics',
}
BOOKS = {
    'WWW': ['3543507','3589334','3696410','3774904'],
    'WWW Companion': ['3543873','3589335','3701716','3774905'],
    'WSDM': ['3539597','3616855','3701551','3773966','3779211'],
    'ICAIF': ['3604237','3677052','3768292','3858063'],
}
MARKET = re.compile(r'\b(stock(?:s|agent)?|trad(?:e|ers?|ing)|invest(?:ing|ors?|ments?)|financ\w*|'
                    r'portfolios?|market making|price impact|order book|market impact|arbitrage|'
                    r'asset pricing|asset allocation|hedging|backtest\w*|alpha (?:factor\w*|mining|discovery)|'
                    r'cryptocurrenc\w*|bitcoin|equity markets?|earnings calls?)\b',re.I)
AGENT = re.compile(r'\b(?:llms?|agents?|agentic|language models?|GPT\w*|ChatGPT|generative ai|multiagent)\b',re.I)
START, END='2023-01-01','2026-12-17'
log,records=[],{}


def write(file,items):
    with file.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=items[0].keys())
        writer.writeheader()
        writer.writerows(items)


def fetch(url,**params):
    time.sleep(1.1)
    r=requests.get(url,params=params,timeout=65)
    if r.status_code in (429,502,503,504):
        time.sleep(6)
        r=requests.get(url,params=params,timeout=65)
    r.raise_for_status()
    return r


def record(r,scope,total,seen,matched):
    log.append(dict(date=date.today().isoformat(),scope=scope,total=total,rows=seen,matched=matched,
                    url=r.url,sha256=hashlib.sha256(r.content).hexdigest()))
    write(out/'queries.csv',log)
    if records:
        write(out/'candidates.csv',list(records.values()))
    print(scope,total,seen,matched,flush=True)


def clean(s):
    return ' '.join(html.unescape(re.sub('<[^>]*>','',s or '')).split())


def add(scope,venue,year,title,doi,url,authors='',abstract='',pdf='',pages='',book=''):
    key=doi.lower() if doi else re.sub(r'\W','',title.lower())
    if key in records:
        row=records[key]
        if scope not in row['routes'].split(';'):
            row['routes']+=';'+scope
        if abstract and not row['abstract']:
            row['abstract']=clean(abstract)
        if pdf and not row['pdf']:
            row['pdf']=pdf
    else:
        records[key]=dict(routes=scope,venue=venue,year=year,title=clean(title),doi=doi.lower(),url=url,
                          authors=authors,abstract=clean(abstract),pdf=pdf,pages=pages,book=book)


def journals():
    terms={
        'language':'title_and_abstract.search:("large language model" OR "language models" OR LLM OR GPT OR ChatGPT OR "generative AI") AND (stock OR trading OR financial OR investment OR portfolio OR investor OR finance)',
        'market':'title.search:stock OR trading OR investor OR portfolio OR liquidity OR "limit orders" OR "order book" OR volatility OR execution OR "price impact" OR "market impact" OR "market making" OR "asset pricing" OR "earnings calls" OR "order flow" OR "transaction costs" OR "alpha mining"',
    }
    for label,term in terms.items():
        scope='OpenAlex '+label
        filters=f'from_publication_date:{START},to_publication_date:{END},primary_location.source.id:'+'|'.join(JOURNALS)+','+term
        ids=set()
        for page in range(1,10):
            r=fetch('https://api.openalex.org/works',filter=filters,per_page=100,page=page,
                    sort='publication_date:asc',select='id,title,doi,publication_year,primary_location,best_oa_location,authorships,abstract_inverted_index,biblio')
            result=r.json()
            total=result['meta']['count']
            for work in result['results']:
                ids.add(work['id'])
                source=work['primary_location']['source']['id'].split('/')[-1]
                inv=work['abstract_inverted_index'] or {}
                abstract=' '.join(w for _,w in sorted((p,w) for w in inv for p in inv[w]))
                doi=(work['doi'] or '').removeprefix('https://doi.org/')
                add(scope,JOURNALS[source],work['publication_year'],work['title'],doi,work['doi'] or work['id'],
                    '; '.join(a['author']['display_name'] for a in work['authorships']),abstract,
                    (work['best_oa_location'] or {}).get('pdf_url') or '')
            count=len(result['results'])
            record(r,scope,total,count,count)
            if page*100>=total:
                break
        if len(ids)!=total:
            raise ValueError(f'{scope}: expected {total}, saw {len(ids)}')
    for year in range(2023,2027):
        r=fetch(f'https://raw.githubusercontent.com/acl-org/acl-anthology/master/data/xml/{year}.tacl.xml')
        root=ET.fromstring(r.content)
        hits=0
        papers=root.findall('volume/paper')
        for vol in root.findall('volume'):
            for p in vol.findall('paper'):
                title=''.join(p.find('title').itertext())
                abstract=' '.join(''.join(a.itertext()) for a in p.findall('abstract'))
                if not MARKET.search(title+' '+abstract):
                    continue
                key=f"{root.get('id')}-{vol.get('id')}.{p.get('id')}"
                add('Anthology TACL',JOURNALS['S2729999759'],year,title,p.findtext('doi',''),
                    f'https://aclanthology.org/{key}/',abstract=abstract,pdf=f'https://aclanthology.org/{key}.pdf')
                hits+=1
        record(r,'Anthology TACL',len(papers),len(papers),hits)


def proceedings():
    books={}
    for short,parents in BOOKS.items():
        for parent in parents:
            r=fetch('https://api.crossref.org/works/10.1145/'+parent)
            title=r.json()['message']['title'][0]
            books[title]=short
    write(out/'containers.csv',[dict(venue=v,container=k) for k,v in books.items()])
    for book,short in books.items():
        scope='Crossref '+short
        ids=set()
        for offset in (0,1000,2000):
            r=fetch('https://api.crossref.org/works',filter=f'container-title:{book},from-pub-date:{START},until-pub-date:{END},prefix:10.1145',
                    rows=1000,offset=offset,select='title,DOI,container-title,published')
            result=r.json()['message']
            total=result['total-results']
            hits=0
            for w in result['items']:
                doi=w['DOI']
                ids.add(doi)
                t=clean(w.get('title',[''])[0])
                if doi.split('/')[1].split('.')[0] not in BOOKS[short]:
                    continue
                if not (AGENT if short=='ICAIF' else MARKET).search(t):
                    continue
                add(scope,short,w['published']['date-parts'][0][0],t,doi,'https://doi.org/'+doi,book=book)
                hits+=1
            record(r,scope,total,len(result['items']),hits)
            if offset+1000>=total:
                break
        if len(ids)!=total:
            raise ValueError(f'{book}: expected {total}, saw {len(ids)}')


def enrich():
    chosen={}
    for folder in ['journals','webconf']:
        with Path('data',folder,'candidates.csv').open() as f:
            pool={row['doi']:row for row in csv.DictReader(f)}
        for item in csv.DictReader(open('data/venue_cases.psv'),delimiter='|'):
            if item['doi'] in pool:
                chosen[item['doi']]=dict(**pool[item['doi']],key=item['key'])
    ids=list(chosen)
    for i in range(0,len(ids),15):
        batch=ids[i:i+15]
        r=fetch('https://api.crossref.org/works',filter=','.join('doi:'+doi for doi in batch),
                select='title,DOI,author,page,volume,issue,publisher,published,container-title,abstract',rows=20)
        result=r.json()['message']
        record(r,'Crossref metadata',result['total-results'],len(result['items']),len(result['items']))
        for m in result['items']:
            row=chosen[m['DOI'].lower()]
            row.update(year=m['published']['date-parts'][0][0],title=clean(m['title'][0]),
                       pages=m.get('page',''),book=m['container-title'][0],
                       authors='; '.join((a.get('given','')+' '+a.get('family','')).strip()
                                         for a in m.get('author',[])))
            row.update(volume=m.get('volume',''),issue=m.get('issue',''),publisher=m.get('publisher',''))
            if m.get('abstract'):
                row['abstract']=clean(m['abstract'])
        r=fetch('https://api.openalex.org/works',filter='doi:'+'|'.join(batch),
                select='title,doi,locations,abstract_inverted_index',per_page=50)
        result=r.json()
        record(r,'OpenAlex metadata',result['meta']['count'],len(result['results']),len(result['results']))
        for w in result['results']:
            row=chosen[w['doi'].removeprefix('https://doi.org/').lower()]
            inv=w['abstract_inverted_index'] or {}
            if not row['abstract']:
                row['abstract']=' '.join(token for _,token in sorted((p,token) for token in inv for p in inv[token]))
            for loc in w['locations']:
                if (loc['pdf_url'] or '').startswith('https://arxiv.org/pdf/') and not row['pdf']:
                    row['pdf']=loc['pdf_url']
    for row in chosen.values():
        for field in ['volume','issue','publisher']:
            row.setdefault(field,'')
    write(out/'metadata.csv',list(chosen.values()))


def supplementary():
    from bs4 import BeautifulSoup
    url='https://www2026.thewebconf.org/accepted/industry.html'
    r=fetch(url)
    soup=BeautifulSoup(r.content,'lxml')
    talks=soup.select('li:has(.paper-id)')
    for code,key,doi,preprint in [('ind0088','ama','10.1145/3774904.3792821','2510.11695'),
                                  ('ind0233','wind','10.1145/3774904.3792839','2503.17909')]:
        item=next(item for item in talks if code in item.get_text())
        title=item.get_text(' ',strip=True).split(' — ')[0].split(') ',1)[1]
        authors='; '.join(a.split(':')[0].strip() for a in item.select_one('.paper-authors').get_text().split(';') if a.strip())
        add('WWW 2026 official industry program','WWW Industry',2026,title,doi,url,authors,
            pdf='https://arxiv.org/pdf/'+preprint,book='Proceedings of the ACM Web Conference 2026')
        records[doi].update(key=key,volume='',issue='',publisher='ACM')
    record(r,'WWW industry: two targeted checks',len(talks),len(talks),2)
    doi='10.1109/tbdata.2025.3593370'
    r=fetch('https://api.crossref.org/works/'+doi)
    m=r.json()['message']
    a=fetch('https://api.openalex.org/works/https://doi.org/'+doi)
    inv=a.json()['abstract_inverted_index']
    abstract=' '.join(w for _,w in sorted((p,w) for w in inv for p in inv[w]))
    add('Targeted journal version',m['container-title'][0],m['published']['date-parts'][0][0],
        m['title'][0],doi,'https://doi.org/'+doi,'; '.join(x['given']+' '+x['family'] for x in m['author']),
        abstract,pages=m['page'],book=m['container-title'][0])
    records[doi].update(key='finmem',volume=m['volume'],issue=m['issue'],publisher=m['publisher'])
    record(r,'FinMem metadata',1,1,1)
    record(a,'FinMem abstract',1,1,1)


if __name__=='__main__':
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=True,parents=True)
    {'journals':journals,'proceedings':proceedings,'enrich':enrich,'supplementary':supplementary}[sys.argv[2]]()
