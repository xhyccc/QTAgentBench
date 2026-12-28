"""Search official ACL Anthology collection XML. Run with an external cache path."""
import csv
import datetime
import hashlib
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

today = datetime.date.today().isoformat()
market = re.compile(r'\b(stock(?:s|agent)?|traders?|trading|portfolio(?:s)?|market making|'
                    r'order book|asset pricing|asset allocation|investing|investment strateg\w*|'
                    r'financial markets?|equity returns?|alpha mining|hedging|arbitrage|backtest\w*|'
                    r'crypto(?:currency|currencies)?|bitcoin|price movements?)\b', re.I)
agent = re.compile(r'\b(agent(?:s|ic)?|multiagent\w*|tool use|tool calling|reflection|'
                   r'large language models?|LLMs?|GPT-?4\w*)\b', re.I)
families = ['acl','emnlp','naacl','eacl','aacl','ijcnlp','coling','lrec','findings']


def write(name,rows):
    with Path('data',name+'.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def text(node,field):
    child=node.find(field)
    return ' '.join(''.join(child.itertext()).split()) if child is not None else ''


def search():
    hits,log=[],[]
    for year in range(2023,2027):
        for family in families:
            name=f'{year}.{family}'
            url=f'https://raw.githubusercontent.com/acl-org/acl-anthology/master/data/xml/{name}.xml'
            file=cache/(name+'.xml')
            if not file.exists():
                r=requests.get(url,timeout=60)
                if r.status_code==404:
                    log.append(dict(day=today,url=url,volume='',status=404,count='',matched='',sha256=''))
                    continue
                r.raise_for_status()
                file.write_bytes(r.content)
            root=ET.parse(file).getroot()
            digest=hashlib.sha256(file.read_bytes()).hexdigest()
            assert root.get('id')==name
            if not root.findall('volume'):
                log.append(dict(day=today,url=url,volume='event-only',status=200,
                                count='',matched='',sha256=digest))
            for vol in root.findall('volume'):
                vid=vol.get('id')
                if family=='findings' and not re.match('acl|emnlp|naacl|eacl|aacl|ijcnlp|coling',vid):
                    continue
                book=text(vol,'meta/booktitle')
                before=len(hits)
                for p in vol.findall('paper'):
                    title,abstract=text(p,'title'),text(p,'abstract')
                    hay=re.sub(r'[-–—]',' ',title+' '+abstract)
                    if not (market.search(hay) and agent.search(hay)):
                        continue
                    key=f"{name}-{vid}.{p.get('id')}"
                    byline=' and '.join(' '.join([text(a,'first'),text(a,'last')]).strip() for a in p.findall('author'))
                    hits.append(dict(id=key,title=title,book=book,authors=byline,doi=text(p,'doi'),
                                     pages=text(p,'pages'),url=f'https://aclanthology.org/{key}/',abstract=abstract))
                log.append(dict(day=today,url=url,volume=vid,status=200,count=len(vol.findall('paper')),
                                matched=len(hits)-before,sha256=digest))
            print(name,len(hits),flush=True)
            write('nlp_queries',log)
            if hits:
                write('nlp_candidates',hits)
    write('nlp_queries',log)
    assert len(hits)==len(set(h['id'] for h in hits))


def retrieve():
    attempts=[]
    for h in csv.DictReader(open('data/nlp_candidates.csv')):
        if not re.search(r'trad(?:ing|er)|invest|stock|portfolio|financial market|backtest|alpha mining|order book|arbitrage|asset allocation',
                         h['title']+' '+h['abstract'],re.I):
            continue
        if not re.search(r'\bagents?\b|agentic|multiagent|tool.use|reflection',h['title']+' '+h['abstract'],re.I):
            continue
        key=h['id']
        assert re.fullmatch(r'202[3-6]\.[\w-]+\.\d+',key)
        url=f'https://aclanthology.org/{key}.pdf'
        r=requests.get(url,timeout=40)
        n=0
        if r.ok and r.content.startswith(b'%PDF'):
            t=subprocess.run(['pdftotext','-','-'],input=r.content,capture_output=True,check=True).stdout.decode()
            (cache/(key+'.txt')).write_text(t)
            n=t.count('\f')
        attempts.append(dict(day=today,id=key,url=url,status=r.status_code,pages=n,
                             sha256=hashlib.sha256(r.content).hexdigest() if n else ''))
        write('nlp_retrieval',attempts)
        print(key,n,flush=True)
        time.sleep(.5)


def export():
    candidates=list(csv.DictReader(open('data/nlp_candidates.csv')))
    attempts={r['id']:r for r in csv.DictReader(open('data/nlp_retrieval.csv'))}
    papers={r['id']:r for r in candidates}
    chosen=list(csv.DictReader(open('data/nlp_cases.psv'),delimiter='|'))
    originals={re.sub(r'\W','',r['title'].lower()) for r in csv.DictReader(open('data/agent_evidence.csv'))}
    assert len(candidates)==len(papers)==109 and len(attempts)==38 and len(chosen)==18
    entries=[]
    for row in chosen:
        item=papers[row['id']]
        assert re.sub(r'\W','',item['title'].lower()) not in originals
        assert max(map(int,row['pdf_pages'].split(',')))<=int(attempts[item['id']]['pages'])
        fields=dict(author=item['authors'],title='{'+item['title']+'}',booktitle=item['book'],
                    pages=item['pages'].replace('-','--'),year=item['id'][:4],
                    publisher='Association for Computational Linguistics',doi=item['doi'],url=item['url'])
        values=',\n'.join('  '+k+' = {'+re.sub(r'([&%#$_])',r'\\\1',v)+'}'
                          for k,v in fields.items())
        entries.append('@inproceedings{nlp'+row['key']+',\n'+values+'\n}\n')
    Path('nlp.bib').write_text('\n'.join(entries))
    write('nlp_evidence',[{**r,**{k:papers[r['id']][k] for k in ('title','authors','doi','url')},
                           'copy':attempts[r['id']]['url']} for r in chosen])


if __name__=='__main__':
    if sys.argv[1]=='export':
        export()
        sys.exit()
    cache=Path(sys.argv[1])
    cache.mkdir(exist_ok=True,parents=True)
    if sys.argv[2]=='search':
        search()
    elif sys.argv[2]=='retrieve':
        retrieve()
    else:
        raise SystemExit('Use search or retrieve')
