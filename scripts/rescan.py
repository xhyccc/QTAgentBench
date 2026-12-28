"""Separate venue-led discovery pass. Do not renumber the original PRISMA cohort."""
import ast
import csv
import hashlib
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from history_search import norm, write, hits

cache=Path(sys.argv[1])
cache.mkdir(exist_ok=True,parents=True)
terms=next(ast.literal_eval(n.value) for n in ast.parse(Path('scripts/search.py').read_text()).body
           if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='terms')
query=re.compile(r'\b('+terms+r'|market microstructure|alpha generation|microprice|order flow|'
                 r'quantitative investing|execution cost|slippage|asset management|limit order|'
                 r'liquidity mining|option pricing|stochastic discount factor|stockformer|alpha gen)\b',re.I)
existing={norm(r['title']):i for i,r in enumerate(hits,1)}
doi_map={r['doi']:i for i,r in enumerate(hits,1) if r['doi']}
log, matches, copies=[],[],[]
targets={87:'https://arxiv.org/pdf/2508.02739',124:'https://personal.ntu.edu.sg/boan/papers/KDD23_Stock.pdf'}
sources=[
    ('KDD',2023,'https://kdd.org/kdd2023/'+route+'/', 'h5') for route in ['research-track-papers','ads-track-papers']
]+[
    ('KDD',2024,'https://kdd.org/kdd2024/'+route+'/','td strong') for route in ['research-track-papers','applied-data-science-track-papers']
]+[
    ('KDD',2025,'https://www.kdd.org/kdd2025/'+route+'-papers-2/','td strong')
    for route in ['research-track','applied-data-science-ads-track','datasets-and-benchmarks-track']
]+[('KDD',2026,'https://kdd2026.kdd.org/papers/','cycle arrays'),
   ('NeurIPS',2026,'https://neurips.cc/virtual/2026/papers.html','li a[href*="/poster/"]')
]+[('ICLR',y,f'https://proceedings.iclr.cc/paper_files/paper/{y}','a[href*="-Abstract"]') for y in range(2024,2027)]

for venue,year,url,selector in sources:
    response=requests.get(url,timeout=45)
    response.raise_for_status()
    soup=BeautifulSoup(response.content,'lxml')
    if selector=='cycle arrays':
        items=[(x['title'],x['url']) for m in re.finditer(r'const cycle[12]Papers\s*=\s*',response.text)
               for x in json.JSONDecoder().raw_decode(response.text[m.end():])[0]]
    else:
        items=[(' '.join(a.stripped_strings),urljoin(url,a.get('href',''))) for a in soup.select(selector)]
    before=len(matches)
    for title,link in items:
        if not query.search(re.sub(r'[\s\-–—]+',' ', title)):
            continue
        i=doi_map.get(link.lower().removeprefix('https://doi.org/')) or existing.get(norm(title))
        matches.append(dict(venue=venue,year=year,title=title,url=link,original_id=i or '',index=url))
        if venue=='ICLR' and i in {168,196,249,250,255,257}:
            targets[i]=link.replace('/hash/','/file/').replace('-Abstract','-Paper').replace('.html','.pdf')
    log.append(dict(date=date.today(),url=url,selector=selector,parsed=len(items),hits=len(matches)-before))
    print(url,len(items),len(matches)-before,flush=True)
    write('rescan_log.csv',log)
    if matches:
        write('rescan_hits.csv',matches)

for i,url in targets.items():
    r=requests.get(url,timeout=45)
    p=0
    if r.ok and r.content.startswith(b'%PDF'):
        text=subprocess.run(['pdftotext','-','-'],input=r.content,capture_output=True,check=True).stdout.decode()
        (cache/f'{i}.txt').write_text(text)
        p=text.count('\f')
    copies.append(dict(id=i,date=date.today(),url=url,http=r.status_code,pages=p,
                       sha256=hashlib.sha256(r.content).hexdigest() if p else ''))
    write('recovered.csv',copies)
    print(i,p,flush=True)
