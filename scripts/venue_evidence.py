"""Build the separate journal/web case ledger and ACM references from local snapshots."""
import csv
import hashlib
import re
import sys
import time
from pathlib import Path

import fitz
import requests

from venue_search import clean, write

data=Path('data')
papers={}
for filename in ['venue_support/metadata.csv','venue_extra/candidates.csv']:
    for row in csv.DictReader((data/filename).open()):
        papers[row['doi']]=row

locators={
    'verify':'2-3,7','flow':'3,5','dups':'2-4','game':'1,3',
    'reflect':'1,5','hedge':'2-4','storm':'1-4','vision':'1,3',
    'survey':'1,3-4','ama':'3-4','wind':'1-2',
}


def fetch_copies():
    copies=[]
    for item in papers.values():
        if item['key'] not in locators:
            continue
        url=item['pdf']
        if 'arxiv.org/' in url:
            time.sleep(3.1)
        r=requests.get(url,timeout=50)
        r.raise_for_status()
        if not r.content.startswith(b'%PDF'):
            raise ValueError(f'No PDF at {url}')
        with fitz.open(stream=r.content,filetype='pdf') as doc:
            copies.append(dict(key=item['key'],url=url,pages=len(doc),sha256=hashlib.sha256(r.content).hexdigest()))
    write(data/'venue_support/copies.csv',copies)


def latex(value):
    return re.sub(r'([&%#$_])',r'\\\1',clean(value)).replace('‐','-')


def export():
    copies={r['key']:r for r in csv.DictReader((data/'venue_support/copies.csv').open())}
    sources=list(csv.DictReader((data/'venue_cases.psv').open(),delimiter='|'))
    assert set(copies)==set(locators)
    assert len(sources)==len(papers)==len(set(r['key'] for r in sources))==26
    selected=[]
    bib=[]
    for ref in sources:
        key=ref['key']
        m=papers[ref['doi']]
        assert m['key']==key and m['authors'] and m['title']
        is_acm=m['doi'].startswith('10.1145/')
        is_program=m['venue']=='WWW Industry'
        if key in copies:
            assert copies[key]['url']==m['pdf']
            assert max(map(int,re.findall(r'\d+',locators[key])))<=int(copies[key]['pages'])
            basis='publisher PDF' if key=='verify' else 'author or working version'
        else:
            assert m['abstract']
            basis='abstract only'
        selected.append(dict(**ref,venue=m['venue'],year=m['year'],title=m['title'],authors=m['authors'],
                             evidence=basis,pdf_pages=locators.get(key,''),copy=copies.get(key,{}).get('url',''),
                             publication_record=m['url'],route=m['routes']))
        authors=m['authors'].replace('chuheng zhang','Chuheng Zhang')
        fields=dict(author=authors.replace('; ',' and '),title=m['title'],year=m['year'],doi=m['doi'])
        if is_acm:
            fields.update(booktitle=m['book'],publisher='ACM',address='New York, NY, USA')
            if is_program:
                fields['note']='Industry track'
        else:
            fields.update(journal=m['book'],volume=m['volume'],number=m['issue'])
        fields['pages']=m['pages'].replace('-','--')
        if key=='ama':
            fields['pages']='7833--7844'
        rendered=[]
        for k,v in fields.items():
            if v:
                value=latex(v)
                if k=='title':
                    value='{'+value+'}'
                rendered.append('  '+k+' = {'+value+'}')
        bib.append('@'+('inproceedings' if is_acm else 'article')+'{ext'+key+',\n'+',\n'.join(rendered)+'\n}\n')
    Path('venues.bib').write_text('\n'.join(bib))
    write(data/'venue_evidence.csv',selected)


if __name__=='__main__':
    if '--fetch' in sys.argv:
        fetch_copies()
    export()
