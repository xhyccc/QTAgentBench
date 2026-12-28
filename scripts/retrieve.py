"""Fetch public text for a frozen screen; store private working copies outside the project."""
import csv
import re
import sys
import time
import subprocess
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

cache = Path(sys.argv[1])
cache.mkdir(exist_ok=True, parents=True)
records = dict(enumerate(csv.DictReader(open("data/hits.csv")), 1))
sought = [int(i) for i in """
2 6 13 14 16 22 23 25 26 28 31 33 34 36 40 41 42 45 47 49 51 52 54 62 64 66 69 70 74 75 77 78 79
83 87 90 92 93 95 99 100 105 107 108 109 110 112 113 116 118 120 122 123 124 127
133 135 136 138 139 140 141 142 147 148 149 150 152 153 155 156 157 158 161 162 164 165 167 168
169 170 172 173 175 176 177 178 180 181 183 184 185 186 187 188 189 190 193 194 195 196
197 199 200 201 202 203 204 205 206 207 208 210 212 213 216 217 218 219 220 221 222 223
225 226 227 228 229 233 234 237 238 239 241 242 244 248 249 250 251 252 255 257 259 260 261 263 266
""".split()]
assert len(records) == 266 and len(set(sought)) == len(sought)

def norm(t):
    return re.sub('[^a-z0-9]', '', re.sub('<[^>]+>', '', t).lower())


def alternate():
    ids = [i for i in sought if records[i]['source'] != 'Index' or records[i]['venue']=='ICLR']
    pairs, log = {}, []
    for start in range(0, len(ids), 9):
        batch = ids[start:start+9]
        titles = {norm(records[i]['title']):i for i in batch}
        phrases = ['"'+ ' '.join(re.findall('[A-Za-z0-9]+', re.sub('<[^>]+>', '', records[i]['title']))[:10])+'"' for i in batch]
        r = requests.get('https://api.openalex.org/works',params={
            'filter':'title.search:'+' OR '.join(phrases),'select':'title,locations','per_page':100},timeout=35)
        log.append([r.url,r.status_code,r.json()['meta']['count'] if r.ok else ''])
        if r.ok:
            for a in r.json()['results']:
                idx = titles.get(norm(a['title']))
                if idx:
                    for l in a['locations']:
                        u = l['pdf_url'] or ''
                        if u.startswith('https://arxiv.org/pdf/'):
                            pairs[idx] = u
        time.sleep(1)
    with (cache/'lookup.csv').open('w') as f:
        csv.writer(f).writerows([['url','http','expected_top100_only']]+log)
    return pairs


def extract(i):
    row = records[i]
    u, pdf = row['url'], row['pdf']
    authors = row['authors']
    if i in alt:
        pdf = alt[i]
    elif row['venue'] == 'IJCAI':
        root, number = u.rsplit('/',1)
        pdf = root+'/'+number.zfill(4)+'.pdf'
    elif row['venue'] in ('ICLR','NeurIPS'):
        r = requests.get(u,timeout=25)
        s = BeautifulSoup(r.content,'lxml')
        authors = '; '.join(a['content'] for a in s.select('meta[name=citation_author]'))
        if row['venue']=='NeurIPS':
            link = s.select_one('meta[name=citation_pdf_url]')
            pdf = link['content'] if link else u.replace('/hash/','/file/').replace('-Abstract','-Paper').replace('.html','.pdf')
        else:
            link = s.select_one('a[href*="openreview.net/forum?id="]')
            if link:
                pdf = link['href'].replace('forum?', 'pdf?')
            au = s.select_one('.maincardBody')
            if au:
                authors = au.get_text(' ',strip=True)
    if not pdf:
        pdf = u
    pdf = re.sub('^http:', 'https:', pdf)
    if urlparse(pdf).scheme != 'https':
        return [i,u,'invalid link',0,'',authors]
    r = requests.get(pdf, timeout=30)
    code, digest, pages = str(r.status_code), '', 0
    if r.ok and b'%PDF-' in r.content[:200]:
        digest = hashlib.sha256(r.content).hexdigest()
        p = subprocess.run(['pdftotext','-','-'],input=r.content,capture_output=True,check=True)
        text = p.stdout.decode()
        pages = text.count('\f')
        (cache/f'{i}.txt').write_text(text)
    elif r.ok:
        code = 'landing page only'
    return [i,pdf,code,pages,digest,authors]


def worker(i):
    try:
        return extract(i)
    except requests.RequestException as err:
        return [i,records[i]['url'],type(err).__name__,0,'',records[i]['authors']]


def batch(ids, name, threads):
    with (cache/name).open('w',newline='') as f, ThreadPoolExecutor(threads) as pool:
        writer = csv.writer(f)
        writer.writerow(['id','attempt','status','pages','sha256','authors'])
        for a in pool.map(worker,ids):
            writer.writerow(a)
            f.flush()
            print(a[0],a[2],a[3],flush=True)
            if threads == 1:
                time.sleep(3)


if __name__ == '__main__':
    alt = {}
    if sys.argv[2]=='index':
        batch([i for i in sought if records[i]['source']=='Index'], 'index.csv', 4)
    else:
        alt = alternate()
        ids = [i for i in sought if records[i]['source']!='Index' or i in alt]
        arxiv = [i for i in ids if 'arxiv.org' in alt.get(i,records[i]['pdf'])]
        batch([i for i in ids if i not in arxiv], 'direct.csv', 3)
        batch(arxiv, 'authors.csv', 1)
