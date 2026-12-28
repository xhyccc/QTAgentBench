"""Run from project root with a NEW output directory. Never refresh decisions in place."""
import csv
import datetime
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

OUT = Path(sys.argv[1])
supplement = sys.argv[2:] == ['--supplement']
if not supplement:
    OUT.mkdir(parents=True, exist_ok=False)
DAY = datetime.date.today().isoformat()
venues = dict(zip("2159-5399 0162-1459 0090-5364 1369-7412 0006-3444 1532-4435 1041-4347 1556-4681 0004-3702 1076-9757".split(),
                  "AAAI JASA AoS JRSSB Biometrika JMLR TKDE TKDD AIJ JAIR".split()))
terms = ('stock|stocks|trading|trader|traders|portfolio|portfolios|order book|order books|'
         'market making|market maker|market makers|financial|finance|hedging|asset pricing|'
         'optimal execution|trade execution|order execution|alpha mining|alpha discovery|'
         'alpha factor|alpha factors|market impact|asset allocation|backtesting|equity returns|'
         'return prediction|factor investing|quantitative investment|cryptocurrency|bitcoin|'
         'arbitrage|price prediction|volatility forecasting|pairs trade|liquidity provision')
matcher = re.compile(r'\b(' + terms + r')\b', re.I)
hits, log = [], []


def save(file, rows):
    with (OUT/file).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def hit(source, venue, year, title, url, doi='', pdf='', authors='', abstract=''):
    hits.append(dict(source=source, venue=venue, year=year, title=' '.join(title.split()),
                     url=url, doi=doi.lower(), pdf=pdf, authors=authors, abstract=abstract))


def query(source, url, params, parse):
    before = len(hits)
    r = requests.get(url, params=params, timeout=55)
    if r.status_code in (429, 503):
        time.sleep(5)
        r = requests.get(url, params=params, timeout=55)
    total, n = parse(r) if r.ok else ('', 0)
    entry = dict(date=DAY, source=source, http=r.status_code, total=total, inspected=n,
                 hits=len(hits)-before, url=r.url)
    log.append(entry)
    print(*list(entry.values())[:-1], flush=True)
    save('queries.csv', log)
    if hits:
        save('hits.csv', hits)
    return total


def alex(r):
    data = r.json()
    for a in data['results']:
        loc = a['primary_location']
        authors = '; '.join(i['author']['display_name'] for i in a['authorships'])
        inv = a.get('abstract_inverted_index') or {}
        abstract = ' '.join(w for _, w in sorted((p, w) for w in inv for p in inv[w]))
        pdf = (a['best_oa_location'] or {}).get('pdf_url')
        hit('OpenAlex', venues[loc['source']['issn_l']], a['publication_year'], a['title'],
            loc['landing_page_url'] or a['id'], (a['doi'] or '').removeprefix('https://doi.org/'),
            pdf, authors, abstract)
    return data['meta']['count'], len(data['results'])


def match(t):
    return matcher.search(re.sub(r'[\s\-–—]+', ' ', t))


def kdd(r):
    data = r.json()['message']
    for a in data['items']:
        t = a.get('title', [''])[0]
        if a['DOI'].split('.')[1].split('/')[-1] in parents and match(t):
            hit('Crossref', 'KDD', year, t, 'https://doi.org/'+a['DOI'], a['DOI'],
                authors='; '.join((i.get('given','')+' '+i.get('family','')).strip()
                                  for i in a.get('author',[])))
    return data['total-results'], len(data['items'])


def index(r):
    page = BeautifulSoup(r.content, 'lxml')
    nodes = page.select(selector)
    for a in nodes:
        t = ' '.join(a.stripped_strings)
        if not match(t):
            continue
        box = a.parent
        if venue == 'ICML':
            link = box.select_one('a[href$=".html"]')
        else:
            link = a
        u = urljoin(r.url, link['href'])
        pdf = box.select_one('a[href$=".pdf"]')
        authors = box.select_one('.authors, i')
        hit('Index', venue, year, t, u, pdf=urljoin(r.url,pdf['href']) if pdf else '',
            authors=' '.join(authors.stripped_strings) if authors else '')
    return 'index', len(nodes)


if supplement:
    hits = list(csv.DictReader(open(OUT/'hits.csv')))
    log = list(csv.DictReader(open(OUT/'queries.csv')))
    assert len(log) == 22 and len(hits) == 257
    venue, year, selector = 'NeurIPS', 2025, 'a[href*="-Abstract"]'
    query('NeurIPS2025main', 'https://proceedings.neurips.cc/paper_files/paper/2025/vol38-main-conference', {}, index)
    sys.exit()

title = ' OR '.join(f'"{t}"' if ' ' in t else t for t in terms.split('|'))
f = ('from_publication_date:2023-01-01,to_publication_date:2026-12-16,'
     'primary_location.source.issn:'+'|'.join(venues)+',title.search:'+title)
for page in range(1, 11):
    expected = query('OpenAlex', 'https://api.openalex.org/works',
                     dict(filter=f, per_page=100, page=page, sort='publication_date:asc'), alex)
    if not expected or page*100 >= expected:
        break
assert expected and len(hits) == expected

parents = {'3580305','3637528','3690624','3711896','3770854','3770855'}
for year, vol in enumerate([202,235,267,306], 2023):
    query('Crossref'+str(year), 'https://api.crossref.org/works', {
        'query.container-title':'Proceedings of the ACM SIGKDD Conference on Knowledge Discovery and Data Mining',
        'filter':f'from-pub-date:{year}-01-01,until-pub-date:{year}-12-31,type:proceedings-article',
        'select':'title,DOI,author,container-title', 'rows':1000}, kdd)
    for venue, url, selector in [
        ('ICML', f'https://proceedings.mlr.press/v{vol}/', '.paper .title'),
        ('NeurIPS', f'https://proceedings.neurips.cc/paper_files/paper/{year}', 'a[href*="-Abstract"]'),
        ('IJCAI', f'https://www.ijcai.org/proceedings/{year}/', '.paper_wrapper a.title'),
        ('ICLR', f'https://iclr.cc/virtual/{year}/papers.html', 'li a[href*="/poster/"]')]:
        query(venue+str(year), url, {}, index)
