"""Produce a metadata-only evidence trail from the local text cache."""
from pathlib import Path
import csv
import re
import sys
from shutil import copyfile

cache = Path(sys.argv[1])
out = Path("data")
attempts, links, cues = [], [], []
for name in ['index','direct','authors']:
    attempts.extend(csv.DictReader((cache/(name+'.csv')).open()))
copyfile(cache/'lookup.csv', out/'alternate_queries.csv')
for r in attempts:
    if not r['sha256']:
        continue
    seen = set()
    for j,p in enumerate((cache/(r['id']+'.txt')).read_text().split('\f'),1):
        p = ' '.join(p.split())
        for m in re.finditer(r'https?://(?:github\.com|huggingface\.co|zenodo\.org|gitlab\.com|anonymous\.4open\.science)/[^\s]+',p,re.I):
            link = m.group().rstrip('.,;)]')
            if link not in seen:
                links.append([r['id'],j,link])
                seen.add(link)
        for kind,pat in {
            'operational':r'live trad|live (?:market|order|test)|real.money|real capital|in production|deployed (?:in|at|to|on)|real.world deployment|real funds|real trading|actual trading|brokerage|paper trading|production system|field trial|realized P.?n.?L|lessons learned',
            'cost':r'slippage|transaction fee|transaction cost|commission|trading cost|execution cost',
            'time':r'out.of.sample|look.ahead|lookahead|data leakage|survivorship|walk.forward|chronological',
            'feedback':r'market impact|price impact|matching engine|order matching|market replay'
        }.items():
            m = re.search(pat,p,re.I)
            if m:
                cues.append([r['id'],j,kind,m.group()])
with (out/'retrieval.csv').open('w',newline='') as f:
    w = csv.DictWriter(f,fieldnames=attempts[0].keys())
    w.writeheader()
    w.writerows(attempts)
for filename,head,rows in [('link_leads',['id','page','unverified_link_fragment'],links),
                           ('audit_cues',['id','page','domain','first_match'],cues)]:
    with (out/(filename+'.csv')).open('w',newline='') as f:
        csv.writer(f).writerows([head]+rows)
