"""Refresh DOI metadata separately from the offline paper build."""
import requests
import json
from pathlib import Path

results = {}
for key, doi in [('scr','10.7326/M18-0850'),('prisma','10.1136/bmj.n71'),
                 ('search','10.1186/s13643-020-01542-z')]:
    r = requests.get('https://api.crossref.org/works/'+doi,timeout=25)
    r.raise_for_status()
    m = r.json()['message']
    assert m['DOI'].lower()==doi.lower()
    results[key] = dict(title=m['title'][0],doi=doi,journal=m['container-title'][0],
                        year=m['published']['date-parts'][0][0],
                        author=' and '.join(a['given']+' '+a['family'] for a in m['author'] if 'family' in a))
    for field in ['volume','issue','page','article-number']:
        if field in m:
            results[key][{'issue':'number','page':'pages','article-number':'articleno'}.get(field,field)] = m[field]
Path('data/guidelines.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
