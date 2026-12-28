"""For sparse negative profiles, check one prior publication without a subject filter."""
import csv
from history_search import get, data, log, write

bylines=list(csv.DictReader((data/'bylines.csv').open()))
prior={(x['year'],x['author_id']):x['prior_count'] for x in csv.DictReader((data/'prior_counts.csv').open())}
log.extend(x for x in csv.DictReader((data/'history_queries.csv').open()) if not x['purpose'].startswith('negative'))
audit=[]
for r in bylines:
    if r['id'] not in {'34','138','157','189','226','241','242','259'} or prior.get((r['year'],r['author_id'])):
        continue
    key=r['author_id'].split('/')[-1]
    if not key:
        continue
    rows,total=get('negative '+r['id']+' '+key,
                   filter=f"author.id:{key},to_publication_date:{int(r['year'])-1}-12-31,type:article|conference-paper|book-chapter",
                   select='id,title,publication_year',sort='publication_date:desc',per_page=1)
    prior_work=rows[0] if rows else {}
    audit.append({**r,'count':total,'example':prior_work.get('title',''),'work':prior_work.get('id','')})
    write('negative_checks.csv',audit)
