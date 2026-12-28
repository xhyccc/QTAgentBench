"""Audit the cited parent reports. Default: offline validation; --refresh: public metadata only.

IDs are one-based CSV record numbers, not file line numbers. Author comparison
changes separators and explicit "family, given" order only. No PDF page counts.
"""

import argparse
import csv
import json
import re
import time
from collections import Counter, defaultdict
from datetime import date
from html.parser import HTMLParser
from itertools import zip_longest
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener


DATA = Path(__file__).resolve().parents[1] / "data"
LEDGER = DATA / "bibliographic_checks.csv"
IDS = (34, 66, 77, 78, 83, 135, 138, 140, 147, 152, 158, 161, 172, 189, 195,
       204, 208, 213, 217, 221, 222, 225, 226, 228, 233, 251, 252, 259, 261)
COLUMNS = ("id key checked_date source_url additional_sources status venue doi source_title "
           "title_match source_authors author_match year container volume number pages "
           "publisher updates notes").split()
CR = "https://api.crossref.org/works/"
PUBLIC = re.compile(
    r"https://(?:api\.crossref\.org/works/10\.(?:1145|1109|1609|24963|52202)/[\w./-]+"
    r"|ijcai\.org/proceedings/\d{4}/\d+|proceedings\.mlr\.press/v\d+/\w+\.html"
    r"|iclr\.cc/virtual/\d{4}/poster/\d+|proceedings\.neurips\.cc/paper_files/paper/\d{4}/"
    r"(?:hash/[a-f0-9]{32}-Abstract-\w+\.html|file/[a-f0-9]{32}-Bibtex-\w+\.bib))"
)
# Dated manual cross-checks; do not retry a challenge or pass it off as a live result.
MANUAL = {
    34: ("https://ojs.aaai.org/index.php/AAAI/article/view/29643", "AAAI also lists Wilfred Siu Hung NG."),
    66: ("https://ojs.aaai.org/index.php/AAAI/article/view/33365", "AAAI also lists Hamid Arian and Luis Angel Seco."),
    77: ("https://ieeexplore.ieee.org/document/11204671/", "IEEE returned HTTP 202 without usable date metadata."),
    251: ("https://openreview.net/forum?id=PcjIe5xNaY", "Linked OpenReview page presented a challenge; not checked."),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inputs():
    with (DATA / "hits.csv").open(encoding="utf-8-sig", newline="") as f:
        hits = {i: {k: row[k] for k in ("title", "authors", "venue", "year", "doi", "url")}
                for i, row in enumerate(csv.DictReader(f), 1) if i in IDS}
    seen = []
    with (DATA / "evidence.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if not row["id"].isdigit() or int(row["id"]) not in IDS:
                continue
            i = int(row["id"])
            seen.append(i)
            hit = hits[i]
            for k in ("title", "venue", "year", "url", "authors"):
                require(not hit[k] or hit[k] == row[k], f"p{i}: input conflict in {k}")
            names = re.split(r";" if ";" in row["authors"] else ",", row["authors"])
            hit["authors"] = byline(names)
            if hit["doi"]:
                require(hit["url"] == "https://doi.org/" + hit["doi"], f"p{i}: DOI URL mismatch")
                hit["url"] = CR + hit["doi"]
    require(sorted(seen) == list(IDS), "Expected each selected evidence ID once")
    return hits


def byline(names):
    return "; ".join(" ".join(reversed(name.strip().split(", ", 1))) for name in names)


class Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.values = defaultdict(list)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "meta" and a.get("name", "").startswith("citation_"):
            self.values[a["name"][9:]].append(a.get("content", ""))


class Direct(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def fetch(url):
    require(PUBLIC.fullmatch(url) and ".." not in url, f"Not a permitted metadata URL: {url}")
    mime = "application/json" if url.startswith(CR) else "application/x-bibtex" if url.endswith(".bib") else "text/html"
    time.sleep(0.4)
    req = Request(url, headers={"Accept": mime, "User-Agent": "PublicationMetadataCheck/1.0"})
    with build_opener(Direct).open(req, timeout=15) as response:
        require(response.status == 200 and response.info().get_content_type() == mime, f"Unexpected response: {url}")
        if url.startswith("https://ijcai.org/"):
            lines = []
            for line in response:
                if b"</head>" in line or b"ld+json" in line:
                    break
                lines.append(line)
            return b"".join(lines).decode()
        return response.read(2_000_000).decode()


def crossref(doi):
    m = json.loads(fetch(CR + doi))["message"]
    require(m["DOI"].lower() == doi.lower(), f"Crossref DOI mismatch: {doi}")
    notices = {k for k in ("update-to", "updated-by", "update-from") if m.get(k)}
    notices.update(k for k in m.get("relation", {}) if re.search("correct|retract|withdraw|errat|update|concern", k))
    published = m.get("published-print") or m["published"]
    return dict(doi=doi, source_title=m["title"][0], container=m["container-title"][0],
                source_authors=byline(f"{a.get('given', '')} {a['family']}" for a in m["author"]),
                year=str(published["date-parts"][0][0]), volume=m.get("volume", ""),
                number=m.get("issue", ""), pages=m.get("page", ""), publisher=m.get("publisher", ""),
                updates="; ".join(sorted(notices)) or "none_indicated_in_crossref")


def proceedings(hit, links, notes):
    url, venue = hit["url"], hit["venue"]
    page = fetch(url)
    if venue == "ICLR":
        obj = json.loads(re.search(r"<script[^>]*ld\+json[^>]*>(.*?)</script>", page, re.S)[1])
        notes.append("ICLR poster record only; no DOI, publisher, volume, issue or pages established.")
        return dict(source_title=obj["name"], source_authors=byline(a["name"] for a in obj["author"]),
                    year=obj["datePublished"][:4], updates="unavailable")
    parser = Tags()
    parser.feed(page.split("</head>")[0])
    tags = parser.values
    meta = {k: v[0] for k, v in tags.items()}
    pubdate = meta["publication_date"]
    data = dict(doi=meta.get("doi", ""), source_title=meta["title"], source_authors=byline(tags["author"]),
                year=pubdate[:4], container=meta.get("conference_title") or meta.get("journal_title"),
                volume=meta.get("volume", ""), number=meta.get("issue", ""), updates="unavailable",
                pages=f"{meta['firstpage']}-{meta['lastpage']}", publisher=meta.get("publisher", ""))
    if venue in ("NeurIPS", "ICML"):
        if venue == "NeurIPS":
            # Canonical destinations of the proceedings' public BibTeX links.
            links.append(url.replace("/hash/", "/file/").replace("-Abstract-", "-Bibtex-").replace(".html", ".bib"))
            page = fetch(links[-1])
        bib = dict(re.findall(r"(?m)^\s*(booktitle|volume|publisher|year|pages|doi)\s*=\s*\{(.+?)\},?\s*$", page))
        require(bib["pages"].replace("--", "-") == data["pages"] and bib.get("doi", "") == data["doi"],
                f"HTML/BibTeX conflict: {url}")
        data.update(container=bib["booktitle"], publisher=bib["publisher"], year=bib["year"],
                    volume=meta.get("volume") or bib["volume"])
        if data["year"] != pubdate[:4]:
            notes.append(f"HTML citation_publication_date {pubdate}; citation year from BibTeX.")
    if data["doi"]:
        links.append(CR + data["doi"])
        other = crossref(data["doi"])
        data["updates"] = other["updates"]
        for k in ("source_title", "source_authors", "year", "pages", "publisher"):
            if data[k] != other[k]:
                notes.append(f"{k} conflict: proceedings [{data[k]}] vs Crossref [{other[k]}].")
                if k in ("pages", "publisher", "year"):
                    data[k] = ""
    return data


def matches(hit, row):
    title = row["source_title"]
    same_words = title.split() == hit["title"].split()
    authors = row["source_authors"]
    return ("exact" if title == hit["title"] else "whitespace_only" if same_words else "different",
            "exact" if authors == hit["authors"] else "case_only" if authors.casefold() == hit["authors"].casefold() else "different")


def check_one(i, hit):
    notes, links = [], []
    row = dict.fromkeys(COLUMNS, "")
    row.update(id=str(i), key=f"p{i}", checked_date=date.today().isoformat(),
               source_url=hit["url"], venue=hit["venue"], doi=hit["doi"])
    try:
        row.update(crossref(hit["doi"]) if hit["doi"] else proceedings(hit, links, notes))
    except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
        row.update(status="unavailable", title_match="unavailable", author_match="unavailable",
                   updates="unavailable", additional_sources=" | ".join(links),
                   notes=f"Cannot verify metadata: {type(error).__name__}: {error}")
        return row
    row["title_match"], row["author_match"] = matches(hit, row)
    if row["title_match"] != "exact":
        notes.append("Title: " + row["title_match"] + ".")
    if row["title_match"] == "different":
        for k in ("year", "container", "volume", "number", "pages", "publisher"):
            row[k] = ""
    for j, (a, b) in enumerate(zip_longest(hit["authors"].split("; "), row["source_authors"].split("; ")), 1):
        if a != b:
            notes.append(f"Author {j}: input [{a}] vs source [{b}].")
    if row["year"] != hit["year"]:
        notes.append(f"Input year {hit['year']} vs citation year {row['year'] or 'unconfirmed'}.")
        if hit["venue"] == "TKDE":
            notes.append("Crossref print issue; online publication date not established.")
    if i in MANUAL:
        url, note = MANUAL[i]
        links.append(url)
        notes.append("2026-12-23: " + note)
    if re.search(r"\b(retract\w*|withdraw\w*|corrigendum|erratum|correction)\b", row["source_title"], re.I):
        row["updates"] = "check_title"
    review = (any("conflict:" in n for n in notes) or row["year"] != hit["year"]
              or row["title_match"] != "exact" or row["author_match"] != "exact"
              or row["updates"] not in ("none_indicated_in_crossref", "unavailable"))
    row["status"] = "review" if review else "verified" if row["pages"] and row["publisher"] else "partial"
    row["additional_sources"] = " | ".join(links)
    row["notes"] = " ".join(notes)
    return row


def validate(rows, hits):
    require([r["id"] for r in rows] == list(map(str, IDS)), "Unexpected IDs or row order")
    for row in rows:
        i = int(row["id"])
        hit = hits[i]
        require(list(row) == COLUMNS and None not in row.values(), f"p{i}: malformed CSV")
        require(row["key"] == f"p{i}" and date.fromisoformat(row["checked_date"]) <= date.today(), f"p{i}: key/date")
        require(row["source_url"] == hit["url"] and row["venue"] == hit["venue"], f"p{i}: source")
        require(not hit["doi"] or row["doi"] == hit["doi"], f"p{i}: DOI")
        if row["status"] == "unavailable":
            require(row["notes"] and not any(row[k] for k in ("year", "pages", "number", "publisher", "volume")),
                    f"p{i}: unverifiable metadata")
            continue
        require(matches(hit, row) == (row["title_match"], row["author_match"]), f"p{i}: identity flags")
        require(row["status"] in ("verified", "review", "partial") and row["updates"], f"p{i}: status")
        if row["status"] == "verified":
            require(matches(hit, row) == ("exact", "exact") and row["year"] == hit["year"]
                    and row["pages"] and row["publisher"] and not row["notes"], f"p{i}: unsupported verification")
        else:
            require(row["notes"], f"p{i}: missing explanation")
        for k in ("volume", "number", "year"):
            require(not row[k] or row[k].isdigit(), f"p{i}: {k}")
        if row["pages"]:
            first, last = map(int, row["pages"].split("-"))
            require(0 < first <= last, f"p{i}: page range")
        for k in ("year", "pages", "publisher"):
            require(f"{k} conflict:" not in row["notes"] or not row[k], f"p{i}: unresolved {k}")
    print(f"{len(rows)} rows; {dict(Counter(r['status'] for r in rows))}; "
          f"{sum(bool(r['pages']) for r in rows)} page ranges")


def checked_rows():
    with LEDGER.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    validate(rows, inputs())
    return {int(r["id"]): r for r in rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--refresh", action="store_true", help="Fetch public records and regenerate after validation")
    modes.add_argument("--check", action="store_true", help="Check the saved ledger offline (default)")
    args = cli.parse_args()
    if args.refresh:
        hits = inputs()
        rows = [check_one(i, hit) for i, hit in hits.items()]
        validate(rows, hits)
        failures = [r["key"] + ": " + r["notes"] for r in rows if r["status"] == "unavailable"]
        require(not failures or not LEDGER.exists(), "Keeping prior ledger:\n" + "\n".join(failures))
        with LEDGER.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        checked_rows()
