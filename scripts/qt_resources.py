"""Supplementary resource discovery. Never execute or redistribute third-party code."""

import argparse
import base64
import csv
import hashlib
import json
import re
import subprocess
import time
from datetime import date
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "qt_resources"
QUERIES = {
    "GitHub": [
        "LLM trading benchmark",
        "financial agent benchmark",
        "quant agent benchmark",
        "LLM trading agents",
        "trading gym order book",
        "alpha mining LLM",
        "stock market simulation LLM",
        "trading execution benchmark",
        "trade reconciliation benchmark",
        "quantitative finance benchmark",
        "StockBench in:name",
        "TradingBench in:name",
        "OpenFinGym in:name",
    ],
    "Hugging Face": [
        "FinBen",
        "InvestorBench",
        "stock trading",
        "limit order book",
        "financial news",
        "alpha mining",
        "BacktestBench",
        "financial agent",
    ],
    "OpenAlex": [
        "trading agent benchmark",
        "LLM quantitative trading benchmark",
        "financial agent gym",
        "trade execution simulator benchmark",
    ],
}


def save(name, rows):
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def gh(route, **params):
    args = ["gh", "api", "--method", "GET", route]
    for key, value in params.items():
        args.extend(["-f", f"{key}={value}"])
    return json.loads(subprocess.check_output(args, timeout=40))


def search(source, query, limit):
    if source == "GitHub":
        result = gh("search/repositories", q=query + " is:public archived:false", per_page=limit)
        return [(r["full_name"], r["html_url"], r["description"]) for r in result["items"]]
    if source == "Hugging Face":
        res = requests.get(
            "https://huggingface.co/api/datasets", params={"search": query, "limit": limit}, timeout=35
        )
        res.raise_for_status()
        return [(r["id"], "https://huggingface.co/datasets/" + r["id"], "") for r in res.json()]
    res = requests.get(
        "https://api.openalex.org/works",
        params={
            "filter": f"title_and_abstract.search:{query},from_publication_date:2023-01-01,"
            f"to_publication_date:{date.today()}",
            "per_page": limit,
            "select": "id,title,doi,publication_year",
        },
        timeout=35,
    )
    res.raise_for_status()
    return [(r["title"], r["doi"] or r["id"], str(r["publication_year"])) for r in res.json()["results"]]


def discover():
    log, hits = [], {}
    for source, queries in QUERIES.items():
        for q in queries:
            tag = f"Q{len(log) + 1:02d}"
            try:
                found = search(source, q, 20)
                status = "ok"
            except (requests.RequestException, subprocess.SubprocessError) as exc:
                found, status = [], type(exc).__name__
                print(tag, source, q, status)
            log.append(
                dict(
                    id=tag,
                    date=date.today(),
                    source=source,
                    query=q,
                    limit=20,
                    status=status,
                    returned=len(found),
                )
            )
            for name, url, detail in found:
                rec = hits.setdefault(
                    url.casefold(),
                    dict(
                        source=source,
                        name=name,
                        url=url,
                        detail=" ".join((detail or "").split())[:180],
                        queries=[],
                    ),
                )
                rec["queries"].append(tag)
            time.sleep(0.55)
    save("queries.csv", log)
    save("candidates.csv", [{**r, "queries": ";".join(r["queries"])} for r in hits.values()])
    print(sum(r["returned"] for r in log), "hits;", len(hits), "unique URLs")


def audit(cache):
    """Record public repository identities and pin the exact README consulted."""
    with (DATA / "inventory.psv").open(encoding="utf-8") as f:
        inventory = list(csv.DictReader(f, delimiter="|"))
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for rec in inventory:
        repo = rec["repository"]
        if not repo:
            continue
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
            raise ValueError(repo)
        row = dict(
            resource=rec["resource"],
            date=date.today(),
            repo=repo,
            status="",
            url="https://github.com/" + repo,
            license="",
            commit="",
            file="",
            sha256="",
        )
        try:
            info = gh(f"repos/{repo}")
            if info["private"]:
                raise ValueError("Nonpublic record")
            row.update(url=info["html_url"], license=(info["license"] or {}).get("spdx_id", ""))
            row["commit"] = gh(f"repos/{repo}/commits/HEAD")["sha"]
            readme = gh(f"repos/{repo}/readme", ref=row["commit"])
            raw = base64.b64decode(readme["content"])
            if not raw:
                raise ValueError("README content missing")
            row.update(status="readme", file=readme["path"], sha256=hashlib.sha256(raw).hexdigest())
            if cache:
                (cache / (repo.replace("/", "_") + ".txt")).write_bytes(raw)
        except subprocess.SubprocessError as exc:
            row["status"] = "readme unavailable" if row["commit"] else "unresolved"
            print(repo, row["status"], type(exc).__name__, flush=True)
        rows.append(row)
        save("repository_checks.csv", rows)
    print(len(rows), "repositories checked")


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="|" if path.suffix == ".psv" else ","))


def export():
    sources = {}
    for file, prefix, key, url in [
        ("evidence", "p", "id", "url"),
        ("agent_evidence", "p", "id", "record"),
        ("nlp_evidence", "nlp", "key", "url"),
        ("venue_evidence", "ext", "key", "publication_record"),
    ]:
        for paper in read(ROOT / "data" / f"{file}.csv"):
            sources[prefix + paper[key]] = (
                "https://doi.org/" + paper["doi"] if prefix == "ext" else paper[url]
            )
    checks = {r["resource"]: r for r in read(DATA / "repository_checks.csv")}
    catalog, references = [], []
    cited = {
        "TradingAgents": "tradingagents",
        "ABIDES": "abides",
        "TradeArena": "tradearena",
        "Agent Trading Arena": "reflexive",
        "QuantitativeFinance-Bench": "qfbench",
        "Qlib": "qlib",
        "StockBench": "stockbench",
        "TieOutBench": "tieout",
        "Pave": "pave",
        "QuantCode-Bench": "quantcode",
        "FinVault": "finvault",
    }
    for rec in read(DATA / "inventory.psv"):
        key, name = rec["evidence"], rec["resource"]
        link = key if key.startswith("https://") else sources.get(key, "")
        pinned = ""
        if rec["repository"]:
            c = checks[name]
            if c["repo"] != rec["repository"] or c["status"] != "readme":
                raise ValueError(f"Review repository identity for {name}")
            pinned = f"{c['url']}/blob/{c['commit']}/{c['file']}"
            if name in cited:
                owner = c["url"].split("/")[3]
                stamp = date.fromisoformat(c["date"])
                accessed = stamp.strftime("%B %d, %Y")
                references.append(
                    f"@misc{{{cited[name]},\n  author={{{{{owner}}}}},\n"
                    f"  title={{{{{name}}}: Repository documentation, {accessed} snapshot}},\n"
                    f"  year={{{stamp.year}}}, lastaccessed={{{accessed}}},\n  url={{{pinned}}}\n}}\n"
                )
        if not link and (key != "repo" or not pinned):
            raise ValueError(f"No evidence source for {name}")
        catalog.append(
            dict(
                resource=name,
                kind=rec["kind"],
                functions=rec["stages"],
                task=rec["object"],
                source=link or pinned,
                readme=pinned,
                key=key,
            )
        )
    if len(set(r["resource"] for r in catalog)) != len(catalog) or len(references) != len(cited):
        raise ValueError("Duplicate resource or incomplete bibliography")
    save("catalog.csv", catalog)
    (ROOT / "resources.bib").write_text("\n".join(references))
    print(f"{len(catalog)} catalog entries; {len(checks)} versioned README checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["discover", "audit", "export"])
    parser.add_argument("--cache", type=Path, help="Private scratch directory for human review")
    options = parser.parse_args()
    if options.mode == "discover":
        discover()
    elif options.mode == "audit":
        audit(options.cache)
    else:
        export()
