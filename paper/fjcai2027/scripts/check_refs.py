#!/usr/bin/env python3
"""Check that every reference the FJCAI 2027 paper cites is real and that its BibTeX matches the source.

    cd paper/fjcai2027 && python3 scripts/check_refs.py [--json out.json]

For each key cited in build/main.aux (build the paper first), the entry in ../refs.bib is compared with
an authoritative record:
  * DOI      -> Crossref (title, authors, year, venue, pages)
  * arXiv id -> arXiv API (title, authors, year)
  * no DOI   -> the official proceedings page listed in OFFICIAL (PMLR index, the paper's BibTeX on
                NeurIPS / MLSys / ICLR proceedings or CVF open access, the IEEE Data Eng. Bull. issue page,
                or the ICLR accepted-paper list for ICLR 2021-2022, whose proceedings live on OpenReview)
A reference is OK when the title matches (similarity >= 0.93 after normalization), every author's family
name matches in order, the year differs by at most one (online-first vs issue) and the pages agree.
Only public metadata (DOIs, arXiv ids, proceedings URLs) is sent to these services.
"""
import difflib
import html
import json
import os
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
BIB = os.path.join(PAPER, "..", "refs.bib")
AUX = os.path.join(PAPER, "build", "main.aux")
UA = {"User-Agent": "reference-check/1.0 (academic paper bibliography verification)"}

# Entries without a DOI: (kind, official URL).
OFFICIAL = {
    "radford2021learningtransferablevisualmodels": ("pmlr", "https://proceedings.mlr.press/v139/"),
    "mcmahan2023communicationefficientlearningdeepnetworks": ("pmlr", "https://proceedings.mlr.press/v54/"),
    "houlsby2019parameterefficienttransferlearningnlp": ("pmlr", "https://proceedings.mlr.press/v97/"),
    "karimireddy2021scaffoldstochasticcontrolledaveraging": ("pmlr", "https://proceedings.mlr.press/v119/"),
    "li2020federatedoptimizationheterogeneousnetworks": ("nips", "https://proceedings.mlsys.org/paper_files/paper/2020"),
    "wang2020tacklingobjectiveinconsistencyproblem": ("nips", "https://papers.nips.cc/paper_files/paper/2020"),
    "sun2024improvingloraprivacypreservingfederated": ("nips", "https://proceedings.iclr.cc/paper_files/paper/2024"),
    "xu2026fedbpromptfederateddomaingeneralization": ("cvf", "https://openaccess.thecvf.com/CVPR2026?day=all"),
    "lu2023fedclipfastgeneralizationpersonalization": ("debull", "http://sites.computer.org/debull/A23mar/issue1.htm"),
    "hu2021loralowrankadaptationlarge": ("iclr", "https://iclr.cc/static/virtual/data/iclr-2022-orals-posters.json"),
    "dosovitskiy2021imageworth16x16words": ("iclr", "https://iclr.cc/static/virtual/data/iclr-2021-orals-posters.json"),
}
_cache = {}


def get(url, tries=3):
    if url in _cache:
        return _cache[url]
    err = None
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                _cache[url] = r.read().decode("utf-8", "replace")
                return _cache[url]
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"{url}: {err}")


def entries(bib):
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", bib):
        depth, k = 0, bib.index("{", m.start())
        while True:
            depth += {"{": 1, "}": -1}.get(bib[k], 0)
            if depth == 0:
                break
            k += 1
        body, fields = bib[m.end():k], {}
        for f in re.finditer(r"(\w+)\s*=\s*\{", body):
            d, j = 1, f.end()
            while d:
                d += {"{": 1, "}": -1}.get(body[j], 0)
                j += 1
            fields[f.group(1).lower()] = body[f.end():j - 1]
        yield m.group(2), m.group(1).lower(), fields


def norm(s):
    s = unicodedata.normalize("NFKD", html.unescape(s)).encode("ascii", "ignore").decode()
    s = re.sub(r"\\[a-zA-Z]+|[{}$]", "", s)
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def sim(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def bib_authors(s):
    out = []
    for a in re.split(r"\s+and\s+", " ".join(s.split())):
        a = a.strip()
        out.append(a.split(",")[0].strip() if "," in a else a.split()[-1])
    return out


def last(full):
    return html.unescape(full).replace("\xa0", " ").strip().split()[-1]


def family_match(a, b):
    a, b = norm(a), norm(b)
    return a == b or a.endswith(b) or b.endswith(a) or a.replace(" ", "") == b.replace(" ", "")


def from_bibtex(text):
    for _, _, f in entries(text):
        return {"title": f.get("title", ""), "authors": bib_authors(f.get("author", "")), "year": f.get("year"),
                "venue": f.get("booktitle", f.get("journal", "")), "pages": f.get("pages", "")}
    raise RuntimeError("no BibTeX entry on the page")


def crossref(doi):
    m = json.loads(get("https://api.crossref.org/works/" + urllib.parse.quote(doi)))["message"]
    year = None
    for k in ("published-print", "issued", "published", "published-online"):
        if m.get(k, {}).get("date-parts") and m[k]["date-parts"][0][0]:
            year = m[k]["date-parts"][0][0]
            break
    return {"title": (m.get("title") or [""])[0], "authors": [a.get("family", a.get("name", "")) for a in m.get("author", [])],
            "year": year, "venue": (m.get("container-title") or [""])[0], "pages": m.get("page", ""),
            "volume": m.get("volume", ""), "issue": m.get("issue", "")}


def arxiv(arxiv_id):
    root = ET.fromstring(get("https://export.arxiv.org/api/query?id_list=" + arxiv_id))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    e = root.find("a:entry", ns)
    return {"title": " ".join(e.findtext("a:title", "", ns).split()),
            "authors": [last(n.findtext("a:name", "", ns)) for n in e.findall("a:author", ns)],
            "year": int(e.findtext("a:published", "0", ns)[:4]), "venue": "arXiv", "pages": ""}


def official(kind, url, title):
    page = get(url)
    if kind == "pmlr":
        for m in re.finditer(r'<p class="title">(.*?)</p>\s*<p class="details">\s*<span class="authors">(.*?)</span>;\s*'
                             r'<span class="info"><i>(.*?)</i>, PMLR \d+:(\d+)-(\d+)', page, re.S):
            if sim(m.group(1), title) > 0.93:
                return {"title": m.group(1), "authors": [last(a) for a in m.group(2).split(",&nbsp;")], "year": None,
                        "venue": m.group(3), "pages": f"{m.group(4)}-{m.group(5)}"}
    elif kind == "nips":  # NeurIPS, MLSys and ICLR (2024+) proceedings share one site layout
        links = re.findall(r'href="([^"]*-Abstract[^"]*\.html)"[^>]*>([^<]+)</a>', page)
        href, t = max(links, key=lambda x: sim(x[1], title))
        if sim(t, title) > 0.93:
            base = re.match(r"https?://[^/]+", url).group(0)
            abs_page = get(base + href)
            bib = re.search(r"""href=['"]([^'"]*(?:/bibtex|-Bibtex\.bib))['"]""", abs_page).group(1)
            return from_bibtex(get(base + bib))
    elif kind == "cvf":
        links = re.findall(r'href="(/content/[^"]+_paper\.html)">\s*([^<]+?)\s*</a>', page)
        href, t = max(links, key=lambda x: sim(x[1], title))
        if sim(t, title) > 0.93:
            div = re.search(r'<div class="bibref[^"]*">(.*?)</div>', get("https://openaccess.thecvf.com" + href), re.S)
            return from_bibtex(html.unescape(re.sub(r"<[^>]+>", "", div.group(1))))
    elif kind == "debull":
        lines = [x.strip() for x in html.unescape(re.sub(r"<[^>]+>", "\n", page)).replace("\xa0", " ").splitlines()]
        lines = [x for x in lines if x]
        i = max(range(len(lines)), key=lambda j: sim(lines[j], title))
        nums = [j for j in range(i + 1, len(lines)) if lines[j].isdigit()]
        if sim(lines[i], title) > 0.93 and len(nums) >= 2:
            names = re.split(r",\s*(?:and\s+)?|\s+and\s+", lines[i + 1])
            return {"title": lines[i], "authors": [last(a) for a in names if a], "year": None,
                    "venue": "IEEE Data Eng. Bull.", "pages": f"{lines[nums[0]]}-{int(lines[nums[1]]) - 1}"}
    elif kind == "iclr":  # accepted-paper list of the ICLR virtual site (the file may be cut off; search as text)
        j = page.lower().find('"name": "' + re.sub(r"[{}]", "", title).lower()[:40])
        if j >= 0:
            chunk = page[j: j + 4000]
            authors = chunk.split('"authors":', 1)[1].split("]", 1)[0]
            name = re.search(r'"name":\s*"([^"]+)"', chunk).group(1)
            return {"title": name, "authors": [last(n) for n in re.findall(r'"fullname":\s*"([^"]+)"', authors)],
                    "year": None, "venue": "ICLR accepted-paper list", "pages": ""}
    raise RuntimeError(f"title not found on {url}")


def compare(f, rec):
    issues = []
    t = sim(f.get("title", ""), rec["title"])
    if t < 0.93:
        issues.append(f"title differs ({t:.2f}): {rec['title']!r}")
    ba = bib_authors(f.get("author", ""))
    if rec["authors"]:
        if len(ba) != len(rec["authors"]):
            issues.append(f"{len(ba)} authors in bib vs {len(rec['authors'])} in source: {rec['authors']}")
        bad = [f"{x}/{y}" for x, y in zip(ba, rec["authors"]) if not family_match(x, y)]
        if bad:
            issues.append("author names differ (bib/source): " + ", ".join(bad))
    if rec.get("year") and f.get("year") and abs(int(f["year"]) - int(rec["year"])) > 1:
        issues.append(f"year {f['year']} vs {rec['year']}")
    if rec.get("pages") and f.get("pages"):
        p1, p2 = (re.sub(r"[^0-9a-zA-Z]+", "-", p).strip("-") for p in (f["pages"], rec["pages"]))
        if p1 != p2:
            issues.append(f"pages {f['pages']} vs {rec['pages']}")
    if rec.get("volume") and f.get("volume") and f["volume"] != rec["volume"]:
        issues.append(f"volume {f['volume']} vs {rec['volume']}")
    return issues


def main():
    cited = re.findall(r"\\bibcite\{([^}]+)\}\{(\d+)\}", open(AUX).read())
    bib = {k: (t, f) for k, t, f in entries(open(BIB, encoding="utf-8").read())}
    report = []
    for key, num in cited:
        etype, f = bib[key]
        r = {"num": int(num), "key": key, "title": f.get("title", ""), "source": "", "record": None, "issues": []}
        doi = f.get("doi")
        ax = re.search(r"(\d{4}\.\d{4,5})", " ".join(f.get(k, "") for k in ("howpublished", "eprint", "journal", "url", "note")))
        try:
            if doi:
                rec, r["source"] = crossref(doi), f"Crossref doi:{doi}"
            elif ax:
                rec, r["source"] = arxiv(ax.group(1)), f"arXiv:{ax.group(1)}"
                time.sleep(3)  # arXiv API etiquette
            elif key in OFFICIAL:
                kind, url = OFFICIAL[key]
                rec, r["source"] = official(kind, url, f["title"]), f"official {kind}: {url}"
            else:
                raise RuntimeError("no DOI, arXiv id or official page")
            r["record"] = rec
            r["issues"] += compare(f, rec)
        except Exception as e:  # noqa: BLE001
            r["issues"].append(f"lookup failed: {e}")
        r["status"] = "OK" if not r["issues"] else "CHECK"
        report.append(r)
        rec = r["record"] or {}
        print(f"[{num:>2}] {r['status']:5s} {key[:46]:46s} {r['source']}", flush=True)
        print(f"        source says: {rec.get('venue', '')} {rec.get('year') or ''} pp. {rec.get('pages') or '-'}", flush=True)
        for i in r["issues"]:
            print("        -", i, flush=True)
    if "--json" in sys.argv:
        json.dump(report, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1, ensure_ascii=False)
    print(f"\n{sum(r['status'] == 'OK' for r in report)}/{len(report)} OK", flush=True)


if __name__ == "__main__":
    main()
