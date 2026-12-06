"""Retrieve citation candidates for an author's search and provide an offline example."""

from __future__ import annotations

import json
import re
from html import unescape
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


CROSSREF_WORKS = "https://api.crossref.org/works"
MAX_QUERY = 240
MAX_SOURCES = 5
MAX_BYTES = 512 * 1024


def _plain(value: object, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    # Crossref titles sometimes contain inline JATS or HTML formatting.
    value = re.sub(r"</?[A-Za-z][\w:.-]*(?:\s+[^<>]{0,200})?\s*/?>", "", value)
    return " ".join(unescape(value).split())[:limit]


def _source(item: object, index: int) -> dict | None:
    if not isinstance(item, dict):
        return None
    doi = item.get("DOI")
    titles = item.get("title")
    if not isinstance(doi, str) or len(doi) > 255 or not isinstance(titles, list) or not titles:
        return None
    doi = doi.strip()
    if not doi.isprintable() or not re.fullmatch(r"10\.[0-9]{4,9}/\S+", doi):
        return None
    if any(part in {".", ".."} for part in doi.split("/")):
        return None
    title = _plain(titles[0], 600)
    if not title:
        return None
    names = []
    authors = item.get("author")
    if isinstance(authors, list):
        for author in authors[:5]:
            if isinstance(author, dict):
                name = " ".join(filter(None, (_plain(author.get("given"), 80),
                                               _plain(author.get("family"), 100))))
                name = name or _plain(author.get("name"), 180)
                if name:
                    names.append(name)
        if len(authors) > 5 and names:
            names.append("et al.")
    date = item.get("published")
    parts = date.get("date-parts") if isinstance(date, dict) else None
    year = None
    if isinstance(parts, list) and parts and isinstance(parts[0], list) and parts[0]:
        if type(parts[0][0]) is int and 1000 <= parts[0][0] <= 9999:
            year = parts[0][0]
    return {"id": f"R{index}", "title": title, "authors": ", ".join(names),
            "year": year, "doi": doi, "url": "https://doi.org/" + quote(doi, safe="/")}


def search_literature(query: str) -> list[dict]:
    """Look up only the search terms the author entered. Return DOI-linked metadata."""
    if not isinstance(query, str) or len(query) > MAX_QUERY:
        raise ValueError(f"Use up to {MAX_QUERY} characters for the literature search.")
    query = query.strip()
    if not query:
        return []
    params = urlencode({"query.bibliographic": query, "rows": MAX_SOURCES,
                        "select": "DOI,title,author,published"})
    request = Request(f"{CROSSREF_WORKS}?{params}", headers={
        "Accept": "application/json", "User-Agent": "Margin-math-writing-review/1.0",
    })
    try:
        with urlopen(request, timeout=12) as response:
            raw = response.read(MAX_BYTES + 1)
    except HTTPError as exc:
        raise RuntimeError(f"Crossref returned HTTP {exc.code}. Try again or clear the search terms.") from exc
    except (OSError, HTTPException) as exc:
        raise RuntimeError("Crossref could not be reached. Try again or clear the search terms.") from exc
    if len(raw) > MAX_BYTES:
        raise RuntimeError("The Crossref response was too large. Try a more specific search.")
    try:
        items = json.loads(raw)["message"]["items"]
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        raise RuntimeError("Crossref returned unreadable search results. Try again.") from exc
    if not isinstance(items, list):
        raise RuntimeError("Crossref returned unreadable search results. Try again.")

    sources = []
    seen = set()
    for item in items[:MAX_SOURCES]:
        source = _source(item, len(sources) + 1)
        if source and source["doi"].casefold() not in seen:
            sources.append(source)
            seen.add(source["doi"].casefold())
    return sources


def worked_example() -> dict:
    """An authored, offline example. Each quoted anchor occurs once in the excerpt."""
    optimal = "The algorithm therefore returns a matching of maximum size."
    criterion = "One could test optimality by searching for an augmenting path."
    cover = ("To show that C covers every edge, we trace the run and record when each "
             "edge first acquired a matched endpoint.")
    return {
        "text": (
            "Let G be a finite simple graph. Starting with an empty matching M, repeatedly "
            "add any edge whose endpoints are both unmatched. Stop when no such edge remains. "
            + optimal + " " + criterion + "\n\n"
            "Let C be the set of endpoints of edges in the final matching M. " + cover
        ),
        "bibliography": "",
        "query": "Claude Berge Two Theorems in Graph Theory 1957",
        "findings": [
            {
                "kind": "reasoning", "title": "Greedy can stop one edge short", "quote": optimal,
                "explanation": (
                    "Take the path 1–2–3–4 and choose edge 2–3 first. Greedy stops with one edge. "
                    "The two disjoint edges 1–2 and 3–4 form a larger matching."
                ),
                "next_step": (
                    "If maximality suffices, state that no edge can be added. If maximum size is "
                    "required, the algorithm needs an augmentation step and a new stopping proof."
                ),
                "source": None,
            },
            {
                "kind": "literature", "title": "Trace the optimality test to Berge", "quote": criterion,
                "explanation": (
                    "Theorem 1 of Berge’s paper gives the criterion used here. A matching is "
                    "maximum precisely when it has no augmenting path."
                ),
                "next_step": (
                    "Check the full bibliography for Berge or a reference proving the criterion. "
                    "If coverage is missing, cite the result where the test first appears."
                ),
                "source": {"id": "R1", "title": "Two Theorems in Graph Theory", "authors": "Claude Berge",
                           "year": 1957, "doi": "10.1073/pnas.43.9.842",
                           "url": "https://doi.org/10.1073/pnas.43.9.842"},
            },
            {
                "kind": "simplification", "title": "Use the stopping condition directly", "quote": cover,
                "explanation": (
                    "An uncovered edge would have two endpoints outside C. Both would "
                    "be unmatched, so greedy could take another step."
                ),
                "next_step": (
                    "Use the short argument “At termination every edge has a matched endpoint, "
                    "so C is a vertex cover.” This uses only maximality."
                ),
                "source": None,
            },
        ],
    }
