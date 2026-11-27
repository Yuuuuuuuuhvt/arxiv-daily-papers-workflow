from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from html import unescape
from uuid import uuid4

import arxiv
import feedparser
import httpx

from .models import ArxivPaper

logger = logging.getLogger(__name__)
RSS_GROUP_SIZE = 4
RSS_ENTRY_LIMIT = 2000
RSS_RETRY_DELAYS = (0, 15, 45)


def _strip_version(arxiv_id: str) -> tuple[str, int]:
    m = re.match(r"^(\d+\.\d+)(v(\d+))?$", arxiv_id)
    if m:
        return m.group(1), int(m.group(3)) if m.group(3) else 1
    return arxiv_id, 1


def _extract_id_from_url(url: str) -> str:
    m = re.search(r"(\d{4}\.\d{4,5})(v\d+)?", url)
    return m.group(1) if m else ""


def build_query(direction_config: dict) -> str:
    clauses = []

    if direction_config.get("title_keywords"):
        ti_parts = [f'ti:"{kw}"' for kw in direction_config["title_keywords"]]
        clauses.append(f'({" OR ".join(ti_parts)})')

    if direction_config.get("abstract_keywords"):
        abs_parts = [f'abs:"{kw}"' for kw in direction_config["abstract_keywords"]]
        clauses.append(f'({" OR ".join(abs_parts)})')

    for combo in direction_config.get("abstract_combos", []):
        combo_parts = [f'abs:"{term}"' for term in combo]
        clauses.append(f'({" AND ".join(combo_parts)})')

    keyword_query = " OR ".join(clauses)

    cats = direction_config.get("categories", [])
    if cats:
        cat_query = " OR ".join([f"cat:{c}" for c in cats])
        return f"({keyword_query}) AND ({cat_query})"

    return keyword_query


def _result_to_paper(result: arxiv.Result, direction_id: str) -> ArxivPaper:
    raw_id = result.entry_id.split("/")[-1]
    base_id, version = _strip_version(raw_id)
    return ArxivPaper(
        arxiv_id=base_id,
        version=version,
        title=result.title.replace("\n", " ").strip(),
        abstract=result.summary.replace("\n", " ").strip(),
        authors=[a.name for a in result.authors],
        categories=[c for c in result.categories],
        primary_category=result.primary_category,
        published=result.published,
        updated=result.updated,
        pdf_url=result.pdf_url,
        abs_url=result.entry_id,
        comment=result.comment,
        journal_ref=result.journal_ref,
        matched_direction=direction_id,
    )


def fetch_api(config: dict, report_date: str | None = None) -> dict[str, ArxivPaper]:
    papers: dict[str, ArxivPaper] = {}
    day = datetime.strptime(report_date, "%Y-%m-%d") if report_date else None
    max_results = config["arxiv"].get("api_max_results_per_direction", 50)
    delay = config["arxiv"].get("api_delay_seconds", 3)
    num_retries = config["arxiv"].get("api_num_retries", 5)

    for direction_id, direction_config in config["research_directions"].items():
        query = build_query(direction_config)
        if day:
            stamp = day.strftime("%Y%m%d")
            query = f"({query}) AND submittedDate:[{stamp}0000 TO {stamp}2359]"
        logger.info("Fetching API for %s: %s", direction_id, query[:120])

        client = arxiv.Client(
            delay_seconds=delay,
            num_retries=num_retries,
        )
        search = arxiv.Search(
            query=query,
            max_results=None if day else max_results,
            sort_by=arxiv.SortCriterion.LastUpdatedDate,
            sort_order=arxiv.SortOrder.Descending,
        )

        count = 0
        try:
            for result in client.results(search):
                paper = _result_to_paper(result, direction_id)
                if paper.arxiv_id not in papers:
                    papers[paper.arxiv_id] = paper
                count += 1
            logger.info("API returned %d papers for %s", count, direction_id)
        except arxiv.HTTPError as e:
            if day:
                raise
            logger.warning("arXiv API rate-limited for %s after %d retries: %s",
                           direction_id, num_retries, e)
        except Exception as e:
            if day:
                raise
            logger.warning("arXiv API failed for %s: %s", direction_id, e)

        time.sleep(delay)

    return papers


def _parse_rss_entry(entry: dict) -> tuple[str, ArxivPaper | None, dict]:
    """Parse a single RSS entry into (arxiv_id, ArxivPaper | None, metadata)."""
    arxiv_id = _extract_id_from_url(entry.get("link", ""))
    if not arxiv_id:
        return "", None, {}

    announce_type = "new"
    primary_category = ""
    for tag in entry.get("tags", []):
        term = tag.get("term", "")
        if term in ("new", "replace", "cross", "replace-cross"):
            announce_type = term
        elif term:
            primary_category = primary_category or term

    if hasattr(entry, "arxiv_announce_type"):
        announce_type = entry.arxiv_announce_type

    metadata = {
        "announce_type": announce_type,
        "pub_date": entry.get("published", ""),
    }

    # Extract abstract from summary (format: "arXiv:XXXX.XXXXvN Announce Type: ...\nAbstract: ...")
    summary = entry.get("summary", "")
    abstract = summary
    abs_marker = "Abstract: "
    idx = summary.find(abs_marker)
    if idx != -1:
        abstract = summary[idx + len(abs_marker):].strip()

    # Parse authors (RSS puts all authors in one name field, comma-separated)
    authors = []
    for a in entry.get("authors", []):
        authors.extend([name.strip() for name in a.get("name", "").split(",") if name.strip()])

    # RSS's pubDate is the announcement date. The official GUID carries the
    # paper version and is enough to locate versioned source without a date.
    guid = re.fullmatch(r"oai:arXiv\.org:(\d{4}\.\d{4,5})v([1-9]\d*)", entry.get("id", ""))
    version = int(guid.group(2)) if guid and guid.group(1) == arxiv_id else 0
    source_id = f"{arxiv_id}v{version}" if version else arxiv_id

    categories = [tag.get("term", "") for tag in entry.get("tags", [])
                  if tag.get("term", "") not in ("new", "replace", "cross", "replace-cross")]

    paper = ArxivPaper(
        arxiv_id=arxiv_id,
        version=version,
        title=entry.get("title", "").replace("\n", " ").strip(),
        abstract=abstract.replace("\n", " ").strip(),
        authors=authors,
        categories=categories or [primary_category] if primary_category else [],
        primary_category=primary_category,
        published=None,
        updated=None,
        pdf_url=f"https://arxiv.org/pdf/{source_id}",
        abs_url=f"https://arxiv.org/abs/{source_id}",
        announce_type=announce_type,
        rss_pub_date=entry.get("published", ""),
    )

    return arxiv_id, paper, metadata


def _fetch_rss_group(categories: list[str], expected_date: str) -> list[dict]:
    group = "+".join(categories)
    url = f"https://rss.arxiv.org/rss/{group}"
    for delay in RSS_RETRY_DELAYS:
        if delay:
            time.sleep(delay)
        try:
            # A cached HTTP 200 can contain an empty batch even after arXiv
            # has generated today's entries. A fresh URL bypasses that cache.
            response = httpx.get(f"{url}?refresh={uuid4().hex}", timeout=60, follow_redirects=True)
            response.raise_for_status()
            feed = feedparser.parse(response.content)
            if feed.bozo or not feed.version:
                raise ValueError("invalid feed")
            published = feed.feed.get("published_parsed")
            batch_date = datetime(*published[:6], tzinfo=timezone.utc).date().isoformat() if published else None
            if batch_date != expected_date:
                raise ValueError(f"announcement date {batch_date}, expected {expected_date}")
            if not feed.entries:
                raise ValueError("empty announcement feed")
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("RSS group %s rejected: %s", group, exc)
            continue
        if len(feed.entries) < RSS_ENTRY_LIMIT:
            logger.info("RSS group %s returned %d entries for %s", group, len(feed.entries), batch_date)
            return feed.entries
        # A response at the arXiv RSS limit may have omitted entries.
        if len(categories) == 1:
            raise ValueError(f"arXiv RSS category {group} reached the {RSS_ENTRY_LIMIT}-entry limit")
        middle = len(categories) // 2
        return (_fetch_rss_group(categories[:middle], expected_date)
                + _fetch_rss_group(categories[middle:], expected_date))
    raise ValueError(f"Could not verify arXiv RSS group {group} for {expected_date}")


def fetch_rss(config: dict, expected_date: str | None = None) -> tuple[dict[str, ArxivPaper], dict[str, dict]]:
    """Fetch and verify the full arXiv announcement batch before filtering."""
    expected_date = expected_date or datetime.now(timezone.utc).date().isoformat()
    categories = config["arxiv"].get("rss_categories", "cs.CV+cs.RO+cs.AI+cs.LG+cs.MA").split("+")
    papers: dict[str, ArxivPaper] = {}
    metadata: dict[str, dict] = {}
    priority = {"new": 2, "cross": 1, "replace": 0, "replace-cross": 0}
    for start in range(0, len(categories), RSS_GROUP_SIZE):
        for entry in _fetch_rss_group(categories[start:start + RSS_GROUP_SIZE], expected_date):
            arxiv_id, paper, meta = _parse_rss_entry(entry)
            if not arxiv_id or paper is None:
                continue
            previous = papers.get(arxiv_id)
            if previous:
                categories_seen = list(dict.fromkeys(previous.categories + paper.categories))
                if priority.get(previous.announce_type, 0) >= priority.get(paper.announce_type, 0):
                    previous.categories = categories_seen
                    continue
                paper.categories = categories_seen
            papers[arxiv_id] = paper
            metadata[arxiv_id] = meta

    if not papers:
        raise ValueError(f"No recognizable arXiv RSS entries for {expected_date}")

    logger.info("RSS returned %d entries", len(metadata))
    return papers, metadata


def _matches_direction(paper: ArxivPaper, direction: dict) -> bool:
    """Match configured phrases against an announcement before model filtering."""
    def normalized(text: str) -> str:
        return " " + re.sub(r"[\W_]+", " ", unescape(text).casefold()).strip() + " "

    categories = direction.get("categories", [])
    if categories and not set(categories).intersection(paper.categories):
        return False
    title, abstract = normalized(paper.title), normalized(paper.abstract)
    return (
        any(normalized(term) in title for term in direction.get("title_keywords", []))
        or any(normalized(term) in abstract for term in direction.get("abstract_keywords", []))
        or any(combo and all(normalized(term) in abstract for term in combo)
               for combo in direction.get("abstract_combos", []))
    )


def hybrid_fetch(config: dict, report_date: str | None = None,
                 announcement_date: str | None = None) -> list[ArxivPaper]:
    if report_date:
        api_papers = fetch_api(config, report_date)
        # 补收按 UTC 首次提交日期查询，不能把当前 RSS 当作历史公告。
        return [paper for paper in api_papers.values()
                if paper.published and paper.published.astimezone(timezone.utc).strftime("%Y-%m-%d") == report_date]
    rss_papers, _ = fetch_rss(config, announcement_date)
    selected = {}
    for paper_id, paper in rss_papers.items():
        if paper.announce_type not in ("new", "cross"):
            continue
        for direction_id, direction in config["research_directions"].items():
            if _matches_direction(paper, direction):
                paper.matched_direction = direction_id
                selected[paper_id] = paper
                break

    # The RSS batch fixes membership and provides verified source versions.
    # The API adds submission dates and optional bibliographic fields. Stop
    # calling it on rate limiting, and keep the versioned RSS entries.
    client = arxiv.Client(delay_seconds=config["arxiv"].get("api_delay_seconds", 3), num_retries=0)
    papers = {}
    ids = list(selected)
    try:
        for start in range(0, len(ids), 100):
            batch = ids[start:start + 100]
            search = arxiv.Search(id_list=batch, max_results=len(batch))
            for result in client.results(search):
                paper_id = _strip_version(result.entry_id.split("/")[-1])[0]
                if paper_id not in batch:
                    raise ValueError("arXiv API returned an unrequested paper")
                announcement = selected[paper_id]
                paper = _result_to_paper(result, announcement.matched_direction)
                paper.announce_type = announcement.announce_type
                paper.rss_pub_date = announcement.rss_pub_date
                papers[paper_id] = paper
    except arxiv.HTTPError as exc:
        if exc.status not in {429, 503, 504}:
            raise
        missing = [selected[paper_id] for paper_id in ids if paper_id not in papers]
        if any(paper.version < 1 for paper in missing):
            raise ValueError("arXiv RSS did not identify every missing paper version") from exc
        papers.update((paper.arxiv_id, paper) for paper in missing)
        logger.warning("arXiv API HTTP %d; used versioned RSS metadata for %d papers", exc.status, len(missing))
    if set(papers) != set(selected):
        raise ValueError("arXiv API omitted announced papers; refusing a partial collection")
    logger.info("Announcement fetch: %d RSS entries -> %d candidates", len(rss_papers), len(papers))
    return [papers[paper_id] for paper_id in ids]
