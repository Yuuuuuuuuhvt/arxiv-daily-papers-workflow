from datetime import datetime, timezone
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx
import pytest

from src import fetcher
from src.models import ArxivPaper


def config():
    return {"arxiv": {"api_delay_seconds": 0, "api_max_results_per_direction": 50},
            "research_directions": {"scene_reconstruction": {
                "title_keywords": ["Gaussian splatting"], "categories": ["cs.GR"],
                "abstract_combos": [["scene", "simulation"]]}}}


def announcement(number, **changes):
    values = dict(arxiv_id=f"2611.{number:05}", version=1, title="3D Gaussian splatting",
                  abstract="Scene reconstruction", authors=[], categories=["cs.GR"],
                  primary_category="cs.GR", published=datetime(2026, 11, 9, tzinfo=timezone.utc),
                  updated=datetime(2026, 11, 9, tzinfo=timezone.utc),
                  pdf_url="", abs_url="", announce_type="new", rss_pub_date="Monday")
    return ArxivPaper(**(values | changes))


def test_announced_batch_has_no_search_cap_and_keeps_source_identity(monkeypatch):
    papers = {p.arxiv_id: p for p in [announcement(i) for i in range(205)]}
    for p in [announcement(900, announce_type="replace"),
              announcement(901, title="Gaussian splatting", categories=["math.OC"]),
              announcement(902, title="Clinical reconstruction")]:
        papers[p.arxiv_id] = p
    papers["2611.00000"].announce_type = "cross"
    monkeypatch.setattr(fetcher, "fetch_rss", lambda *args: (papers, {}))
    searches = []
    class Client:
        def __init__(self, **kwargs):
            pass
        def results(self, search):
            searches.append(search)
            for paper_id in reversed(search.id_list):
                yield SimpleNamespace(
                    entry_id=f"https://arxiv.org/abs/{paper_id}v2", title=papers[paper_id].title,
                    summary="Full API abstract", authors=[], categories=["cs.GR"],
                    primary_category="cs.GR", published=datetime(2026, 11, 5, tzinfo=timezone.utc),
                    updated=datetime(2026, 11, 6, tzinfo=timezone.utc),
                    pdf_url=f"https://arxiv.org/pdf/{paper_id}v2", comment=None, journal_ref=None)
    monkeypatch.setattr(fetcher.arxiv, "Client", Client)
    result = fetcher.hybrid_fetch(config())
    assert len(result) == 205
    assert [len(s.id_list) for s in searches] == [100, 100, 5]
    assert all(s.max_results == len(s.id_list) for s in searches)
    assert result[0].arxiv_id == "2611.00000" and result[0].announce_type == "cross"
    assert all(p.version == 2 and p.published.day == 5 for p in result)
    assert all(p.matched_direction == "scene_reconstruction" for p in result)


def test_missing_api_metadata_fails_instead_of_reporting_a_partial_batch(monkeypatch):
    paper = announcement(1)
    monkeypatch.setattr(fetcher, "fetch_rss", lambda *args: ({paper.arxiv_id: paper}, {}))
    monkeypatch.setattr(fetcher.arxiv, "Client", lambda **kw: SimpleNamespace(results=lambda s: iter(())))
    with pytest.raises(ValueError, match="omitted"):
        fetcher.hybrid_fetch(config())

    entry = fetcher.feedparser.parse(feed_xml((1, "new", "cs.GR"))).entries[0]
    _, versioned, _ = fetcher._parse_rss_entry(entry)
    versioned.title = "3D Gaussian splatting"
    monkeypatch.setattr(fetcher, "fetch_rss", lambda *args: ({versioned.arxiv_id: versioned}, {}))
    def limited(*args):
        raise fetcher.arxiv.HTTPError("https://export.arxiv.org/api/query", 0, 429)
    monkeypatch.setattr(fetcher.arxiv, "Client", lambda **kw: SimpleNamespace(results=limited))
    assert fetcher.hybrid_fetch(config()) == [versioned]
    assert versioned.version == 2 and versioned.pdf_url.endswith("2611.00001v2")
    assert versioned.published is None and versioned.updated is None
    versioned.version = 0
    with pytest.raises(ValueError, match="missing paper version"):
        fetcher.hybrid_fetch(config())


def test_rss_transport_and_invalid_feed_fail_closed(monkeypatch):
    monkeypatch.setattr(fetcher, "RSS_RETRY_DELAYS", (0,))
    for status, body in [(503, b"unavailable"), (200, b"<html>maintenance</html>"), (200, feed_xml())]:
        monkeypatch.setattr(fetcher.httpx, "get", lambda *a, **kw: httpx.Response(
            status, content=body, request=httpx.Request("GET", "https://rss.arxiv.org/rss/cs.GR")))
        with pytest.raises(ValueError, match="Could not verify"):
            fetcher.fetch_rss(config(), "2026-11-24")


def test_valid_feed_without_matches_does_not_request_api(monkeypatch):
    paper = announcement(1, title="Clinical reconstruction")
    monkeypatch.setattr(fetcher, "fetch_rss", lambda *args: ({paper.arxiv_id: paper}, {}))
    monkeypatch.setattr(fetcher.arxiv.Client, "results", lambda *a: pytest.fail("No API request expected"))
    assert fetcher.hybrid_fetch(config()) == []
    direction = config()["research_directions"]["scene_reconstruction"]
    assert fetcher._matches_direction(announcement(1, title="Gaussian-splatting"), direction)
    assert fetcher._matches_direction(announcement(1, title="Assets", abstract="Scene for simulation"), direction)
    assert not fetcher._matches_direction(announcement(1, title="Assets", abstract="Simulation alone"), direction)


def feed_xml(*entries, day=24):
    items = "".join(
        f"<item><title>Paper {number}</title><link>https://arxiv.org/abs/2611.{number:05}</link>"
        f'<guid isPermaLink="false">oai:arXiv.org:2611.{number:05}v2</guid>'
        f"<arxiv:announce_type>{kind}</arxiv:announce_type><category>{category}</category></item>"
        for number, kind, category in entries
    )
    return (f'<rss version="2.0" xmlns:arxiv="http://arxiv.org/schemas/atom"><channel>'
            f'<pubDate>{day} Nov 2026 00:00:00 -0500</pubDate>{items}</channel></rss>').encode()


def test_rss_retries_empty_and_stale_groups_and_splits_at_limit(monkeypatch):
    monkeypatch.setattr(fetcher, "RSS_ENTRY_LIMIT", 3)
    monkeypatch.setattr(fetcher, "RSS_RETRY_DELAYS", (0, 0, 0))
    calls = []
    truncated = feed_xml(*((i, "cross", "cs.GR") for i in range(7, 10)))
    responses = {
        "/rss/cs.GR+cs.RO": iter((feed_xml(), feed_xml((1, "new", "cs.RO"), day=23), truncated)),
        "/rss/cs.GR": iter((feed_xml((1, "replace", "cs.GR"), (2, "new", "cs.GR")),)),
        "/rss/cs.RO": iter((feed_xml((1, "new", "cs.RO")),)),
    }

    def get(url, **kwargs):
        calls.append(url)
        return httpx.Response(200, content=next(responses[urlsplit(url).path]), request=httpx.Request("GET", url))

    monkeypatch.setattr(fetcher.httpx, "get", get)
    settings = config()
    settings["arxiv"]["rss_categories"] = "cs.GR+cs.RO"
    papers, metadata = fetcher.fetch_rss(settings, "2026-11-24")
    assert len(set(calls)) == len(calls) == 5
    assert set(papers) == set(metadata) == {"2611.00001", "2611.00002"}
    assert papers["2611.00001"].announce_type == metadata["2611.00001"]["announce_type"] == "new"
    assert papers["2611.00001"].categories == ["cs.GR", "cs.RO"]
