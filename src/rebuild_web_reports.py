"""Rebuild web-mode HTML for daily reports that exist only as Markdown.

Reports written before HTML output existed, and reports from failed runs whose
checkpoints were discarded with the CI job, keep their analysis only in
reports/<date>.md and papers_index.json. This command reconstructs the
checkpoint fields that the HTML renderer reads, without any model request:

- the paper list, detailed summary and DeepResearch text come from the Markdown,
  because the index never stored the long-form text;
- scores, key terms, affiliations and code links come from papers_index.json,
  falling back to the Markdown values for papers missing from the index;
- abstracts, categories and dates come from the arXiv API, because neither file
  kept the abstract. A paper the API does not return keeps the index metadata.

Dates that already have <date>.html are left untouched: those were rendered
from a real checkpoint and are more complete than a reconstruction.

Usage: PAPERS_WEB_REPORTS=1 python -m src.rebuild_web_reports [--data-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path

import arxiv

from .config import DATA_DIR
from .fetcher import _result_to_paper
from .models import model_id
from .report_generator import save_reading_report, save_report_index

logger = logging.getLogger("rebuild_web_reports")

LINK = re.compile(r"\[(arXiv|PDF|Code)\]\((https?://[^)\s]+)\)")
ABS_ID = re.compile(r"arxiv\.org/abs/([^)\sv]+)")
SCORE = re.compile(r"Score: ([\d.]+)/5\.0")
PART_SCORES = re.compile(r"Novelty (\d+)/5 \| Impact (\d+)/5 \| Reproducibility (\d+)/5")


def parse_markdown(text: str) -> dict:
    """Return the core and peripheral papers of one report, in report order.

    The Highlights section repeats core papers, so only the Core Papers and
    Peripheral Papers sections are read.
    """
    papers, section, current, block = [], None, None, None
    for line in text.splitlines():
        # Summaries and DeepResearch text carry their own ## and ### headings, so inside a
        # block only the lines that close it are structural.
        if block == "detail" and not line.startswith(("**Key Terms**: ", "**Scores**: ", "#### Deep Research")) \
                and line.strip() != "</details>":
            if line.strip() != "---":
                current["detail"].append(line)
            continue
        if block == "research" and line.strip() != "</details>":
            current["research"].append(line)
            continue
        if line.startswith("## "):
            section = {"Core": "core", "Peripheral": "peripheral"}.get(line[3:].split(" ")[0])
            current = None
            continue
        if section is None:
            continue
        if line.startswith("### "):
            current = {"title": line[4:].strip(), "level": section, "detail": [], "research": []}
            papers.append(current)
            block = None
            continue
        if current is None:
            continue
        if line.startswith("> ") and "one_line" not in current:
            current["one_line"] = line[2:].strip()
        elif line.startswith("**摘要级分析模型**: "):
            current["generation_model"] = model_id(line.removeprefix("**摘要级分析模型**: ").strip("`"))
        elif line.startswith("**Authors**: "):
            current["authors"] = [a.strip() for a in line[13:].split(",") if a.strip()]
        elif line.startswith("**Links**: "):
            for label, url in LINK.findall(line):
                current[label.lower()] = url
            match = ABS_ID.search(line)
            current["id"] = match.group(1) if match else None
        elif line.startswith("**Key Terms**: "):
            current["terms"] = [t.strip() for t in line[15:].split(",") if t.strip()]
            block = None
        elif line.startswith("**Scores**: "):
            match = PART_SCORES.search(line)
            if match:
                current["novelty"], current["impact"], current["reproducibility"] = map(int, match.groups())
        elif line.strip() == "<summary>详细分析</summary>":
            block = "detail"
        elif line.strip() == "#### Deep Research 深度解读":
            block = "research"
        elif line.strip() == "</details>":
            block = None
        if "score" not in current and (match := SCORE.search(line)):
            current["score"] = float(match.group(1))
    status = "partial" if "本次运行存在未完成的论文" in text else (
        "budget_exhausted" if "本次运行因预算不足而提前停止" in text else "completed")
    return {"papers": [p for p in papers if p.get("id")], "status": status}


def fetch_arxiv(ids: list[str]) -> dict[str, dict]:
    """Look up current arXiv metadata in batches of 100, at the API's 3 s pace."""
    client = arxiv.Client(delay_seconds=3, num_retries=5)
    found = {}
    for start in range(0, len(ids), 100):
        batch = ids[start:start + 100]
        for result in client.results(arxiv.Search(id_list=batch, max_results=len(batch))):
            paper = _result_to_paper(result, "")
            found[paper.arxiv_id] = {
                "abstract": paper.abstract, "categories": paper.categories,
                "primary_category": paper.primary_category, "version": paper.version,
                "published": paper.published.isoformat(), "updated": paper.updated.isoformat(),
                "comment": paper.comment,
            }
        logger.info("arXiv metadata: %d of %d papers", min(start + 100, len(ids)), len(ids))
    return found


def build_state(date_str: str, report: dict, index: dict, meta: dict) -> dict:
    candidates, analyses, research = [], {}, {}
    for paper in report["papers"]:
        pid = paper["id"]
        entry = index.get(pid, {})
        scores = entry.get("scores") or {}
        current = meta.get(pid, {})
        candidates.append({
            "arxiv_id": pid, "title": paper["title"],
            "authors": entry.get("authors") or paper.get("authors") or [],
            "abs_url": paper.get("arxiv") or entry.get("abs_url"),
            "pdf_url": paper.get("pdf") or entry.get("pdf_url"),
            "abstract": current.get("abstract"),
            "categories": current.get("categories") or entry.get("categories") or [],
            "primary_category": current.get("primary_category") or entry.get("primary_category"),
            "version": current.get("version"),
            "published": current.get("published") or entry.get("published"),
            "updated": current.get("updated") or entry.get("updated"),
            "comment": current.get("comment") or entry.get("comment"),
            "matched_direction": entry.get("direction"),
        })
        detail = "\n".join(paper["detail"]).strip()
        analyses[pid] = {
            "direction": entry.get("direction"),
            "one_line_summary": entry.get("one_line_summary") or paper.get("one_line"),
            "detailed_summary": detail or None,
            "generation_model": paper.get("generation_model"),
            "key_terms": entry.get("key_terms") or paper.get("terms") or [],
            "affiliation_names": entry.get("affiliation_names") or [],
            "has_code": entry.get("has_code"),
            "code_url": entry.get("code_url") or paper.get("code"),
            "novelty_score": scores.get("novelty", paper.get("novelty")),
            "impact_score": scores.get("impact", paper.get("impact")),
            "reproducibility_score": scores.get("reproducibility", paper.get("reproducibility")),
            "focus_relevance_score": scores.get("focus_relevance"),
            "weighted_score": scores.get("weighted", paper.get("score")),
        }
        text = "\n".join(paper["research"]).strip()
        if text:
            research[pid] = text
    return {
        "date": date_str, "stage": report["status"], "candidates": candidates,
        "core_ids": [p["id"] for p in report["papers"] if p["level"] == "core"],
        "peripheral_ids": [p["id"] for p in report["papers"] if p["level"] == "peripheral"],
        "analyses": analyses, "deep_research_reports": research,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if os.environ.get("PAPERS_WEB_REPORTS", "").strip() != "1":
        parser.error("set PAPERS_WEB_REPORTS=1; this command only writes web-mode reports")
    data_dir = args.data_dir
    reports_dir = data_dir / "reports"
    index = json.loads((data_dir / "papers_index.json").read_text(encoding="utf-8"))
    pending = {}
    for path in sorted(reports_dir.glob("????-??-??.md")):
        datetime.strptime(path.stem, "%Y-%m-%d")
        if not (reports_dir / f"{path.stem}.html").exists():
            pending[path.stem] = parse_markdown(path.read_text(encoding="utf-8"))
    ids = sorted({p["id"] for report in pending.values() for p in report["papers"]})
    logger.info("Rebuilding %d reports with %d papers", len(pending), len(ids))
    meta = fetch_arxiv(ids)
    for date_str, report in pending.items():
        state = build_state(date_str, report, index, meta)
        summary_path = data_dir / "run-metadata" / f"{date_str}.json"
        # Counts are read from the Markdown report itself. Dates without a run record get a new
        # one marked as rebuilt; older records that predate the analyzed and DeepResearch counters
        # only gain the missing keys, listed under derived_from_markdown, and keep every recorded value.
        core, peripheral = len(state["core_ids"]), len(state["peripheral_ids"])
        derived = {"status": report["status"], "core": core, "peripheral": peripheral,
                   "analyzed": core + peripheral, "deep_research_completed": len(state["deep_research_reports"])}
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            added = [key for key in ("analyzed", "deep_research_completed") if key not in summary]
            if added:
                summary.update({key: derived[key] for key in added}, derived_from_markdown=added)
                summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        else:
            summary = {"date": date_str, **derived, "source": "rebuilt_from_markdown"}
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        save_reading_report(state, {**summary, "query_mode": "rebuilt-markdown"}, data_dir)
    save_report_index(data_dir)


if __name__ == "__main__":
    main()
