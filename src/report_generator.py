from __future__ import annotations

import logging
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from .config import TEMPLATES_DIR, DATA_DIR, release_pdf_url
from .models import AnalysisResult, ArxivPaper, model_id
from .html_report import generate_html_report, generate_web_report

logger = logging.getLogger(__name__)

DIRECTION_DISPLAY = {
    "embodied_ai": "Embodied AI / VLA",
    "world_models": "World Models",
    "autonomous_driving": "Autonomous Driving",
    "agentic": "Agentic AI",
    "robotics": "Robotics",
    "scene_reconstruction": "3DGS / 三维重建与仿真场景",
    "llm_foundation": "LLM / 基础模型",
    "llm_safety": "LLM 安全与对齐",
    "multiple": "Multiple",
}


def _paper_view(
    paper: ArxivPaper,
    analysis: AnalysisResult,
    hjfy_template: str,
    date_str: str = "",
    deep_research: str = "",
    pdf_available: bool = True,
) -> dict:
    return {
        "arxiv_id": paper.arxiv_id,
        "title": paper.title,
        "authors_str": ", ".join(paper.authors[:5]) + (" et al." if len(paper.authors) > 5 else ""),
        "abs_url": paper.abs_url,
        "pdf_url": paper.pdf_url,
        "release_pdf_url": release_pdf_url(date_str, paper.arxiv_id) if pdf_available else "",
        "hjfy_url": hjfy_template.format(arxiv_id=paper.arxiv_id),
        "code_url": analysis.code_url,
        "one_line_summary": analysis.one_line_summary,
        "generation_model": model_id(analysis.generation_model),
        "detailed_summary": analysis.detailed_summary,
        "direction_display": DIRECTION_DISPLAY.get(analysis.direction, analysis.direction),
        "tags_display": " ".join(analysis.tags),
        "weighted_score": analysis.weighted_score,
        "novelty": analysis.novelty_score,
        "impact": analysis.impact_score,
        "reproducibility": analysis.reproducibility_score,
        "affiliation_names_str": ", ".join(analysis.affiliation_names) if analysis.affiliation_names else "Unknown",
        "affiliation_tier": analysis.affiliation_tier,
        "key_terms_str": ", ".join(analysis.key_terms),
        "deep_research": deep_research,
    }


def generate_daily_report(
    date_str: str,
    core_papers: list[ArxivPaper],
    peripheral_papers: list[ArxivPaper],
    analyses: dict[str, AnalysisResult],
    deep_research_reports: dict[str, str],
    config: dict,
) -> str:
    env = Environment(loader=FileSystemLoader(str(TEMPLATES_DIR)), autoescape=False)
    template = env.get_template("daily_report.md.j2")

    hjfy_template = config.get("hjfy", {}).get("link_template", "https://hjfy.top/arxiv/{arxiv_id}")
    hot_threshold = config.get("scoring", {}).get("hot_threshold", 4.0)

    downloaded = set(config.get("downloaded_pdf_ids", []))
    core_views = []
    for paper in core_papers:
        a = analyses.get(paper.arxiv_id, AnalysisResult())
        dr = deep_research_reports.get(paper.arxiv_id, "")
        core_views.append(_paper_view(paper, a, hjfy_template, date_str, dr, paper.arxiv_id in downloaded))
    core_views.sort(key=lambda v: v["weighted_score"], reverse=True)

    peripheral_views = []
    for paper in peripheral_papers:
        a = analyses.get(paper.arxiv_id, AnalysisResult())
        peripheral_views.append(_paper_view(paper, a, hjfy_template, date_str, pdf_available=paper.arxiv_id in downloaded))
    peripheral_views.sort(key=lambda v: v["weighted_score"], reverse=True)

    highlights = [v for v in core_views if v["weighted_score"] >= hot_threshold]

    direction_counts = {}
    for v in core_views + peripheral_views:
        d = v["direction_display"]
        direction_counts[d] = direction_counts.get(d, 0) + 1

    ctx = {
        "date": date_str,
        "run_status": config.get("run_status", "completed"),
        "core_count": len(core_views),
        "peripheral_count": len(peripheral_views),
        "paper_count": len(core_views) + len(peripheral_views),
        "highlights": highlights,
        "core_papers": core_views,
        "peripheral_papers": peripheral_views,
        "direction_counts": direction_counts,
        "top_score": core_views[0]["weighted_score"] if core_views else 0,
        "top_paper_title": core_views[0]["title"] if core_views else "N/A",
    }

    return template.render(**ctx)


def save_report(content: str, date_str: str, data_dir: Path | None = None) -> Path:
    reports_dir = (data_dir if data_dir is not None else DATA_DIR) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"{date_str}.md"
    path.write_text(content, encoding="utf-8")
    logger.info("Report saved: %s", path)
    return path


def save_html_report(content: str, date_str: str, data_dir: Path | None = None) -> Path:
    reports_dir = (data_dir if data_dir is not None else DATA_DIR) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"{date_str}.html"
    targets = [path]
    # Historical backfills must not replace the newest report's stable entry point.
    newest = max((p.stem for p in reports_dir.glob("????-??-??.html")), default=date_str)
    if date_str >= newest:
        targets.append(reports_dir / "latest.html")
    for target in targets:
        _write_text_atomic(target, content)
    logger.info("HTML report saved: %s", path)
    return path


def save_reading_report(state: dict, summary: dict, data_dir: Path | None = None) -> Path:
    """Save standalone HTML locally, or an on-demand web reader for HTTP hosting."""
    data_dir = data_dir if data_dir is not None else DATA_DIR
    if os.environ.get("PAPERS_WEB_REPORTS", "").strip() != "1":
        return save_html_report(generate_html_report(state, summary), state["date"], data_dir)
    content, assets = generate_web_report(state, summary)
    for name, payload in assets.items():
        path = data_dir / "reports" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            _write_text_atomic(path, payload)
        elif path.read_text(encoding="utf-8") != payload:
            raise ValueError(f"Existing immutable paper payload is damaged: {path.name}")
    return save_html_report(content, state["date"], data_dir)


def _write_text_atomic(path: Path, content: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        file.write(content)
        temporary = file.name
    os.replace(temporary, path)


CONFIRMED_EMPTY_STATUSES = {"no_candidates", "no_relevant_papers", "already_indexed", "completed"}


def save_report_index(data_dir: Path | None = None) -> Path:
    """Build a static reading index from saved reports, without exposing run ledgers."""
    data_dir = data_dir if data_dir is not None else DATA_DIR
    reports_dir = data_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    labels = {
        "completed": "已经完成", "partial": "部分完成", "budget_exhausted": "预算停止",
        "no_candidates": "未抓取到候选论文", "no_relevant_papers": "没有相关论文",
        "already_indexed": "候选论文已收录",
        "running": "正在运行", "failed": "运行失败", "pdf_incomplete": "全文解读未完成",
    }
    items = []
    for path in sorted(reports_dir.glob("????-??-??.html"), reverse=True):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            if datetime.strptime(path.stem, "%Y-%m-%d").strftime("%Y-%m-%d") != path.stem:
                continue
        except ValueError:
            continue
        try:
            summary = json.loads((data_dir / "run-metadata" / f"{path.stem}.json").read_text(encoding="utf-8"))
            if not isinstance(summary, dict):
                summary = {}
        except (OSError, ValueError):
            summary = {}
        # Older completed backfills used pdf_research_completed for this count.
        analyzed = summary.get("analyzed")
        # Only a confirmed empty weekend is hidden. A missing, failed, partial or running record
        # may still hide papers, so those days stay visible. The files themselves are never deleted.
        if (datetime.strptime(path.stem, "%Y-%m-%d").weekday() >= 5 and type(analyzed) is int and analyzed == 0
                and summary.get("status") in CONFIRMED_EMPTY_STATUSES):
            continue
        deep_completed = summary.get("deep_research_completed", summary.get("pdf_research_completed"))
        items.append({"date": path.stem, "url": path.name,
                      "status_label": labels.get(summary.get("status"), "缺少运行记录"),
                      "analyzed": analyzed if type(analyzed) is int and analyzed >= 0 else None,
                      "deep_completed": deep_completed if type(deep_completed) is int and deep_completed >= 0 else None})
    latest_with_papers = next((item for item in items if item["analyzed"]), None)
    env = Environment(loader=FileSystemLoader(str(TEMPLATES_DIR)), autoescape=True)
    content = env.get_template("report_index.html.j2").render(
        favicon_url=os.environ.get("PAPERS_FAVICON_URL", ""),
        items=items, latest=items[0] if items else None,
        latest_with_papers=latest_with_papers,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    )
    # save_html_report points latest.html at the newest date even when that day has no papers, for
    # example when arXiv skips an announcement. The stable entry is re-synced here to the newest
    # report with papers, matching the index's main entry; only when no day has papers does it fall
    # back to the newest visible report, or to this index.
    primary = latest_with_papers or (items[0] if items else None)
    _write_text_atomic(reports_dir / "latest.html",
                (reports_dir / primary["url"]).read_text(encoding="utf-8") if primary else content)
    path = reports_dir / "index.html"
    _write_text_atomic(path, content)
    return path


def generate_email_html(
    date_str: str,
    papers: list[ArxivPaper],
    analyses: dict[str, AnalysisResult],
    config: dict,
) -> str:
    env = Environment(loader=FileSystemLoader(str(TEMPLATES_DIR)), autoescape=True)
    template = env.get_template("email_digest.html.j2")

    hjfy_template = config.get("hjfy", {}).get("link_template", "https://hjfy.top/arxiv/{arxiv_id}")
    hot_threshold = config.get("scoring", {}).get("hot_threshold", 4.0)
    max_highlights = config.get("email", {}).get("max_highlights_in_email", 3)

    all_views = []
    for paper in papers:
        a = analyses.get(paper.arxiv_id, AnalysisResult())
        all_views.append(_paper_view(paper, a, hjfy_template, date_str))

    all_views.sort(key=lambda v: v["weighted_score"], reverse=True)
    highlights = all_views[:max_highlights]

    direction_counts = {}
    for v in all_views:
        d = v["direction_display"]
        direction_counts[d] = direction_counts.get(d, 0) + 1

    return template.render(
        date=date_str,
        paper_count=len(all_views),
        highlights=highlights,
        direction_counts=direction_counts,
    )
