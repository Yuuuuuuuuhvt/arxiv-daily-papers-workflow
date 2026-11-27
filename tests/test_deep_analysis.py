from __future__ import annotations

import asyncio
import json

import pytest

from src import config, deep_analysis
from src.models import ArxivPaper, ModelCompletion


def test_aria_retries_invalid_summary_once_and_reports_persistent_failure(monkeypatch):
    scoring = config.load_config()["scoring"]
    paper = ArxivPaper("2611.12345", 1, "Sample paper", "Sample abstract", [],
                       ["cs.RO"], "cs.RO", None, None, "", "")
    model = {"provider": "aria-relay", "model_id": "qwen4-max,ustc-deepseek-flash"}
    calls = []
    replies = iter([
        ModelCompletion('{}', "qwen4-max"),
        ModelCompletion(json.dumps({"one_line_summary": "One line", "detailed_summary": "Paper details"}),
                        "ustc-deepseek-flash"),
    ])

    async def answer(**kwargs):
        calls.append(kwargs)
        return next(replies)

    monkeypatch.setattr(deep_analysis, "complete_llm", answer)
    result = asyncio.run(deep_analysis.analyze_paper(paper, model, scoring, "test-key"))
    assert result.detailed_summary == "Paper details"
    assert result.generation_model == "ustc-deepseek-flash"
    assert [call["model"] for call in calls] == [model["model_id"]] * 2
    assert calls[1]["temperature"] == 0
    assert "Return exactly one JSON object" in calls[1]["messages"][-1]["content"]

    calls.clear()
    replies = iter([ModelCompletion('{}', "qwen4-max"),
                    ModelCompletion('{"detailed_summary": ""}', "ustc-deepseek-flash")])
    with pytest.raises(ValueError, match="missing a structured summary"):
        asyncio.run(deep_analysis.analyze_paper(paper, model, scoring, "test-key"))
    assert len(calls) == 2
