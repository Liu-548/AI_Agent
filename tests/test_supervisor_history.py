from __future__ import annotations

import json
from pathlib import Path

from app.agents.supervisor.history import previous_report_context


def test_previous_report_context_with_sample_fixture():
    fixture_path = Path(__file__).parent / "fixtures" / "paper_review_sample.json"
    extras = json.loads(fixture_path.read_text(encoding="utf-8"))

    result = previous_report_context(extras)

    assert result.startswith("[PREVIOUS REPORT] keywords: rotary position embedding;")
    assert "[1] RoFormer: Enhanced Transformer with Rotary Position Embedding (2021)" in result
    assert "[2] RoFormer: Enhanced Transformer with Rotary Position Embedding (2023)" in result
    assert " | result: Introduces rotary position embedding" in result
    assert "doi: 10.1016/j.neucom.2023.127063 | result: Reports the journal publication" in result
    assert result.endswith("[END PREVIOUS REPORT]")


def test_previous_report_context_missing_data_is_safe():
    assert previous_report_context({}) == ""
    assert previous_report_context({"papers": []}) == ""
    assert previous_report_context({"papers": [{"year": 2021}]}) == (
        "[PREVIOUS REPORT]\n[1] (2021)\n[END PREVIOUS REPORT]"
    )
    assert previous_report_context(None) == ""


def test_previous_report_context_caps_papers_and_line_lengths():
    extras = {
        "keywords": ["x" * 300],
        "papers": [
            {
                "title": "T" * 300 if index == 0 else "Paper",
                "year": 2024,
                "doi": "10.1/test",
                "result": "R" * 200,
            }
            for index in range(25)
        ],
    }

    result = previous_report_context(extras)
    lines = result.splitlines()
    paper_lines = [line for line in lines if line.startswith("[") and line[1:2].isdigit()]
    result_texts = [line.split("result: ", 1)[1] for line in paper_lines if "result: " in line]

    assert len(paper_lines) == 20
    assert all(len(line) <= 250 for line in lines)
    assert all(len(text) <= 120 for text in result_texts)
    assert "[20]" in paper_lines[-1]
