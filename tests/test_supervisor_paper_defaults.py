from __future__ import annotations

from app.agents.supervisor import agent as supervisor_agent
from app.agents.supervisor.prompts import (
    PAPERS_SUPERVISOR_PROMPT,
    SUPERVISOR_PROMPT_TEMPLATE,
)
from app.agents.supervisor.tools import SUPERVISOR_TOOLS
from app.core.config import Settings


def _build_and_capture(monkeypatch, scope, **kwargs):
    import app.core.config as config_module

    captured = {}
    monkeypatch.setattr(config_module, "settings", Settings(app_scope=scope))
    monkeypatch.setattr(supervisor_agent, "kem_ngay", lambda prompt: prompt)
    monkeypatch.setattr(
        supervisor_agent,
        "create_react_agent",
        lambda **arguments: captured.update(arguments) or object(),
    )
    supervisor_agent.build_supervisor(model=object(), **kwargs)
    return captured


def test_papers_scope_selects_paper_tools_and_prompt(monkeypatch):
    from app.agents.supervisor.paper_tools import PAPER_TOOLS

    captured = _build_and_capture(monkeypatch, "papers")

    assert captured["tools"] == PAPER_TOOLS
    assert captured["prompt"] == PAPERS_SUPERVISOR_PROMPT


def test_all_scope_keeps_existing_tools_and_prompt(monkeypatch):
    captured = _build_and_capture(monkeypatch, "all")

    assert captured["tools"] == SUPERVISOR_TOOLS
    assert captured["prompt"] == SUPERVISOR_PROMPT_TEMPLATE.format(
        agent_catalog=supervisor_agent.agent_catalog()
    )


def test_explicit_agents_and_prompt_are_preserved(monkeypatch):
    class CustomAgent:
        name = "custom_agent"

        def invoke(self, state, config=None):
            return {"messages": []}

    captured = _build_and_capture(
        monkeypatch, "papers", agents=[CustomAgent()], prompt="custom prompt"
    )

    assert [tool.name for tool in captured["tools"]] == ["transfer_to_custom_agent"]
    assert captured["prompt"] == "custom prompt"


def test_explicit_tools_are_preserved_with_papers_prompt_default(monkeypatch):
    selected_tool = SUPERVISOR_TOOLS[0]

    captured = _build_and_capture(monkeypatch, "papers", tools=[selected_tool])

    assert captured["tools"] == [selected_tool]
    assert captured["prompt"] == PAPERS_SUPERVISOR_PROMPT
