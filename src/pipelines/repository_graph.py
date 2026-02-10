from __future__ import annotations

from dataclasses import dataclass
from time import sleep
from typing import Any, Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agents.clarify_or_answer_agent import (
    AgentCycleResult,
    ClarifyOrAnswerAgent,
    IssueBrief,
    IssueContext,
    IssueType,
)
from src.integrations.github_client import GitHubClient
from src.integrations.llm_client import LLMClient

_CLARIFY_MARKER = "[issue2patch][LLM][clarify]"
_ANSWER_MARKER = "[issue2patch][LLM][answer]"


class GraphState(TypedDict):
    issue: dict[str, Any]
    context: IssueContext | None
    result: AgentCycleResult | None
    bug_brief: "BugBrief | None"


@dataclass(slots=True)
class BugBrief:
    schema_version: str
    repository: str
    issue_number: int
    issue_title: str
    title: str
    description: str
    code_place: str | None
    recreating: str | None
    logs: str | None
    solve_idea: str | None
    triage_reason: str
    missing_fields: tuple[str, ...]
    ready_for_patch: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "repository": self.repository,
            "issue_number": self.issue_number,
            "issue_title": self.issue_title,
            "title": self.title,
            "description": self.description,
            "code_place": self.code_place,
            "recreating": self.recreating,
            "logs": self.logs,
            "solve_idea": self.solve_idea,
            "triage_reason": self.triage_reason,
            "missing_fields": list(self.missing_fields),
            "ready_for_patch": self.ready_for_patch,
        }


@dataclass(slots=True)
class RepositoryGraphRunResult:
    repository: str
    issue_number: int
    issue_title: str
    cycle_result: AgentCycleResult
    bug_brief: BugBrief | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "repository": self.repository,
            "issue_number": self.issue_number,
            "issue_title": self.issue_title,
            "cycle_result": self.cycle_result.as_dict(),
            "bug_brief": self.bug_brief.as_dict() if self.bug_brief is not None else None,
        }


class RepositoryGraph:
    """Repository-bound LangGraph workflow that monitors issues and runs triage."""

    def __init__(
        self,
        *,
        repository: str,
        github_client: GitHubClient | None = None,
        llm_client: LLMClient | None = None,
        max_questions: int = 4,
        max_clarification_rounds: int = 3,
    ) -> None:
        self.repository = repository
        self._github_client = github_client or GitHubClient.from_repository(repository)
        self._max_clarification_rounds = max_clarification_rounds
        self._seen_issue_numbers: set[int] = set()
        self._active_issue_number: int | None = None

        resolved_model = llm_client or LLMClient.from_env()
        resolved_model = resolved_model.build_chat_model()

        self._agent = ClarifyOrAnswerAgent(
            model=resolved_model,
            reply_tool=self._reply_on_issue,
            max_questions=max_questions,
        )
        self._graph = self._build_graph()

    def run_issue(self, issue: dict[str, Any]) -> RepositoryGraphRunResult:
        issue_number = self._parse_issue_number(issue)
        issue_title = str(issue.get("title") or "").strip()

        self._active_issue_number = issue_number
        try:
            final_state = self._graph.invoke({"issue": issue})
        finally:
            self._active_issue_number = None

        cycle_result = final_state.get("result")
        if cycle_result is None:
            raise RuntimeError("Graph did not produce AgentCycleResult")
        bug_brief = final_state.get("bug_brief")
        return RepositoryGraphRunResult(
            repository=self.repository,
            issue_number=issue_number,
            issue_title=issue_title,
            cycle_result=cycle_result,
            bug_brief=bug_brief,
        )

    def monitor_once(
        self, *, state: str = "open", per_page: int = 100
    ) -> list[RepositoryGraphRunResult]:
        issues = self._github_client.list_issues(state=state, per_page=per_page)
        fresh_issues: list[dict[str, Any]] = []
        for issue in issues:
            issue_number = issue.get("number")
            if not isinstance(issue_number, int):
                continue
            if issue_number in self._seen_issue_numbers:
                continue
            fresh_issues.append(issue)

        results: list[RepositoryGraphRunResult] = []
        for issue in fresh_issues:
            result = self.run_issue(issue)
            self._seen_issue_numbers.add(result.issue_number)
            results.append(result)
        return results

    def monitor_forever(
        self,
        *,
        poll_interval_seconds: float = 30.0,
        state: str = "open",
        per_page: int = 100,
        on_result: Callable[[RepositoryGraphRunResult], Any] | None = None,
    ) -> None:
        while True:
            results = self.monitor_once(state=state, per_page=per_page)
            if on_result is not None:
                for item in results:
                    on_result(item)
            sleep(poll_interval_seconds)

    def _build_graph(self):
        graph_builder = StateGraph(GraphState)
        graph_builder.add_node("clarify_or_answer", self._clarify_or_answer_node)
        graph_builder.add_node("pack_bug_brief", self._pack_bug_brief_node)
        graph_builder.add_edge(START, "clarify_or_answer")
        graph_builder.add_conditional_edges(
            "clarify_or_answer",
            self._route_after_clarify,
            {"pack_bug_brief": "pack_bug_brief", "end": END},
        )
        graph_builder.add_edge("pack_bug_brief", END)
        return graph_builder.compile()

    def _clarify_or_answer_node(self, state: GraphState) -> GraphState:
        issue = state["issue"]
        context = self._build_issue_context(issue)
        result = self._agent.run_cycle(context)
        return {"context": context, "result": result}

    def _route_after_clarify(self, state: GraphState) -> str:
        result = state.get("result")
        if (
            result is not None
            and result.status == "finished"
            and result.issue_type == "bug"
        ):
            return "pack_bug_brief"
        return "end"

    def _pack_bug_brief_node(self, state: GraphState) -> GraphState:
        context = state.get("context")
        result = state.get("result")
        issue = state["issue"]
        if context is None or result is None:
            return {"bug_brief": None}

        issue_number = self._parse_issue_number(issue)
        issue_title = str(issue.get("title") or "").strip()
        issue_brief = result.issue_brief or self._fallback_issue_brief(context)
        ready_for_patch = result.status == "finished" and not result.missing_fields

        bug_brief = BugBrief(
            schema_version="bug-brief-v1",
            repository=self.repository,
            issue_number=issue_number,
            issue_title=issue_title,
            title=issue_brief.title,
            description=issue_brief.description,
            code_place=issue_brief.code_place,
            recreating=issue_brief.recreating,
            logs=issue_brief.logs,
            solve_idea=issue_brief.solve_idea,
            triage_reason=result.reason,
            missing_fields=result.missing_fields,
            ready_for_patch=ready_for_patch,
        )
        return {"bug_brief": bug_brief}

    def _build_issue_context(self, issue: dict[str, Any]) -> IssueContext:
        issue_number = self._parse_issue_number(issue)
        raw_comments = self._github_client.list_issue_comments(issue_number)
        labels = self._extract_label_names(issue.get("labels"))
        comments = self._extract_comment_bodies(raw_comments)
        return IssueContext(
            title=str(issue.get("title") or ""),
            body=str(issue.get("body") or ""),
            labels=labels,
            comments=comments,
            issue_type_hint=self._infer_issue_type_hint(labels),
            clarification_round=self._count_agent_replies(raw_comments),
            max_clarification_rounds=self._max_clarification_rounds,
        )

    def _extract_label_names(self, labels: Any) -> tuple[str, ...]:
        if not isinstance(labels, list):
            return ()
        names: list[str] = []
        for label in labels:
            if isinstance(label, dict):
                name = str(label.get("name") or "").strip()
                if name:
                    names.append(name)
            elif isinstance(label, str):
                name = label.strip()
                if name:
                    names.append(name)
        return tuple(names)

    def _infer_issue_type_hint(self, labels: tuple[str, ...]) -> IssueType | None:
        normalized = {label.lower() for label in labels}
        if any("bug" in label for label in normalized):
            return "bug"
        if any("feature" in label or "enhancement" in label for label in normalized):
            return "feature"
        if any("question" in label for label in normalized):
            return "question"
        return None

    def _parse_issue_number(self, issue: dict[str, Any]) -> int:
        issue_number = issue.get("number")
        if not isinstance(issue_number, int) or issue_number <= 0:
            raise ValueError("Issue payload must include a positive integer number")
        return issue_number

    def _fallback_issue_brief(self, context: IssueContext) -> IssueBrief:
        title = context.title.strip() or "(no title)"
        description = context.body.strip() or "(no description)"
        return IssueBrief(title=title, description=description)

    def _reply_on_issue(self, message: str, kind: Literal["clarify", "answer"]) -> Any:
        if self._active_issue_number is None:
            raise RuntimeError("No active issue bound to reply_on_issue tool")
        payload = self._decorate_agent_reply(message, kind=kind)
        return self._github_client.comment_on_issue(self._active_issue_number, payload)

    def _decorate_agent_reply(self, message: str, *, kind: Literal["clarify", "answer"]) -> str:
        marker = _CLARIFY_MARKER if kind == "clarify" else _ANSWER_MARKER
        body = message.strip()
        if not body:
            return marker
        return f"{marker}\n\n{body}"

    def _extract_comment_bodies(self, comments: list[dict[str, Any]]) -> tuple[str, ...]:
        cleaned: list[str] = []
        for item in comments:
            raw = item.get("body")
            text = self._strip_agent_markers(raw)
            if text:
                cleaned.append(text)
        return tuple(cleaned)

    def _count_agent_replies(self, comments: list[dict[str, Any]]) -> int:
        count = 0
        for item in comments:
            body = str(item.get("body") or "")
            if _CLARIFY_MARKER in body or _ANSWER_MARKER in body:
                count += 1
        return count

    def _strip_agent_markers(self, body: Any) -> str:
        text = str(body or "")
        text = text.replace(_CLARIFY_MARKER, "")
        text = text.replace(_ANSWER_MARKER, "")
        return text.strip()
