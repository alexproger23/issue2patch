from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.errors import GraphInterrupt

from src.agents.prompts.clarify_or_answer_prompts import (
    SYSTEM_PROMPT_TEMPLATE,
    USER_PROMPT_TEMPLATE,
)


IssueType = Literal["bug", "feature", "question", "unknown"]
FinalIssueType = Literal["bug", "feature", "question"]
RunStatus = Literal["waiting_user", "answered", "finished"]
ToolName = Literal["reply_on_issue", "finish_triage"]

ReplyTool = Callable[[str, Literal["clarify", "answer"]], Any]


@dataclass(slots=True)
class IssueContext:
    title: str
    body: str
    labels: tuple[str, ...] = ()
    comments: tuple[str, ...] = ()
    issue_type_hint: IssueType | None = None
    clarification_round: int = 0
    max_clarification_rounds: int = 3


@dataclass(slots=True)
class IssueBrief:
    title: str
    description: str
    code_place: str | None = None
    recreating: str | None = None
    logs: str | None = None
    solve_idea: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "description": self.description,
            "code_place": self.code_place,
            "recreating": self.recreating,
            "logs": self.logs,
            "solve_idea": self.solve_idea,
        }


@dataclass(slots=True)
class AgentCycleResult:
    status: RunStatus
    tool_name: ToolName
    tool_input: dict[str, Any]
    reason: str
    issue_type: FinalIssueType | None = None
    missing_fields: tuple[str, ...] = ()
    tool_output: Any = None
    ready_requirements: dict[str, Any] = field(default_factory=dict)
    issue_brief: IssueBrief | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "tool_name": self.tool_name,
            "tool_input": self.tool_input,
            "reason": self.reason,
            "issue_type": self.issue_type,
            "missing_fields": list(self.missing_fields),
            "tool_output": self.tool_output,
            "ready_requirements": self.ready_requirements,
            "issue_brief": self.issue_brief.as_dict() if self.issue_brief is not None else None,
        }


class ClarifyOrAnswerAgent:
    def __init__(
        self,
        *,
        model: Any,
        reply_tool: ReplyTool,
        max_questions: int = 4,
    ) -> None:
        self._reply_tool = reply_tool
        self._tool_calls: list[dict[str, Any]] = []

        self._reply_on_issue_tool = self._build_reply_on_issue_tool()
        self._finish_triage_tool = self._build_finish_triage_tool()
        self._agent = create_agent(
            model=model,
            tools=[self._reply_on_issue_tool, self._finish_triage_tool],
            system_prompt=SYSTEM_PROMPT_TEMPLATE.format(max_questions=max_questions),
            interrupt_after=["tools"],
        )

    def run_cycle(self, context: IssueContext) -> AgentCycleResult:
        self._tool_calls = []

        if context.clarification_round >= context.max_clarification_rounds:
            issue_type = self._normalize_issue_type(context.issue_type_hint)
            reason = "Max clarification rounds reached"
            tool_output = self._build_finish_output(
                issue_type=issue_type,
                reason=reason,
                missing_fields=(),
            )
            return AgentCycleResult(
                status="finished",
                tool_name="finish_triage",
                tool_input={"issue_type": issue_type, "reason": reason},
                reason=reason,
                issue_type=issue_type,
                tool_output=tool_output,
                ready_requirements=self._build_requirements(issue_type, context),
                issue_brief=self._build_issue_brief(context, tool_payload=None),
            )

        try:
            self._agent.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": self._build_user_prompt(context),
                        }
                    ]
                }
            )
        except GraphInterrupt:
            # interrupt_after=["tools"] raises after first tool call.
            # We intentionally continue and read buffered tool calls.
            pass

        if not self._tool_calls:
            issue_type = self._normalize_issue_type(context.issue_type_hint)
            reason = "Agent did not call any tool"
            tool_output = self._build_finish_output(
                issue_type=issue_type,
                reason=reason,
                missing_fields=(),
            )
            return AgentCycleResult(
                status="finished",
                tool_name="finish_triage",
                tool_input={"issue_type": issue_type, "reason": reason},
                reason=reason,
                issue_type=issue_type,
                tool_output=tool_output,
                ready_requirements=self._build_requirements(issue_type, context),
                issue_brief=self._build_issue_brief(context, tool_payload=None),
            )

        call = self._tool_calls[0]
        issue_type = call.get("issue_type")
        ready_requirements = self._build_requirements(issue_type, context)
        issue_brief = self._build_issue_brief(
            context, tool_payload=call.get("issue_brief_payload")
        )
        return AgentCycleResult(
            status=call["status"],
            tool_name=call["tool_name"],
            tool_input=call["tool_input"],
            reason=call["reason"],
            issue_type=issue_type,
            missing_fields=tuple(call.get("missing_fields", ())),
            tool_output=call["tool_output"],
            ready_requirements=ready_requirements,
            issue_brief=issue_brief,
        )

    def evaluate(self, context: IssueContext) -> AgentCycleResult:
        return self.run_cycle(context)

    def _build_reply_on_issue_tool(self):
        @tool
        def reply_on_issue(
            message: str,
            kind: Literal["clarify", "answer"],
            reason: str,
        ) -> str:
            """Reply in the issue thread to ask clarification or provide a direct answer."""
            tool_output = self._reply_tool(message, kind)
            status: RunStatus = "waiting_user" if kind == "clarify" else "answered"
            self._tool_calls.append(
                {
                    "status": status,
                    "tool_name": "reply_on_issue",
                    "tool_input": {
                        "message": message,
                        "kind": kind,
                        "reason": reason,
                    },
                    "reason": reason,
                    "issue_type": "question" if kind == "answer" else None,
                    "tool_output": tool_output,
                }
            )
            return "reply_on_issue executed"

        return reply_on_issue

    def _build_finish_triage_tool(self):
        @tool
        def finish_triage(
            issue_type: FinalIssueType,
            reason: str,
            missing_fields: list[str] | None = None,
            title: str | None = None,
            description: str | None = None,
            code_place: str | None = None,
            recreating: str | None = None,
            logs: str | None = None,
            solve_idea: str | None = None,
        ) -> str:
            """Finish triage and return final issue type: bug, feature, or question."""
            normalized_missing_fields = tuple(missing_fields or [])
            tool_output = self._build_finish_output(
                issue_type=issue_type,
                reason=reason,
                missing_fields=normalized_missing_fields,
            )
            issue_brief_payload = {
                "title": title,
                "description": description,
                "code_place": code_place,
                "recreating": recreating,
                "logs": logs,
                "solve_idea": solve_idea,
            }
            self._tool_calls.append(
                {
                    "status": "finished",
                    "tool_name": "finish_triage",
                    "tool_input": {
                        "issue_type": issue_type,
                        "reason": reason,
                        "missing_fields": missing_fields or [],
                        **issue_brief_payload,
                    },
                    "reason": reason,
                    "issue_type": issue_type,
                    "missing_fields": normalized_missing_fields,
                    "tool_output": tool_output,
                    "issue_brief_payload": issue_brief_payload,
                }
            )
            return "finish_triage executed"

        return finish_triage

    def _build_user_prompt(self, context: IssueContext) -> str:
        comments_text = "\n".join(context.comments) if context.comments else "(no comments)"
        labels_text = ", ".join(context.labels) if context.labels else "(no labels)"
        return USER_PROMPT_TEMPLATE.format(
            title=context.title,
            body=context.body,
            labels=labels_text,
            comments=comments_text,
            issue_type_hint=context.issue_type_hint or "none",
            clarification_round=context.clarification_round,
            max_clarification_rounds=context.max_clarification_rounds,
        )

    def _normalize_issue_type(self, issue_type_hint: IssueType | None) -> FinalIssueType:
        if issue_type_hint in {"bug", "feature", "question"}:
            return issue_type_hint
        return "question"

    def _build_requirements(
        self, issue_type: FinalIssueType | None, context: IssueContext
    ) -> dict[str, Any]:
        return {
            "issue_type": issue_type,
            "title": context.title.strip(),
            "body": context.body.strip(),
            "labels": list(context.labels),
            "comments_count": len(context.comments),
            "clarification_round": context.clarification_round,
        }

    def _build_issue_brief(
        self, context: IssueContext, tool_payload: dict[str, Any] | None
    ) -> IssueBrief:
        payload = tool_payload or {}
        title = self._clean_text(payload.get("title")) or self._fallback_title(context)
        description = self._clean_text(payload.get("description")) or self._fallback_description(
            context
        )
        return IssueBrief(
            title=title,
            description=description,
            code_place=self._clean_text(payload.get("code_place")),
            recreating=self._clean_text(payload.get("recreating")),
            logs=self._clean_text(payload.get("logs")),
            solve_idea=self._clean_text(payload.get("solve_idea")),
        )

    def _fallback_title(self, context: IssueContext) -> str:
        title = self._clean_text(context.title)
        if title is not None:
            return title
        return "(no title)"

    def _fallback_description(self, context: IssueContext) -> str:
        body = self._clean_text(context.body)
        if body is not None:
            return body
        if context.comments:
            comments = [item.strip() for item in context.comments if item.strip()]
            if comments:
                return "\n".join(comments)
        return "(no description)"

    def _clean_text(self, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        if not text:
            return None
        return text

    def _build_finish_output(
        self,
        *,
        issue_type: FinalIssueType,
        reason: str,
        missing_fields: tuple[str, ...],
    ) -> dict[str, Any]:
        return {
            "issue_type": issue_type,
            "reason": reason,
            "missing_fields": list(missing_fields),
        }
