import unittest

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from src.agents.clarify_or_answer_agent import ClarifyOrAnswerAgent, IssueContext


class _ToolFriendlyFakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class ClarifyOrAnswerAgentTests(unittest.TestCase):
    def test_calls_reply_tool_with_clarification(self):
        reply_calls: list[tuple[str, str]] = []

        model = _ToolFriendlyFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "reply_on_issue",
                            "args": {
                                "message": "Please share exact reproduction steps.",
                                "kind": "clarify",
                                "reason": "Missing reproduction details",
                            },
                            "id": "call-1",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )

        def _reply_tool(message: str, kind: str):
            reply_calls.append((message, kind))
            return {"comment_id": 101}

        agent = ClarifyOrAnswerAgent(
            model=model,
            reply_tool=_reply_tool,
        )
        context = IssueContext(
            title="Bug: app fails",
            body="Crash.",
            clarification_round=0,
            max_clarification_rounds=2,
        )

        result = agent.run_cycle(context)

        self.assertEqual(result.status, "waiting_user")
        self.assertEqual(result.tool_name, "reply_on_issue")
        self.assertEqual(len(reply_calls), 1)
        self.assertEqual(reply_calls[0][1], "clarify")
        self.assertIsNotNone(result.issue_brief)
        self.assertEqual(result.issue_brief.title, "Bug: app fails")
        self.assertEqual(result.issue_brief.description, "Crash.")

    def test_calls_reply_tool_with_answer(self):
        reply_calls: list[tuple[str, str]] = []

        model = _ToolFriendlyFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "reply_on_issue",
                            "args": {
                                "message": "Pagination stops when page length is below per_page.",
                                "kind": "answer",
                                "reason": "Sufficient context for direct answer",
                            },
                            "id": "call-2",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )

        def _reply_tool(message: str, kind: str):
            reply_calls.append((message, kind))
            return {"comment_id": 202}

        agent = ClarifyOrAnswerAgent(
            model=model,
            reply_tool=_reply_tool,
        )
        context = IssueContext(
            title="How does pagination work?",
            body="How does list_issues pagination work in github_client.py?",
            clarification_round=0,
            max_clarification_rounds=2,
        )

        result = agent.run_cycle(context)

        self.assertEqual(result.status, "answered")
        self.assertEqual(result.tool_name, "reply_on_issue")
        self.assertEqual(len(reply_calls), 1)
        self.assertEqual(reply_calls[0][1], "answer")

    def test_calls_finish_tool(self):
        reply_calls: list[tuple[str, str]] = []

        model = _ToolFriendlyFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "finish_triage",
                            "args": {
                                "issue_type": "feature",
                                "reason": "Enough information to proceed",
                                "missing_fields": [],
                                "title": "Feature: add label filter",
                                "description": "Need label filtering in issue list.",
                                "solve_idea": "Add labels parameter to list_issues API.",
                            },
                            "id": "call-3",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )

        def _reply_tool(message: str, kind: str):
            reply_calls.append((message, kind))
            return {"comment_id": 303}

        agent = ClarifyOrAnswerAgent(
            model=model,
            reply_tool=_reply_tool,
        )
        context = IssueContext(
            title="Feature: add label filter",
            body="Goal and acceptance criteria are provided in issue body.",
            clarification_round=0,
            max_clarification_rounds=2,
        )

        result = agent.run_cycle(context)

        self.assertEqual(result.status, "finished")
        self.assertEqual(result.tool_name, "finish_triage")
        self.assertEqual(result.issue_type, "feature")
        self.assertEqual(len(reply_calls), 0)
        self.assertEqual(result.tool_output["issue_type"], "feature")
        self.assertEqual(result.tool_output["reason"], "Enough information to proceed")
        self.assertIsNotNone(result.issue_brief)
        self.assertEqual(result.issue_brief.solve_idea, "Add labels parameter to list_issues API.")

    def test_max_rounds_forces_finish_without_model_call(self):
        reply_calls: list[tuple[str, str]] = []

        model = _ToolFriendlyFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "reply_on_issue",
                            "args": {
                                "message": "Need more details",
                                "kind": "clarify",
                                "reason": "Missing details",
                            },
                            "id": "call-4",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )

        def _reply_tool(message: str, kind: str):
            reply_calls.append((message, kind))
            return {"comment_id": 404}

        agent = ClarifyOrAnswerAgent(
            model=model,
            reply_tool=_reply_tool,
        )
        context = IssueContext(
            title="Bug: client fails",
            body="Still failing.",
            issue_type_hint="bug",
            clarification_round=2,
            max_clarification_rounds=2,
        )

        result = agent.run_cycle(context)

        self.assertEqual(result.status, "finished")
        self.assertEqual(result.tool_name, "finish_triage")
        self.assertEqual(result.issue_type, "bug")
        self.assertEqual(len(reply_calls), 0)
        self.assertEqual(result.tool_output["issue_type"], "bug")
        self.assertEqual(result.tool_output["reason"], "Max clarification rounds reached")
        self.assertIsNotNone(result.issue_brief)
        self.assertEqual(result.issue_brief.title, "Bug: client fails")

    def test_as_dict_is_serializable(self):
        model = _ToolFriendlyFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "finish_triage",
                            "args": {
                                "issue_type": "question",
                                "reason": "No code change needed",
                                "missing_fields": [],
                            },
                            "id": "call-5",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )

        agent = ClarifyOrAnswerAgent(
            model=model,
            reply_tool=lambda message, kind: None,
        )
        context = IssueContext(
            title="Question about code usage",
            body="How should this method be used?",
        )

        payload = agent.run_cycle(context).as_dict()

        self.assertIn("status", payload)
        self.assertIn("tool_name", payload)
        self.assertIn("tool_input", payload)
        self.assertIn("ready_requirements", payload)
        self.assertIn("issue_brief", payload)


if __name__ == "__main__":
    unittest.main()
