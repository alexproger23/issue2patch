import unittest

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from src.pipelines.repository_graph import RepositoryGraph


class _ToolFriendlyFakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class _FakeGitHubClient:
    def __init__(self, issues, comments_by_issue=None):
        self._issues = issues
        self._comments_by_issue = comments_by_issue or {}
        self.comment_calls: list[tuple[int, str]] = []

    def list_issues(self, *, state: str = "open", per_page: int = 100, include_pull_requests: bool = False):
        return list(self._issues)

    def comment_on_issue(self, issue_number: int, body: str):
        self.comment_calls.append((issue_number, body))
        return {"id": 5001, "body": body}

    def list_issue_comments(self, issue_number: int, *, per_page: int = 100):
        return list(self._comments_by_issue.get(issue_number, []))


class _FakeLLMClient:
    def __init__(self, model):
        self._model = model

    def build_chat_model(self):
        return self._model


class RepositoryGraphTests(unittest.TestCase):
    def test_monitor_once_runs_graph_for_new_issue(self):
        model = _ToolFriendlyFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "finish_triage",
                            "args": {
                                "issue_type": "feature",
                                "reason": "Enough info for triage",
                                "missing_fields": [],
                            },
                            "id": "call-graph-1",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )
        client = _FakeGitHubClient(
            issues=[
                {
                    "number": 77,
                    "title": "Feature: add graph monitor",
                    "body": "Need graph for issue monitoring",
                    "labels": [{"name": "enhancement"}],
                }
            ]
        )

        workflow = RepositoryGraph(
            repository="octocat/Hello-World",
            llm_client=_FakeLLMClient(model),
            github_client=client,
        )

        first_run = workflow.monitor_once()
        second_run = workflow.monitor_once()

        self.assertEqual(len(first_run), 1)
        self.assertEqual(len(second_run), 0)
        self.assertEqual(first_run[0].issue_number, 77)
        self.assertEqual(first_run[0].cycle_result.status, "finished")
        self.assertEqual(first_run[0].cycle_result.issue_type, "feature")
        self.assertIsNone(first_run[0].bug_brief)

    def test_monitor_once_calls_comment_on_clarify(self):
        model = _ToolFriendlyFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "reply_on_issue",
                            "args": {
                                "message": "Please share reproduction steps.",
                                "kind": "clarify",
                                "reason": "Need reproducible steps",
                            },
                            "id": "call-graph-2",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )
        client = _FakeGitHubClient(
            issues=[
                {
                    "number": 42,
                    "title": "Bug: crash on startup",
                    "body": "App crashes",
                    "labels": [{"name": "bug"}],
                }
            ]
        )

        workflow = RepositoryGraph(
            repository="octocat/Hello-World",
            llm_client=_FakeLLMClient(model),
            github_client=client,
        )

        runs = workflow.monitor_once()

        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].cycle_result.status, "waiting_user")
        self.assertEqual(len(client.comment_calls), 1)
        self.assertEqual(client.comment_calls[0][0], 42)
        self.assertIn("reproduction", client.comment_calls[0][1])
        self.assertIn("[issue2patch][LLM][clarify]", client.comment_calls[0][1])

    def test_init_without_model_uses_llm_client(self):
        model = _ToolFriendlyFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "finish_triage",
                            "args": {
                                "issue_type": "question",
                                "reason": "Handled by llm_client-provided model",
                                "missing_fields": [],
                            },
                            "id": "call-graph-llm-client",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )
        client = _FakeGitHubClient(
            issues=[
                {
                    "number": 88,
                    "title": "Question issue",
                    "body": "Need details",
                    "labels": [{"name": "question"}],
                }
            ]
        )
        llm_client = _FakeLLMClient(model)
        workflow = RepositoryGraph(
            repository="octocat/Hello-World",
            github_client=client,
            llm_client=llm_client,
        )

        runs = workflow.monitor_once()

        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].issue_number, 88)
        self.assertEqual(runs[0].cycle_result.status, "finished")

    def test_run_issue_requires_positive_issue_number(self):
        model = _ToolFriendlyFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "finish_triage",
                            "args": {
                                "issue_type": "question",
                                "reason": "No issue number",
                                "missing_fields": [],
                            },
                            "id": "call-graph-3",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )
        client = _FakeGitHubClient(issues=[])
        workflow = RepositoryGraph(
            repository="octocat/Hello-World",
            llm_client=_FakeLLMClient(model),
            github_client=client,
        )

        with self.assertRaises(ValueError):
            workflow.run_issue({"title": "Broken payload", "body": "No number"})

    def test_run_issue_builds_bug_brief_for_finished_bug(self):
        model = _ToolFriendlyFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "finish_triage",
                            "args": {
                                "issue_type": "bug",
                                "reason": "Reproduction details are sufficient",
                                "missing_fields": [],
                                "title": "Bug: app fails to boot",
                                "description": "App crashes with ValueError on startup.",
                                "code_place": "src/main.py:47",
                                "recreating": "1. Run app 2. Observe crash",
                                "logs": "ValueError: invalid literal",
                                "solve_idea": "Guard empty input before parsing",
                            },
                            "id": "call-graph-bug-brief",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )
        client = _FakeGitHubClient(
            issues=[
                {
                    "number": 105,
                    "title": "Bug: app fails to boot",
                    "body": "App crashes with ValueError on startup.\n\nTraceback attached.",
                    "labels": [{"name": "bug"}, {"name": "backend"}],
                }
            ]
        )
        workflow = RepositoryGraph(
            repository="octocat/Hello-World",
            llm_client=_FakeLLMClient(model),
            github_client=client,
        )

        result = workflow.monitor_once()[0]

        self.assertIsNotNone(result.bug_brief)
        self.assertEqual(result.bug_brief.schema_version, "bug-brief-v1")
        self.assertEqual(result.bug_brief.issue_number, 105)
        self.assertEqual(result.bug_brief.title, "Bug: app fails to boot")
        self.assertEqual(result.bug_brief.description, "App crashes with ValueError on startup.")
        self.assertEqual(result.bug_brief.code_place, "src/main.py:47")
        self.assertEqual(result.bug_brief.logs, "ValueError: invalid literal")
        self.assertTrue(result.bug_brief.ready_for_patch)

    def test_builds_context_with_comment_history_and_agent_reply_count(self):
        model = _ToolFriendlyFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "finish_triage",
                            "args": {
                                "issue_type": "bug",
                                "reason": "Enough context from thread",
                                "missing_fields": [],
                                "title": "Bug: first run fails",
                                "description": "Fails on first startup",
                            },
                            "id": "call-graph-context-history",
                            "type": "tool_call",
                        }
                    ],
                )
            ]
        )
        client = _FakeGitHubClient(
            issues=[
                {
                    "number": 203,
                    "title": "Bug: first run fails",
                    "body": "Crash on startup",
                    "labels": [{"name": "bug"}],
                }
            ],
            comments_by_issue={
                203: [
                    {"body": "User says it fails on fresh install"},
                    {"body": "[issue2patch][LLM][clarify]\n\nCan you share logs?"},
                    {"body": "Logs: ValueError in parser"},
                ]
            },
        )
        workflow = RepositoryGraph(
            repository="octocat/Hello-World",
            llm_client=_FakeLLMClient(model),
            github_client=client,
        )

        run = workflow.monitor_once()[0]

        self.assertEqual(run.cycle_result.ready_requirements["comments_count"], 3)
        self.assertEqual(run.cycle_result.ready_requirements["clarification_round"], 1)


if __name__ == "__main__":
    unittest.main()
