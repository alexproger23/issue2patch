import json
import unittest
from unittest.mock import patch

from src.integrations.github_client import GitHubClient


class _FakeResponse:
    def __init__(self, payload):
        self._payload = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class GitHubClientTests(unittest.TestCase):
    @patch("src.integrations.github_client.urlopen")
    def test_list_issues_reads_token_from_dotenv(self, mock_urlopen):
        headers: dict[str, str | None] = {}

        def _fake_urlopen(request, *args, **kwargs):
            headers["authorization"] = request.get_header("Authorization")
            return _FakeResponse([])

        mock_urlopen.side_effect = _fake_urlopen

        with patch("src.integrations.github_client.dotenv_values", return_value={"GITHUB_TOKEN": "ghp_test_123"}):
            client = GitHubClient("octocat", "Hello-World")
            client.list_issues()

        self.assertEqual(headers["authorization"], "Bearer ghp_test_123")

    @patch("src.integrations.github_client.urlopen")
    def test_list_issues_excludes_pull_requests_by_default(self, mock_urlopen):
        mock_urlopen.return_value = _FakeResponse(
            [
                {
                    "id": 1,
                    "number": 101,
                    "title": "Bug report",
                },
                {
                    "id": 2,
                    "number": 102,
                    "pull_request": {"url": "https://example/pull/102"},
                    "title": "PR title",
                },
            ]
        )

        client = GitHubClient("octocat", "Hello-World")
        result = client.list_issues()

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["number"], 101)

    @patch("src.integrations.github_client.urlopen")
    def test_list_issues_can_include_pull_requests(self, mock_urlopen):
        mock_urlopen.return_value = _FakeResponse(
            [
                {
                    "id": 2,
                    "number": 102,
                    "pull_request": {"url": "https://example/pull/102"},
                }
            ]
        )

        client = GitHubClient("octocat", "Hello-World")
        result = client.list_issues(include_pull_requests=True)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["number"], 102)

    @patch("src.integrations.github_client.urlopen")
    def test_list_issues_reads_all_pages(self, mock_urlopen):
        mock_urlopen.side_effect = [
            _FakeResponse([{"number": 1}]),
            _FakeResponse([{"number": 2}]),
            _FakeResponse([]),
        ]

        client = GitHubClient("octocat", "Hello-World")
        issues = client.list_issues(per_page=1)

        self.assertEqual([item["number"] for item in issues], [1, 2])
        self.assertEqual(mock_urlopen.call_count, 3)

    @patch("src.integrations.github_client.urlopen")
    def test_comment_on_issue_posts_comment_body(self, mock_urlopen):
        request_data: dict[str, object] = {}

        def _fake_urlopen(request, *args, **kwargs):
            request_data["method"] = request.get_method()
            request_data["url"] = request.full_url
            request_data["body"] = json.loads(request.data.decode("utf-8"))
            return _FakeResponse({"id": 999, "body": "Thanks"})

        mock_urlopen.side_effect = _fake_urlopen

        with patch("src.integrations.github_client.dotenv_values", return_value={"GITHUB_TOKEN": "ghp_test_123"}):
            client = GitHubClient("octocat", "Hello-World")
            response = client.comment_on_issue(42, "Thanks")

        self.assertEqual(request_data["method"], "POST")
        self.assertEqual(
            request_data["url"],
            "https://api.github.com/repos/octocat/Hello-World/issues/42/comments",
        )
        self.assertEqual(request_data["body"], {"body": "Thanks"})
        self.assertEqual(response["id"], 999)

    @patch("src.integrations.github_client.urlopen")
    def test_list_issue_comments_reads_all_pages(self, mock_urlopen):
        mock_urlopen.side_effect = [
            _FakeResponse([{"id": 11, "body": "first"}]),
            _FakeResponse([{"id": 12, "body": "second"}]),
            _FakeResponse([]),
        ]

        client = GitHubClient("octocat", "Hello-World")
        comments = client.list_issue_comments(42, per_page=1)

        self.assertEqual([item["id"] for item in comments], [11, 12])
        self.assertEqual(mock_urlopen.call_count, 3)

    def test_list_issue_comments_validates_arguments(self):
        client = GitHubClient("octocat", "Hello-World")

        with self.assertRaises(ValueError):
            client.list_issue_comments(0)
        with self.assertRaises(ValueError):
            client.list_issue_comments(1, per_page=0)


if __name__ == "__main__":
    unittest.main()
