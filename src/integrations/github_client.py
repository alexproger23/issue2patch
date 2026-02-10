from __future__ import annotations

import json
from typing import Any
from dotenv import dotenv_values
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class GitHubClient:
    def __init__(
        self,
        owner: str,
        repo: str,
        *,
        api_base_url: str = "https://api.github.com",
        timeout: float = 30.0,
    ) -> None:

        self.owner = owner
        self.repo = repo
        self.repository = f"{owner}/{repo}"
        self._api_base_url = api_base_url.rstrip("/")
        self._timeout = timeout
        self._token = dotenv_values(".env").get("GITHUB_TOKEN")

    @classmethod
    def from_repository(cls, repository: str, **kwargs: Any) -> "GitHubClient":
        owner, repo = repository.split("/", maxsplit=1)
        return cls(owner, repo, **kwargs)

    def list_issues(
        self,
        *,
        state: str = "open",
        per_page: int = 100,
        include_pull_requests: bool = False,
    ) -> list[dict[str, Any]]:
        if state not in {"open", "closed", "all"}:
            raise ValueError("state must be one of: open, closed, all")
        if per_page < 1 or per_page > 100:
            raise ValueError("per_page must be between 1 and 100")

        issues: list[dict[str, Any]] = []
        page = 1

        while True:
            response = self._request_json(
                "GET",
                f"/repos/{self.owner}/{self.repo}/issues",
                query={"state": state, "per_page": per_page, "page": page},
            )
            if not isinstance(response, list):
                raise RuntimeError("GitHub API returned unexpected payload for issues list")

            raw_count = len(response)
            if include_pull_requests:
                issues.extend(response)
            else:
                issues.extend(item for item in response if "pull_request" not in item)

            if raw_count < per_page:
                break
            page += 1

        return issues

    def comment_on_issue(self, issue_number: int, body: str) -> dict[str, Any]:
        if issue_number <= 0:
            raise ValueError("issue_number must be a positive integer")
        if not body or not body.strip():
            raise ValueError("body must not be empty")

        response = self._request_json(
            "POST",
            f"/repos/{self.owner}/{self.repo}/issues/{issue_number}/comments",
            payload={"body": body},
        )
        if not isinstance(response, dict):
            raise RuntimeError("GitHub API returned unexpected payload for issue comment")
        return response

    def list_issue_comments(
        self,
        issue_number: int,
        *,
        per_page: int = 100,
    ) -> list[dict[str, Any]]:
        if issue_number <= 0:
            raise ValueError("issue_number must be a positive integer")
        if per_page < 1 or per_page > 100:
            raise ValueError("per_page must be between 1 and 100")

        comments: list[dict[str, Any]] = []
        page = 1
        while True:
            response = self._request_json(
                "GET",
                f"/repos/{self.owner}/{self.repo}/issues/{issue_number}/comments",
                query={"per_page": per_page, "page": page},
            )
            if not isinstance(response, list):
                raise RuntimeError(
                    "GitHub API returned unexpected payload for issue comments list"
                )

            comments.extend(item for item in response if isinstance(item, dict))
            if len(response) < per_page:
                break
            page += 1

        return comments

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> Any:

        url = f"{self._api_base_url}{path}"
        if query:
            url = f"{url}?{urlencode(query)}"

        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "issue2patch-github-client",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        request = Request(url=url, data=data, headers=headers, method=method)

        try:
            with urlopen(request, timeout=self._timeout) as response:
                raw = response.read().decode("utf-8")
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"GitHub API request failed with status {error.code}: {detail}"
            ) from error
        except URLError as error:
            raise RuntimeError(f"GitHub API request failed: {error.reason}") from error

        if not raw:
            return None

        try:
            return json.loads(raw)
        except json.JSONDecodeError as error:
            raise RuntimeError("GitHub API returned invalid JSON") from error
