from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running the script directly from repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.integrations.github_client import GitHubClient


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manual real GitHub API check for GitHubClient."
    )
    parser.add_argument(
        "repository",
        help="Repository in format owner/repo, for example: octocat/Hello-World",
    )
    parser.add_argument(
        "--state",
        choices=["open", "closed", "all"],
        default="open",
        help="Issue state filter.",
    )
    parser.add_argument(
        "--per-page",
        type=int,
        default=30,
        help="GitHub page size (1..100).",
    )
    parser.add_argument(
        "--include-pull-requests",
        action="store_true",
        help="Include pull requests in list response.",
    )
    parser.add_argument(
        "--show",
        type=int,
        default=5,
        help="How many issues to print from the result.",
    )
    parser.add_argument(
        "--comment-issue",
        type=int,
        default=None,
        help="Issue number to comment on.",
    )
    parser.add_argument(
        "--comment-body",
        type=str,
        default=None,
        help="Comment text to post.",
    )
    parser.add_argument(
        "--allow-comment",
        action="store_true",
        help="Required safety flag for posting comment.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    client = GitHubClient.from_repository(args.repository)

    try:
        issues = client.list_issues(
            state=args.state,
            per_page=args.per_page,
            include_pull_requests=args.include_pull_requests,
        )
    except Exception as error:  # pragma: no cover - manual script
        print(f"Failed to list issues: {error}", file=sys.stderr)
        return 1

    print(f"Repository: {args.repository}")
    print(f"Total issues fetched: {len(issues)}")
    for issue in issues[: max(args.show, 0)]:
        number = issue.get("number")
        title = issue.get("title")
        issue_type = "PR" if "pull_request" in issue else "ISSUE"
        print(f"- [{issue_type}] #{number}: {title}")

    wants_comment = args.comment_issue is not None or args.comment_body is not None
    if not wants_comment:
        return 0

    if args.comment_issue is None or not args.comment_body:
        print(
            "Both --comment-issue and --comment-body are required for comment posting.",
            file=sys.stderr,
        )
        return 2

    if not args.allow_comment:
        print(
            "Comment posting skipped. Add --allow-comment to execute POST request.",
            file=sys.stderr,
        )
        return 3

    try:
        comment = client.comment_on_issue(args.comment_issue, args.comment_body)
    except Exception as error:  # pragma: no cover - manual script
        print(f"Failed to post comment: {error}", file=sys.stderr)
        return 1

    print("Comment posted successfully.")
    print(f"Comment id: {comment.get('id')}")
    print(f"Comment url: {comment.get('html_url')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
