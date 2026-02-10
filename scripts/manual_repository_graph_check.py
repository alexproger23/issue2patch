from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running the script directly from repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipelines.repository_graph import RepositoryGraph


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manual check for RepositoryGraph on a real repository."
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
        "--poll-interval",
        type=float,
        default=None,
        help="If set, run monitor_forever() with this interval in seconds.",
    )
    return parser


def _print_result(result) -> None:
    cycle = result.cycle_result
    print(
        f"- #{result.issue_number} {result.issue_title!r}: "
        f"status={cycle.status}, tool={cycle.tool_name}, issue_type={cycle.issue_type}"
    )


def main() -> int:
    args = build_parser().parse_args()
    try:
        workflow = RepositoryGraph(repository=args.repository)
    except Exception as error:  # pragma: no cover - manual script
        print(f"Failed to initialize graph: {error}", file=sys.stderr)
        return 1

    if args.poll_interval is not None:
        print(
            f"Repository: {args.repository}. Running monitor_forever() every {args.poll_interval} sec"
        )
        try:
            workflow.monitor_forever(
                poll_interval_seconds=args.poll_interval,
                state=args.state,
                per_page=args.per_page,
                on_result=_print_result,
            )
        except KeyboardInterrupt:
            print("Stopped by user.")
        return 0

    try:
        results = workflow.monitor_once(state=args.state, per_page=args.per_page)
    except Exception as error:  # pragma: no cover - manual script
        print(f"Failed to run graph monitor: {error}", file=sys.stderr)
        return 1

    print(f"Repository: {args.repository}")
    print(f"Graph runs: {len(results)}")
    for item in results:
        _print_result(item)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
