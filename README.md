# issue2patch

Minimal GitHub issues client.

## What is implemented

- `src/integrations/github_client.py`
  - binds to one repository (`owner/repo`)
  - reads token from `.env` (`GITHUB_TOKEN`)
  - reads all issues with pagination
  - can post comments to an issue

## Environment

Create `.env` in project root:

```env
GITHUB_TOKEN=ghp_your_token_here
```

## Run tests locally

```powershell
python -m unittest tests/unit/test_github_client.py
```

## Run tests with Docker Compose

```powershell
docker compose up --build tests
```

Test image Dockerfile is located at `tests/Dockerfile`.

## Manual real GitHub check

List issues from real repository:

```powershell
python tests/integration/manual_github_client_check.py octocat/Hello-World --state open --show 5
```

Post a real comment (explicit safety flag required):

```powershell
python tests/integration/manual_github_client_check.py octocat/Hello-World --comment-issue 1 --comment-body "Smoke test comment" --allow-comment
```
