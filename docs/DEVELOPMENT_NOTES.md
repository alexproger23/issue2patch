# Development Notes

## Текущее состояние

- Основная логика: `src/integrations/github_client.py`.
- Клиент привязан к одному репозиторию (`owner/repo`).
- Токен читается из `.env` через `python-dotenv` (`GITHUB_TOKEN`).
- Реализованы:
  - `list_issues(...)` с пагинацией.
  - `comment_on_issue(...)` для ответа в issue.

## Что важно не сломать

- В `list_issues` по умолчанию PR должны отфильтровываться.
- Пагинация должна идти до пустой/неполной страницы.
- Для `comment_on_issue` обязательны:
  - `issue_number > 0`
  - непустой `body`
- Авторизационный заголовок должен ставиться только если токен найден.

## Тесты

- Unit: `tests/unit/test_github_client.py`.
- Интеграционный ручной чек: `tests/integration/manual_github_client_check.py`.
- Запуск unit:
  - `python -m unittest tests/unit/test_github_client.py`

## Docker

- Compose: `docker-compose.yml`
- Dockerfile для тестов: `tests/Dockerfile`
- Запуск:
  - `docker compose up --build tests`
