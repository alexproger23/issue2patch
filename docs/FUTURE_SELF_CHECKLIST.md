# Future Self Checklist

## Перед изменениями

- Убедись, что `.env` не попадет в git.
- Проверь, что `GITHUB_TOKEN` задан в `.env`.
- Подтверди целевой репозиторий (`owner/repo`) перед реальными POST-запросами.

## После изменений

- Прогоняй:
  - `python -m unittest tests/unit/test_github_client.py`
- Для живой проверки API:
  - `python tests/integration/manual_github_client_check.py owner/repo --show 5`

## Безопасность

- Не запускай комментарии в прод-репах без явного подтверждения.
- Для ручной публикации комментария используй защитный флаг:
  - `--allow-comment`

## Если нужно расширять клиент

- Добавляй новые методы через общий `_request_json`.
- Держи валидацию аргументов в публичных методах.
- В unit-тестах мокай сеть (`urlopen`) и `dotenv_values`.
