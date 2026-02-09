FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY src /app/src
COPY tests /app/tests

ENV PYTHONPATH=/app

CMD ["python", "-m", "unittest", "tests/unit/test_github_client.py"]
