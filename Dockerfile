FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src
COPY datasets ./datasets

RUN uv pip install --system --no-cache .

ENTRYPOINT ["agent-eval-ops"]
CMD ["--help"]
