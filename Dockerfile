FROM python:3.12-slim
WORKDIR /app
RUN useradd --system --uid 10001 appuser
COPY pyproject.toml README.md ./
COPY src src
COPY knowledge knowledge
RUN pip install --no-cache-dir .
USER appuser
EXPOSE 8000
CMD ["uvicorn", "runbook_copilot.api:app", "--host", "0.0.0.0", "--port", "8000"]
