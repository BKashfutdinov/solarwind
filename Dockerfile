# Solarwind web service: FastAPI + uvicorn on 0.0.0.0:8003.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8003

# Non-root runtime user.
RUN groupadd --system app && useradd --system --create-home --home-dir /home/app -g app app

WORKDIR /app

# Install dependencies: package metadata + source.
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir -e ".[web,parquet]"

# Drop privileges for the runtime process.
USER app

EXPOSE 8003

HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8003/health', timeout=3)"

CMD ["uvicorn", "solarwind.interfaces.web.app:app", "--host", "0.0.0.0", "--port", "8003"]
