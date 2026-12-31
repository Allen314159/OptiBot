FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN useradd --create-home --shell /bin/sh appuser

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .
COPY src ./src
COPY scripts ./scripts

RUN mkdir -p /app/articles /app/data && chown -R appuser:appuser /app

USER appuser

ENTRYPOINT ["python"]
CMD ["main.py"]
