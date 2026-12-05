FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends git curl && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt
RUN pip install "pathspec<1.0" "sqlalchemy<2.1"

COPY . /app

RUN mkdir -p /data /evidence /models /mlflow /app/data && \
    ( [ -f /app/data/nvda.csv ] || dvc pull || cp -f /app/dvc_store/files/md5/42/b763422347afac23e5491c4f9b03a7 /app/data/nvda.csv ) && \
    cp -f /app/data/nvda.csv /data/nvda.csv

EXPOSE 8000

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
