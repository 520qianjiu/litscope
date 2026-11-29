FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

# Dependencies first so a code change does not invalidate the wheel layer.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Caches live on a volume when one is mounted; without a volume they are simply
# rebuilt on each container start, which is the pre-existing behaviour.
ENV LITSCOPE_INDEX_CACHE=/data/index \
    LITSCOPE_FULLTEXT_CACHE=/data/fulltext
RUN mkdir -p /data/index /data/fulltext && useradd --create-home --uid 10001 litscope \
    && chown -R litscope:litscope /data /app
USER litscope

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT','8000') + '/api/health', timeout=4)"

CMD ["python", "scripts/serve.py"]
