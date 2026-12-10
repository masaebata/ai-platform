FROM python:3.12-slim
 
WORKDIR /app
 
COPY requirements.txt .
 
RUN pip install --no-cache-dir -r requirements.txt
 
COPY common.py .
COPY ingest.py .
COPY crawler.py .
COPY server.py .
COPY urls.txt .
COPY seeds.txt .
 
# Run as an unprivileged system user
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid 10001 \
    --no-create-home --home-dir /nonexistent \
    --shell /usr/sbin/nologin app \
 && mkdir -p /models/huggingface /state \
 && chown 10001:10001 /models/huggingface /state \
 && chmod 0750 /models/huggingface /state
 
ENV HF_HOME=/models/huggingface
 
USER 10001:10001
 
CMD ["python", "server.py"]