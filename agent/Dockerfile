FROM python:3.12-slim
 
WORKDIR /app
 
COPY requirements.txt .
 
RUN pip install --no-cache-dir -r requirements.txt
 
COPY app.py .
COPY agent_graph.py .
 
EXPOSE 8080
 
# Run as an unprivileged system user
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid 10001 \
    --no-create-home --home-dir /nonexistent \
    --shell /usr/sbin/nologin app
 
USER 10001:10001
 
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]