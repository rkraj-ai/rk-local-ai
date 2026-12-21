FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY server_cloud.py dashboard.html ./
RUN mkdir -p media && chmod -R 777 /app
ENV PORT=10000
EXPOSE 10000
CMD ["sh", "-c", "uvicorn server_cloud:app --host 0.0.0.0 --port ${PORT:-10000}"]
