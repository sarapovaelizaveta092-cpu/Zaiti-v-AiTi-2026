# Hybrid diagnostics service. Build once with internet, then move offline:
#   docker build -t hybrid-diag:1.0 .
#   docker save hybrid-diag:1.0 -o hybrid-diag-1.0.tar     (copy to plant PC)
#   docker load -i hybrid-diag-1.0.tar
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TZ=Europe/Moscow
WORKDIR /app
COPY requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt
COPY service service
COPY simulator simulator
COPY config config
COPY models models
COPY data data
RUN useradd --system --uid 10001 hybrid && mkdir -p journal && chown hybrid journal
USER hybrid
EXPOSE 4841 8080
HEALTHCHECK --interval=60s --timeout=5s --retries=3 CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=4).status == 200 else 1)"
CMD ["python", "-m", "service.app", "--config", "config/docker.yaml"]
