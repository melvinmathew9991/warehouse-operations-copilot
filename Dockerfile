FROM python:3.12-slim
# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock
COPY pyproject.toml README.md ./
COPY src src
RUN pip install --no-cache-dir --no-deps . \
 && useradd --create-home --uid 1000 app && mkdir /state && chown app /state
USER app
# made-up orders for the public demo, so that a small host does not make them at every start
RUN warehouse-copilot fixture /home/app/demo-data --orders 12000
ENV WAREHOUSE_STORE=/state/warehouse_web.sqlite WAREHOUSE_DEMO_DATA=/home/app/demo-data PYTHONUNBUFFERED=1
VOLUME /state
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8000/health', timeout=4)"]
ENTRYPOINT ["warehouse-copilot"]
CMD ["web", "--demo", "--host", "0.0.0.0", "--log", "-"]
