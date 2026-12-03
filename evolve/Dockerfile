# lic-evolve: controllers, discovery, learning pipeline, reconciler. Build context = repo root.
FROM python:3.12-slim
WORKDIR /app
COPY evolve/requirements.txt /tmp/req.txt
RUN pip install --no-cache-dir -r /tmp/req.txt
COPY router/ /app/router/
COPY loadgen/ /app/loadgen/
COPY evolve/ /app/evolve/
COPY deploy/desired_state/ /app/deploy/desired_state/
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "-m"]
CMD ["evolve.pipeline", "--help"]
