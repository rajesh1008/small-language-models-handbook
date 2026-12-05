# Template. The policy check will fail until BASE_DIGEST is a 64-hex digest recorded in the deployment note.
# Do not ship :latest. Do not leave REPLACE in a production deployment note.
ARG BASE_DIGEST=REPLACE_WITH_DEPLOYMENT_NOTE_DIGEST
FROM python:3.12-slim@sha256:${BASE_DIGEST}
WORKDIR /app
# Install from a pinned requirements hash in the deployment note, not from an unpinned pip latest.
COPY requirements.txt /app/requirements.txt
RUN python3 -m pip install --no-cache-dir -r /app/requirements.txt \
    && useradd -u 10001 -m fieldnote \
    && mkdir -p /app /models /var/empty \
    && chown -R fieldnote:fieldnote /app
USER fieldnote
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s --retries=3 CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health')"
# Weights and adapters live in a mounted volume, not in this layer, so a target change
# does not require rebuilding the world, and so the image is not a secret store.
CMD ["python3", "-m", "fieldnote.serve"]
