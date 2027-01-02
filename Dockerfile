FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Dependencies first, so editing the code does not reinstall them.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
# Editable, so the code keeps its place next to eval/ (paths are resolved from the source tree).
RUN pip install -e ".[postgres]"

COPY app.py ./
COPY eval ./eval
COPY docker ./docker

# Run as an unprivileged user. The only place it writes is feedback/ (the thumbs up/down ratings),
# which docker-compose.yml keeps on a named volume.
RUN useradd --create-home --uid 10001 chatdb && mkdir -p /app/feedback && chown chatdb /app/feedback
USER chatdb

EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=6 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
