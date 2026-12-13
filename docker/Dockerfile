# EDDIE with the PyCaret engine (PyCaret 3.3 requires Python <= 3.11)
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# one resolve so pip picks versions compatible with PyCaret's pins (pandas<2.2, numpy<1.27, ...);
# pyarrow>=20 needs numpy 2; scikit-plot (PyCaret dep) needs six
RUN pip install --no-cache-dir "pycaret==3.3.2" "pyarrow<20" six -e ".[kedro,dev]"

COPY app.py ./
COPY .streamlit ./.streamlit
COPY site ./site
COPY docs/img ./docs/img
COPY examples ./examples
COPY tests ./tests

ENV EDDIE_HOME=/data \
    OLLAMA_HOST=http://host.docker.internal:11434 \
    PYTHONUNBUFFERED=1
VOLUME ["/data"]
EXPOSE 8500 8501 8765

HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
# landing / docs site on :8500 and the app on :8501
CMD ["python", "-m", "eddie.launch", "--host", "0.0.0.0", "--no-browser"]
