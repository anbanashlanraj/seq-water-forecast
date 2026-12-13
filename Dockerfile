FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY site ./site
COPY data ./data
COPY tests ./tests
RUN pip install --no-cache-dir -e ".[dev]"

# Runs the full pipeline and writes results.json and index.html to /app/docs
CMD ["python", "-m", "seqwater_forecast", "--out-dir", "docs"]
