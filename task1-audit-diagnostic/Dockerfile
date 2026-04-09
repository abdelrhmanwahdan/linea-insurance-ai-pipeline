FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
RUN pip install --no-cache-dir -e ".[dev]"

COPY . .

# Default: run tests
CMD ["pytest", "tests/", "-v"]

# To run the dashboard:
#   docker run -p 8501:8501 audit-diagnostic streamlit run src/dashboard/audit_dashboard.py --server.address=0.0.0.0
#
# To run the main entry point:
#   docker run audit-diagnostic python -m src.main --rag-mismatch --export-anonymized
