FROM python:3.12-slim
COPY docker/constraints.txt /tmp/constraints.txt
# Binary wheels only: python:3.12-slim has no compiler, and a missing wheel should fail
# here with "No matching distribution found for <exact pin>" instead of a resolver error.
RUN pip install --no-cache-dir --only-binary=:all: -c /tmp/constraints.txt "pydantic>=2.7,<3" \
    && python -c "import pydantic, pydantic_core; print('pydantic', pydantic.VERSION, pydantic_core.__version__)"
COPY src/faultline /opt/faultline/faultline
ENV PYTHONPATH=/opt/faultline PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER 65534:65534
