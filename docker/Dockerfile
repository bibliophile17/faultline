FROM python:3.12-slim
RUN pip install --no-cache-dir "pydantic>=2.7,<3"
COPY src/faultline /opt/faultline/faultline
ENV PYTHONPATH=/opt/faultline PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER 65534:65534
