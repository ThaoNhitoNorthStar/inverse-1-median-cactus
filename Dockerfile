FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /opt/thesis01
COPY requirements.txt ./requirements.txt
RUN python -m pip install --upgrade pip && python -m pip install -r requirements.txt
COPY src ./src
COPY tests ./tests
COPY validation ./validation
COPY docs ./docs
ENV PYTHONPATH=/opt/thesis01/src
CMD ["python", "-m", "pytest", "-q", "tests"]
