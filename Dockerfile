FROM python:3.12-slim
LABEL authors="User"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    tensorflow \
    pydantic \
    numpy \
    pandas \
    matplotlib \
    pyyaml \
    pillow \
    jupyterlab

COPY . /app

EXPOSE 8888

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]
