FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV ROUTER_HOST=0.0.0.0
ENV ROUTER_PORT=8000
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY . /app

RUN make clean && make

RUN pip3 install --no-cache-dir "fastapi>=0.110,<1" "uvicorn>=0.27,<1" "httpx>=0.27,<1"

EXPOSE 8000
CMD ["python3", "gateway_server.py"]
