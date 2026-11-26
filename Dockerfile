FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY . /app

RUN make clean && make

RUN pip3 install --no-cache-dir fastapi uvicorn httpx requests numpy

EXPOSE 8000
CMD ["python3", "gateway_server.py"]
