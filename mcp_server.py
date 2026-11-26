import os
import json
import struct
import subprocess
import urllib.request
from typing import List, Optional
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("tensor-flux-router")

GATEWAY_URL = os.getenv("TENSOR_FLUX_GATEWAY", "http://127.0.0.1:8000")
ROUTER_TOKEN = os.getenv("ROUTER_CLIENT_TOKEN", "dev-client-token")


@mcp.tool()
def find_cheapest_gpu(
    gpu_name: str = "RTX 5090",
    max_usd_hour: float = 1.20
) -> str:
    """
    Quét thị trường Vast.ai theo thời gian thực để tìm nút GPU Spot rẻ nhất
    bằng VAST_API_KEY cấu hình trong môi trường.
    """
    api_key = os.getenv("VAST_API_KEY", "")
    if not api_key:
        return json.dumps({"error": "Thiếu VAST_API_KEY trong mcp_config.json"})

    env = os.environ.copy()
    env["VAST_API_KEY"] = api_key
    env["SPOT_GPU_NAME"] = gpu_name
    env["SPOT_MAX_USD_HOUR"] = str(max_usd_hour)

    result = subprocess.run(
        ["python3", "spot_orchestrator.py", "--offers"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30
    )
    if result.returncode != 0:
        return json.dumps({"error": result.stderr.strip() or "Failed to query Vast.ai"})
    return result.stdout.strip()


@mcp.tool()
def deploy_spot_worker(
    docker_image: str,
    gpu_name: str = "RTX 5090",
    max_usd_hour: float = 1.20
) -> str:
    """
    Khởi chạy bộ điều phối GPU Spot chạy nền trên Vast.ai để tự động thuê/xả máy.
    """
    api_key = os.getenv("VAST_API_KEY", "")
    admin_token = os.getenv("ROUTER_ADMIN_TOKEN", "")
    if not api_key or not admin_token:
        return json.dumps({
            "error": "Thiếu VAST_API_KEY hoặc ROUTER_ADMIN_TOKEN trong mcp_config.json"
        })

    env = os.environ.copy()
    env["VAST_API_KEY"] = api_key
    env["ROUTER_ADMIN_TOKEN"] = admin_token
    env["SPOT_GPU_NAME"] = gpu_name
    env["SPOT_MAX_USD_HOUR"] = str(max_usd_hour)
    env["SPOT_IMAGE"] = docker_image

    log_file = open("spot_orchestrator.log", "a")
    proc = subprocess.Popen(
        ["python3", "spot_orchestrator.py", "--apply"],
        env=env,
        stdout=log_file,
        stderr=log_file,
        start_new_session=True
    )
    return json.dumps({
        "status": "started",
        "pid": proc.pid,
        "log": "spot_orchestrator.log",
        "gpu_name": gpu_name,
        "max_usd_hour": max_usd_hour
    })


@mcp.tool()
def route_tensor_batch(
    flat_values: List[float],
    batch_size: int,
    dim: int,
    gateway_url: Optional[str] = None,
    client_token: Optional[str] = None
) -> str:
    """
    Đóng gói mảng số thực thành giao thức nhị phân zero-overhead và đẩy qua lõi
    C++/CUDA libtensor_router.so để định tuyến siêu tốc.
    """
    if len(flat_values) != batch_size * dim:
        return json.dumps({
            "error": f"Kích thước không khớp: nhận {len(flat_values)} phần tử, cần {batch_size * dim}"
        })

    binary_payload = struct.pack(f"<{len(flat_values)}f", *flat_values)
    target_url = f"{(gateway_url or GATEWAY_URL).rstrip('/')}/v1/compute/route"

    req = urllib.request.Request(
        target_url,
        data=binary_payload,
        method="POST",
        headers={
            "Content-Type": "application/octet-stream",
            "Authorization": f"Bearer {client_token or ROUTER_TOKEN}",
            "X-Tensor-Batch": str(batch_size),
            "X-Tensor-Dim": str(dim),
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw_out = resp.read()
            expected_bytes = 8 * batch_size + 4 * dim
            if len(raw_out) != expected_bytes:
                return json.dumps({
                    "error": f"Độ dài phản hồi sai: nhận {len(raw_out)} bytes, cần {expected_bytes}"
                })

            unpacked = struct.unpack(f"<{batch_size}i{batch_size}f{dim}f", raw_out)
            statuses = list(unpacked[:batch_size])
            costs = list(unpacked[batch_size : 2 * batch_size])
            sink = list(unpacked[2 * batch_size :])

            return json.dumps({
                "status": "ok",
                "batch_size": batch_size,
                "dim": dim,
                "row_status": statuses,
                "route_cost": costs,
                "sink": sink
            })
    except Exception as exc:
        return json.dumps({"error": str(exc)})


if __name__ == "__main__":
    mcp.run()
