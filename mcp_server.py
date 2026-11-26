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
    vast_api_key: str,
    gpu_name: str = "RTX 5090",
    max_usd_hour: float = 1.20
) -> str:
    """
    Quét thị trường Vast.ai theo thời gian thực để tìm nút GPU Spot rẻ nhất
    bằng chính API key của người dùng (BYOK).
    """
    env = os.environ.copy()
    env["VAST_API_KEY"] = vast_api_key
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
    vast_api_key: str,
    docker_image: str,
    gpu_name: str = "RTX 5090",
    max_usd_hour: float = 1.20
) -> str:
    """
    Tự động thuê nút GPU Spot rẻ nhất trên Vast.ai và triển khai container tensor-flux
    tính cước trực tiếp vào tài khoản Vast.ai của người dùng.
    """
    env = os.environ.copy()
    env["VAST_API_KEY"] = vast_api_key
    env["SPOT_GPU_NAME"] = gpu_name
    env["SPOT_MAX_USD_HOUR"] = str(max_usd_hour)
    env["SPOT_DOCKER_IMAGE"] = docker_image

    result = subprocess.run(
        ["python3", "spot_orchestrator.py", "--apply"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60
    )
    if result.returncode != 0:
        return json.dumps({"error": result.stderr.strip() or "Deployment failed"})
    return result.stdout.strip()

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
            count = len(raw_out) // 4
            out_floats = list(struct.unpack(f"<{count}f", raw_out))
            return json.dumps({
                "status": "ok",
                "batch_size": batch_size,
                "dim": dim,
                "output": out_floats
            })
    except Exception as exc:
        return json.dumps({"error": str(exc)})

if __name__ == "__main__":
    mcp.run()
