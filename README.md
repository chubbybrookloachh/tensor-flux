# Tensor-Flux MCP Router

Zero-overhead binary tensor routing, pressure-based AI/GPU flow control, and dynamic Vast.ai spot orchestration over MCP.

## Architecture



cat << 'EOF' > README.md
# Tensor-Flux MCP Router

Zero-overhead binary tensor routing, pressure-based AI/GPU flow control, and dynamic Vast.ai spot orchestration over MCP.

## Architecture

- MCP Thin Client (`mcp_server.py`) -> Gateway (`gateway_server.py`)
- Gateway (`gateway_server.py`): binary wire protocol (`application/octet-stream`), `FlowRouter` (EWMA latency + error choking), and SQLite WAL billing ledger (`Idempotency-Key`)
- Local C++/CUDA core (`libtensor_router.so`) and SSH-forwarded tunnels (`127.0.0.1`) to Vast.ai Spot GPU workers managed by `spot_orchestrator.py`

## Key Features

- Zero-overhead binary routing: streams `float32` batches into `libtensor_router.so` without JSON overhead.
- Pressure-based flow control (`flow_router.py`): tracks node latency and error pressure over time, choking degraded nodes and rerouting traffic.
- Crash-safe spot orchestration (`spot_orchestrator.py`): persists order intents with `fsync`, verifies binaries via SHA-256, and uses SSH tunnels.
- Built-in metering: SQLite WAL ledger with `Idempotency-Key` support.

## Quick Start

### 1. Build the C++/CUDA Core
make clean && make

### 2. Start the Gateway
export ROUTER_LIB=./libtensor_router.so
export ROUTER_ADMIN_TOKEN="replace-with-16-char-admin-token"
export ROUTER_CLIENTS='{"dev":"dev-client-token-1234"}'
python3 gateway_server.py

### 3. Connect via MCP (`mcp_config.json`)
Configure `mcp_config.json` in your MCP client with `TENSOR_FLUX_GATEWAY`, `ROUTER_CLIENT_TOKEN`, and `VAST_API_KEY`.

## Available MCP Tools

- `find_cheapest_gpu`: query live Vast.ai spot offers within your price ceiling.
- `deploy_spot_worker`: launch the background spot autoscaler for your fleet.
- `route_tensor_batch`: send binary `float32` batches and receive `row_status`, `route_cost`, and `sink`.
