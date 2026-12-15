#!/usr/bin/env bash
set -euo pipefail

# Start FastAPI backend internally on port 8000
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000 &
API_PID=$!

# Wait until FastAPI health endpoint is ready (up to 30s)
python - <<'PY'
import time
import urllib.request

url = "http://127.0.0.1:8000/health"
for _ in range(60):
    try:
        with urllib.request.urlopen(url, timeout=1) as resp:
            if resp.status == 200:
                print("FastAPI backend is online.")
                break
    except Exception:
        time.sleep(0.5)
else:
    raise RuntimeError("FastAPI backend did not become ready in time.")
PY

# Trap exit so background uvicorn stops cleanly
trap 'kill $API_PID 2>/dev/null || true' EXIT

# Start Streamlit on port 7860 (Hugging Face Spaces public port)
exec python -m streamlit run app/dashboard.py \
    --server.port=7860 \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --browser.gatherUsageStats=false
