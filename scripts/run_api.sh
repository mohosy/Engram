#!/bin/bash
# ============================================================
# Engram AI — Run REST API Server
#
# Starts the FastAPI memory API (no ROS2/Docker required).
# Use this for testing the API locally or for dashboard dev.
#
# Usage:
#   ./scripts/run_api.sh
#   Then visit: http://localhost:8000/docs
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo ""
echo "============================================"
echo "  Engram AI — REST API Server"
echo "============================================"
echo ""
echo "  API docs: http://localhost:8000/docs"
echo "  Health:   http://localhost:8000/health"
echo ""

python3 -m uvicorn engram.api.server:app --host 0.0.0.0 --port 8000 --reload
