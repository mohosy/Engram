#!/bin/bash
# ============================================================
# Engram AI — Run Full PoC Demo
#
# This script builds and runs the complete demo in Docker:
#   1. Launches Gazebo warehouse simulation
#   2. Starts RTAB-Map SLAM + Nav2 navigation
#   3. Starts Engram perception + memory + query nodes
#   4. Runs the demo controller (explore → return → query → navigate)
#
# Prerequisites:
#   - Docker Desktop installed
#   - XQuartz installed (for GUI on macOS): brew install --cask xquartz
#   - XQuartz configured: Preferences > Security > Allow network clients
#   - After installing/configuring XQuartz, restart it and run: xhost +localhost
#
# Usage:
#   ./scripts/run_demo.sh
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo ""
echo "============================================"
echo "  Engram AI — PoC Demo"
echo "============================================"
echo ""

# Check Docker
if ! command -v docker &> /dev/null; then
    echo "ERROR: Docker is not installed. Please install Docker Desktop."
    exit 1
fi

# Build the container
echo "[1/3] Building Docker image..."
docker compose -f "$PROJECT_DIR/docker/docker-compose.yml" build engram-gui

# Check XQuartz (macOS)
if [[ "$(uname)" == "Darwin" ]]; then
    echo ""
    echo "[INFO] macOS detected. Make sure XQuartz is running with:"
    echo "  1. XQuartz open"
    echo "  2. Preferences > Security > 'Allow connections from network clients' checked"
    echo "  3. Run: xhost +localhost"
    echo ""
    read -p "Press Enter when ready (or Ctrl+C to cancel)..."
fi

# Run the demo
echo "[2/3] Starting simulation + Engram stack..."
echo ""
docker compose -f "$PROJECT_DIR/docker/docker-compose.yml" up engram-gui
