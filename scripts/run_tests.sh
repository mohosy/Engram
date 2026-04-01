#!/bin/bash
# ============================================================
# Engram AI — Run Tests
#
# Runs the core engine tests (no ROS2/Docker required).
# These test the pure Python memory engine.
#
# Usage:
#   ./scripts/run_tests.sh
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo ""
echo "============================================"
echo "  Engram AI — Running Tests"
echo "============================================"
echo ""

python3 -m pytest tests/ -v

echo ""
echo "All tests passed!"
