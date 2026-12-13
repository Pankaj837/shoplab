#!/bin/bash
# Starts the ShopPilot MCP server on stdio. Nothing may be printed to stdout except MCP messages.
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
exec ~/venvs/great-project/bin/python -W ignore -m src.shoppilot.mcp_server
