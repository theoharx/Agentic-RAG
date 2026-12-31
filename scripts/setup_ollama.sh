#!/usr/bin/env bash
# Pulls the local models this project expects.
# Run after `ollama serve` is up (or after `docker compose up -d ollama`).
set -e

echo "Pulling LLM (llama3.1:8b)..."
ollama pull llama3.1:8b

echo "Pulling embedding model (bge-m3)..."
ollama pull bge-m3

echo "Done. Models available:"
ollama list
