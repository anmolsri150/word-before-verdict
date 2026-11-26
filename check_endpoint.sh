#!/bin/bash
# usage: ./check_endpoint.sh <base_url ending in /v1> <key>
BASE="$1"; KEY="$2"
echo "--- models"; curl -s -H "Authorization: Bearer $KEY" "$BASE/models" | head -c 600; echo
echo "--- chat"; curl -s -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" "$BASE/chat/completions" \
  -d '{"model":"'"${3:-x}"'","messages":[{"role":"user","content":"Say OK"}],"max_tokens":8}' | head -c 600; echo
