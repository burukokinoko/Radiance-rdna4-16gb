#!/usr/bin/env bash
# Static validation without requiring a GPU or model file.
set -euo pipefail
cd "$(dirname "$0")/.."

for script in run.sh tools/*.sh; do
    bash -n "$script"
done
./run.sh help >/dev/null
python3 tools/bench_quality.py --selftest
python3 tools/bench_16gb.py --help >/dev/null
python3 tools/bench_kld.py --help >/dev/null

python3 - <<'PY'
from pathlib import Path
import yaml

for path in sorted(Path("tools").glob("*.py")):
    compile(path.read_bytes(), str(path), "exec")

configs = sorted(Path("configs").rglob("*.yaml"))
if not configs:
    raise SystemExit("No YAML files found in configs/")
for path in configs:
    cfg = yaml.safe_load(path.read_bytes())
    srv = cfg["server"]
    if srv["host"] != "127.0.0.1" or "api-key" in srv:
        raise SystemExit(f"{path}: default configs must bind 127.0.0.1 with no api-key")
    if not isinstance(srv["port"], int) or not 1 <= srv["port"] <= 65535:
        raise SystemExit(f"{path}: invalid server.port")
    mem = cfg.get("memory") or {}
    qr = mem.get("queue-reserve")
    if qr is not None and not (1 <= qr <= 4):
        raise SystemExit(f"{path}: 16 GB presets should set memory.queue-reserve in 1..4 (got {qr})")
    models = cfg.get("models") or {}
    if not models:
        raise SystemExit(f"{path}: empty models block")
    for mid, m in models.items():
        if not m.get("model"):
            raise SystemExit(f"{path}: {mid} requires model")
        if m.get("kv-cache-dtype") not in ("i4r", "i6r"):
            raise SystemExit(f"{path}: 16 GB presets must use i4r or i6r KV cache ({mid})")
        if "media-cache-mib" in m:
            raise SystemExit(f"{path}: unsupported key media-cache-mib in upstream v2.12.1 ({mid})")
print(f"OK: Bash, Python, {len(configs)} 16GB YAML configs")
PY
