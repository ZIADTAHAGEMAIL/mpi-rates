#!/usr/bin/env bash
# Run the project on the 3-node Docker cluster. Execute INSIDE node0:
#   docker compose exec -u student node0 bash   (from the config/ folder)
#   cd ~/work && ./run_cluster.sh setup
#
#   ./run_cluster.sh setup             create .venv and install requirements (once)
#   ./run_cluster.sh check             prove ranks run on node0, node1 and node2
#   ./run_cluster.sh price [SIMS]      one distributed pricing on 6 ranks across the 3 nodes
#   ./run_cluster.sh test              run the test-suite
#   ./run_cluster.sh benchmark         1..6 rank benchmark, ranks spread over the 3 nodes
#   ./run_cluster.sh plots             make the plots from the benchmark data
set -euo pipefail
cd "$(dirname "$0")"
HOSTFILE="${HOSTFILE:-hostfile}"
OUT="${OUT:-results}"
PROJECT_DIR="$(pwd)"

if [ -x "$PROJECT_DIR/.venv/bin/python" ]; then PY="$PROJECT_DIR/.venv/bin/python"; else PY="${PYTHON:-python3}"; fi
EXTRA=""
if [ "$(id -u)" = "0" ]; then EXTRA="--allow-run-as-root"; fi

case "${1:-price}" in
  setup)
    python3 -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -r requirements.txt ;;
  check)
    mpirun $EXTRA --hostfile "$HOSTFILE" -n 6 hostname ;;
  price)
    mpirun $EXTRA --hostfile "$HOSTFILE" -n 6 "$PY" "$PROJECT_DIR/distributed.py" --sims "${2:-50000000}" ;;
  test)
    "$PY" -m pytest -v ;;
  benchmark)
    "$PY" benchmark.py --hostfile "$HOSTFILE" --outdir "$OUT" ;;
  plots)
    "$PY" visualization.py --outdir "$OUT" ;;
  *) echo "usage: $0 {setup|check|price [SIMS]|test|benchmark|plots}"; exit 1 ;;
esac
