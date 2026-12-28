#!/bin/bash
# Stage 5 acceptance: kill -9 the coordinator, resume; kill -9 one worker. Run from the repo root in WSL.
source ~/idc/.venv/bin/activate && export HF_HUB_OFFLINE=1
counts() {
  python - "$1" <<'P'
import sqlite3, sys
db = sqlite3.connect("campaigns.db")
q = "SELECT count(*), count(DISTINCT seed), min(seed), max(seed) FROM runs WHERE campaign = ? AND why = ''"
print(q, "->", db.execute(q, (sys.argv[1],)).fetchone())
q = "SELECT status, count(*) FROM runs WHERE campaign = ? GROUP BY status"
print(q, "->", db.execute(q, (sys.argv[1],)).fetchall())
print("state ->", db.execute("SELECT status FROM campaigns WHERE id = ?", (sys.argv[1],)).fetchone())
P
}
N=3000
echo "== kill -9 coordinator"
python -m idcheck campaign --n $N --workers 6 >/dev/null 2>/tmp/s5.err &
P=$!; sleep 18
ID=$(awk '/^campaign /{print $2}' /tmp/s5.err)
kill -9 $P; wait $P 2>/dev/null; sleep 1
echo "killed $ID; idcheck processes left: $(pgrep -fc 'idcheck campaign')"
counts $ID
python -m idcheck campaign --resume $ID --workers 6 2>/dev/null | python -c 'import json,sys;d=json.load(sys.stdin);print("resume ran",d["ran"],d["statuses"])'
counts $ID
echo "== kill -9 one worker"
python -m idcheck campaign --n $N --workers 6 >/tmp/s5.out 2>/tmp/s5.err &
P=$!; sleep 18
W=$(pgrep -P $P | head -1); kill -9 $W; echo "killed worker $W of $P"
wait $P; echo "exit $?"
python -c 'import json;d=json.load(open("/tmp/s5.out"));print({k:d[k] for k in ("campaign","ran","worker_deaths","statuses")})'
counts $(awk '/^campaign /{print $2}' /tmp/s5.err)
