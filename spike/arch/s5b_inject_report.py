"""Table of the injected-fault campaigns (seed0 920000) from campaigns.db."""
import collections
import json
import sqlite3

db = sqlite3.connect("campaigns.db")
for cid, params in db.execute("SELECT id, params FROM campaigns ORDER BY created_at"):
    p = json.loads(params)
    if p.get("seed0") != 920000:
        continue
    rows = db.execute("SELECT seed, status, checks, secs, extra FROM runs WHERE campaign = ?", (cid,)).fetchall()
    st = collections.Counter(r[1] for r in rows)
    checks = collections.Counter()
    for r in rows:
        checks.update((r[2] or "").strip("[]").replace(chr(34), "").split(",") if r[2] else [])
    first = min((r[0] for r in rows if r[1] == "violation"), default=None)
    print(p["model"], p["variant"].split(",")[1], p["tier"], "async" if p["async_sched"] else "sync",
          f"{len(rows)}/{p['n']}", dict(st), "first", first, "secs", round(sum(r[3] or 0 for r in rows)),
          checks.most_common(3))
