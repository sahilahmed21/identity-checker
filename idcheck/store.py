"""campaigns.db: campaigns, runs and finding signatures. Only the coordinator writes (v1 §6, trimmed)."""
import json
import sqlite3
import time
from collections import Counter
from pathlib import Path

SCHEMA_VERSION = 1
# `why` is '' for a campaign's own seeds, else the router's reason for an extra run of a seed.
# `rep` is 0 except for imported rows: runs.jsonl holds reruns of the same seed.
TABLES = """
CREATE TABLE IF NOT EXISTS campaigns(
  id TEXT PRIMARY KEY, created_at REAL, engine TEXT, adapter TEXT, harness TEXT, params TEXT, status TEXT);
CREATE TABLE IF NOT EXISTS runs(
  campaign TEXT, seed INT, model TEXT, why TEXT, rep INT, spec_sha TEXT, tier TEXT, status TEXT,
  checks TEXT, replay TEXT, secs REAL, at REAL, extra TEXT,
  PRIMARY KEY (campaign, seed, model, why, rep)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS findings(
  campaign TEXT, tier TEXT, signature TEXT, seed INT, replay TEXT, count INT,
  PRIMARY KEY (campaign, tier, signature));
CREATE TABLE IF NOT EXISTS corpus(
  campaign TEXT, slot INT, entry TEXT, PRIMARY KEY (campaign, slot));
"""
CORPUS_SQL = "INSERT OR REPLACE INTO corpus VALUES(?,?,?)"
RUN_SQL = "INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)"
FINDING_SQL = ("INSERT INTO findings VALUES(?,?,?,?,?,1) "
               "ON CONFLICT(campaign, tier, signature) DO UPDATE SET count = count + 1")


def connect(path):
    db = sqlite3.connect(path, timeout=30)
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version not in (0, SCHEMA_VERSION):
        raise SystemExit(f"{path}: schema version {version}, this harness writes {SCHEMA_VERSION}")
    db.executescript(TABLES + f"PRAGMA user_version = {SCHEMA_VERSION};")
    return db


def signature_key(sig):
    return json.dumps(list(sig))


def import_runs(db_path, jsonl):
    """One-off: every runs.jsonl row goes into a `legacy:` campaign. Signatures come from the replays."""
    db = connect(db_path)
    if db.execute("SELECT 1 FROM campaigns WHERE id LIKE 'legacy:%' LIMIT 1").fetchone():
        raise SystemExit("runs.jsonl is already imported")
    replays, reps, campaigns, n = Path(jsonl).parent / "replays", Counter(), {}, 0
    with db, open(jsonl) as lines:
        for line in lines:
            r = json.loads(line)
            params = dict(model=r.get("model", "attn"), variant=r["variant"], policy=r["policy"],
                          async_sched=r["async"], selftest=r["selftest"],
                          **{k: r[k] for k in ("ctl", "depth") if k in r})
            cid = "legacy:" + "/".join(str(v) for v in params.values())
            if cid not in campaigns:
                campaigns[cid] = params
                db.execute("INSERT INTO campaigns VALUES(?,?,?,?,?,?,?)",
                           (cid, time.time(), "vllm-0.35.0", None, None, json.dumps(params), "imported"))
            tier, why = r.get("tier", "fast"), r.get("why", "")
            why = "" if why == tier else why
            model = "faithful" if why == "own-profile" else params["model"]
            key = (cid, r["seed"], model, why)
            extra = {"faithful_secs": r["faithful_secs"]} if "faithful_secs" in r else {}
            db.execute(RUN_SQL, (*key, reps[key], Path(r["replay"]).stem if r["replay"] else None, tier,
                                 r["status"], ",".join(r["checks"]), r["replay"], None, None, json.dumps(extra)))
            reps[key] += 1
            n += 1
            if r["replay"] and (replays / r["replay"]).exists():
                for sig in json.loads((replays / r["replay"]).read_text())["signatures"]:
                    db.execute(FINDING_SQL, (cid, tier, signature_key(sig), r["seed"], r["replay"]))
    db.close()
    return dict(rows=n, campaigns=len(campaigns))


def report(db_path, cid=None):
    """Counts by status and check, per campaign."""
    db = connect(db_path)
    where, args = (" WHERE id = ?", (cid,)) if cid else ("", ())
    out = []
    for cid, status in db.execute(f"SELECT id, status FROM campaigns{where} ORDER BY created_at, id", args).fetchall():
        statuses, checks = Counter(), Counter()
        for st, names, n in db.execute(
                "SELECT status, checks, count(*) FROM runs WHERE campaign = ? GROUP BY status, checks", (cid,)):
            statuses[st] += n
            checks.update({name: n for name in names.split(",") if name})
        signatures = db.execute("SELECT count(*) FROM findings WHERE campaign = ?", (cid,)).fetchone()[0]
        out.append(dict(campaign=cid, state=status, runs=sum(statuses.values()), statuses=dict(statuses),
                        checks=dict(checks), signatures=signatures))
    db.close()
    return out
