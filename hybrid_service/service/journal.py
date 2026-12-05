"""SQLite journal: every minute's outputs, alarm events, operator feedback and the unit archive.

The unit archive keeps episodes an engineer chose to save: metadata, the engineer's
conclusion and status, and a COPY of every minute around the episode (model outputs and
channel values), so the history of the unit survives any cleanup of the minute table.

Operator feedback ("defect confirmed" / "false alarm") is the future labelled dataset:
export it with  python -m service.journal export journal/hybrid.sqlite labels.csv
"""
from pathlib import Path
import json
import sqlite3
import sys
import threading
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS outputs (unit TEXT, dt TEXT, state TEXT, judge REAL, local REAL,
    nn REAL, health REAL, grp TEXT, payload TEXT, PRIMARY KEY (unit, dt));
CREATE TABLE IF NOT EXISTS events (unit TEXT, dt TEXT, event TEXT, level TEXT, grp TEXT,
    since TEXT, logged_at TEXT DEFAULT (datetime('now','localtime')));
CREATE TABLE IF NOT EXISTS feedback (unit TEXT, dt TEXT, verdict TEXT, comment TEXT,
    author TEXT, logged_at TEXT DEFAULT (datetime('now','localtime')));
CREATE TABLE IF NOT EXISTS archive (id INTEGER PRIMARY KEY AUTOINCREMENT, unit TEXT, title TEXT,
    start_dt TEXT, end_dt TEXT, from_dt TEXT, to_dt TEXT, level TEXT, grp TEXT, peak REAL,
    verdict TEXT, status TEXT, comment TEXT, author TEXT, notes TEXT,
    created TEXT DEFAULT (datetime('now','localtime')), rows TEXT);
"""
ARCHIVE_VERDICTS = ("pending", "defect_confirmed", "false_regime", "sensor_fault", "unclear")
ARCHIVE_STATUS = ("open", "closed")
ARCHIVE_FIELDS = ("id", "unit", "title", "start_dt", "end_dt", "from_dt", "to_dt", "level", "grp",
                  "peak", "verdict", "status", "comment", "author", "notes", "created")
MAX_ARCHIVE_MINUTES = 4320  # 3 days around one episode


def _plain(v):
    if isinstance(v, pd.Timestamp):
        return str(v)
    if hasattr(v, "item"):
        return v.item()
    return v


class Journal:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()

    def output(self, out):
        payload = {k: _plain(v) for k, v in out.items()}
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO outputs VALUES (?,?,?,?,?,?,?,?,?)",
                            (out["unit"], str(out["dt"]), out["state"], out.get("judge_score"),
                             out.get("local_score"), out.get("nn_score"), out.get("health_index"),
                             out.get("suspected_group"), json.dumps(payload, ensure_ascii=False)))

    def event(self, e):
        with self.lock, self.db:
            self.db.execute("INSERT INTO events (unit, dt, event, level, grp, since) VALUES (?,?,?,?,?,?)",
                            (e["unit"], e["dt"], e["event"], e["level"], e["group"], e["since"]))

    def feedback(self, unit, dt, verdict, comment="", author="operator"):
        if verdict not in ("defect_confirmed", "false_alarm", "sensor_fault", "unclear"):
            raise ValueError("verdict must be defect_confirmed|false_alarm|sensor_fault|unclear")
        with self.lock, self.db:
            self.db.execute("INSERT INTO feedback (unit, dt, verdict, comment, author) VALUES (?,?,?,?,?)",
                            (unit, str(dt), verdict, comment[:500], author[:80]))

    def history(self, unit, limit=360, full=False):
        if full:
            with self.lock:
                rows = self.db.execute("SELECT payload FROM outputs WHERE unit=? ORDER BY dt DESC LIMIT ?",
                                       (unit, int(limit))).fetchall()
            return [json.loads(r[0]) for r in rows[::-1]]
        with self.lock:
            rows = self.db.execute("SELECT dt, state, judge, local, health FROM outputs WHERE unit=? "
                                   "ORDER BY dt DESC LIMIT ?", (unit, int(limit))).fetchall()
        return [dict(zip(("dt", "state", "judge", "local", "health"), r)) for r in rows[::-1]]

    # ------------------------------------------------------------ unit archive
    def archive_add(self, unit, title, start_dt, end_dt, from_dt, to_dt, level="", grp="",
                    peak=None, verdict="pending", comment="", author="инженер"):
        if verdict not in ARCHIVE_VERDICTS:
            raise ValueError(f"verdict must be one of {ARCHIVE_VERDICTS}")
        f, t, s, e = (str(pd.Timestamp(x)) for x in (from_dt, to_dt, start_dt, end_dt))
        if not f <= s <= e <= t:
            raise ValueError("period must contain the episode: from <= start <= end <= to")
        with self.lock:
            rows = self.db.execute("SELECT payload FROM outputs WHERE unit=? AND dt>=? AND dt<=? "
                                   "ORDER BY dt LIMIT ?", (unit, f, t, MAX_ARCHIVE_MINUTES)).fetchall()
        if not rows:
            raise ValueError("no minutes of this unit in the chosen period")
        with self.lock, self.db:
            cur = self.db.execute(
                "INSERT INTO archive (unit, title, start_dt, end_dt, from_dt, to_dt, level, grp, peak, "
                "verdict, status, comment, author, notes, rows) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (unit, title[:160], s, e, f, t, level[:2], (grp or "")[:40], peak, verdict, "open",
                 comment[:1000], author[:80], "[]", "[" + ",".join(r[0] for r in rows) + "]"))
        return cur.lastrowid

    def archive_list(self, unit=None):
        sql = f"SELECT {', '.join(ARCHIVE_FIELDS)} FROM archive"
        args = ()
        if unit:
            sql, args = sql+" WHERE unit=?", (unit,)
        with self.lock:
            rows = self.db.execute(sql+" ORDER BY start_dt DESC", args).fetchall()
        out = [dict(zip(ARCHIVE_FIELDS, r)) for r in rows]
        for o in out:
            o["notes"] = json.loads(o["notes"] or "[]")
        return out

    def archive_get(self, item_id):
        with self.lock:
            r = self.db.execute(f"SELECT {', '.join(ARCHIVE_FIELDS)}, rows FROM archive WHERE id=?",
                                (int(item_id),)).fetchone()
        if not r:
            raise ValueError("no such archive item")
        out = dict(zip(ARCHIVE_FIELDS+("rows",), r))
        out["notes"] = json.loads(out["notes"] or "[]")
        out["rows"] = json.loads(out["rows"])
        return out

    def archive_update(self, item_id, verdict=None, status=None, note=None, author="инженер", title=None):
        item = self.archive_get(item_id)
        if verdict is not None and verdict not in ARCHIVE_VERDICTS:
            raise ValueError(f"verdict must be one of {ARCHIVE_VERDICTS}")
        if status is not None and status not in ARCHIVE_STATUS:
            raise ValueError(f"status must be one of {ARCHIVE_STATUS}")
        notes = item["notes"]
        stamp = pd.Timestamp.now().strftime("%d.%m.%Y %H:%M")
        if verdict and verdict != item["verdict"]:
            notes.append({"time": stamp, "author": author[:80], "text": f"заключение: {verdict}"})
        if status and status != item["status"]:
            notes.append({"time": stamp, "author": author[:80], "text": f"статус: {status}"})
        if note:
            notes.append({"time": stamp, "author": author[:80], "text": note[:1000]})
        with self.lock, self.db:
            self.db.execute("UPDATE archive SET verdict=?, status=?, notes=?, title=? WHERE id=?",
                            (verdict or item["verdict"], status or item["status"],
                             json.dumps(notes, ensure_ascii=False), (title or item["title"])[:160], int(item_id)))
        return self.archive_get(item_id)

    def events(self, limit=50):
        with self.lock:
            rows = self.db.execute("SELECT unit, dt, event, level, grp, logged_at FROM events "
                                   "ORDER BY rowid DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(zip(("unit", "dt", "event", "level", "group", "logged_at"), r)) for r in rows]


def export_labels(db_path, csv_path):
    db = sqlite3.connect(db_path)
    pd.read_sql("SELECT * FROM feedback", db).to_csv(csv_path, index=False)


if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "export":
    export_labels(sys.argv[2], sys.argv[3])
