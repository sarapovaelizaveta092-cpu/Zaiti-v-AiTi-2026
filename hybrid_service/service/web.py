"""Built-in HMI page and JSON API (standard library only, works offline on a plant PC).

GET  /              operator / engineer page
GET  /api/status    latest outputs + alarm tags per unit
GET  /api/history?unit=..&n=360[&full=1]   full=1: every output field incl. channels
GET  /api/events
GET  /health        200 if every unit produced a minute within stale_after_seconds
POST /api/ack       {"unit": ..}
POST /api/shelve    {"unit": .., "minutes": 60}
POST /api/feedback  {"unit": .., "dt": .., "verdict": defect_confirmed|false_alarm|sensor_fault|unclear}
GET  /api/archive[?unit=..]     saved episodes of the unit archive (without minutes)
GET  /api/archive/item?id=..    one saved episode with all its minutes
POST /api/archive               {"unit","title","start","end","from","to","level","group","peak","verdict","comment","author"}
POST /api/archive/update        {"id", "verdict"?, "status"?, "note"?, "title"?, "author"?}
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import json
import threading
import time
import pandas as pd

PAGE = (Path(__file__).parent/"static"/"index.html")


def _json_default(v):
    if isinstance(v, pd.Timestamp):
        return str(v)
    if hasattr(v, "item"):
        return v.item()
    return str(v)


class State:
    """Shared between the asyncio service loop and the HTTP thread."""

    def __init__(self, app):
        self.app = app
        self.lock = threading.Lock()
        self.latest = {}
        self.updated = {}

    def put(self, out):
        with self.lock:
            self.latest[out["unit"]] = out
            self.updated[out["unit"]] = time.time()


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep service logs clean
            pass

        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            data = body if isinstance(body, bytes) else \
                json.dumps(body, ensure_ascii=False, default=_json_default).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            app = state.app
            if url.path == "/":
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/status":
                with state.lock:
                    units = []
                    for u in app.settings.units:
                        out = dict(state.latest.get(u.name, {"unit": u.name, "state": "no_data"}))
                        out["alarm"] = app.alarms.tags(u.name)
                        out["age_s"] = round(time.time()-state.updated.get(u.name, 0), 1) \
                            if u.name in state.updated else None
                        units.append(out)
                return self._send(200, {"mode": app.settings.mode, "model": app.bundle.version,
                                        "units": units})
            if url.path == "/api/history":
                q = parse_qs(url.query)
                return self._send(200, app.journal.history(q.get("unit", [""])[0],
                                                           min(int(q.get("n", ["360"])[0]), 1440),
                                                           q.get("full", ["0"])[0] == "1"))
            if url.path == "/api/archive":
                q = parse_qs(url.query)
                return self._send(200, app.journal.archive_list(q.get("unit", [None])[0]))
            if url.path == "/api/archive/item":
                try:
                    return self._send(200, app.journal.archive_get(parse_qs(url.query).get("id", ["0"])[0]))
                except ValueError as exc:
                    return self._send(404, {"error": str(exc)})
            if url.path == "/api/events":
                return self._send(200, app.journal.events())
            if url.path == "/health":
                stale = app.settings.output.get("stale_after_seconds", 180)
                now = time.time()
                ages = {u.name: now-state.updated.get(u.name, 0) for u in app.settings.units}
                ok = all(a < stale for a in ages.values())
                return self._send(200 if ok else 503, {"ok": ok, "age_s": ages})
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            app = state.app
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                path = urlparse(self.path).path
                if path == "/api/archive/update":
                    item = app.journal.archive_update(int(body["id"]), body.get("verdict"), body.get("status"),
                                                      body.get("note"), body.get("author", "инженер"), body.get("title"))
                    item.pop("rows", None)
                    return self._send(200, {"ok": True, "item": item})
                unit = body["unit"]
                if unit not in {u.name for u in app.settings.units}:
                    raise ValueError("unknown unit")
                if path == "/api/archive":
                    item_id = app.journal.archive_add(
                        unit, body.get("title", ""), body["start"], body["end"], body["from"], body["to"],
                        body.get("level", ""), body.get("group", ""), body.get("peak"),
                        body.get("verdict", "pending"), body.get("comment", ""), body.get("author", "инженер"))
                    app.journal.event({"unit": unit, "dt": body["start"], "event": f"в архив агрегата №{item_id}",
                                       "level": body.get("level", ""), "group": body.get("group"), "since": None})
                    return self._send(200, {"ok": True, "id": item_id})
                if path == "/api/ack":
                    event = app.alarms.ack(unit, body.get("author", "operator"))
                elif path == "/api/shelve":
                    event = app.alarms.shelve(unit, int(body.get("minutes", 60)), body.get("author", "operator"))
                elif path == "/api/feedback":
                    app.journal.feedback(unit, body["dt"], body["verdict"], body.get("comment", ""),
                                         body.get("author", "operator"))
                    event = {"unit": unit, "dt": body["dt"], "event": f"feedback {body['verdict']}",
                             "level": "-", "group": None, "since": None}
                else:
                    return self._send(404, {"error": "not found"})
                app.journal.event(event)
                return self._send(200, {"ok": True, "event": event})
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                return self._send(400, {"error": str(exc)})
    return Handler


def start_http(state, host, port):
    server = ThreadingHTTPServer((host, port), make_handler(state))
    thread = threading.Thread(target=server.serve_forever, name="hmi-http", daemon=True)
    thread.start()
    return server
