"""Service entry point.

python -m service.app --config config/service.yaml
python -m service.app --config config/demo_csv.yaml        # no OPC UA needed

One asyncio task per unit: source row -> StreamingEngine (thread pool) -> alarms ->
journal + OPC UA output server + HMI. A failing source reconnects; a stale unit is
reported as "no_data" (OPC UA tag State, HMI, /health -> 503).
"""
import argparse
import asyncio
import logging
import signal
import time
import pandas as pd
from .settings import load_settings
from .bundle import ModelBundle
from .engine import StreamingEngine
from .alarms import AlarmManager
from .journal import Journal
from .web import State, start_http
from .core.data_quality import read_data

log = logging.getLogger("hybrid")


async def csv_rows(path, speed):
    """Replay a CSV (same format as training data). speed = seconds per minute row."""
    frame = read_data(path)
    for record in frame.to_dict("records"):
        record.pop("row_id", None)
        yield record, []
        await asyncio.sleep(speed)


class App:
    def __init__(self, settings):
        self.settings = settings
        m = settings.model
        self.bundle = ModelBundle(settings.path(m["dir"]), m.get("backend", "numpy"),
                                  int(m.get("threads", 1)), bool(m.get("verify_sha256", True)),
                                  bool(m.get("use_streaming_thresholds", True)))
        self.engines = {u.name: StreamingEngine(self.bundle, u.name, settings.engine)
                        for u in settings.units}
        self.alarms = AlarmManager(self.bundle.cfg.event_merge_minutes)
        self.journal = Journal(settings.path(settings.output.get("journal", "journal/hybrid.sqlite")))
        self.state = State(self)
        self.out_server = None
        self.stop = asyncio.Event()

    async def handle(self, unit, row, bad):
        loop = asyncio.get_running_loop()
        out = await loop.run_in_executor(None, self.engines[unit].step, row, bad)
        if out is None:
            return
        out["mode"] = self.settings.mode
        for event in self.alarms.update(out):
            self.journal.event(event)
            log.warning("%s %s %s (%s)", unit, event["event"], event["level"], event["group"])
        self.journal.output(out)
        self.state.put(out)
        if self.out_server:
            await self.out_server.publish(out, self.alarms.tags(unit))

    async def run_unit_csv(self, unit):
        u = next(x for x in self.settings.units if x.name == unit)
        async for row, bad in csv_rows(self.settings.path(u.csv), float(self.settings.source.get("speed", 1))):
            if self.stop.is_set():
                return
            await self.handle(unit, row, bad)
        log.info("%s: CSV finished", unit)

    async def run_opcua(self):
        from .opcua_io import OpcUaSource
        src = self.settings.source
        while not self.stop.is_set():
            source = OpcUaSource(self.settings)
            try:
                await source.connect()
                tasks = []
                for u in self.settings.units:
                    if src.get("time_source", "tag") == "tag":
                        gen = source.rows_by_tag(u.name, float(src.get("poll_seconds", .2)))
                    else:
                        gen = source.rows_by_clock(u.name, float(src.get("sample_seconds", 5)),
                                                   float(src.get("min_good_share", .5)))
                    tasks.append(asyncio.create_task(self._consume(u.name, gen)))
                stopper = asyncio.create_task(self.stop.wait())
                done, pending = await asyncio.wait(tasks+[stopper], return_when=asyncio.FIRST_COMPLETED)
                for t in pending:
                    t.cancel()
                for t in done:
                    if t is not stopper and t.exception():
                        raise t.exception()
            except Exception as exc:  # noqa: BLE001 - any link failure -> reconnect
                log.error("OPC UA source error: %s; reconnect in %ss", exc, src.get("reconnect_seconds", 5))
                await asyncio.sleep(float(src.get("reconnect_seconds", 5)))
            finally:
                await source.disconnect()

    async def _consume(self, unit, gen):
        async for row, bad in gen:
            await self.handle(unit, row, bad)

    async def watchdog(self):
        stale = float(self.settings.output.get("stale_after_seconds", 180))
        while not self.stop.is_set():
            await asyncio.sleep(10)
            now = time.time()
            for u in self.settings.units:
                last = self.state.updated.get(u.name)
                if last is not None and now-last > stale:
                    out = {"unit": u.name, "dt": pd.Timestamp.now().floor("s"), "state": "no_data",
                           "quality": f"no new data for {int(now-last)} s"}
                    with self.state.lock:
                        self.state.latest[u.name] = {**self.state.latest[u.name], **out}
                    if self.out_server:
                        await self.out_server.publish(out)

    async def main(self):
        out_cfg = self.settings.output
        if out_cfg.get("http", {}).get("enabled", True):
            h = out_cfg.get("http", {})
            start_http(self.state, h.get("host", "127.0.0.1"), int(h.get("port", 8080)))
            log.info("HMI: http://%s:%s/", h.get("host", "127.0.0.1"), h.get("port", 8080))
        if out_cfg.get("opcua_server", {}).get("enabled", False):
            from .opcua_io import OpcUaOutputServer
            self.out_server = OpcUaOutputServer(self.settings, self.bundle.version)
            await self.out_server.start()
        log.info("model %s, mode=%s, units=%s", self.bundle.version, self.settings.mode,
                 [u.name for u in self.settings.units])
        tasks = [asyncio.create_task(self.watchdog())]
        if self.settings.source["type"] == "csv":
            tasks += [asyncio.create_task(self.run_unit_csv(u.name)) for u in self.settings.units]
        else:
            tasks.append(asyncio.create_task(self.run_opcua()))
        await self.stop.wait()
        for t in tasks:
            t.cancel()
        if self.out_server:
            await self.out_server.stop()


def main():
    parser = argparse.ArgumentParser(description="Hybrid vibration diagnostics service")
    parser.add_argument("--config", default="config/service.yaml")
    parser.add_argument("--log", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(level=args.log, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = App(load_settings(args.config))

    async def runner():
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, app.stop.set)
            except (NotImplementedError, RuntimeError):  # Windows: Ctrl+C raises KeyboardInterrupt
                pass
        await app.main()
    try:
        asyncio.run(runner())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
