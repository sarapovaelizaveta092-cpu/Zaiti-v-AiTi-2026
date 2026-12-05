"""Demo SCADA: an OPC UA server that replays CSV files as live plant tags.

python simulator/scada_sim.py --unit "ГПА-1=data/КС-2.csv.gz" --unit "ГПА-2=data/норма_март_демо.csv.gz" --speed 0.5

Address space (ns=2):  Objects/Plant/<unit>/<code>  node id  ns=2;s=<unit>.<code>
                       Objects/Plant/<unit>/dt      node id  ns=2;s=<unit>.dt  (written LAST each minute)
NaN in the file -> the tag gets StatusCode Bad, like a broken sensor channel.
--fault "ГПА-2:Fc3:120:30" freezes/drops a channel to test quality handling:
    unit:code:start_row:duration_rows  (value becomes NaN with Bad status)
Requires: pip install asyncua
"""
import argparse
import asyncio
import logging
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service.core.data_quality import read_data  # noqa: E402

log = logging.getLogger("scada-sim")


async def main():
    from asyncua import Server, ua
    p = argparse.ArgumentParser(description="OPC UA SCADA simulator (CSV replay)")
    p.add_argument("--unit", action="append", required=True, help='"NAME=path.csv.gz"')
    p.add_argument("--endpoint", default="opc.tcp://0.0.0.0:4840/hybrid-sim/")
    p.add_argument("--speed", type=float, default=0.5, help="seconds per data minute")
    p.add_argument("--loop", action="store_true", help="start again at the end of a file")
    p.add_argument("--fault", action="append", default=[], help="unit:code:start_row:rows")
    a = p.parse_args()
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s")
    server = Server()
    await server.init()
    server.set_endpoint(a.endpoint)
    server.set_server_name("Hybrid demo SCADA")
    idx = await server.register_namespace("urn:hybrid:sim")
    if idx != 2:
        log.warning("namespace index is %s, adjust node_template in service.yaml", idx)
    plant = await server.nodes.objects.add_folder(idx, "Plant")
    units = {}
    for spec in a.unit:
        name, path = spec.split("=", 1)
        frame = read_data(path).drop(columns="row_id")
        obj = await plant.add_object(ua.NodeId(name, idx), name)
        nodes = {}
        for code in frame.columns:
            vt = ua.VariantType.String if code == "dt" else ua.VariantType.Double
            init = "" if code == "dt" else 0.
            nodes[code] = await obj.add_variable(ua.NodeId(f"{name}.{code}", idx), code, ua.Variant(init, vt))
        units[name] = (frame, nodes)
        log.info("unit %s: %d rows %s .. %s", name, len(frame), frame.dt.min(), frame.dt.max())
    faults = []
    for f in a.fault:
        u, code, start, rows = f.split(":")
        faults.append((u, code, int(start), int(start)+int(rows)))

    def status(good):
        code = ua.StatusCode(ua.StatusCodes.Good if good else ua.StatusCodes.BadSensorFailure)
        return code

    async def write(node, value, vt, good=True):
        try:
            dv = ua.DataValue(ua.Variant(value, vt), StatusCode_=status(good))
        except TypeError:
            dv = ua.DataValue(ua.Variant(value, vt), StatusCode=status(good))
        await node.write_value(dv)

    async def replay(name):
        frame, nodes = units[name]
        while True:
            for i, rec in enumerate(frame.to_dict("records")):
                for code, value in rec.items():
                    if code == "dt":
                        continue
                    broken = any(u == name and c == code and s <= i < e for u, c, s, e in faults)
                    x = float(value) if value is not None else float("nan")
                    good = math.isfinite(x) and not broken
                    await write(nodes[code], x if good else float("nan"), ua.VariantType.Double, good)
                await write(nodes["dt"], rec["dt"].strftime("%Y-%m-%d %H:%M:%S"), ua.VariantType.String)
                await asyncio.sleep(a.speed)
            log.info("unit %s: end of file", name)
            if not a.loop:
                return

    async with server:
        log.info("SCADA simulator on %s (ns=%s)", a.endpoint, idx)
        await asyncio.gather(*(replay(n) for n in units))
        log.info("all files replayed; server keeps running (Ctrl+C to stop)")
        await asyncio.Event().wait()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
