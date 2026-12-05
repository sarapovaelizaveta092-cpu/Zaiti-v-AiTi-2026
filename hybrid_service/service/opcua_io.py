"""OPC UA input (client) and output (server) built on asyncua (pip install asyncua).

Input  : reads the unit's channel tags with their StatusCode. Bad/Uncertain -> the channel
         is reported in `bad_tags` and the engine treats the minute as invalid.
Output : the service's own OPC UA server, one folder per unit:
         Objects/HybridDiagnostics/<unit>/{State, HealthIndex, JudgeScore, LocalScore, ...}
         node ids are ns=<idx>;s=<unit>.<Name>, so SCADA can address them by name.
Read-only towards the plant: the client never writes to source nodes.
"""
import asyncio
import logging
import math
import os
import pandas as pd

log = logging.getLogger("hybrid.opcua")

OUTPUT_TAGS = {  # name: (OPC UA type, description)
    "State": ("String", "normal|warning|alarm|warming_up|unavailable|no_data"),
    "HealthIndex": ("Double", "0..100, 100 = no deviation (model score)"),
    "JudgeScore": ("Double", "meta-judge logit, held 10 min"),
    "LocalScore": ("Double", "local residual branch, held 10 min"),
    "NNScore": ("Double", "neural network logit"),
    "SuspectedGroup": ("String", "bearing group with the largest residual"),
    "NNGroup": ("String", "group predicted by the network"),
    "ThresholdAlarm": ("Double", "frozen alarm threshold for JudgeScore"),
    "ThresholdWarnLocal": ("Double", "frozen warning threshold for LocalScore"),
    "BaselineFrozen": ("Boolean", "baseline held while warning/alarm is active"),
    "ReadyInMinutes": ("Int32", "minutes until the alarm channel is available"),
    "Quality": ("String", "ok or reason the minute was not scored"),
    "RegimeOutOfEnvelope": ("Boolean", "operating regime outside training data (v6 models)"),
    "DataTimestamp": ("String", "time of the scored minute"),
    "LatencyMs": ("Double", "scoring time of the minute"),
    "Heartbeat": ("Int64", "increments every processed minute"),
    "ModelVersion": ("String", "policy file + sha + backend"),
    "Mode": ("String", "shadow or advisory"),
}
ALARM_TAGS = {"AlarmActive": "Boolean", "WarningActive": "Boolean", "AlarmAcked": "Boolean",
              "AlarmShelved": "Boolean", "AlarmPriority": "String", "AlarmText": "String"}
OUT_MAP = {"State": "state", "HealthIndex": "health_index", "JudgeScore": "judge_score",
           "LocalScore": "local_score", "NNScore": "nn_score", "SuspectedGroup": "suspected_group",
           "NNGroup": "nn_group", "ThresholdAlarm": "thr_judge_alarm",
           "ThresholdWarnLocal": "thr_local_warn", "BaselineFrozen": "baseline_frozen",
           "ReadyInMinutes": "ready_in_min", "Quality": "quality",
           "RegimeOutOfEnvelope": "regime_out_of_envelope", "DataTimestamp": "dt",
           "LatencyMs": "latency_ms"}


def _ua():
    from asyncua import ua
    return ua


def _status_good(dv):
    code = getattr(dv, "StatusCode_", None) or getattr(dv, "StatusCode", None)
    if code is None:
        return True
    try:
        return code.is_good()
    except AttributeError:
        return int(getattr(code, "value", code)) == 0


def _number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


async def apply_security(endpoint_obj, spec, is_server):
    """spec: 'Basic256Sha256,SignAndEncrypt,cert.der,key.pem' or None (no security, demo only)."""
    if not spec:
        return
    policy, mode, cert, key = [p.strip() for p in spec.split(",")]
    ua = _ua()
    if is_server:
        endpoint_obj.set_security_policy([getattr(ua.SecurityPolicyType, f"{policy}_{mode}")])
        await endpoint_obj.load_certificate(cert)
        await endpoint_obj.load_private_key(key)
    else:
        await endpoint_obj.set_security_string(f"{policy},{mode},{cert},{key}")


class OpcUaSource:
    """One client for all units of one SCADA endpoint."""

    def __init__(self, settings):
        self.s = settings
        self.src = settings.source
        self.client = None
        self.nodes = {}

    async def connect(self):
        from asyncua import Client
        self.client = Client(self.src["endpoint"], timeout=10)
        if self.src.get("username"):
            self.client.set_user(self.src["username"])
            self.client.set_password(os.environ.get("HYBRID_OPCUA_PASSWORD", ""))
        await apply_security(self.client, self.src.get("security"), is_server=False)
        await self.client.connect()
        self.nodes = {}
        for u in self.s.units:
            self.nodes[u.name] = {"dt": self.client.get_node(u.time_node()),
                                  **{c: self.client.get_node(u.node(c)) for c in self.s.channels}}
        log.info("connected to %s (%d units)", self.src["endpoint"], len(self.nodes))

    async def disconnect(self):
        if self.client:
            try:
                await self.client.disconnect()
            except Exception:  # noqa: BLE001 - best effort on shutdown
                pass

    async def read_unit(self, unit):
        """Return (row dict without dt, bad_tags list)."""
        nodes = self.nodes[unit]
        codes = self.s.channels
        dvs = await asyncio.gather(*(nodes[c].read_data_value() for c in codes))
        row, bad = {}, []
        for c, dv in zip(codes, dvs):
            value = _number(dv.Value.Value if dv.Value is not None else None)
            row[c] = value
            if not _status_good(dv) or not math.isfinite(value):
                bad.append(c)
        return row, bad

    async def read_dt(self, unit):
        dv = await self.nodes[unit]["dt"].read_data_value()
        return dv.Value.Value if dv.Value is not None else None

    async def rows_by_tag(self, unit, poll):
        """Replay/historian mode: one row per change of the unit's dt tag (consistent read)."""
        last = None
        while True:
            dt = await self.read_dt(unit)
            if dt is not None and dt != last:
                row, bad = await self.read_unit(unit)
                if await self.read_dt(unit) != dt:  # source advanced while reading: retry
                    continue
                last = dt
                row["dt"] = pd.Timestamp(dt)
                yield row, bad
            await asyncio.sleep(poll)

    async def rows_by_clock(self, unit, sample_seconds, min_good_share):
        """Live mode: sample every few seconds, emit 1-minute averages at minute boundaries."""
        samples, minute = [], pd.Timestamp.now().floor("min")
        while True:
            row, bad = await self.read_unit(unit)
            now = pd.Timestamp.now()
            if now.floor("min") > minute:
                if samples:
                    frame = pd.DataFrame([r for r, _ in samples])
                    good = frame.notna().mean()
                    out = frame.mean(numeric_only=True).to_dict()
                    bad_codes = [c for c in self.s.channels if good.get(c, 0) < min_good_share]
                    out["dt"] = minute
                    yield out, bad_codes
                samples, minute = [], now.floor("min")
            for c in bad:
                row[c] = float("nan")
            samples.append((row, bad))
            await asyncio.sleep(sample_seconds)


class OpcUaOutputServer:
    def __init__(self, settings, version):
        self.s, self.version = settings, version
        self.cfg = settings.output["opcua_server"]
        self.server, self.vars, self.idx = None, {}, None
        self.heartbeat = {}

    async def start(self):
        from asyncua import Server
        ua = _ua()
        self.server = Server()
        await self.server.init()
        self.server.set_endpoint(self.cfg["endpoint"])
        self.server.set_server_name("Hybrid vibration diagnostics")
        await apply_security(self.server, self.cfg.get("security"), is_server=True)
        self.idx = await self.server.register_namespace(self.cfg.get("namespace", "urn:hybrid:diagnostics"))
        root = await self.server.nodes.objects.add_folder(self.idx, "HybridDiagnostics")
        tags = dict((k, v[0]) for k, v in OUTPUT_TAGS.items())
        if self.s.mode == "advisory":
            tags.update(ALARM_TAGS)
        for u in self.s.units:
            folder = await root.add_object(ua.NodeId(f"{u.name}", self.idx), u.name)
            self.vars[u.name] = {}
            for name, vtype in tags.items():
                variant = getattr(ua.VariantType, vtype)
                init = {"String": "", "Double": float("nan"), "Boolean": False,
                        "Int32": 0, "Int64": 0}[vtype]
                node = await folder.add_variable(ua.NodeId(f"{u.name}.{name}", self.idx), name,
                                                 ua.Variant(init, variant))
                self.vars[u.name][name] = (node, variant)
            self.heartbeat[u.name] = 0
        await self.server.start()
        for u in self.s.units:
            await self._write(u.name, "ModelVersion", str(self.version))
            await self._write(u.name, "Mode", self.s.mode)
        log.info("output OPC UA server on %s (ns=%s)", self.cfg["endpoint"], self.idx)

    async def stop(self):
        if self.server:
            await self.server.stop()

    async def _write(self, unit, name, value):
        ua = _ua()
        if name not in self.vars.get(unit, {}):
            return
        node, variant = self.vars[unit][name]
        good = value is not None and not (isinstance(value, float) and math.isnan(value))
        if variant == ua.VariantType.Double:
            value = float(value) if good else float("nan")
        elif variant == ua.VariantType.String:
            value = "" if value is None else str(value)
        elif variant == ua.VariantType.Boolean:
            value = bool(value) if good else False
        else:
            value = int(value) if good else 0
        status = ua.StatusCode(ua.StatusCodes.Good if good else ua.StatusCodes.BadWaitingForInitialData)
        try:
            dv = ua.DataValue(ua.Variant(value, variant), StatusCode_=status)
        except TypeError:  # older asyncua names the field StatusCode
            dv = ua.DataValue(ua.Variant(value, variant), StatusCode=status)
        await node.write_value(dv)

    async def publish(self, out, alarm_tags=None):
        unit = out["unit"]
        self.heartbeat[unit] += 1
        for name, key in OUT_MAP.items():
            await self._write(unit, name, out.get(key))
        await self._write(unit, "Heartbeat", self.heartbeat[unit])
        if alarm_tags and self.s.mode == "advisory":
            for name, value in alarm_tags.items():
                await self._write(unit, name, value)
