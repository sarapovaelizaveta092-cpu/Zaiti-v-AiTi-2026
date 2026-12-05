"""Causal quality, raw-row partition, and strictly nonoverlapping blocks."""
import numpy as np
import pandas as pd
try:
    from .constants import CH, COND
except ImportError:
    from constants import CH, COND

VIB = ["VoГГ", "Fc2", "Fc3", "Fc4", "Fтк4", "Fцс", "F1", "2F1", "3F1",
       "F2", "2F2", "3F2", "Fкпа", "3.77F2"]
REQUIRED = list(dict.fromkeys(CH+COND+["V1", "V2", "T606", "T638", "T600"]+VIB))


def read_data(path):
    d = pd.read_csv(path)
    if "dt" not in d:
        raise ValueError("CSV requires dt; convert source XLSX to CSV without header preamble")
    d["dt"] = pd.to_datetime(d.dt, dayfirst=True, format="mixed", errors="raise")
    if d.dt.isna().any() or d.dt.duplicated().any() or not d.dt.is_monotonic_increasing:
        raise ValueError("dt must be unique, nonmissing, and strictly increasing")
    missing = set(REQUIRED)-set(d)
    if missing:
        raise ValueError(f"Missing required channels: {sorted(missing)}")
    for c in REQUIRED:
        d[c] = pd.to_numeric(d[c], errors="raise")
    # Own row IDs, never trust IDs precomputed in a different partition.
    d = d.drop(columns="row_id", errors="ignore")
    d.insert(0, "row_id", np.arange(len(d), dtype=np.int64))
    return d


def quality(df):
    missing = set(REQUIRED)-set(df)
    if missing:
        raise ValueError(f"Quality cannot be checked without {sorted(missing)}")
    finite = np.isfinite(df[REQUIRED].to_numpy(float)).all(axis=1)
    same = df[VIB].eq(df[VIB].shift()).all(axis=1) & df.dt.diff().eq(pd.Timedelta(minutes=1))
    consecutive_unchanged = same.groupby((~same).cumsum()).cumsum()
    # 30 equal transitions = 30 minutes elapsed, needs 31 observations.
    reasons = np.select([~finite, df.N2.le(11000), df.T600.le(30),
                         consecutive_unchanged.ge(30)],
                        ["nonfinite", "outside_working_regime",
                         "T600_outside_envelope", "vibration_unchanged_30min"],
                        default="ok")
    return pd.Series(reasons, index=df.index, name="quality")


def split_raw(df, cfg):
    t = df.dt
    def within(bounds):
        return t.ge(pd.Timestamp(bounds[0])) & t.lt(pd.Timestamp(bounds[1]))
    result = {
        "train": df.loc[within(cfg.train_range) & t.dt.month.ne(cfg.exclude_train_month)].copy(),
        "calibration": df.loc[within(cfg.cal_range)].copy(),
        "test": df.loc[within(cfg.test_range)].copy()}
    sets = {k: set(v.row_id) for k, v in result.items()}
    for i, name in enumerate(sets):
        for other in list(sets)[i+1:]:
            if sets[name] & sets[other]:
                raise ValueError(f"Raw rows overlap: {name}/{other}")
    if any(not len(x) for x in result.values()):
        raise ValueError("Empty raw split: edit TRAIN_RANGE/CAL_RANGE/TEST_RANGE for your dates")
    return result


def make_blocks(df, cfg, split):
    reasons = quality(df)
    d = df.loc[reasons.eq("ok")].copy()
    segment = d.dt.diff().ne(pd.Timedelta(minutes=1)).cumsum()
    blocks, manifest = [], []
    for _, part in d.groupby(segment, sort=False):
        for i in range(0, len(part)-cfg.window_rows+1, cfg.window_rows):
            w = part.iloc[i:i+cfg.window_rows].reset_index(drop=True)
            bid = f"{split}_{len(blocks):05}"
            blocks.append((bid, w))
            manifest.append({"split": split, "block": bid, "start": w.dt.iloc[0],
                             "end": w.dt.iloc[-1], "rows": len(w),
                             "first_row_id": int(w.row_id.iloc[0]),
                             "last_row_id": int(w.row_id.iloc[-1])})
    audit = {"split": split, "raw_rows": len(df), "valid_rows": len(d),
             "blocks": len(blocks), "used_rows": len(blocks)*cfg.window_rows,
             "discarded_valid_tail_rows": len(d)-len(blocks)*cfg.window_rows,
             "quality_reasons": reasons.value_counts().to_dict()}
    return blocks, manifest, audit


def assert_disjoint_blocks(parts):
    seen_rows, seen_times = set(), set()
    for split, blocks in parts.items():
        for bid, w in blocks:
            rows, times = set(w.row_id), set(w.dt)
            if len(rows) != len(w) or len(times) != len(w):
                raise AssertionError("Repeated rows inside block")
            if seen_rows & rows or seen_times & times:
                raise AssertionError(f"Overlapping window: {split}/{bid}")
            if not w.dt.diff().iloc[1:].eq(pd.Timedelta(minutes=1)).all():
                raise AssertionError("Window crosses a gap")
            seen_rows |= rows
            seen_times |= times


def episode_segments(df, cfg):
    """Keep valid continuous runs; reset ALL histories after gaps/exclusions."""
    d = df.loc[quality(df).eq("ok")].copy()
    ids = d.dt.diff().ne(pd.Timedelta(minutes=1)).cumsum()
    return [(f"segment_{i:04}", w.reset_index(drop=True))
            for i, (_, w) in enumerate(d.groupby(ids, sort=False))
            if len(w) >= cfg.start_minute]
