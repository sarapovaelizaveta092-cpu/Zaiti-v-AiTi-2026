"""USER ENTRYPOINT: format already computed v6 results; never fits or calibrates.

Optional parts (baselines from evaluate_v6.py, drift from drift_v6.py) are included
when their folders exist.
"""
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import pandas as pd
from openpyxl import load_workbook
from src.config import sha


def read(path):
    return pd.read_csv(path) if Path(path).exists() else None


def md_table(frame, columns=None, digits=3):
    if frame is None or frame.empty:
        return "_нет данных_"
    f = frame[columns] if columns else frame
    f = f.copy()
    for c in f.select_dtypes("number"):
        f[c] = f[c].round(digits)
    head = "| "+" | ".join(map(str, f.columns))+" |"
    sep = "|"+"---|"*len(f.columns)
    body = ["| "+" | ".join("" if pd.isna(v) else str(v) for v in row)+" |" for row in f.values]
    return "\n".join([head, sep]+body)


def main():
    parser = argparse.ArgumentParser(description="Export existing Hybrid v6 results")
    parser.add_argument("--output", default="outputs_v6")
    out = Path(parser.parse_args().output)
    policy = json.loads((out/"frozen_policy_v6.json").read_text(encoding="utf-8"))
    digest = (out/"frozen_policy_v6.sha256").read_text().strip()
    if sha(out/"frozen_policy_v6.json") != digest:
        raise ValueError("Frozen policy SHA256 mismatch")
    for name, expected in policy["artifacts"].items():
        if sha(out/name) != expected:
            raise ValueError(f"Model changed since freeze: {name}")
    tables = {
        "Норма (test)": read(out/"normal_metrics.csv"),
        "Эпизоды КС": read(out/"episode_metrics.csv"),
        "Пороги EVT-conformal": read(out/"threshold_report.csv"),
        "Leave-one-month-out": read(out/"leave_one_month_out.csv"),
        "Пул по месяцам": read(out/"calibration_by_source.csv"),
        "События синт. (политика)": read(out/"event_metrics_frozen_policy.csv"),
        "События синт. (cross-fold)": read(out/"event_metrics_crossfold.csv"),
        "Baseline сводка": read(out/"evaluation_v6"/"summary.csv"),
        "Baseline cross-fold": read(out/"evaluation_v6"/"event_metrics_crossfold.csv"),
        "Baseline AUC": read(out/"evaluation_v6"/"minute_auc_ap.csv"),
        "Дрейф сводка": read(out/"drift_v6"/"drift_summary.csv"),
        "Дрейф каналы": read(out/"drift_v6"/"drift_channels.csv"),
        "События нормы": read(out/"normal_events.csv"),
        "Обучение и валидация": read(out/"training_loss.csv"),
        "Блоки": read(out/"block_manifest.csv"),
        "Поминутно КС-1": read(out/"episode_КС-1.csv"),
        "Поминутно КС-2": read(out/"episode_КС-2.csv")}
    tables = {k: v for k, v in tables.items() if v is not None}
    tables["Политика"] = pd.DataFrame([{"parameter": k, "value": json.dumps(v, ensure_ascii=False)}
                                       for k, v in policy.items()])
    book = out/"Результаты_Hybrid_v6.xlsx"
    with pd.ExcelWriter(book, engine="xlsxwriter", datetime_format="dd.mm.yyyy hh:mm") as writer:
        header = writer.book.add_format({"bold": True, "bg_color": "#19344D",
                                         "font_color": "white", "text_wrap": True})
        for name, frame in tables.items():
            frame = frame.copy()
            for c in ("dt", "first", "start", "end"):
                if c in frame:
                    frame[c] = pd.to_datetime(frame[c], errors="coerce")
            sheet = name[:31]
            frame.to_excel(writer, sheet_name=sheet, index=False)
            ws = writer.sheets[sheet]
            ws.freeze_panes(1, 1)
            if len(frame.columns):
                ws.autofilter(0, 0, len(frame), len(frame.columns)-1)
            ws.set_row(0, 45)
            for i, col in enumerate(frame):
                ws.write(0, i, col, header)
                ws.set_column(i, i, min(60, max(14, len(str(col))+2,
                    max((len(str(v)) for v in frame[col].head(40)), default=0)+2)))
    checked = load_workbook(book, read_only=True, data_only=True)
    for ws in checked:
        for row in ws:
            if any(c.data_type == "e" for c in row):
                raise ValueError("Workbook contains Excel error")
    checked.close()
    t = policy["thresholds"]
    text = [
        "# Hybrid v6 — результаты", "",
        "Все значения вычислены по сохранённым моделям и замороженной политике.", "",
        "## Политика", "",
        f"- метод порогов: `{policy['threshold_method']}`, пул: `{policy['calibration_pool']}` "
        f"{policy['calibration_pool_blocks']}",
        f"- thr_judge_alarm = {t['thr_judge_alarm']:.4f}; thr_judge_warn = {t['thr_judge_warn']:.4f}; "
        f"thr_local_warn = {t['thr_local_warn']:.4f}", f"- SHA-256 политики: `{digest}`", "",
        "## Ложные события на отложенной норме", "",
        md_table(tables.get("Норма (test)")), "",
        "## Перенос порога на невиданный месяц (leave-one-month-out)", "",
        md_table(tables.get("Leave-one-month-out")), "",
        "## Синтетические дефекты, честные пороги по другим фолдам", "",
        md_table(tables.get("События синт. (cross-fold)")), "",
        "## Сравнение с baseline", "", md_table(tables.get("Baseline сводка")), "",
        "## Дрейф данных", "", md_table(tables.get("Дрейф сводка")), "",
        "## Эпизоды КС", "", md_table(tables.get("Эпизоды КС")), "",
        "## Ограничения", "",
        "Норма не подтверждена разметкой; дефекты для метрик синтетические. Conformal-гарантия "
        "предполагает взаимозаменяемость блоков нормы; сезонность её нарушает, поэтому смотрите "
        "leave-one-month-out. Пул калибровки смешивает оценки финальных и fold-моделей. "
        "КС и март уже изучались; это не независимое внешнее испытание."]
    (out/"Отчет_Hybrid_v6.md").write_text("\n".join(text)+"\n", encoding="utf-8")
    print("Exported:", book)


if __name__ == "__main__":
    main()
