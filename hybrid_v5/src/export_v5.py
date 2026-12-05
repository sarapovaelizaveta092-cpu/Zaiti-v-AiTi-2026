"""USER ENTRYPOINT: format already computed results; never fit or calibrate."""
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import pandas as pd
from openpyxl import load_workbook
from src.config import sha


def main():
    parser = argparse.ArgumentParser(description="Export existing Hybrid v5 results")
    parser.add_argument("--output", default="outputs_v5")
    out = Path(parser.parse_args().output)
    policy = json.loads((out/"frozen_policy_v5.json").read_text(encoding="utf-8"))
    digest = (out/"frozen_policy_v5.sha256").read_text().strip()
    if sha(out/"frozen_policy_v5.json") != digest:
        raise ValueError("Frozen policy SHA256 mismatch")
    for name, expected in policy["artifacts"].items():
        if sha(out/name) != expected:
            raise ValueError(f"Model changed since freeze: {name}")
    normal = pd.read_csv(out/"normal_metrics.csv")
    episodes = pd.read_csv(out/"episode_metrics.csv")
    tables = {
        "Норма": normal, "Эпизоды КС": episodes,
        "События": pd.read_csv(out/"normal_events.csv"),
        "Калибровочная сетка": pd.read_csv(out/"calibration_grid.csv"),
        "Блоки": pd.read_csv(out/"block_manifest.csv"),
        "Обучение": pd.read_csv(out/"training_loss.csv"),
        "Порог и нормировки": pd.DataFrame([
            {"parameter": k, "value": json.dumps(v, ensure_ascii=False)} for k, v in policy.items()])}
    for name in ("КС-1", "КС-2"):
        tables["Поминутно "+name] = pd.read_csv(out/f"episode_{name}.csv")
    book = out/"Результаты_Hybrid_v5.xlsx"
    with pd.ExcelWriter(book, engine="xlsxwriter", datetime_format="dd.mm.yyyy hh:mm") as writer:
        header = writer.book.add_format({"bold": True, "bg_color": "#19344D",
                                         "font_color": "white", "text_wrap": True})
        for name, frame in tables.items():
            for c in ("dt", "first", "start", "end"):
                if c in frame:
                    frame[c] = pd.to_datetime(frame[c])
            frame.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes(1, 1)
            ws.autofilter(0, 0, len(frame), len(frame.columns)-1)
            ws.set_row(0, 45)
            for i, col in enumerate(frame):
                ws.write(0, i, col, header)
                ws.set_column(i, i, min(75, max(18, len(str(col))+2,
                    max((len(str(v)) for v in frame[col].head(40)), default=0)+2)))
    checked = load_workbook(book, read_only=True, data_only=True)
    for ws in checked:
        for row in ws:
            if any(c.data_type == "e" for c in row):
                raise ValueError("Workbook contains Excel error")
    checked.close()
    vendor = policy["vendor"]
    text = [
        "# Hybrid v5 — результаты выполненного запуска", "",
        "Значения вычислены по сохранённым моделям и замороженной политике, а не заданы вручную.", "",
        "## Частота событий на предполагаемой норме", "",
        normal.to_csv(index=False), "## Первые сигналы КС и группы", "",
        episodes.to_csv(index=False), "## Контрольные суммы", "",
        f"Политика SHA-256: `{digest}`",
        f"vendor статус: {vendor['status']}; SHA-256 манифеста: {vendor['aggregate_sha256']}", "",
        "## Ограничения", "",
        "Высокий уровень возникает только по судье; локальная ветка не заменяет его. "
        "Норма не подтверждена; обучающие цели синтетические. DECIDE — неподтверждённые "
        "ориентиры, не начало дефекта. Оценки опоры нейросетью и детектором не являются дефектацией. "
        "Март и КС уже просмотрены; это не новое внешнее испытание. Bootstrap использует "
        "целые блоки: [0,0] при нуле событий не гарантирует нулевой будущий риск. "
        "Бюджет калибровки не гарантирован на тесте. Финальные веса и OOF-модели имеют "
        "разные обучающие наборы; возможен сдвиг шкалы судьи. Работа непрерывного "
        "агрегата не эквивалентна блокам со сбросом базовой линии."]
    (out/"Отчет_Hybrid_v5.md").write_text("\n".join(text)+"\n", encoding="utf-8")
    print("Exported existing user-run metrics; no new fitting.")


if __name__ == "__main__":
    main()
