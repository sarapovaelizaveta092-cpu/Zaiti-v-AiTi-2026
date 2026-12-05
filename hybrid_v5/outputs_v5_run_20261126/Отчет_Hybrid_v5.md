# Hybrid v5 — результаты выполненного запуска

Значения вычислены по сохранённым моделям и замороженной политике, а не заданы вручную.

## Частота событий на предполагаемой норме

split,level,monitoring_hours,events,events_per_100h,bootstrap90_low,bootstrap90_high,active_minutes,within_budget,status
calibration,warning,188.8,0,0.0,0.0,0.0,0,True,ASSUMED_NORMAL_PREVIOUSLY_INSPECTED_DEVELOPMENT
calibration,alarm,165.2,0,0.0,0.0,0.0,0,True,ASSUMED_NORMAL_PREVIOUSLY_INSPECTED_DEVELOPMENT
test,warning,180.93333333333334,0,0.0,0.0,0.0,0,True,ASSUMED_NORMAL_PREVIOUSLY_INSPECTED_DEVELOPMENT
test,alarm,158.31666666666666,0,0.0,0.0,0.0,0,True,ASSUMED_NORMAL_PREVIOUSLY_INSPECTED_DEVELOPMENT

## Первые сигналы КС и группы

source,level,first,local_group,nn_group,lead_to_UNCONFIRMED_reference_min,status
КС-1,warning,2021-01-05 09:08:00,КВД передняя,КНД задняя,300.0,NO_CONFIRMED_ONSET_LABEL_PREVIOUSLY_INSPECTED
КС-1,alarm,2021-01-05 10:07:00,КВД передняя,КНД задняя,241.0,NO_CONFIRMED_ONSET_LABEL_PREVIOUSLY_INSPECTED
КС-2,warning,2022-01-16 11:07:00,КВД передняя,КВД передняя,694.0,NO_CONFIRMED_ONSET_LABEL_PREVIOUSLY_INSPECTED
КС-2,alarm,2022-01-16 11:07:00,КВД передняя,КВД передняя,694.0,NO_CONFIRMED_ONSET_LABEL_PREVIOUSLY_INSPECTED

## Контрольные суммы

Политика SHA-256: `5a6ecd6903803798ea98c4ad0c17a511b404d8e70368ad0fb019ab7e04d73382`
vendor статус: HASHED; SHA-256 манифеста: d8f043d2df684df310f20a688010dd5c998ff294a2f7930a217107048be378f2

## Ограничения

Высокий уровень возникает только по судье; локальная ветка не заменяет его. Норма не подтверждена; обучающие цели синтетические. DECIDE — неподтверждённые ориентиры, не начало дефекта. Оценки опоры нейросетью и детектором не являются дефектацией. Март и КС уже просмотрены; это не новое внешнее испытание. Bootstrap использует целые блоки: [0,0] при нуле событий не гарантирует нулевой будущий риск. Бюджет калибровки не гарантирован на тесте. Финальные веса и OOF-модели имеют разные обучающие наборы; возможен сдвиг шкалы судьи. Работа непрерывного агрегата не эквивалентна блокам со сбросом базовой линии.
