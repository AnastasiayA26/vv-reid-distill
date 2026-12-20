"""Create a self-contained retrieval report from measured results."""

import csv
import html
import json
from pathlib import Path

from vv_effects import render

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/rtx4090"


def table_data(key):
    with (OUT / f"{key}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x, n=2):
    if x == "":
        return "—"
    return f"{float(x):.{n}f}".replace(".", ",").replace("-", "−")


def diff(x, n=2):
    return ("+" if float(x) > 0 else "") + num(x, n)


def pair(row, col, n=2, sd=None):
    v = row[sd or col + "_sd"]
    return num(row[col], n) + (f" ± {num(v, n)}" if v else "")


def delta(row):
    return (
        diff(row["delta_pp"]) + " ± " + num(row["delta_pp_sd"])
        if row["kd"] not in ("", "0")
        else "—"
    )


def table(head, rows, accent=0):
    def tr(cells, el):
        return (
            "<tr>"
            + "".join(
                f"<{el}"
                + (' class="primary"' if i == accent else "")
                + ">"
                + html.escape(str(c))
                + f"</{el}>"
                for i, c in enumerate(cells)
            )
            + "</tr>"
        )

    return (
        '<div class="scroll"><table><thead>'
        + tr(head, "th")
        + "</thead><tbody>"
        + "".join(tr(row, "td") for row in rows)
        + "</tbody></table></div>"
    )


STYLE = """
:root {
    color-scheme: light;
    --ink: #000000;
    --text: #111111;
    --muted: #454c56;
    --line: #B7D1E9;
    --accent: #124F80;
}
* { box-sizing: border-box }
html { scroll-padding-top: 24px }
body {
    max-width: 1096px;
    margin: 0 auto;
    padding: 0 36px 80px;
    background: white;
    color: var(--text);
    font: 17px/1.58 Arial, Helvetica, sans-serif;
    -webkit-font-smoothing: antialiased;
}
header { padding: 54px 0 0 }
h1, h2, h3 { color: var(--ink); font-weight: 650; letter-spacing: -.025em; line-height: 1.15; text-wrap: balance }
h1 { margin: 0 0 18px; font-size: clamp(32px, 4.7vw, 48px) }
h2 { font-size: clamp(25px, 3.2vw, 32px); margin: 48px 0 14px; padding-top: 32px; border-top: 1px solid var(--line) }
h2#quality { margin-top: 0; border-top: 0 }
h3 { font-size: 22px; margin: 34px 0 12px }
p { max-width: 855px; margin: 12px 0; text-wrap: pretty }
header p { max-width: 825px; font-size: 19px; line-height: 1.5 }
b, strong { color: var(--ink); font-weight: 620 }
a { color: var(--accent); text-decoration: none }
a:hover { text-decoration: underline; text-underline-offset: 4px }
nav { display: flex; flex-wrap: wrap; gap: 8px 22px; padding: 16px 0; margin-top: 26px; border-block: 1px solid var(--line); font-size: 15px; font-weight: 500 }
table { width: 100%; border-collapse: separate; border-spacing: 0; line-height: 1.4; font-size: 15px; font-variant-numeric: tabular-nums }
th, td { padding: 10px 12px; text-align: right; border-bottom: 1px solid var(--line); white-space: nowrap }
th:first-child, td:first-child { text-align: left; padding-left: 8px }
th { background: #A4C9F0; color: #000000; font-size: 14px; font-weight: 600; vertical-align: bottom }
td { background: white }
tbody tr:nth-child(even) td { background: #E8F3FF }
td.primary { color: var(--ink); font-weight: 650 }
tr:hover td { background: #D4E9FF }
.scroll { overflow-x: auto; margin: 20px 0 14px }
.chart { margin: 22px 0 12px; overflow-x: auto }
.chart svg { display: block; width: 100%; height: auto; min-width: 725px }
small, .aside, #out { display: block; color: var(--muted); font-size: 15px }
details { margin: 1.2em 0 }
summary { font-weight: 560; color: var(--accent); cursor: pointer }
form { display: flex; flex-wrap: wrap; gap: 12px 20px; margin: 16px 0 10px }
label { display: grid; gap: 5px; font-size: 14px; color: var(--muted); width: min(320px,100%) }
input, select { font: inherit; font-size: 16px; width: 100%; padding: 9px 10px; border: 1px solid #B7D1E9; border-radius: 6px; background: white; color: var(--ink) }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 3px }
code { font-size: .92em; overflow-wrap: anywhere }
@media (max-width: 720px) {
    body { font-size: 16px; padding: 0 18px 42px }
    header { padding-top: 30px }
    header p { font-size: 17px }
    nav { gap: 8px 15px; margin-top: 20px; font-size: 14px }
    h2 { margin-top: 32px; padding-top: 24px }
    th, td { padding: 9px 8px; font-size: 14px }
    #list td:first-child { min-width: 138px; overflow-wrap: anywhere }
    th:first-child, td:first-child { position: sticky; left: 0; border-right: 1px solid var(--line); min-width: 114px; max-width: 40vw; white-space: normal; overflow-wrap: break-word }
}
@media print {
    body { padding: 0; font-size: 10.5pt }
    nav, form, #out, #sku { display: none }
    header { padding: 0 }
    h1 { font-size: 26pt }
    h2, h3 { break-after: avoid }
    h2 { font-size: 18pt; margin-top: 15pt; padding-top: 12pt }
    .scroll, .chart { overflow: visible }
    .chart, tr { break-inside: avoid }
    .chart svg { min-width: 0 }
    th, td { font-size: 8pt; padding: 5px 3px; white-space: normal }
}
"""


def effect_text(summary):
    runs = {x["kd"]: x for x in summary if x["model"] == "ConvNeXt-Tiny"}
    if "10" not in runs:
        return ""
    a, b = runs["1"], runs["10"]
    change = float(b["R1_pct"]) - float(a["R1_pct"])
    seeds = sorted(
        (
            s
            for s in table_data("seeds")
            if s["model"] == b["model"] and s["kd"] == "10"
        ),
        key=lambda s: int(s["seed"]),
    )
    gain = [int(s["fixed"]) - int(s["lost"]) for s in seeds]
    assert len(gain) == 3
    detail = (
        f"Число верных ответов изменилось на {diff(gain[0], 0)}, {diff(gain[1], 0)} и "
        f"{diff(gain[2], 0)} на сидах 42, 43 и 44 соответственно. "
    )
    if sum(gain) == 1:
        detail += "За три прогона по одним и тем же 1 862 снимкам получился всего один дополнительный верный ответ. "
    if min(gain) < 0 < max(gain):
        detail += "Устойчивого прироста я не увидела."
    return (
        f"Для ConvNeXt-Tiny я отдельно проверила, что даст увеличение λ с 1 до 10. "
        f"Средний Recall@1 изменился на {diff(change)} п.п. и составил {pair(b, 'R1_pct')}%. "
        f"По сравнению с обучением без учителя разница составила {delta(b)} п.п. "
        + detail
    )


def make():
    records = {
        n: table_data(n)
        for n in (
            "summary",
            "seeds",
            "inference",
            "graphs",
            "products",
            "confusions",
            "training",
            "precision",
            "recheck",
        )
    }
    summary = records["summary"]
    sections = []
    add = sections.append

    def h(key, title):
        add(f'<h2 id="{key}">{title}</h2>')

    def p(t, aside=False):
        add(('<p class="aside">' if aside else "<p>") + t + "</p>")

    def t(head, rows, accent=0):
        add(table(head, rows, accent))

    teacher = summary[0]
    students = summary[1:]
    kd = [r for r in students if r["kd"] == "1"]
    rows = [teacher] + kd
    assert len(rows) == 4 and len(summary) in (9, 10)
    extra = bool(effect_text(summary))
    rep, res, conv = kd
    best = max(students, key=lambda r: float(r["R1_pct"]))

    def lat(src, b):
        return [
            r
            for r in records[src]
            if r["batch"] == str(b) and r["run"] != "v2_resnet50_kd0"
        ]

    hw = lat("inference", 1)
    graphs = lat("graphs", 1)
    assert len(hw) == 4 and [r["model"] for r in hw] == [r["model"] for r in rows]
    assert len(records["training"]) == (9 if extra else 6) and len(
        records["seeds"]
    ) == (28 if extra else 25)

    def ms(r):
        return pair(r, "mean_ms", 3, "sd_between_runs_ms")

    def key(r):
        return r["model"] + (f" (λ = {r['kd']})" if r["kd"] else "")

    add(
        '<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Поиск товаров по фотографии</title><style>'
        + STYLE
        + "</style></head><body>"
    )
    add("<header><h1>Поиск товаров по фотографии</h1>")
    p(
        f"На 1 862 снимках <b>{key(best)}</b> верно определила товар в {num(best['R1_pct'])}% случаев. "
        f"У учителя C‑RADIOv4‑H точность составила {num(teacher['R1_pct'])}%. "
        f"При переходе на ResNet‑50 время обработки снимка на RTX 4090 сократилось "
        f"с {num(hw[0]['mean_ms'])} до {num(hw[2]['mean_ms'])} мс."
    )
    add(
        "<nav>"
        + "".join(
            f'<a href="#{k}">{n}</a>'
            for k, n in [
                ("quality", "Точность"),
                ("seeds", "Повторяемость"),
                ("time", "Скорость"),
                ("outputs", "Расхождения"),
                ("gallery", "Галерея"),
                ("errors", "Товары"),
                ("analysis", "Разбор причин"),
                ("method", "Методика"),
            ]
        )
        + "</nav></header>"
    )
    h("quality", "Точность поиска")
    p(
        "Модель получает фотографию упаковки и ищет похожую в каталоге. Recall@1 показывает, как часто первый найденный снимок относится к нужному товару."
    )
    p(
        "В каталоге 107 товаров, по пять фотографий каждого. Все запросы относятся к 54 товарам, которых модель не видела при обучении. Для учеников привожу среднее и стандартное отклонение по трём запускам."
    )
    t(
        ["Модель", "λ", "Recall@1, %", "Recall@5, %", "mAP", "Δ к λ = 0, п.п."],
        [
            [
                r["model"],
                r["kd"] or "—",
                pair(r, "R1_pct"),
                pair(r, "R5_pct"),
                pair(r, "mAP", 3),
                delta(r),
            ]
            for r in summary
        ],
        2,
    )
    p(
        "Recall@5 учитывает попадание в первые пять снимков. mAP зависит от позиций всех подходящих эталонов в выдаче. Коэффициент λ задаёт вес дистилляции. При λ = 0 ученик обучается только по меткам товаров.",
        True,
    )
    p(
        f"У ConvNeXt-Tiny дистилляция с λ = 1 дала в среднем {diff(conv['delta_pp'])} п.п. На сиде 42 модель потеряла 62 правильных ответа, на сиде 43 прибавила 9, на сиде 44 прибавила 57. Эффект сильно зависит от инициализации. ConvNeXt стартовала с весов ImageNet-22k, дообученных на ImageNet-1k. У исходных моделей иная инициализация, поэтому разницу между архитектурами нельзя приписать одной дистилляции."
    )
    if extra:
        p(effect_text(summary))
    h("seeds", "Устойчивость результата")
    add('<div class="chart">' + render() + "</div>")
    p(
        "Для каждого сида отдельно вычла Recall@1 модели с λ = 0 из результата с учителем. Положительное число означает, что ученик стал чаще находить нужную упаковку. Все значения в таблице приведены в процентных пунктах."
    )
    paired = [r for r in students if r["kd"] != "0"]

    def seeds_of(r):
        return [
            z
            for z in records["seeds"]
            if (z["model"], z["kd"]) == (r["model"], r["kd"])
        ]

    t(
        ["Модель", "λ", "42", "43", "44", "Среднее ± σ", "95% ДИ по товарам"],
        [
            [
                r["model"],
                r["kd"],
                *[diff(s["delta_pp"]) for s in seeds_of(r)],
                delta(r),
                f"{diff(r['paired_class_lo_pp'])} … {diff(r['paired_class_hi_pp'])}",
            ]
            for r in paired
        ],
        5,
    )
    p(
        "У RepViT умеренная дистилляция помогла во всех трёх запусках. При этом интервал по товарам включает ноль. С другим ассортиментом эффект может измениться. У ResNet‑50 средний результат повышается за счёт первого запуска. При λ = 10 ResNet‑50 теряет точность во всех трёх парах."
    )
    p(
        "Разброс между сидами и интервал по товарам отвечают на разные вопросы. Для интервала 10 000 раз выбирала с возвращением 54 товара и сохраняла все их кадры, одинаковые для обеих моделей. Сиды фиксированы. Такой расчёт учитывает сходство соседних кадров, но не гарантирует перенос результата на новый каталог.",
        True,
    )
    h("time", "Сколько времени и памяти занимает распознавание")
    p(
        "Измерила один проход энкодера на свободной RTX 4090 с 24 ГиБ памяти. Брала по одному снимку и по 32 за раз. Ниже указано время всего батча в миллисекундах. Снимки уже находятся на GPU. Чтение файлов, детектор и поиск по каталогу в это время не входят."
    )
    t(
        [
            "Модель",
            "1 снимок, мс",
            "p95, мс",
            "32 снимка, мс",
            "На один из 32, мс",
            "Ускорение при B=1",
        ],
        [
            [
                a["model"],
                ms(a),
                num(a["p95_ms"]),
                ms(b),
                num(b["per_image_ms"], 3),
                num(a["speedup"], 1) + "×",
            ]
            for a, b in zip(hw, lat("inference", 32), strict=True)
        ],
        1,
    )
    p(
        "В каждой ячейке с ± показаны среднее и выборочное стандартное отклонение средних по трём сериям. p95 взят по всем замерам при одном снимке. Для каждой архитектуры ученика измеряла веса с λ = 1 и сидом 42. Дополнительный контроль ResNet‑50 без учителя приведён в CSV.",
        True,
    )
    add("<h3>Число параметров и пик памяти</h3>")
    t(
        [
            "Модель",
            "Млн параметров",
            "Сокращение",
            "FP32, МиБ",
            "Пик B=1, МиБ",
            "Пик B=32, МиБ",
        ],
        [
            [
                a["model"],
                num(float(a["params"]) / 1e6),
                num(a["fewer_params_pct"]) + "%" if i else "—",
                num(a["fp32_MiB"], 1),
                num(a["peak_MiB"], 1),
                num(b["peak_MiB"], 1),
            ]
            for i, (a, b) in enumerate(zip(hw, lat("inference", 32), strict=True))
        ],
        4,
    )
    p(
        "Для сопоставимости размер весов в FP32 считаю как число параметров × 4 байта. Сокращение считаю относительно полного энкодера C‑RADIOv4‑H. Пик VRAM замерен через torch.cuda.max_memory_allocated с моделью, входом и промежуточными тензорами. Резерв аллокатора и контекст CUDA сюда не входят. Для RepViT свернула ветви свёрток перед замером.",
        True,
    )
    add("<h3>Что даёт CUDA Graph</h3>")
    p(
        "В обычном PyTorch малые модели тратили почти одинаковое время на один снимок и на батч из 32. Проверила, как меняется задержка, если записать последовательность операций один раз и повторять её на буферах фиксированного размера."
    )
    t(
        [
            "Модель",
            "Обычный режим, мс",
            "CUDA Graph, мс",
            "Ускорение к учителю¹",
            "CUDA Graph B=32, мс",
        ],
        [
            [a["model"], ms(a), ms(g), num(g["speedup"], 1) + "×", ms(b)]
            for a, g, b in zip(hw, graphs, lat("graphs", 32), strict=True)
        ],
        2,
    )
    p(
        "¹ В колонке ускорения сравниваю модели при B=1 в режиме CUDA Graph. Для каждой формы входа проверила выход графа относительно обычного прямого прохода. Показатели относятся к серверу. Задержку системы на самом роботе ещё предстоит измерить.",
        True,
    )

    h("outputs", "Когда ученик и учитель отвечают по-разному")
    p(
        "Сравнила первый товар в выдаче ученика и учителя на каждом из 1 862 запросов. Если модели выбрали разные фотографии одного товара, ответ совпал. В последних трёх столбцах показано среднее число запросов за запуск."
    )
    t(
        [
            "Модель и вес дистилляции",
            "Разные ответы",
            "Δ Recall@1, п.п.",
            "Прав только ученик",
            "Прав только учитель",
            "Ошиблись по-разному",
        ],
        [
            [
                key(r),
                num(r["disagree_pct"]) + "%",
                diff(r["vs_teacher_pp"]),
                num(r["only_student"], 1),
                num(r["only_teacher"], 1),
                num(r["both_wrong_diff"], 1),
            ]
            for r in students
        ],
        1,
    )
    p(
        f"У ResNet‑50 с λ = 1 и учителя первый ответ различается в среднем в {num(res['different'], 1)} случаях. Разрыв в точности составляет {num(abs(float(res['vs_teacher_pp'])))} п.п. Две модели могут одинаково часто отвечать верно и ошибаться на разных товарах."
    )
    add("<h3>Сходство самих векторов</h3>")
    p(
        "Для тех же снимков сравнила нормированные векторы ученика S и учителя T до поиска по каталогу. Относительное отличие равно 100 × ‖S − T‖F / ‖T‖F. Оно может превышать 100%. Поворот пространства признаков меняет эту величину, хотя расстояния между товарами могут остаться прежними."
    )
    t(
        [
            "Модель",
            "λ",
            "Относительное L2, %",
            "Средний косинус",
            "Запас сходства",
            "Recall@1, %",
        ],
        [
            [
                r["model"],
                r["kd"],
                num(r["relative_L2_pct"]),
                num(r["cosine"], 3),
                num(r["margin"], 3),
                num(r["R1_pct"]),
            ]
            for r in students
        ],
        2,
    )
    p(
        "Запас сходства равен разности между косинусами для лучшего правильного и лучшего чужого эталона. При отрицательном запасе модель ставит чужой товар выше правильного.",
        True,
    )
    h("gallery", "Сколько фотографий нужно на товар")
    p(
        "Сначала меняла только число фотографий на товар, сохраняя состав каталога. Для всех вариантов взяла одни и те же 1 800 запросов. Часть кадров пришлось исключить, чтобы они не попадали одновременно и в галерею, и в запросы. В таблице приведён Recall@1 в процентах."
    )
    t(
        ["Модель", "1 фото", "2 фото", "3 фото", "5 фото", "10 фото", "До 20 фото"],
        [
            [key(r), *[num(r[f"k{k}_pct"]) for k in (1, 2, 3, 5, 10, 20)]]
            for r in summary
        ],
        4,
    )
    p(
        f"Для ResNet‑50 с λ = 1 переход с одной фотографии на пять дал {diff(float(res['k5_pct']) - float(res['k1_pct']))} п.п., а с пяти на десять ещё {diff(float(res['k10_pct']) - float(res['k5_pct']))} п.п. В последнем столбце 2 119 разных кадров вместо 2 140, поскольку для части товаров не набралось двадцати уникальных снимков."
    )
    add("<h3>Что меняется при расширении каталога</h3>")
    p(
        "Затем зафиксировала пять эталонов и вернулась ко всем 1 862 запросам. Сначала искала среди 54 новых товаров, потом добавила 53 знакомых. При таком сравнении меняется только набор конкурирующих товаров."
    )
    t(
        ["Модель", "54 товара, %", "107 товаров, %", "Разница, п.п."],
        [
            [key(r), num(r["R1_54_pct"]), num(r["R1_pct"]), diff(r["extra_gallery_pp"])]
            for r in summary
        ],
        3,
    )
    h("errors", "Какие упаковки сложно различить")
    common = next(
        r
        for r in records["confusions"]
        if r["model"] == teacher["model"]
        and r["sku"] == "barilla_penne"
        and r["pred"] == "barilla_phalaphele"
    )
    add("<h3>Две коробки Barilla</h3>")
    p(
        f"В {common['errors']} из {common['out_of']} запросов с Penne учитель выбрал Farfalle. На этих кадрах видна боковая сторона коробки, а название сорта напечатано мелко. Следующим шагом я бы сравнила случайные эталоны с набором обязательных ракурсов, включая лицевую сторону и торец."
    )
    products = records["products"]
    pr = {(r["model"], r["kd"], r["sku"]): r for r in products}
    codes = sorted({r["sku"] for r in products})
    assert len(codes) == 54

    def product_rows(code):
        return [pr[(r["model"], r["kd"], code)] for r in rows]

    ordered = sorted(
        codes, key=lambda code: sum(float(r["R1_pct"]) for r in product_rows(code))
    )
    p(
        "Ниже пять товаров с самым низким средним Recall@1 по учителю и трём ученикам с λ = 1. В столбцах показана доля правильных ответов в процентах."
    )
    t(
        ["Товар", "Запросов", *[r["model"] for r in rows]],
        [
            [
                c,
                product_rows(c)[0]["n_queries"],
                *[num(r["R1_pct"], 1) for r in product_rows(c)],
            ]
            for c in ordered[:5]
        ],
    )
    add(
        '<section id="sku"><h3>Все 54 товара</h3><form onsubmit="return false"><label>Режим<select id="pick">'
        + "".join(
            f'<option value="{i}"'
            + (" selected" if i == 5 else "")
            + ">"
            + html.escape(key(r))
            + "</option>"
            for i, r in enumerate(summary)
        )
        + '</select></label><label>Поиск<input id="search" type="search" placeholder="barilla"></label></form><span id="out"></span><div id="list"></div></section>'
    )
    add(
        "<noscript>При отключённом JavaScript полная разбивка доступна в products.csv.</noscript>"
    )
    catalog = []
    for r in summary:
        entries = sorted(
            (pr[r["model"], r["kd"], c] for c in codes),
            key=lambda x: float(x["R1_pct"]),
        )
        catalog.append(
            [
                [
                    x["sku"],
                    x["n_queries"],
                    num(x["R1_pct"]),
                    diff(x["delta_pp"]) if r["kd"] not in ("", "0") else "—",
                    num(x["diff_vs_teacher_pct"]),
                    x["most_confused"] or "—",
                    x["count"],
                ]
                for x in entries
            ]
        )
    add(
        "<script>const rows="
        + json.dumps(catalog, ensure_ascii=False).replace("<", r"\u003c")
        + """;
const pick=document.getElementById("pick"),search=document.getElementById("search");
function update(){
const matches=rows[Number(pick.value)].filter(r=>r[0].toLowerCase().includes(search.value.trim().toLowerCase()));
const box=document.createElement("div");box.className="scroll";
const table=document.createElement("table");box.append(table);
const head=table.createTHead().insertRow(),body=table.createTBody();
for(const x of ['Товар','Запросов','R@1, %','Δ к λ = 0, п.п.','Разных с учителем, %','Чаще всего путает с','Ошибок в паре']){const c=document.createElement("th"); c.textContent=x;head.append(c)}
for(const row of matches){const tr=body.insertRow();for(const d of row)tr.insertCell().textContent=d}
document.getElementById("list").replaceChildren(box);
document.getElementById("out").textContent="Показано "+matches.length+" из 54. Число ошибок в паре суммируется по всем запускам выбранного режима.";
}
pick.onchange=search.oninput=update;update();
</script>"""
    )
    h("analysis", "Почему эффект различается")
    p(
        f"<b>RepViT.</b> При λ = 1 модель в среднем исправляет {num(rep['fixed'], 1)} прежних ошибок, но теряет {num(rep['lost'], 1)} правильных ответов. Разница соответствует приросту {diff(rep['delta_pp'])} п.п. В исходной проверке эффективный ранг признаков снизился с 54 до 34. Упрощение представления здесь совместимо с лучшим поиском."
    )
    strong = next(r for r in students if r["model"] == "ResNet-50" and r["kd"] == "10")
    ctl = next(r for r in students if r["model"] == "ResNet-50" and r["kd"] == "0")
    p(
        f"<b>ResNet‑50.</b> Без помощи учителя модель уже достигает {num(ctl['R1_pct'])}%. При λ = 10 косинус с учителем растёт с {num(ctl['cosine'], 3)} до {num(strong['cosine'], 3)}, а запас между правильным и чужим эталоном сокращается с {num(ctl['margin'], 3)} до {num(strong['margin'], 3)}. Recall@1 при этом меняется на {diff(strong['delta_pp'])} п.п."
    )
    p(
        "Возможное объяснение состоит в том, что сильное притяжение к признакам учителя мешает различать близкие упаковки. Это согласуется с сокращением запаса, но причинную связь такой эксперимент не устанавливает. Чтобы проверить гипотезу, можно менять вес дистилляции только на примерах, где учитель путает два товара."
    )
    p(
        f"<b>ConvNeXt‑Tiny.</b> При λ = 1 точность выросла у {conv['sku_improved']} товаров и снизилась у {conv['sku_declined']}. У остальных среднее число распознанных снимков не изменилось. В таблицах выше видны и разброс по запускам, и чувствительность к составу каталога."
    )
    if extra:
        high = next(
            r for r in summary if r["model"] == "ConvNeXt-Tiny" and r["kd"] == "10"
        )
        p(
            f"При увеличении λ с 1 до 10 у ConvNeXt-Tiny среднее косинусное сходство с учителем изменилось с {num(conv['cosine'], 3)} до {num(high['cosine'], 3)}. Запас сходства с правильным товаром изменился с {num(conv['margin'], 3)} до {num(high['margin'], 3)}. В среднем на 1 862 запросах по сравнению с λ = 0 модель исправила {num(high['fixed'], 1)} прежних ошибок и допустила {num(high['lost'], 1)} новых."
        )
        shifts = sorted(
            (pr[conv["model"], "10", code] for code in codes),
            key=lambda x: float(x["delta_pp"]),
        )
        add("<h3>Где у ConvNeXt-Tiny сильнее всего изменился результат</h3>")
        p(
            f"При λ = 10 по сравнению с λ = 0 точность выросла у {high['sku_improved']} товаров "
            f"и снизилась у {high['sku_declined']}. Ниже я выбрала по два товара с наибольшим "
            "приростом и падением. Для каждого товара усреднила Recall@1 по трём сидам."
        )
        t(
            [
                "Товар",
                "Запросов",
                "λ = 0, %",
                "λ = 1, %",
                "λ = 10, %",
                "Δ к λ = 0, п.п.",
            ],
            [
                [
                    x["sku"],
                    x["n_queries"],
                    *[
                        num(pr[conv["model"], w, x["sku"]]["R1_pct"])
                        for w in ("0", "1", "10")
                    ],
                    diff(x["delta_pp"]),
                ]
                for x in [*shifts[-2:][::-1], *shifts[:2]]
            ],
            5,
        )
    h("method", "Как повторить сравнение")
    p(
        f"Начала с 18 готовых учеников серии v2. Повторно вычислила выходы всех моделей на тех же изображениях и сверила разбиение для семи протоколов. Для ConvNeXt‑Tiny провела {len(records['training'])} запусков. При одинаковом сиде во всех вариантах λ совпадают начальная проекция и порядок батчей. На тесте использовала веса последней эпохи."
    )
    if extra:
        p(
            "Три дополнительных запуска ConvNeXt-Tiny с λ = 10 прошли на другой RTX 4090. "
            "Я перенесла готовые признаки учителя и сверила контрольные суммы всех 6 423 вырезок. "
            "Время инференса и пик памяти для сравнения архитектур измеряла на первой карте."
        )
    p(
        "Для 3 152 вырезок из 53 обучающих классов подготовила по 16 вариантов. Замороженный учитель видел каждый вариант в разрешении 384 × 384, ученик получал ту же вырезку после уменьшения до 224 × 224. Функция потерь равна ArcFace + λ × (1 − cos). В батче восемь товаров по четыре снимка. Обучение длилось 100 эпох по 98 шагов. Для ConvNeXt использовала AdamW с начальным шагом 0,0001, косинусным расписанием до 0,000001 и смешанной точностью."
    )
    p(
        f"Для 49 из 54 проверочных товаров эталоны и запросы взяты из разных видео. Для остальных пяти после эталонов пропущено пять кадров. Для всех {len(records['seeds'])} моделей использовала одни и те же запросы и одну галерею в рамках каждого протокола."
    )
    checks = records["recheck"]
    p(
        f"При повторном расчёте для учителя и 18 ранее обученных моделей поменялось {sum(int(r['changed_top1']) for r in checks)} ответов из {19 * 1862:,} по сравнению с архивом. В журнале загрузки C‑RADIO есть предупреждение о двух дополнительных буферах нормализации. На 1 862 контрольных запросах у учителя изменилось {next(r['changed_top1'] for r in checks if r['run'] == 'teacher')} ответов.".replace(
            "35,378", "35 378"
        )
    )
    p(
        "Замеры выполняла по одной модели в процессе, без параллельного обучения. Перед каждой серией проверяла отсутствие других вычислительных процессов и загрузку ниже 10%. После прогрева синхронизировала CUDA на каждом шаге. Для учителя провела по 100 замеров при B=1 и 50 при B=32 в каждой из трёх серий. Для учеников соответственно 300 и 200. В режиме CUDA Graph вход и выход имеют фиксированные размеры."
    )
    p(
        "Основные метрики рассчитаны с автоприведением типов в PyTorch. Для замеров скорости веса учеников переведены в FP16. У учителя веса остались в FP32 с автоприведением. Дополнительно сравнила точность исходной модели и варианта для инференса с сидом 42."
    )
    t(
        ["Чекпойнт", "AMP, %", "FP16, %", "Сменили ответ", "Косинус выходов"],
        [
            [
                r["run"],
                num(r["amp_R1_pct"]),
                num(r["fp16_R1_pct"]),
                r["changed_vs_amp"],
                num(r["cosine_amp_fp16"], 6),
            ]
            for r in records["precision"]
        ],
    )
    p(
        "Полные таблицы лежат в reports/rtx4090. Время каждого вызова сохранено в reports/rtx4090/benchmarks. Команды для воспроизведения приведены в docs/rtx4090.md.",
        True,
    )
    add("</body></html>")
    (OUT / "report.html").write_text(
        "\n".join(sections).rstrip() + "\n", encoding="utf-8"
    )
    return records


if __name__ == "__main__":
    make()
    print(OUT / "report.html")
