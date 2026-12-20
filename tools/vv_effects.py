"""Plot the paired change in Recall@1 and the SKU bootstrap intervals as SVG."""

import csv
from pathlib import Path
from xml.etree import ElementTree as ET

OUT = Path(__file__).resolve().parents[1] / "reports" / "rtx4090"


def fmt(value):
    return f"{value:+.2f}".replace("-", "−").replace(".", ",")


def render():
    with (OUT / "summary.csv").open(encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if r["kd"] in ("1", "10")]
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox="0 0 1060 433",
        width="1060",
        height="433",
        role="img",
    )
    ET.SubElement(
        svg, "title"
    ).text = "Эффект дистилляции относительно обучения только с ArcFace"
    ET.SubElement(
        svg, "desc"
    ).text = "Изменение Recall@1 в процентных пунктах и 95% интервалы по товарам."
    ET.SubElement(svg, "rect", width="1060", height="433", fill="#ffffff")
    ET.SubElement(
        svg, "rect", x="18", y="84", width="1024", height="42", fill="#A4C9F0"
    )
    for pos in (169, 255, 341):
        ET.SubElement(
            svg, "rect", x="181", y=str(pos), width="861", height="43", fill="#E8F3FF"
        )
    g = ET.SubElement(svg, "g", {"font-family": "Arial, Helvetica, sans-serif"})
    ink, gray = "#000000", "#343B43"

    def label(x, y, text, size=18, color=ink, bold=False, anchor="start"):
        ET.SubElement(
            g,
            "text",
            {
                "x": str(x),
                "y": str(y),
                "font-weight": "bold" if bold else "normal",
                "fill": color,
                "font-size": str(size),
                "text-anchor": anchor,
            },
        ).text = text

    def line(x1, y1, x2, y2, color, width=1):
        ET.SubElement(
            g,
            "line",
            x1=str(x1),
            y1=str(y1),
            x2=str(x2),
            y2=str(y2),
            stroke=color,
            **{"stroke-width": str(width)},
        )

    def x(v):
        return round(553 + 37 * v, 2)

    label(26, 38, "Влияние дистилляции на Recall@1", 25, bold=True)
    label(
        26,
        68,
        "Точка показывает среднее по трём запускам. Линия — 95% интервал по товарам.",
        18,
        gray,
    )
    for x0, text in [
        (26, "Модель"),
        (211, "λ"),
        (282, "Изменение, п.п."),
        (795, "Среднее"),
        (906, "95% интервал"),
    ]:
        label(x0, 111, text, 17, ink, bold=True)
    for y in (126, 212, 298, 384):
        line(25, y, 1034, y, "#B7D1E9")
    for tick in range(-6, 7, 2):
        line(
            x(tick),
            126,
            x(tick),
            384,
            "#6E8BA7" if not tick else "#DEEAF6",
            2 if not tick else 1,
        )
        label(x(tick), 412, str(tick).replace("-", "−"), 17, gray, anchor="middle")
    for i, row in enumerate(rows):
        value, lo, hi = (
            float(row[f])
            for f in ("delta_pp", "paired_class_lo_pp", "paired_class_hi_pp")
        )
        y = 148 + 43 * i
        color = "#124F80" if row["kd"] == "1" else "#343B43"
        if i % 2 == 0:
            label(26, y + 27, row["model"], 20, bold=True)
        label(216, y + 6, row["kd"], 18, color, True, "middle")
        line(x(lo), y, x(hi), y, color, 3)
        for end in (lo, hi):
            line(x(end), y - 6, x(end), y + 6, color, 2)
        ET.SubElement(
            g,
            "circle",
            cx=str(x(value)),
            cy=str(y),
            r="7",
            fill=color,
            stroke="white",
            **{"stroke-width": "1.5"},
        )
        label(833, y + 6, fmt(value), 19, color, True, "middle")
        label(966, y + 6, f"[{fmt(lo)}  …  {fmt(hi)}]", 17, gray, anchor="middle")
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode")


if __name__ == "__main__":
    (OUT / "effects.svg").write_text(render() + "\n", encoding="utf-8")
