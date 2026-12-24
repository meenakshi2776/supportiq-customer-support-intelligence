"""Altair charts. All share one look and take plain data frames."""

import altair as alt
import pandas as pd

from supportiq.ui.theme import BAR, INK, LINE, MUTED, SEQUENTIAL

FONT = "Public Sans, sans-serif"


def _style(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(font=FONT, background="transparent")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=INK,
            titleColor=MUTED,
            titleFontWeight="normal",
            labelFontSize=12.5,
            titleFontSize=12.5,
            gridColor=LINE,
            domain=False,
            ticks=False,
            labelPadding=8,
            labelLimit=220,
        )
        .configure_legend(
            orient="top",
            title=None,
            labelColor=INK,
            labelFontSize=12.5,
            symbolType="square",
            symbolStrokeWidth=0,
        )
        .configure_header(labelColor=INK, title=None, labelFontSize=12.5)
    )


def bars(
    data: pd.DataFrame,
    label: str,
    value: str,
    total: int | None = None,
    title: str = "Tickets",
    colour: str = BAR,
) -> alt.Chart:
    """Ranked horizontal bars with the value written at the end."""
    data = data.copy()
    data["text"] = [f"{v:,}  ({v / total:.0%})" if total else f"{v:,}" for v in data[value]]
    base = alt.Chart(data).encode(
        y=alt.Y(f"{label}:N", sort=None, title=None),
        x=alt.X(
            f"{value}:Q",
            axis=None,
            scale=alt.Scale(domainMax=float(data[value].max()) * (1.55 if total else 1.28)),
        ),
        tooltip=[alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{value}:Q", format=",", title=title)],
    )
    marks = base.mark_bar(color=colour, height=18, cornerRadiusEnd=4)
    text = base.mark_text(align="left", dx=6, color=INK, fontSize=12.5).encode(text="text:N")
    return _style((marks + text).properties(height=max(30 * len(data), 60)))


def share_bars(
    data: pd.DataFrame, label: str, series: str, order: list[str], colours: dict[str, str]
) -> alt.Chart:
    """Horizontal bars that each add up to 100%."""
    data = data.copy()
    data["rank"] = data[series].map({name: i for i, name in enumerate(order)})
    data["share"] = data["tickets"] / data.groupby(label)["tickets"].transform("sum")
    data = data.sort_values([label, "rank"])
    data["end"] = data.groupby(label)["share"].cumsum()
    data["mid"] = data["end"] - data["share"] / 2
    data["text"] = data["share"].map(lambda v: f"{v:.0%}" if v >= 0.07 else "")
    data["light"] = data[series].isin(["Negative", "High", "Positive"])
    lead = data[data["rank"] == 0].set_index(label)["share"]
    rows = sorted(data[label].unique(), key=lambda name: -lead.get(name, 0))
    y = alt.Y(f"{label}:N", sort=rows, title=None)
    marks = (
        alt.Chart(data)
        .mark_bar(height=22, stroke="white", strokeWidth=2)
        .encode(
            y=y,
            x=alt.X("tickets:Q", stack="normalize", title=None, axis=alt.Axis(format=".0%", tickCount=4)),
            color=alt.Color(f"{series}:N", scale=alt.Scale(domain=order, range=[colours[o] for o in order])),
            order=alt.Order("rank:Q"),
            tooltip=[
                alt.Tooltip(f"{label}:N"),
                alt.Tooltip(f"{series}:N"),
                alt.Tooltip("tickets:Q", format=",", title="Tickets"),
                alt.Tooltip("share:Q", format=".1%", title="Share"),
            ],
        )
    )
    text = (
        alt.Chart(data)
        .mark_text(fontSize=12)
        .encode(
            y=y,
            x=alt.X("mid:Q"),
            text="text:N",
            color=alt.condition("datum.light", alt.value("white"), alt.value(INK)),
        )
    )
    return _style((marks + text).properties(height=34 * len(rows) + 30))


def trend(
    data: pd.DataFrame, value: str, title: str, percent: bool, daily: bool, long: bool = False
) -> alt.Chart:
    """One measure over time with a crosshair readout."""
    number = ".0%" if percent else ",d"
    when = "%d %b %Y" if long else "%a %d %b" if daily else "%a %d %b, %H:%M"
    hover = alt.selection_point(
        fields=["period"], nearest=True, on="pointerover", empty=False, clear="pointerout"
    )
    x = alt.X(
        "period:T",
        title=None,
        axis=alt.Axis(
            format="%d %b %Y" if long else "%a %d %b",
            grid=False,
            tickCount=6 if long else "day",
            labelOverlap=True,
        ),
    )
    base = alt.Chart(data).encode(x=x)
    line = base.mark_line(color=BAR, strokeWidth=2, point=daily and {"color": BAR, "size": 60}).encode(
        y=alt.Y(
            f"{value}:Q",
            title=title,
            axis=alt.Axis(format=number, tickCount=5, **({} if percent else {"tickMinStep": 1})),
            scale=alt.Scale(zero=True),
        )
    )
    tooltip = [
        alt.Tooltip("period:T", format=when, title="Period"),
        alt.Tooltip(f"{value}:Q", format=".1%" if percent else ",d", title=title),
        alt.Tooltip("tickets:Q", format=",", title="All tickets"),
    ]
    rule = (
        base.mark_rule(color=MUTED)
        .encode(opacity=alt.condition(hover, alt.value(0.6), alt.value(0)), tooltip=tooltip)
        .add_params(hover)
    )
    dots = line.mark_point(color=BAR, filled=True, size=80).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0))
    )
    return _style((line + dots + rule).properties(height=300))


def heatmap(
    data: pd.DataFrame,
    x: str,
    y: str,
    value: str,
    text: str,
    x_order,
    y_order,
    x_title: str | None = None,
    y_title: str | None = None,
    tooltip=None,
    maximum=1.0,
) -> alt.Chart:
    data = data.assign(dark=data[value] > maximum * 0.55)
    base = alt.Chart(data).encode(
        x=alt.X(
            f"{x}:N",
            sort=x_order,
            title=x_title,
            axis=alt.Axis(orient="top", labelAngle=0 if len(x_order) <= 6 else -35),
        ),
        y=alt.Y(f"{y}:N", sort=y_order, title=y_title),
        tooltip=tooltip or [x, y, text],
    )
    cells = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color(f"{value}:Q", legend=None, scale=alt.Scale(range=SEQUENTIAL, domain=[0, maximum]))
    )
    labels = base.mark_text(fontSize=12.5).encode(
        text=f"{text}:N", color=alt.condition("datum.dark", alt.value("white"), alt.value(INK))
    )
    return _style((cells + labels).properties(height=42 * len(y_order) + 60))


def model_comparison(data: pd.DataFrame) -> alt.Chart:
    """Cross-validation score with its spread, and the held-out score."""
    long = pd.concat(
        [
            data.assign(score=data["cv_macro_f1"], measure="Cross-validation"),
            data.assign(score=data["test_macro_f1"], measure="Held-out test"),
        ]
    )
    order = data.sort_values("cv_macro_f1", ascending=False)["model"].tolist()
    y = alt.Y("model:N", sort=order, title=None)
    spread = (
        alt.Chart(data.assign(lo=data.cv_macro_f1 - data.cv_std, hi=data.cv_macro_f1 + data.cv_std))
        .mark_rule(color=BAR, strokeWidth=2, opacity=0.5)
        .encode(y=y, x=alt.X("lo:Q", title="Macro F1", axis=alt.Axis(tickCount=5)), x2="hi:Q")
    )
    points = (
        alt.Chart(long)
        .mark_point(size=110, filled=True, opacity=1)
        .encode(
            y=y,
            x=alt.X("score:Q", title="Macro F1", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(tickCount=5)),
            color=alt.Color(
                "measure:N",
                scale=alt.Scale(domain=["Cross-validation", "Held-out test"], range=[BAR, "#e08a1e"]),
            ),
            shape=alt.Shape(
                "measure:N",
                scale=alt.Scale(domain=["Cross-validation", "Held-out test"], range=["circle", "diamond"]),
            ),
            tooltip=["model:N", "measure:N", alt.Tooltip("score:Q", format=".3f")],
        )
    )
    return _style((spread + points).properties(height=44 * len(data) + 50))


def confidence_chart(bins: pd.DataFrame) -> alt.Chart:
    """Stated confidence against how often the model was right."""
    diagonal = (
        alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
        .mark_line(color=MUTED, strokeDash=[4, 4], strokeWidth=1)
        .encode(x="x:Q", y="y:Q")
    )
    axis = alt.Axis(format=".0%", tickCount=5)
    points = (
        alt.Chart(bins)
        .mark_line(color=BAR, strokeWidth=2, point={"color": BAR, "size": 80, "filled": True})
        .encode(
            x=alt.X("mean_confidence:Q", title="Confidence shown by the model", axis=axis),
            y=alt.Y("accuracy:Q", title="Actually correct", axis=axis),
            tooltip=[
                alt.Tooltip("mean_confidence:Q", format=".0%", title="Confidence"),
                alt.Tooltip("accuracy:Q", format=".0%", title="Correct"),
                alt.Tooltip("tickets:Q", format=",", title="Test tickets"),
            ],
        )
    )
    return _style((diagonal + points).properties(height=300))
