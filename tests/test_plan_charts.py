"""Check which chart a question asks for, and that every form can be drawn."""

import pandas as pd
import pytest
from matplotlib.figure import Figure

from src.plan_charts import draw_points, names_nothing, read_chart
from src.plan_executor import run_plan
from test_agent import sales  # noqa: F401
from test_query_plan import SALES, plan


@pytest.mark.parametrize(("question", "text", "form"), [
    ("画各地区销售额总和的柱状图", "各地区销售额总和", "bar"),
    ("每个月的销售额走势，画个折线图", "每个月的销售额走势", "line"),
    ("画销售额的分布直方图", "销售额的分布", "auto"),
    ("各地区的销售额是多少", "各地区的销售额是多少", ""),
    ("各地区的销售额是多少，不用画图", "各地区的销售额是多少", ""),
    ("花钱最多的10个人画出来", "花钱最多的10个人", "auto"),
    ("draw a bar chart of sales by region", "sales by region", "bar")])
def test_question_without_the_words_for_drawing(question, text, form):
    assert read_chart(question) == (text, form)


@pytest.mark.parametrize("question", ["画成图", "换成饼图", "用折线图展示", "画出来", "这个能画图吗", "draw it", "as a pie chart"])
def test_drawing_the_previous_answer(question):
    assert names_nothing(read_chart(question)[0])


@pytest.mark.parametrize(("question", "fields"), [
    ("画各地区的销售额总和", {**SALES, "group_by": "地区"}),
    ("画各产品销售额占比的饼图", {**SALES, "group_by": "产品", "compute": "share"}),
    ("每个月销售额总和的折线图", {**SALES, "group_by": "日期", "time_grain": "month"}),
    ("按渠道分开的每个月销售额总和的折线图", {**SALES, "group_by": "日期", "time_grain": "month", "split_by": "渠道"}),
    ("画销售额的分布图", {"task": "distribution_chart", "value_column": "销售额"}),
    ("画各地区的销售额分布图", {"task": "distribution_chart", "value_column": "销售额", "group_by": "地区"}),
    ("画数量和销售额的散点图", {"task": "relationship", "value_column": "销售额", "group_by": "数量"})])
def test_every_form_is_drawn(sales, question, fields):  # noqa: F811
    text = sales.ask(question, plan(**fields))
    image, = sales.output.glob("*.png")
    assert image.read_bytes().startswith(b"\x89PNG") and "我的理解" in text


def test_drawing_afterwards_needs_no_model(sales):  # noqa: F811
    sales.ask("各地区的销售额总和", plan(**SALES, group_by="地区"))
    assert not list(sales.output.glob("*.png"))
    sales.ask("画成饼图")
    sales.ask("换成柱状图")
    assert len(list(sales.output.glob("*.png"))) == 2


def test_nothing_to_draw_is_said(sales):  # noqa: F811
    assert "没法画成图" in sales.ask("画销售额的总和", plan(**SALES))
    assert "**18,919**" in sales.messages[-1].text and not list(sales.output.glob("*.png"))


def test_averages_are_not_slices_of_a_whole(sales):  # noqa: F811
    text = sales.ask("画各地区平均销售额的饼图", plan(method="mean", value_column="销售额", group_by="地区"))
    assert "换成了更合适的图" in text and list(sales.output.glob("*.png"))


def test_a_score_with_few_steps_is_not_drawn_as_columns_of_points():
    frame = pd.DataFrame({"score": [1, 2, 3, 4, 5] * 40, "pay": range(200)})
    chosen = plan(task="relationship", group_by="score", value_column="pay")
    axes = Figure().add_subplot()
    draw_points(frame, chosen, run_plan(chosen, frame), {"score": "score", "pay": "pay"})(axes)
    assert not axes.collections and [label.get_text() for label in axes.get_xticklabels()] == list("12345")
