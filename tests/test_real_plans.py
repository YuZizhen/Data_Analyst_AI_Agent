"""Plans that the real model wrote for the messy tables, and what the code has to make of them."""

import pytest
from langchain.messages import HumanMessage

from evals import messy
from src.agent import build_analysis_graph
from src.column_meanings import MEANINGS, Meaning, Meanings, remember_meanings, signature
from src.tools.dataset import AnalysisContext, load_dataset
from test_plan_answer import scripted
from test_query_plan import part, plan, where

NAMES = {
    "orders": {"amt": ("金额", "amount"), "qty": ("数量", "quantity"), "rgn": ("地区", "region"), "chnl": ("渠道", "channel"), "cat": ("类别", "category"), "sts": ("状态", "status")},
    "staff": {"yr_sal": ("年薪", "Annual salary"), "gndr": ("性别", "Gender"), "hire_dt": ("入职日期", "Hire date"), "term_dt": ("离职日期", "Termination date")},
}


@pytest.fixture
def ask(tmp_path):
    MEANINGS.clear()
    messages = []

    def run(table, question, *plans):
        model = scripted(plans)
        model.tables["Meanings"] = [Meanings(columns=[Meaning(column=name, zh=zh, en=en) for name, (zh, en) in NAMES.get(table, {}).items()])]
        frame = load_dataset(messy.build(table)[1])
        graph = build_analysis_graph(model, AnalysisContext(frame, f"{table}.csv", tmp_path))
        messages[:] = graph.invoke({"messages": [*messages, HumanMessage(content=question)]})["messages"]
        return messages[-1].text

    return run


def columns(name, *words):
    return [next(column for column in load_dataset(messy.build(name)[1]) if word in column) for word in words]


def test_the_second_column_of_a_scatter_plot_is_taken_from_the_question(ask):
    answer = ask("orders", "画一下数量和金额的散点图", plan(task="relationship", value_column="amt"))
    assert "None" not in answer and "数量（qty）" in answer and "相关系数" in answer and "换成了箱线图" in answer


def test_a_range_from_an_earlier_question_stands_above_the_result(ask):
    total = {"method": "sum", "value_column": "amt"}
    ask("orders", "只看华东的，一共卖了多少", plan(**total, filters=[where("只看华东的", "rgn", "equals", "华东")]))
    answer = ask("orders", "那2024年呢", plan(filters=[where("2024年", "crt_dt", "in_period", "2024")]))
    if "点一个就行" in answer:
        answer = ask("orders", "1")
    assert answer.startswith("（还是只看「地区（rgn）」是华东的记录）") and "有 308 条没有填「地区（rgn）」" in answer


def test_an_average_per_order_is_no_share(ask):
    answer = ask("orders", "每单平均卖多少钱", plan(method="mean", value_column="amt", compute="share", parts=part("qty", "1")))
    assert "「金额（amt）」的平均值是" in answer


def test_young_people_are_compared_with_the_other_ages(ask):
    age, recommends = columns("survey", "年龄段", "推荐")
    crossed = plan(compute="share", filters=[where("愿意", recommends, "equals", "愿意")], parts=part(age, "18-25"))
    answer = ask("survey", "年轻人更愿意推荐吗", crossed)
    assert all(group in answer for group in ("18-25：48.9%", "26-35", "36-45", "46"))


def test_advice_does_not_complete_an_open_question(ask):
    score, city = columns("survey", "满意度", "城市")
    assert "占谁的" in ask("survey", "成都给5分的占多少", plan(compute="share", parts=part(city, "成都") + part(score, "5")))
    assert "怎么做要由你来定" in ask("survey", "给我一些建议")


def test_the_top_earner_is_answered_with_the_amount_and_the_ties(ask):
    answer = ask("staff", "who earns the most", plan(method="max", value_column="yr_sal", group_by="Dept", order="highest_first", limit=1))
    assert "**210,000**" in answer and "16 records share it" in answer


def test_a_year_is_not_read_from_the_salary(ask):
    wrong = plan(group_by="yr_sal", order="highest_first", limit=1)
    right = plan(group_by="hire_dt", time_grain="year", order="highest_first", limit=1)
    assert "2017: 639" in ask("staff", "Which year did we hire the most people?", wrong, right)


def test_a_filter_without_value_or_words_is_left_out(ask):
    answer = ask("staff", "What percentage of employees are women?",
                 plan(compute="share", parts=part("gndr", "F"), filters=[where("全体员工", columns("staff", "ID")[0], "not_equals")]))
    assert "**50.7%**" in answer


def test_how_sales_are_going_is_about_the_whole(ask):
    answer = ask("orders", "卖得怎么样", plan(method="sum", value_column="amt", group_by="rgn", order="highest_first", limit=1))
    assert "总和是" in answer and "华东" not in answer


def test_a_share_of_orders_counts_orders(ask):
    answer = ask("orders", "天猫的手机订单占多少", *[plan(method="sum", value_column="amt", compute="share", parts=part("chnl", "天猫") + part("cat", "手机"))] * 2)
    assert "占记录数" in answer and "总和" not in answer


def test_monthly_numbers_are_a_development(ask):
    answer = ask("orders", "画出每月的数量", plan(task="distribution_chart", value_column="qty", group_by=columns("orders", "crt_dt")[0], time_grain="month"))
    assert "的月分组" in answer and "「数量（qty）」的总和" in answer


def test_code_meanings_stay_with_their_table():
    MEANINGS.clear()
    first = load_dataset(messy.build("orders")[1])
    other = first.iloc[::-1].reset_index(drop=True)
    remember_meanings(first, {"sts": {"zh": "状态，1=已取消", "en": "status"}})
    assert signature(first.copy()) in MEANINGS and signature(other) not in MEANINGS
