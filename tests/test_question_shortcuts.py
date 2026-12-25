from datetime import date

import pandas as pd
import pytest

from src.follow_up import previous_context, read_question
from src.plan_executor import describe_plan, describe_result, run_plan
from src.query_plan import Part, check_plan, make_plan, normalize_plan
from src.question_shortcuts import period_choices, rate_plan
from test_messy_tables import Table, table  # noqa: F401
from test_plan_answer import scripted
from test_query_plan import part, plan, where

SALES = pd.DataFrame({
    "地区": ["华东", "华东", "华南", "华南"] * 6, "品类": ["手机", "电脑"] * 12, "金额": [10, 20, 30, 45] * 6, "满意度": [1, 2, 3, 5] * 6,
    "日期": ["2023-05-01", "2024-05-01"] * 12})


def settled(question, *plans, frame=SALES):
    return make_plan(question, frame, scripted(plans))


@pytest.mark.parametrize("question, today, expected, labels", [
    ("去年卖了多少", date(2024, 6, 1), "2023年卖了多少", []),
    ("去年卖了多少", date(2026, 12, 1), "去年卖了多少", ["去年按 2024年 算", "去年按 2023年 算"]),
    ("今年比去年多卖多少", date(2026, 12, 1), "今年比去年多卖多少", ["今年按 2024年 算，去年按 2023年 算"]),
    ("sales last year", date(2026, 12, 1), "sales last year", ["last year means 2024", "last year means 2023"]),
    ("一共卖了多少", date(2026, 12, 1), "一共卖了多少", [])])
def test_last_year_is_read_from_the_calendar_or_asked_about(question, today, expected, labels):
    text, options = period_choices(question, SALES, today)
    assert text == expected and [label for label, _ in options] == labels


def test_picked_period_continues_the_question(table):  # noqa: F811
    table.frame["crt_dt"] = ["2023-02-01"] * 3 + ["2024-08-01"] * 5
    assert "1. 去年按 2024年 算" in table.ask("去年卖了多少")
    total = plan(method="sum", value_column="amt", filters=[where("2024年", "crt_dt", "in_period", "2024")])
    assert "**300**" in table.ask("1", total, history=table.messages)


def test_rate_uses_the_meaning_of_a_code(table):  # noqa: F811
    table.ask("已取消的订单有多少", plan(filters=[where("已取消", "sts", "equals", "2")]))
    table.ask("2", history=table.messages)
    assert "**25.0%**" in table.ask("取消率是多少", history=table.messages)
    returned = pd.DataFrame({"情况": ["已退货", "正常"] * 3})
    assert run_plan(rate_plan("退货率", returned), returned)["value"] == .5
    assert rate_plan("利润率是多少", SALES) is None


def test_state_that_no_code_explains_offers_the_codes_left(table):  # noqa: F811
    table.ask("已取消的订单有多少", plan(filters=[where("已取消", "sts", "equals", "2")]))
    table.ask("2", history=table.messages)
    answer = table.ask("已完成的有多少", plan(task="unsupported", unclear=["已完成的"]), history=table.messages)
    assert "你说的“已完成”" in answer or "你说的“已完成的”" in answer
    assert "是 0 的" in answer and "是 2" not in answer


def test_every_combination_of_two_columns():
    both = plan(method="sum", value_column="金额", group_by="地区", split_by="品类")
    assert run_plan(both, SALES)["table"] == {"华东 / 手机": 60, "华东 / 电脑": 120, "华南 / 手机": 180, "华南 / 电脑": 270}
    assert "两" not in describe_plan(both, True) and "「地区」和「品类」的每种组合" in describe_plan(both, True)
    one = plan(method="sum", value_column="金额", group_by="地区")
    assert "split_by" in check_plan(one, "每个地区每个品类卖了多少", SALES)[0]
    best = settled("每个地区卖得最好的品类", plan(**both.model_dump(exclude={"order", "limit"}, exclude_defaults=True), order="highest_first", limit=1))["plan"]
    assert best.within and list(run_plan(best, SALES)["table"]) == ["华东 / 电脑", "华南 / 电脑"]


def test_two_numbers_and_a_group_can_be_related():
    numbers = plan(task="relationship", group_by="满意度", value_column="金额")
    text = describe_result(numbers, run_plan(numbers, SALES), True)
    assert "有比较强的关系" in text and "越高，「金额」往往越高" in text and "- 1：10" in text
    groups = run_plan(plan(task="relationship", group_by="地区", value_column="金额"), SALES)
    assert groups["table"] == {"华南": 37.5, "华东": 15} and not groups["numeric"]


def test_share_within_a_group_is_not_a_share_of_everyone():
    filters = [where("华东", "地区", "equals", "华东"), where("手机", "品类", "equals", "手机")]
    outcome = settled("华东的订单里手机占多少", plan(compute="share", filters=filters))
    assert run_plan(outcome["plan"], SALES)["value"] == .5
    outcome = settled("华东手机订单占全部的多少", plan(compute="share", filters=filters))
    assert run_plan(outcome["plan"], SALES)["value"] == .25


def test_small_slips_of_the_model_are_settled():
    frame = SALES.assign(部门=["Engineering", "Sales"] * 12)
    assert not settled("How many engineers are there?", plan(filters=[where("工程师", "部门", "equals", "Engineering")]), frame=frame)["attempts"][0]["problems"]
    between = settled("20到30之间的订单有几个", plan(filters=[where("20到30之间", "金额", "in_period", "20", "30"), where("订单", "地区", "not_equals")]))
    assert between["ready"] and run_plan(between["plan"], SALES)["value"] == 12
    share = normalize_plan(plan(method="count_distinct", value_column="地区", compute="share", parts=part("地区", "华东")), SALES)
    assert run_plan(share, SALES)["value"] == .5


def test_word_that_a_column_records_is_not_missing():
    rejected = plan(task="unsupported", unclear=["满意度"])
    outcome = settled("满意度怎么样", rejected, plan(method="mean", value_column="满意度"))
    assert "'满意度' records" in outcome["attempts"][0]["problems"][0] and outcome["ready"]
    assert "is a value of 地区" in check_plan(plan(task="unsupported", unclear=["华东"]), "华东呢", SALES)[0]
    assert check_plan(plan(task="unsupported", unclear=["利润"]), "利润是多少", SALES) == []


def test_unusual_values_come_with_the_rule_that_found_them(table):  # noqa: F811
    table.frame = pd.DataFrame({"ord_no": range(40), "amt": [*range(10, 49), 900]})
    answer = table.ask("哪些订单金额不正常")
    assert "四分位法" in answer and "高于它的有 1 条" in answer and "「金额（amt）」" in answer


def after(question, chosen):
    from src.plan_answer import context_after
    from langchain.messages import AIMessage
    context = context_after(chosen, run_plan(chosen, SALES), SALES, kept=False)
    return read_question(question, previous_context([AIMessage(content="", response_metadata={"plan_context": context.dump()})]), SALES, None)


def test_short_follow_ups_keep_what_was_measured():
    total = plan(method="sum", value_column="金额", filters=[where("2024", "日期", "in_period", "2024"), where("华南", "地区", "equals", "华南")])
    monthly = after("按月看一下", total).plan
    assert (monthly.group_by, monthly.time_grain, monthly.value_column, len(monthly.filters)) == ("日期", "month", "金额", 2)
    compared = after("比2023年多多少", total).plan
    assert compared.parts == [Part(column="日期", value="2024"), Part(column="日期", value="2023")] and [item.column for item in compared.filters] == ["地区"]
    assert [item.value for item in after("比华东高多少", total).plan.parts] == ["华南", "华东"]
    assert after("by store", total).text == "sum of 金额 by store" or "by store" in after("by store", total).text
    assert after("按部门看平均工资", total).plan is None and after("按部门看平均工资", total).text == "按部门看平均工资"


def test_best_of_every_group_needs_both_columns():
    region_only = plan(method="sum", value_column="金额", group_by="地区", order="highest_first", limit=1)
    assert "inside each group" in check_plan(region_only, "每个地区卖得最好的品类是什么", SALES)[0]
    assert "which one it is" in check_plan(plan(method="sum", value_column="金额"), "华东卖得最好的是什么", SALES)[-1]
    assert "one number" in check_plan(plan(group_by="地区"), "买过两种的客户有多少", SALES)[0]


def test_regular_customers_are_counted(table):  # noqa: F811
    table.frame["客户"] = ["甲", "甲", "乙", "丙", "丙", "丙", "丁", None]
    assert "有 **2** 个「客户」出现了 2 次及以上，占全部 4 个的 50.0%" in table.ask("买了不止一次的客户有多少")
    assert "有 **1** 个" in table.ask("买了三次以上的客户有几个")


def test_unclear_share_offers_both_readings(table):  # noqa: F811
    filters = [where("华东", "rgn", "equals", "华东"), where("20", "amt", "equals", "20")]
    answer = table.ask("华东金额20的占多少", plan(compute="share", filters=filters))
    assert "这个比例是占谁的" in answer
    assert "**25.0%**" in table.ask("1", history=table.messages)


def test_part_and_whole_are_told_apart_by_their_order():
    swapped = plan(compute="share", filters=[where("手机", "品类", "equals", "手机")], parts=part("地区", "华东"))
    chosen = settled("华东的订单里手机占多少", swapped)["plan"]
    assert [item.value for item in chosen.parts] == ["手机"] and [item.column for item in chosen.filters] == ["地区"]


def test_range_of_unusual_values_does_not_stay(table):  # noqa: F811
    table.frame = pd.DataFrame({"ord_no": range(40), "amt": [*range(10, 49), 900]})
    table.ask("哪些订单金额不正常")
    assert "用全部记录" in table.ask("一共多少钱", plan(method="sum", value_column="amt"), history=table.messages)


def test_code_is_shown_with_its_meaning(table):  # noqa: F811
    table.ask("已取消的订单有多少", plan(filters=[where("已取消", "sts", "equals", "2")]))
    assert "「状态（sts）」是2（已取消）的记录" in table.ask("2", history=table.messages)
    assert "「状态=2（已取消）」占记录数" in table.ask("取消率是多少", history=table.messages)


def test_share_in_english_follows_the_sentence():
    frame = pd.DataFrame({"team": ["Sales", "Sales", "Sales", "Support"], "sex": ["F", "M", "M", "F"]})
    women = where("F", "sex", "equals", "F")
    for chosen in (plan(compute="share", filters=[women], parts=part("team", "Sales")), plan(compute="share", parts=[*part("team", "Sales"), *part("sex", "F")])):
        outcome = settled("What share of the sales team are women?", chosen, chosen, frame=frame)
        assert run_plan(outcome["plan"], frame)["value"] == pytest.approx(1 / 3)


def test_reversed_share_is_asked_about(table):  # noqa: F811
    reversed_share = plan(compute="share", filters=[where("金额20", "amt", "equals", "20")], parts=part("rgn", "华东"))
    assert "这个比例是占谁的" in table.ask("华东金额20的占多少", reversed_share)
    assert "**25.0%**" in table.ask("1", history=table.messages)
    assert "**12.5%**" in table.ask("2", history=table.messages[:2])


def test_sentence_after_an_open_range_is_a_new_step(table):  # noqa: F811
    table.frame["crt_dt"] = ["2023-02-01"] * 3 + ["2024-08-01"] * 5
    table.ask("华东一共多少钱", plan(method="sum", value_column="amt", filters=[where("华东", "rgn", "equals", "华东")]))
    assert "要看哪些记录" in table.ask("平均每单多少钱", plan(method="mean", value_column="amt"), history=table.messages)
    monthly = table.ask("按月看一下", history=table.messages)
    assert "2024-08：70" in monthly and "「地区（rgn）」的条件沿用自前面的问题" in monthly


def test_invented_exclusion_is_rejected():
    invented = plan(filters=[where("went out", "地区", "not_equals", "华东")])
    assert "excludes nothing" in check_plan(invented, "How many orders went out?", SALES)[0]
    assert check_plan(plan(filters=[where("not in 华东", "地区", "not_equals", "华东")]), "How many orders are not in 华东?", SALES) == []
    assert check_plan(plan(filters=[where("撇开华东", "地区", "not_equals", "华东")]), "撇开华东有多少订单", SALES) == []
    everyone = settled("病人的平均金额是多少", plan(method="mean", value_column="金额", filters=[where("病人", "地区", "not_equals")]))
    assert everyone["ready"] and not everyone["plan"].filters
