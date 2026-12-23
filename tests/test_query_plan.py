import pandas as pd
import pytest
from langchain_core.tools import ToolException

from evals.questions import BANK, HOLDOUT, expected_values, load_table, questions
from evals.run import numbers_in, score_plan, shows
from src.plan_executor import run_plan
from src.query_plan import EXAMPLES, QueryPlan, check_plan, make_plan, normalize_plan, plan_schema


def where(phrase, column, operator, *values):
    return {"phrase": phrase, "column": column, "operator": operator, "values": list(values)}


def part(column, *values):
    return [{"column": column, "value": value} for value in values]


def plan(**fields):
    return QueryPlan(**{"understanding": "", "task": "aggregate", **fields})


SALES, STAFF = {"method": "sum", "value_column": "销售额"}, {"method": "mean", "value_column": "salary"}
# Correct plans for questions in the bank: the checks must accept them, and the executor must reach the expected answer.
CORRECT_PLANS = {
    "q004": {**SALES, "method": "mean", "filters": [where("去掉华东", "地区", "not_equals", "华东")]},
    "q005": {**SALES, "filters": [where("把华北和西南排除掉", "地区", "not_in", "华北", "西南")]},
    "q006": {**SALES, "method": "mean", "compute": "difference", "parts": part("产品", "电脑", "平板")},
    "q007": {**SALES, "compute": "share", "parts": part("地区", "华东")},
    "q012": {**SALES, "group_by": "日期", "time_grain": "month", "order": "highest_first", "limit": 1},
    "q013": {"filters": [where("线上", "渠道", "equals", "线上"), where("手机", "产品", "equals", "手机")]},
    "q016": {"task": "list_rows", "value_column": "销售额", "method": "max", "order": "highest_first", "limit": 3},
    "q019": {**SALES, "compute": "share", "group_by": "产品"},
    "q024": {**STAFF, "filters": [where("outside Engineering", "department", "not_equals", "engineering")]},
    "q029": {"filters": [where("hired in 2021", "hire_date", "in_period", "2021")]},
    "q034": {"task": "relationship"},
    "q044": {"method": "mean", "value_column": "分数", "filters": [where("2023 年第四季度", "考试日期", "in_period", "2023-Q4")]},
    "q056": {"method": "mean", "value_column": "minutes", "filters": [where("North or South zone", "zone", "in", "North", "South")]},
}


@pytest.mark.parametrize("name", CORRECT_PLANS)
def test_correct_plan_passes_checks_and_reaches_the_expected_answer(name):
    question = next(item for item in questions("dev") if item.id == name)
    frame = load_table(question.table)
    chosen = normalize_plan(plan(**CORRECT_PLANS[name]), frame)
    assert check_plan(chosen, question.text, frame) == []
    result = {**run_plan(chosen, frame), "ordered": chosen.order != "none"}
    assert score_plan(question, result, expected_values(question, frame), frame)


@pytest.mark.parametrize("question, fields, reason", [
    ("销售额总和", {**SALES, "filters": [where("华东", "地区", "equals", "华东")]}, "not in the question"),
    ("去掉华东，平均销售额是多少", {**SALES, "filters": [where("华东", "地区", "equals", "华东")]}, "excludes something"),
    ("华东的销售额总和", SALES, "does not use it"),
    ("华中的销售额总和", {**SALES, "filters": [where("华中", "地区", "equals", "华中")]}, "not a value"),
    ("哪个渠道卖得最差", {**SALES, "group_by": "渠道", "order": "highest_first"}, "lowest_first"),
    ("地区的平均值", {"method": "mean", "value_column": "地区"}, "holds text"),
    ("利润总和", {"method": "sum", "value_column": "利润"}, "do not exist"),
    ("电脑比手机高多少", {**SALES, "compute": "difference", "parts": part("产品", "电脑")}, "exactly two parts"),
    ("三月份的销售额", {**SALES, "filters": [where("三月份", "日期", "in_period", "March")]}, "needs a period"),
    ("销售额和数量有关系吗", {"task": "unsupported"}, "names nothing"),
    ("数量至少 5 的有几单", {"filters": [where("至少 5", "数量", "greater_than", "4")]}, "does not state"),
    ("销售额的中位数", {**SALES, "method": "mean"}, "must be median"),
    ("平均每单卖多少", {**SALES, "method": "mean", "compute": "difference", "parts": part("数量", "总和", "总和")}, "holds numbers"),
    ("手机占多少比例", {**SALES, "compute": "share", "parts": part("产品", "手机", "电脑")}, "Remove the others"),
    ("各产品占比", {**SALES, "compute": "share", "group_by": "产品", "parts": part("地区", "华东", "华南")}, "not both"),
    ("退货率最高的产品", {"method": "sum", "value_column": "数量", "group_by": "产品", "order": "highest_first"}, "No column records"),
    ("数量最多的 4 单", {"task": "list_rows", "value_column": "数量", "order": "lowest_first", "limit": 4}, "highest_first"),
    ("第二季度卖出多少件", {**SALES, "filters": [where("卖出", "数量", "equals", "1")]}, "state none"),
    ("哪个渠道平均更快", {**SALES, "compute": "difference", "parts": part("渠道", "门店", "线上")}, "asks which group"),
    ("每月销售额", {**SALES, "group_by": "日期"}, "needs a time_grain"),
])
def test_wrong_plan_is_rejected_with_a_reason(question, fields, reason):
    frame = load_table("sales")
    assert reason in " ".join(check_plan(normalize_plan(plan(**fields), frame), question, frame))


def test_separate_filters_for_two_labels_mean_either_label():
    frame = load_table("sales")
    chosen = normalize_plan(plan(**SALES, filters=[where("华南", "地区", "equals", "华南"), where("西南", "地区", "equals", "西南")]), frame)
    assert [(item.operator, item.values) for item in chosen.filters] == [("in", ["华南", "西南"])]
    assert run_plan(chosen, frame)["value"] == frame[frame["地区"].isin(["华南", "西南"])]["销售额"].sum()


def test_translated_evidence_is_replaced_by_the_label_in_the_question():
    share = plan(compute="share", filters=[where("在奥斯陆", "city", "equals", "Oslo"), where("salary", "salary", "at_least")])
    outcome = make_plan("What percentage of employees are in Oslo?", load_table("staff"), Planner(share))
    assert outcome["ready"] and [item.phrase for item in outcome["plan"].filters] == ["Oslo"]


def test_number_next_to_the_quoted_words_keeps_the_filter():
    chosen = plan(filters=[where("不及格", "分数", "less_than", "60")])
    outcome = make_plan("不及格（低于 60 分）的有多少人次", load_table("scores"), Planner(chosen))
    assert outcome["ready"] and [item.values for item in outcome["plan"].filters] == [["60"]]


def test_share_of_every_label_becomes_a_share_per_group():
    chosen = normalize_plan(plan(**SALES, compute="share", parts=part("产品", "电脑", "手机", "平板")), load_table("sales"))
    assert (chosen.group_by, chosen.parts) == ("产品", [])


def test_word_for_all_records_is_not_a_filter():
    frame = load_table("deliveries")
    chosen = plan(subject="deliveries", filters=[where("deliveries", "status", "equals", "delivered")])
    assert "is what the question counts" in " ".join(check_plan(normalize_plan(chosen, frame), "How many deliveries were made?", frame))


def test_share_of_a_number_range_is_taken_from_the_other_filters():
    frame = load_table("scores")
    chosen = plan(compute="share", filters=[where("一班", "班级", "equals", "一班"), where("90 分及以上", "分数", "at_least", "90")],
                  parts=part("班级", "90 分及以上"))
    chosen = normalize_plan(chosen, frame)
    assert check_plan(chosen, "一班 90 分及以上的占比", frame) == []
    group = frame[frame["班级"] == "一班"]
    assert run_plan(chosen, frame)["value"] == (group["分数"] >= 90).mean()


def test_numbers_with_thousands_separators_are_numbers():
    frame = pd.DataFrame({"g": ["a", "b"], "v": ["1,200", "300"]})
    chosen = plan(**{**SALES, "value_column": "v"})
    assert check_plan(chosen, "v 的总和", frame) == [] and run_plan(chosen, frame)["value"] == 1500


class Planner:
    def __init__(self, *plans):
        self.plans, self.prompts = list(plans), []

    def with_structured_output(self, schema):
        self.schema = schema
        return self

    def invoke(self, prompt):
        self.prompts.append(prompt)
        answer = self.plans.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def test_rejected_plan_is_corrected_once_with_the_reason():
    model = Planner(plan(**SALES), plan(**SALES, filters=[where("华东", "地区", "equals", "华东")]))
    outcome = make_plan("华东的销售额总和", load_table("sales"), model)
    assert outcome["ready"] and len(model.prompts) == 2
    assert "does not use it" in model.prompts[1]


def test_plan_that_stays_wrong_is_not_run():
    model = Planner(plan(**SALES), ValueError("not JSON"))
    outcome = make_plan("华东的销售额总和", load_table("sales"), model)
    assert not outcome["ready"] and len(outcome["attempts"]) == 2


def test_unsupported_question_is_not_run():
    outcome = make_plan("利润最高的是哪个地区", load_table("sales"), Planner(plan(task="unsupported", unclear=["利润"])))
    assert not outcome["ready"] and len(outcome["attempts"]) == 1


def test_schema_only_allows_existing_columns():
    schema = plan_schema(load_table("sales"))
    complete = {**plan(**SALES).model_dump(), "group_by": "地区"}
    assert schema.model_validate(complete).group_by == "地区"
    with pytest.raises(ValueError):
        schema.model_validate({**complete, "group_by": "利润"})


def test_empty_selection_is_an_error_and_ties_are_kept():
    frame = pd.DataFrame({"g": ["a", "b", "c"], "v": [1, 1, 5]})
    with pytest.raises(ToolException):
        run_plan(plan(method="mean", value_column="v", filters=[where("v above 9", "v", "greater_than", "9")]), frame)
    lowest = plan(method="sum", value_column="v", group_by="g", order="lowest_first", limit=1)
    assert run_plan(lowest, frame)["table"] == {"a": 1, "b": 1}


def test_question_bank_is_complete_and_the_splits_do_not_overlap():
    assert (len(questions("dev")), len(questions("holdout"))) == (100, 40)
    texts = [item[1] for item in (*BANK, *HOLDOUT)] + [text for text, _ in EXAMPLES]
    assert len(texts) == len(set(texts))
    for split in ("dev", "holdout"):
        for question in questions(split):
            answers = expected_values(question, load_table(question.table))
            assert bool(answers) == (question.kind != "ask")
            assert all(pd.notna(answer).all() if isinstance(answer, pd.Series) else pd.notna(answer) for answer in answers)


def test_reply_numbers_match_at_their_shown_precision():
    assert shows(numbers_in("平均 525.53"), 525.5278)
    assert shows(numbers_in("占 41.4%"), 0.41387)
    assert not shows(numbers_in("占 42.4%"), 0.41387)
    assert shows(numbers_in("总计 18,919"), 18919)
