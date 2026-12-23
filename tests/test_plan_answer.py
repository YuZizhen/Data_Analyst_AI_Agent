from pathlib import Path

import pytest
from langchain.messages import AIMessage, HumanMessage
from streamlit.testing.v1 import AppTest

from evals.questions import load_table, questions
from evals.run import run_question
from src import agent, table_store
from src.agent import build_analysis_graph
from src.plan_answer import suits_query_plan
from src.tools import AnalysisContext
from test_agent import ScriptedModel
from test_query_plan import SALES, part, plan, where

EAST = where("华东", "地区", "equals", "华东")


class PlanModel(ScriptedModel):
    """Return prepared query plans."""

    def with_structured_output(self, schema):
        kind = schema.__name__

        class Planner:
            def invoke(planner, prompt):
                self.asked.append(kind)
                return self.tables[kind].pop(0)

        return Planner()


def scripted(plans=(), responses=()):
    model = PlanModel(list(responses))
    object.__setattr__(model, "asked", [])
    object.__setattr__(model, "tables", {"QueryPlan": list(plans), "ScopeLabels": []})
    return model


def ask(question, model, tmp_path, *, history=(), prepared=None):
    graph = build_analysis_graph(model, AnalysisContext(load_table("sales"), "sales.csv", tmp_path), use_query_plan=True)
    return graph.invoke({"messages": [*history, HumanMessage(content=question)], "prepared": prepared})


def test_answer_states_the_reading_and_keeps_the_filter_for_a_follow_up(tmp_path):
    state = ask("华东的销售额总和", scripted([plan(**SALES, filters=[EAST])]), tmp_path)
    answer = state["messages"][-1].text
    assert "我的理解" in answer and "「地区」是华东" in answer and "7,830" in answer
    assert state["prepared"].steps[-1]["parameters"] == {"column_name": "地区", "operator": "equals", "value": "华东"}


def test_new_question_drops_the_earlier_temporary_filter(tmp_path):
    first = ask("华东的销售额总和", scripted([plan(**SALES, filters=[EAST])]), tmp_path)
    second = ask("销售额的中位数", scripted([plan(method="median", value_column="销售额")]), tmp_path,
                 history=first["messages"], prepared=first["prepared"])
    assert "562.5" in second["messages"][-1].text and second["prepared"] is None


def test_difference_and_share_show_their_parts(tmp_path):
    difference = {**SALES, "compute": "difference", "parts": part("渠道", "门店", "线上")}
    assert "（门店 10,971 − 线上 7,948）" in ask("门店比线上多卖了多少钱", scripted([plan(**difference)]), tmp_path)["messages"][-1].text
    share = plan(compute="share", filters=[where("销售额超过 800", "销售额", "greater_than", "800")])
    assert "16.7%" in ask("销售额超过 800 的占多少", scripted([share]), tmp_path)["messages"][-1].text


def test_missing_column_is_named_instead_of_replaced(tmp_path):
    state = ask("利润最高的是哪个地区", scripted([plan(task="unsupported", unclear=["利润"])]), tmp_path)
    assert "没有记录「利润」" in state["messages"][-1].text


def test_choosing_an_offered_reading_continues_the_question(tmp_path):
    asked = ask("华东的销售额总和", scripted([plan(**SALES), plan(**SALES)]), tmp_path)
    reply = asked["messages"][-1]
    assert "你是指" in reply.text and "1. 用全部记录" in reply.text
    for answer in ("1", "是的", reply.response_metadata["plan_choice"]["options"][0]["label"]):
        assert "18,919" in ask(answer, scripted(), tmp_path, history=asked["messages"])["messages"][-1].text


def test_missing_column_can_be_replaced_by_a_column_that_the_user_picks(tmp_path):
    asked = ask("利润最高的是哪个地区", scripted([plan(task="unsupported", unclear=["利润"])]), tmp_path)
    assert "1. 改用「销售额」" in asked["messages"][-1].text
    model = scripted([plan(**SALES, group_by="地区", order="highest_first", limit=1)])
    assert "华东" in ask("销售额", model, tmp_path, history=asked["messages"])["messages"][-1].text


def test_added_detail_is_read_together_with_the_original_question(tmp_path):
    asked = ask("华东的销售额", scripted([plan(**SALES), plan(**SALES)]), tmp_path)
    model = scripted([plan(**{**SALES, "method": "mean"}, filters=[EAST])])
    assert "602.31" in ask("算平均值", model, tmp_path, history=asked["messages"])["messages"][-1].text


def test_new_question_after_asking_back_is_not_mixed_with_the_old_one(tmp_path):
    asked = ask("华东的销售额总和", scripted([plan(**SALES), plan(**SALES)]), tmp_path)
    state = ask("销售额的中位数是多少", scripted([plan(method="median", value_column="销售额")]), tmp_path, history=asked["messages"])
    assert "562.5" in state["messages"][-1].text


def test_general_knowledge_is_answered_and_marked(tmp_path):
    reply = AIMessage(content="欧拉公式是 e^(iπ) + 1 = 0。")
    state = ask("欧拉公式是什么", scripted([plan(task="knowledge")], responses=[reply]), tmp_path)
    assert "不是从你的数据算出来的" in state["messages"][-1].text and "e^(iπ)" in state["messages"][-1].text
    state = ask("欧拉公式是什么", scripted([plan(task="unsupported", unclear=["欧拉公式"])], responses=[reply]), tmp_path)
    assert "e^(iπ)" in state["messages"][-1].text


def test_question_about_the_table_is_never_answered_from_knowledge(tmp_path):
    state = ask("华东的销售额是什么水平", scripted([plan(task="knowledge")] * 2), tmp_path)
    assert "不给数字" in state["messages"][-1].text


def test_plan_that_fails_twice_gives_no_number(tmp_path):
    state = ask("华东的销售额总和", scripted([plan(**SALES), plan(**SALES)]), tmp_path)
    assert "不给数字" in state["messages"][-1].text and state["prepared"] is None


@pytest.mark.parametrize("question", ["画出各地区销售额的柱状图", "删除缺失值", "销售额的平均值和中位数", "预览数据"])
def test_other_requests_stay_in_the_default_workflow(question):
    assert not suits_query_plan([HumanMessage(content=question)], load_table("sales"))


def test_follow_up_stays_in_the_default_workflow():
    earlier = [HumanMessage(content="华东的销售额总和"), AIMessage(content="7,830")]
    assert not suits_query_plan([*earlier, HumanMessage(content="那华南呢？")], load_table("sales"))
    assert suits_query_plan([*earlier, HumanMessage(content="华南的平均销售额是多少")], load_table("sales"))


def test_switch_is_off_by_default(tmp_path):
    model = scripted(responses=[AIMessage(content="unused")])
    graph = build_analysis_graph(model, AnalysisContext(load_table("sales"), "sales.csv", tmp_path))
    state = graph.invoke({"messages": [HumanMessage(content="销售额总和是多少")]})
    assert "QueryPlan" not in model.asked and "我的理解" not in state["messages"][-1].text


def test_filter_without_words_in_the_question_is_offered_as_a_choice(tmp_path):
    invented = plan(**SALES, filters=[where("线下", "渠道", "equals", "门店")])
    state = ask("销售额总和是多少", scripted([invented, invented]), tmp_path)
    labels = [option["label"] for option in state["messages"][-1].response_metadata["plan_choice"]["options"]]
    assert labels == ["用全部记录，计算「销售额」的总和。", "只看「渠道」是门店的记录，计算「销售额」的总和。"]


def test_evaluation_scores_the_calculated_result():
    question = next(item for item in questions("dev") if item.id == "q003")
    record = run_question(question, load_table("sales"), scripted([plan(**SALES, filters=[EAST])]), "planned")
    assert (record["route"], record["outcome"]) == ("plan", "correct")
    wrong = run_question(question, load_table("sales"), scripted([plan(**{**SALES, "method": "max"}, filters=[EAST])]), "planned")
    assert wrong["outcome"] == "wrong"


def test_browser_offers_the_options_as_buttons(monkeypatch, tmp_path):
    monkeypatch.setattr(table_store, "DATASET_DIRECTORY", tmp_path / "t")
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    unused = plan(method="mean", value_column="resale_price")
    model = scripted([unused, unused])
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    app.toggle[0].set_value(True).run()
    app.chat_input[0].set_value("BISHAN 的平均转售价").run()
    app.run()
    button = next(item for item in app.button if item.label.startswith("用全部记录"))
    button.click().run()
    app.run()
    assert not app.exception and len(app.session_state.turns) == 2
    assert "我的理解" in app.session_state.turns[1].messages[-1].text


def test_browser_switch_shows_the_reading_and_the_execution_record(monkeypatch, tmp_path):
    monkeypatch.setattr(table_store, "DATASET_DIRECTORY", tmp_path / "t")
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    ranking = plan(method="mean", value_column="resale_price", group_by="town", order="highest_first", limit=1)
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: scripted([ranking]))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    assert not app.toggle[0].value
    app.toggle[0].set_value(True).run()
    app.chat_input[0].set_value("哪个区的平均转售价最高").run()
    app.run()
    assert not app.exception
    assert any("我的理解" in item.value and "BISHAN" in item.value for item in app.markdown)
    trace = app.session_state.turns[0].trace
    assert any("用了全部记录" in detail for detail in app.session_state.turns[0].activity[0].details)
    assert any("请看「我的理解」" in item.value for item in app.caption)
    assert trace["steps"][0]["tool"] == "run_query_plan" and "group_summary" in trace["steps"][0]["evidence"]
