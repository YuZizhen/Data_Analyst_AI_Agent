from pathlib import Path

import pytest
from langchain.messages import HumanMessage
from streamlit.testing.v1 import AppTest

from evals.questions import load_table
from src import agent, table_store
from src.agent import build_analysis_graph
from src.plan_answer import resume_choice
from src.tools.dataset import AnalysisContext
from test_plan_answer import scripted
from test_query_plan import part, plan, where

MADRID = where("Madrid", "city", "equals", "Madrid")
SALARY = {"method": "mean", "value_column": "salary"}


class Chat:
    """Ask several questions in a row, as the browser does."""

    def __init__(self, tmp_path, table="staff"):
        self.frame, self.directory = load_table(table), tmp_path
        self.messages, self.prepared = [], None

    def ask(self, question, *plans):
        self.model = scripted(plans)
        graph = build_analysis_graph(self.model, AnalysisContext(self.frame, "table.csv", self.directory))
        state = graph.invoke({"messages": [*self.messages, HumanMessage(content=question)], "prepared": self.prepared})
        self.messages, self.prepared = state["messages"], state["prepared"]
        return self.messages[-1]

    def plan(self):
        return self.messages[-1].response_metadata["plan_context"]["plan"]

    def labels(self, kind="plan_choice"):
        stored = self.messages[-1].response_metadata.get(kind, {})
        return [option["label"] for option in (stored.get("options", []) if isinstance(stored, dict) else stored)]


@pytest.fixture
def chat(tmp_path):
    chat = Chat(tmp_path)
    chat.ask("Madrid 有多少人", plan(filters=[MADRID]))
    return chat


def average(frame, city=None):
    return f"{(frame if city is None else frame[frame.city == city]).salary.mean():,.2f}".rstrip("0").rstrip(".")


def test_open_follow_up_offers_both_ranges_and_continues_without_the_model(chat):
    rows = (chat.frame.city == "Madrid").sum()
    reply = chat.ask("平均工资是多少", plan(**SALARY))
    assert chat.labels() == [f"只看「city」是Madrid的记录（{rows} 条）", f"看全部记录（{len(chat.frame)} 条）"]
    before = list(chat.messages)
    for answer, city in ((chat.labels()[0], "Madrid"), (chat.labels()[1], None), ("Madrid", "Madrid"), ("只看 Madrid 的", "Madrid"), ("全部", None), ("2", None)):
        chat.messages = [*before]
        assert average(chat.frame, city) in chat.ask(answer).text
        assert not chat.model.asked
    assert "salary" not in reply.text


def test_chosen_range_is_kept_without_asking_again_and_can_be_left_with_one_click(chat):
    chat.ask("平均工资是多少", plan(**SALARY))
    assert "沿用自前面的问题" in chat.ask("1").text
    answer = chat.ask("工龄最长是几年", plan(method="max", value_column="years_of_service"))
    assert not chat.labels() and "「city」的条件沿用自前面的问题" in answer.text
    assert chat.labels("plan_next")[0] == "不限定「city」是Madrid，再算一次"
    assert "用全部记录" in chat.ask(chat.labels("plan_next")[0]).text


@pytest.mark.parametrize("question, city", [
    ("他们的平均工资是多少", "Madrid"), ("这些人的平均工资是多少", "Madrid"), ("那平均工资呢", "Madrid"),
    ("所有人的平均工资是多少", None), ("整体平均工资是多少", None),
])
def test_clear_wording_settles_the_range(chat, question, city):
    assert average(chat.frame, city) in chat.ask(question, plan(**SALARY)).text
    assert not chat.labels()


def test_own_condition_on_the_same_column_replaces_the_earlier_one(chat):
    answer = chat.ask("Oslo 的平均工资是多少", plan(**SALARY, filters=[where("Oslo", "city", "equals", "Oslo")]))
    assert average(chat.frame, "Oslo") in answer.text and "Madrid" not in answer.text and not chat.labels()


def test_comparing_the_filtered_column_covers_every_group(chat):
    ranking = plan(**SALARY, group_by="city", order="highest_first", limit=1)
    assert "共比较 3 组" in chat.ask("哪个城市平均工资最高", ranking).text
    assert chat.labels("plan_next") == ["看完整排名", "画成图"]
    assert chat.ask("看完整排名").text.count("- ") == 3


def test_short_follow_ups_change_only_what_they_name(chat):
    chat.ask("那 Oslo 呢")
    assert not chat.model.asked and [item["values"] for item in chat.plan()["filters"]] == [["Oslo"]]
    chat.ask("那平均工资呢", plan(**SALARY))
    chat.ask("中位数呢")
    assert chat.plan()["method"] == "median" and "Oslo" in chat.messages[-1].text
    chat.ask("按 department 分呢")
    assert chat.plan()["group_by"] == "department" and "Oslo" in chat.messages[-1].text
    chat.ask("最低的是哪个")
    assert (chat.plan()["order"], chat.plan()["limit"]) == ("lowest_first", 1)


def test_new_label_on_another_column_leaves_the_range_open(chat):
    chat.ask("那 Finance 呢")
    both, single = chat.labels()
    assert "Madrid" in both and "Finance" in both and "Madrid" not in single


def test_pointing_at_the_same_records_adds_the_label_without_asking(chat):
    rows = chat.frame[(chat.frame.city == "Madrid") & (chat.frame.department == "Finance")]
    assert f"**{len(rows)}**" in chat.ask("其中 Finance 的呢").text


def test_replacing_a_kept_condition_does_not_bring_the_old_one_back(chat):
    chat.ask("他们的平均工资是多少", plan(**SALARY))
    answer = chat.ask("那 Oslo 呢")
    assert average(chat.frame, "Oslo") in answer.text and "Madrid" not in answer.text


def test_short_question_with_its_own_condition_leaves_the_range_open(chat):
    chat.ask("那 Finance 的平均工资呢", plan(**SALARY, filters=[where("Finance", "department", "equals", "Finance")]))
    assert len(chat.labels()) == 2


def test_same_question_again_and_the_next_place_need_no_model(tmp_path):
    chat = Chat(tmp_path)
    first = chat.ask("哪个 city 平均工资最高", plan(**SALARY, group_by="city", order="highest_first", limit=1))
    assert chat.ask("再算一次").text == first.text
    second = chat.frame.groupby("city").salary.mean().sort_values().index[-2]
    assert f"- {second}：" in chat.ask("第二名呢").text


def test_statistic_after_a_table_keeps_the_grouping(tmp_path):
    chat = Chat(tmp_path)
    chat.ask("每个 city 有多少人", plan(group_by="city"))
    assert chat.ask("那平均工资呢", plan(**SALARY)).text.count("- ") == 3


def test_pronoun_refers_to_the_group_that_was_named(tmp_path):
    chat = Chat(tmp_path)
    chat.ask("哪个 city 平均工资最高", plan(**SALARY, group_by="city", order="highest_first", limit=1))
    winner = chat.frame.groupby("city").salary.mean().idxmax()
    answer = chat.ask("那里有多少人", plan())
    assert f"**{(chat.frame.city == winner).sum()}**" in answer.text and winner in answer.text


def test_period_is_read_by_the_model_and_replaces_the_earlier_period(tmp_path):
    chat = Chat(tmp_path, "sales")
    sales = {"method": "sum", "value_column": "销售额"}
    chat.ask("三月份卖了多少钱", plan(**sales, filters=[where("三月份", "日期", "in_period", "2024-03")]))
    answer = chat.ask("那四月份呢", plan(filters=[where("四月份", "日期", "in_period", "2024-04")]))
    assert "2024-04" in answer.text and "2024-03" not in answer.text and "「销售额」的总和是" in answer.text


def test_share_within_the_earlier_range(chat):
    share = plan(compute="share", parts=part("department", "Finance"))
    chat.ask("他们里面 Finance 占多少", share)
    rows = chat.frame[chat.frame.city == "Madrid"]
    assert f"（{(rows.department == 'Finance').sum()} ÷ {len(rows)}）" in chat.messages[-1].text


def test_browser_shows_the_ranges_as_buttons(monkeypatch, tmp_path):
    monkeypatch.setattr(table_store, "DATASET_DIRECTORY", tmp_path / "t")
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    price = plan(method="mean", value_column="resale_price")
    model = scripted([plan(filters=[where("BISHAN", "town", "equals", "BISHAN")]), price])
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    for question in ("BISHAN 有多少条", "平均转售价是多少"):
        app.chat_input[0].set_value(question).run()
        app.run()
    assert any(item.value == "这个问题要看哪些记录？点一个就行。" for item in app.markdown)
    next(item for item in app.button if item.label.startswith("只看「town」是BISHAN")).click().run()
    app.run()
    assert not app.exception and len(app.session_state.turns) == 3
    assert "沿用自前面的问题" in app.session_state.turns[-1].messages[-1].text
    assert any(item.label.startswith("不限定「town」") for item in app.button)
    assert not any("看全部记录" in item.label for item in app.button)


def test_reference_covers_one_question_and_a_choice_covers_the_following_ones(chat):
    chat.ask("他们的平均工资是多少", plan(**SALARY))
    chat.ask("平均工龄是多少", plan(method="mean", value_column="years_of_service"))
    assert len(chat.labels()) == 2
    chat.ask("1")
    chat.ask("平均工资是多少", plan(**SALARY))
    assert not chat.labels()


def test_greeting_does_not_repeat_the_question_back(chat):
    chat.ask("平均奖金是多少", plan(task="unsupported", unclear=["奖金"]))
    before = [*chat.messages, HumanMessage(content="你好")]
    assert chat.labels() and resume_choice(before, None, chat.frame, None) is None


def test_english_question_with_a_chinese_column_is_answered_in_english(tmp_path):
    answer = Chat(tmp_path, "sales").ask("What is the average 销售额?", plan(method="mean", value_column="销售额"))
    assert "The average of 销售额 is" in answer.text and "My reading" in answer.text


def test_pronoun_waits_for_the_open_question(chat):
    chat.ask("哪个 department 平均工资最高", plan(**SALARY, group_by="department", order="highest_first", limit=1))
    options = chat.labels()
    assert "请先点一个" in chat.ask("那里有多少人").text and chat.labels() == options
    assert "Madrid" in chat.ask("1").text
    assert "「department」" in chat.ask("那里有多少人", plan()).text


def test_place_word_refers_to_the_earlier_condition(chat):
    assert average(chat.frame, "Madrid") in chat.ask("那里的平均工资是多少", plan(**SALARY)).text
