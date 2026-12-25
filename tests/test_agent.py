"""Exercise the graph with prepared query plans: models, influences, predictions, cleaning and several results."""

import numpy as np
import pandas as pd
import pytest
from langchain.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from src.agent import build_agent, build_analysis_graph, build_model, print_answer, tool_artifacts, tool_trace
from src.table_work import split_commands, split_formula
from src.tools import predictions
from src.tools.dataset import AnalysisContext, AnalysisError
from src.tools.importance import feature_importance
from src.tools.predictions import assess_model
from src.tools.relationships import rank_relationships
from evals.questions import load_table
from test_plan_answer import scripted
from test_query_plan import SALES, part, plan, where


class Session:
    """Ask one question after the other about the same table."""

    def __init__(self, frame, tmp_path):
        self.frame, self.output, self.messages, self.prepared, self.events = frame, tmp_path, [], None, []

    def ask(self, question, *plans, replies=()):
        self.model = scripted(list(plans), [AIMessage(content=text) for text in replies])
        graph = build_analysis_graph(self.model, AnalysisContext(self.frame, "table.csv", self.output))
        before = len(self.messages)
        events = list(graph.stream({"messages": [*self.messages, HumanMessage(content=question)], "prepared": self.prepared}, stream_mode=["values", "custom"]))
        self.events = [value for mode, value in events if mode == "custom"]
        state = next(value for mode, value in reversed(events) if mode == "values")
        self.messages, self.prepared = state["messages"], state["prepared"]
        self.artifacts = list(tool_artifacts(self.messages[before:]))
        self.trace = tool_trace(self.messages[before:])
        return self.messages[-1].text


@pytest.fixture
def sales(tmp_path):
    return Session(load_table("sales"), tmp_path)


def test_ollama_can_use_an_installed_model_without_an_openai_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3.5:4b")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11435")
    model = build_model()
    assert isinstance(model, ChatOllama)
    assert model.model == "qwen3.5:4b"
    assert model.base_url == "http://127.0.0.1:11435"
    assert model.num_ctx == 8192
    monkeypatch.setenv("OLLAMA_NUM_CTX", "16384")
    assert build_model().num_ctx == 16384
    assert build_model("ollama", "another-model:latest").model == "another-model:latest"


def test_openai_override_requires_a_key_and_uses_the_requested_model(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_model("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    model = build_model("openai", "other-api-model")
    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "other-api-model"


def test_command_line_answers_with_a_chart(tmp_path, capsys):
    agent = build_agent(scripted([plan(method="mean", value_column="resale_price", group_by="town")]), output_dir=tmp_path)
    print_answer(agent, "画各区平均转售价的柱状图")
    png, = tmp_path.glob("*.png")
    assert "820,000" in (shown := capsys.readouterr().out) and png.name in shown


def test_several_results_come_in_one_reply(sales):
    share = [plan(method="mean", value_column="销售额", filters=[where("华东", "地区", "equals", "华东")]), plan(**SALES, group_by="产品", order="highest_first", limit=1)]
    text = sales.ask("华东的平均销售额是多少？另外哪个产品卖得最多", *share)
    assert text.count("**我的理解：**") == 2 and len(sales.trace) == 2
    text = sales.ask("全部记录里，销售额的平均值、最大值和总和分别是多少", plan(method="mean", value_column="销售额"))
    assert "的最大值是 **947**" in text and "的总和是 **18,919**" in text


def test_a_question_with_two_marks_is_not_cut_into_pieces(sales):
    text = sales.ask("华东卖了多少钱？谢谢", plan(**SALES, filters=[where("华东", "地区", "equals", "华东")]))
    assert "7,830" in text and "---" not in text


def test_cleaning_needs_no_model_and_stays_for_the_next_question(sales):
    sales.frame = pd.concat([sales.frame, sales.frame.head(3)], ignore_index=True)
    text = sales.ask("去掉重复行，然后算销售额总和", plan(**SALES))
    assert "**3** 条完全一样" in text and "**18,919**" in text
    assert "单价" in sales.ask("新增一列 单价 = 销售额 / 数量") and "单价" in sales.prepared.frame
    assert "没有完全一样的行" in sales.ask("有重复的行吗")
    assert "**39** 条" in sales.ask("恢复原始数据") and sales.prepared is None


def test_gaps_are_never_filled_and_the_column_is_the_users_choice(sales):
    sales.frame.loc[[1, 4], "数量"] = np.nan
    sales.frame.loc[[7], "渠道"] = None
    assert "不会往空着的地方填数" in sales.ask("用平均值填充缺失值")
    assert "想按哪一列来删" in sales.ask("删掉有缺失值的行")
    assert "剩下 **34** 条" in sales.ask("1")


def test_a_command_is_followed_even_while_a_question_is_open(sales):
    sales.frame.loc[[1, 4], "数量"] = np.nan
    sales.frame.loc[[7], "渠道"] = None
    sales.ask("删掉有缺失值的行")
    assert "加了一列" in sales.ask("新增一列 单价 = 销售额 / 数量")


def test_column_influences_are_ranked_and_skip_unusable_ones():
    frame = pd.DataFrame({"target": range(1, 7), "negative": range(6, 0, -1), "weak": [1, 3, 2, 2, 3, 1], "constant": 1,
                          "sparse": [1, np.inf, 3, None, None, None], "label": list("AAABBB"), "identifier": [f"id{number}" for number in range(6)]})
    ranking, review = rank_relationships(frame, "target", 5, confirmed=set())
    assert [item["field"] for item in ranking["numeric"]] == ["negative", "weak"] and ranking["numeric"][0]["r"] == pytest.approx(-1)
    assert [item["field"] for item in ranking["categorical"]] == ["label"]
    fields = {item["field"]: item for item in review["fields"]}
    assert fields["constant"]["reasons"] == ["constant"] and fields["sparse"]["reasons"] == ["few_pairs", "many_missing"]
    assert fields["identifier"]["status"] == "excluded"


def test_a_doubtful_column_counts_only_after_the_user_agrees(tmp_path):
    frame = pd.DataFrame({"price": [10, 20, 30, 40, 50, 60], "order_id": [6, 5, 4, 3, 2, 1], "copy": [10, 20, 30, 40, 50, 60], "quantity": [2, 4, 2, 5, 3, 4]})
    session = Session(frame, tmp_path)
    text = session.ask("什么因素影响 price", plan(task="factors", value_column="price"))
    assert "quantity" in text and "先没有算进去" in text
    session.ask("把「order_id」也算进去")
    assert [row["field"] for row in session.artifacts[0]["relationship_ranking"]["numeric"]] == ["order_id", "quantity"]
    review = {row["field"]: row for row in session.artifacts[0]["candidate_review"]["fields"]}
    assert review["order_id"]["reasons"] == ["identifier", "manual_confirmation"] and review["copy"]["status"] == "needs_confirmation"


def test_importance_is_shared_out_and_drawn(tmp_path):
    random = np.random.default_rng(71)
    count = 240
    volume, delivery = random.uniform(5, 30, count), random.uniform(1, 5, count)
    kind = random.choice(["basic", "premium"], count)
    price = 100 + 18 * volume + np.where(kind == "premium", 130, 0) + 16 * delivery
    session = Session(pd.DataFrame({"volume": volume, "item_type": kind, "delivery": delivery, "constant": 1, "price": price,
                                    "price_recorded": price, "post_sale_commission": price * .05}), tmp_path)
    text = session.ask("画出对预测 price 最重要的前 1 个因素，看重要性", plan(task="factors", value_column="price"))
    evidence, review = session.artifacts[0]["feature_importance"], {row["field"]: row for row in session.artifacts[0]["candidate_review"]["fields"]}
    assert "volume" in text and evidence["baseline_wins"] == 3
    assert evidence["factors"][0]["share"] + evidence["other"]["share"] == pytest.approx(1)
    assert review["price_recorded"]["status"] == review["post_sale_commission"]["status"] == "needs_confirmation"
    assert [event["stage"] for event in session.events if event["event"] == "prediction_progress"] == ["fit"] * 3 + ["importance"] * 3
    assert len(list(tmp_path.glob("*.png"))) == 1


def test_prediction_samples_a_large_table(monkeypatch):
    monkeypatch.setattr(predictions, "MAX_MODEL_ROWS", 60)
    frame = pd.DataFrame({"size": np.arange(120), "amount": np.arange(120) * 2 + 50})
    events = []
    _, evidence, review = assess_model(frame, "amount", "evaluate_prediction", notify=events.append, confirmed=set(), model="random_forest", split="random")
    assert evidence["rows"] == 60 and evidence["available_rows"] == review["target_rows"] == 120
    assert (evidence["scores"][0]["train_rows"], evidence["scores"][0]["test_rows"]) == (48, 12)
    assert evidence["validation_mae"] < evidence["baseline_mae"]
    assert [event["stage"] for event in events if event["event"] == "prediction_progress"] == ["fit"]


@pytest.mark.parametrize(("name", "words"), [("decision_tree", "决策树"), ("linear_regression", "线性回归"), ("ridge", "岭回归"), ("random_forest", "随机森林")])
def test_prediction_estimates_a_record_with_the_named_model(tmp_path, name, words):
    session = Session(pd.DataFrame({"size": np.arange(100), "price": 20 + 3 * np.arange(100)}), tmp_path)
    text = session.ask(f"用{words}预测 size 是 44 时的 price，留 25% 测试", plan(task="prediction", value_column="price", filters=[where("size 是 44", "size", "equals", "44")]))
    evidence = session.artifacts[0]["prediction_evaluation"]
    assert evidence["model"] == name and evidence["split_details"]["test_size"] == .25
    assert evidence["estimate"]["value"] == pytest.approx(152, abs=15) and "「size」是44时，「price」估计是" in text
    assert session.prepared is None  # The described case does not select records.


def test_prediction_by_time_keeps_whole_dates_together(tmp_path):
    dates = np.repeat(pd.date_range("2024-01-01", periods=4, freq="MS").strftime("%Y-%m"), [20, 20, 20, 30])
    size = np.tile(np.arange(10), 9)
    session = Session(pd.DataFrame({"month": dates, "size": size, "price": 20 + 3 * size}), tmp_path)
    session.ask("用决策树预测 price，按时间切分", plan(task="prediction", value_column="price"))
    evidence = session.artifacts[0]["prediction_evaluation"]
    assert (evidence["scores"][0]["train_rows"], evidence["scores"][0]["test_rows"]) == (60, 30)


def test_prediction_of_the_future_is_declined_and_a_small_table_is_explained(tmp_path, sales):
    price = plan(task="prediction", value_column="销售额", filters=[where("销售额", "销售额", "is_empty")])
    dated = plan(task="prediction", value_column="销售额", filters=[where("下一月", "日期", "less_than", "2025-01-01")])
    assert "不会预测以后" in sales.ask("预测下个月的销售额", dated) and not sales.artifacts
    small = Session(sales.frame.head(6), tmp_path)
    assert "现在不够" in small.ask("预测一下卖多少", price)
    with pytest.raises(AnalysisError):
        feature_importance(small.frame, "销售额", 3, notify=lambda event: None, confirmed=set())


def test_small_talk_and_previews(sales):
    assert sales.ask("你好", plan(task="chat"), replies=["你好，想看什么？"]) == "你好，想看什么？"
    sales.ask("看前5行")
    assert len(sales.artifacts[0]["ranked_rows"]["rows"]) == 5


def test_a_range_on_its_own_stays_for_the_next_questions(sales):
    sales.ask("只看华东的", plan(task="list_rows", filters=[where("华东", "地区", "equals", "华东")]))
    text = sales.ask("各产品的平均销售额", plan(method="mean", value_column="销售额", group_by="产品"))
    assert "「地区」的条件沿用自前面的问题" in text and "用到 13 条记录" in text
    best = sales.frame[sales.frame["地区"] == "华东"].groupby("产品")["销售额"].mean().sort_values(ascending=False).index
    assert f"第 2 名是 **{best[1]}：" in sales.ask("第二名呢")
    assert f"最高的是 **{best[0]}" in sales.ask("最高的是哪个")


def test_a_new_request_does_not_complete_an_unanswered_one(sales):
    sales.ask("算一下那个东西", plan(task="aggregate", method="sum"), plan(task="aggregate", method="sum"))
    text = sales.ask("各地区的销售额总和画图", plan(**SALES, group_by="地区"))
    assert "7,830" in text and len(list(sales.output.glob("*.png"))) == 1


def test_abilities_are_not_left_to_the_model(sales):
    assert "**画图**" in sales.ask("你能做什么") and sales.messages[-1].response_metadata["plan_next"]


def test_commands_understand_the_meaning_of_a_column():
    frame = pd.DataFrame({"amt": [1, 2, None], "qty": [1, 2, 3]})
    frame.attrs["meanings"] = {"amt": {"zh": "金额", "en": "amount"}, "qty": {"zh": "数量", "en": "quantity"}}
    assert split_commands("删掉没有填金额的记录", frame) == ([{"tool": "drop_missing", "parameters": {"columns": ["amt"]}}], "")
    assert split_formula("新增一列 单价 = 金额 / 数量", frame)[0]["parameters"] == {"column_name": "单价", "expression": "amt / qty"}


def test_two_english_questions_in_one_sentence(sales):
    text = sales.ask("how many records are there and what is the average 销售额", plan(), plan(method="mean", value_column="销售额"))
    assert "**36**" in text and "525.53" in text


def test_a_range_named_after_a_table_stays_as_well(sales):
    sales.ask("各产品的销售额总和", plan(**SALES, group_by="产品"))
    sales.ask("只看华东的", plan(**SALES, group_by="产品", filters=[where("华东", "地区", "equals", "华东")]))
    assert "用到 13 条记录" in sales.ask("画销售额的分布图", plan(task="distribution_chart", value_column="销售额"))


def test_who_asks_for_a_person_and_the_young_are_an_age_group(tmp_path):
    staff = Session(load_table("staff"), tmp_path)
    staff.ask("who has the highest salary", plan(method="sum", value_column="salary", group_by="department", order="highest_first", limit=1))
    assert staff.artifacts[0]["ranked_rows"]["rows"][0][0] == staff.frame.loc[staff.frame.salary.idxmax(), "employee"]
    survey = Session(pd.DataFrame({"年龄段": ["18-25", "26-40"] * 5, "推荐": ["愿意", "不愿意"] * 5}), tmp_path)
    text = survey.ask("年轻人更愿意推荐吗", plan(compute="share", group_by="年龄段", parts=part("推荐", "愿意"), unclear=["年轻人"]))
    assert "没有记录" not in text


def test_a_share_of_two_labels_offers_every_whole(sales):
    crossed = plan(compute="share", parts=[*part("渠道", "线上"), *part("产品", "手机")])
    sales.ask("线上的手机记录占多少", crossed, crossed.model_copy(deep=True))
    options = [option["label"] for option in sales.messages[-1].response_metadata["plan_choice"]["options"]]
    assert len(options) == 3 and sum(option.startswith("用全部记录") for option in options) == 1


def test_advice_starts_with_calculations(sales):
    assert "没有记录" not in sales.ask("给我一些建议") and sales.messages[-1].response_metadata["plan_next"]
