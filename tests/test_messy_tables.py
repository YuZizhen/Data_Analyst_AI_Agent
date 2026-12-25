from io import BytesIO

import pandas as pd
import pytest
from langchain.messages import HumanMessage

from evals import messy
from src.agent import build_analysis_graph
from src.column_meanings import MEANINGS, Meaning, Meanings, is_unclear
from src.csv_reader import read_csv_export
from src.query_plan import Part, describe_table
from src.table_overview import asks_overview
from src.table_store import TableStore
from src.tools.dataset import AnalysisContext
from src.tools.dataset import load_dataset
from test_plan_answer import scripted
from test_query_plan import plan, where


def read(text, encoding="utf-8"):
    return read_csv_export(BytesIO(text.encode(encoding)))


@pytest.mark.parametrize("name", messy.TABLES)
def test_messy_export_is_read_like_the_clean_table(name):
    clean, path = messy.build(name)
    frame = load_dataset(path)
    assert len(frame) == len(clean)
    amounts = {"orders": ("amt", "金额"), "staff": ("yr_sal", "salary"), "survey": ("Q4.您平均每月的消费金额（元）", "消费"),
               "clinic": ("nl", "年龄"), "parcels": ("dlvry_days", "days")}
    labels = {"orders": ("rgn", "地区"), "staff": ("Dept", "dept"), "survey": ("Q1.您的年龄段是？", "年龄段"),
              "clinic": ("yblx", "医保"), "parcels": ("prod_ctgry", "kind")}
    dates = {"orders": ("crt_dt", "日期"), "staff": ("term_dt", "left"), "clinic": ("jzrq", "日期"), "parcels": ("ship_dt", "sent")}
    shown, wanted = amounts[name]
    assert pd.to_numeric(frame[shown]).sum() == pytest.approx(clean[wanted].sum())
    assert frame[shown].isna().sum() == clean[wanted].isna().sum()
    shown, wanted = labels[name]
    assert frame[shown].value_counts().to_dict() == clean[wanted].value_counts().to_dict()
    if name in dates:
        shown, wanted = dates[name]
        assert pd.to_datetime(frame[shown]).equals(pd.to_datetime(clean[wanted]).rename(shown))


@pytest.mark.parametrize("cells, expected", [
    (["1.2万", "3千", "500"], [12000, 3000, 500]), (["(1,200)", "300"], [-1200, 300]), (["15%", "20%"], [15, 20]),
])
def test_amounts_are_read_as_people_write_them(cells, expected):
    frame, _ = read("name,amount\n" + "\n".join(f'a{number},"{cell}"' for number, cell in enumerate(cells)))
    assert frame["amount"].tolist() == expected


@pytest.mark.parametrize("cells", [["$5", "¥5", "$7"], ["15%", "20", "30%"], ["01/02/2025", "03/02/2025"], ["3-5", "6-8"], ["A1", "B2"]])
def test_values_that_could_mean_two_things_stay_as_they_are(cells):
    frame, _ = read("name,value\n" + "\n".join(f"a{number},{cell}" for number, cell in enumerate(cells)))
    assert frame["value"].tolist() == cells


def test_codes_keep_their_zeros_and_ordinary_labels_stay_apart():
    frame, notes = read("code,city,place\n" + "\n".join(["007,吉林,x", "012,吉林市,y", "100,吉林,x", "101,吉林市,y"]))
    assert frame["code"].tolist() == ["007", "012", "100", "101"] and frame["city"].nunique() == 2 and not notes


def test_notes_are_saved_with_the_table(tmp_path):
    store = TableStore(tmp_path / "t")
    entry = store.save_original("a.csv", "店,额\n东店,1元\n东店,1元\n合计,2元\n".encode("gbk"))
    saved = store.list()[entry.key]
    assert saved.rows == 2 and any("GBK" in note for note in saved.notes) and any("合计" in note for note in saved.notes)
    assert store.read(saved).attrs["repeated"] == 1


@pytest.mark.parametrize("name, unclear", [
    ("amt", True), ("crt_dt", True), ("jzrq", True), ("yr_sal", True), ("Q3.您对本次服务的整体满意度（1-5分）", True),
    ("resale_price", False), ("floor_area_sqm", False), ("hire_date", False), ("销售额", False), ("department", False),
])
def test_only_unclear_names_need_an_explanation(name, unclear):
    assert is_unclear(name) == unclear


class Table:
    def __init__(self, tmp_path):
        self.frame, self.directory = pd.DataFrame({
            "ord_no": [f"D{number}" for number in range(8)] , "rgn": ["华东", "华东", "华南", "华南", None, "华东", "华南", "华东"],
            "amt": [10, 20, None, 40, 50, 60, 70, 80], "sts": [0, 1, 1, 1, 2, 2, 1, 1]}), tmp_path
        MEANINGS.clear()

    def ask(self, question, *plans, history=()):
        model = scripted(plans)
        model.tables["Meanings"] = [Meanings(columns=[
            Meaning(column="amt", zh="金额", en="amount"), Meaning(column="rgn", zh="地区", en="region"), Meaning(column="sts", zh="状态", en="status")])]
        graph = build_analysis_graph(model, AnalysisContext(self.frame, "orders.csv", self.directory))
        self.messages = graph.invoke({"messages": [*history, HumanMessage(content=question)]})["messages"]
        return self.messages[-1].text


@pytest.fixture
def table(tmp_path):
    return Table(tmp_path)


def test_answer_explains_the_column_and_counts_the_missing_values(table):
    answer = table.ask("华南一共卖了多少钱", plan(method="sum", value_column="amt", filters=[where("华南", "rgn", "equals", "华南")]))
    assert "「金额（amt）」的总和是 **110**" in answer
    assert "有 1 条没有填「金额（amt）」" in answer and "有 1 条没有填「地区（rgn）」" in answer
    assert "金额 / amount" in describe_table(table.frame)


def test_unexplained_code_is_asked_about_instead_of_guessed(table):
    answer = table.ask("已取消的订单有多少", plan(filters=[where("已取消", "sts", "equals", "2")]))
    assert "没有说明各代表什么" in answer and "“已取消”" in answer and "是 2 的（2 条）" in answer
    assert "**2**" in table.ask("2", history=table.messages)
    assert "**5**" in table.ask("状态是 1 的有多少", plan(filters=[where("状态是 1", "sts", "equals", "1")]))


def test_missing_values_and_different_values_can_be_counted(table):
    assert "**1**" in table.ask("有多少条没有填地区", plan(filters=[where("没有填地区", "rgn", "is_empty")]))
    assert "一共有 **2** 个不同的「地区（rgn）」" in table.ask("涉及几个地区", plan(method="count_distinct", value_column="rgn"))


def test_repeated_rows_can_be_left_out_with_one_click(tmp_path):
    table = Table(tmp_path)
    table.frame = pd.concat([table.frame, table.frame.head(2)], ignore_index=True)
    table.frame.attrs["repeated"] = 2
    answer = table.ask("一共卖了多少钱", plan(method="sum", value_column="amt"))
    assert "**360**" in answer
    label = table.messages[-1].response_metadata["plan_next"][0]["label"]
    assert label == "去掉重复的 2 行再算"
    assert "**330**" in table.ask(label, history=table.messages) and "去掉重复的行" in table.messages[-1].text


def test_a_code_is_explained_only_once(table):
    cancelled = plan(filters=[where("已取消", "sts", "equals", "2")])
    table.ask("已取消的订单有多少", cancelled)
    table.ask("2", history=table.messages)
    assert "**2**" in table.ask("已取消的有几单", plan(filters=[where("已取消", "sts", "equals", "已取消")]))
    assert "2 is 已取消" in describe_table(table.frame)
    assert "2（已取消）：2" in table.ask("各个状态有多少单", plan(group_by="sts"))
    # Another word for the same code may be a mistake of the model.
    assert "“退款”" in table.ask("退款的订单有多少", plan(filters=[where("退款", "sts", "equals", "2")]))


def test_rate_can_be_the_share_of_a_code(table):
    answer = table.ask("退款率是多少", plan(task="unsupported", unclear=["退款率"]))
    assert "3. 算「状态（sts）」是 2 的占比" in answer
    assert "**25.0%**" in table.ask("3", history=table.messages)


def test_two_periods_can_be_compared(table):
    table.frame["crt_dt"] = ["2023-02-01"] * 3 + ["2024-08-01"] * 5
    parts = [Part(column="crt_dt", value="2024-H2"), Part(column="crt_dt", value="2023")]
    answer = table.ask("2024年下半年比2023年多卖多少", plan(method="sum", value_column="amt", compute="difference", parts=parts))
    assert "高 **270**，也就是高 900.0%" in answer


def test_condition_that_the_measure_is_filled_in_changes_nothing(table):
    answer = table.ask("平均金额是多少", plan(method="mean", value_column="amt", filters=[where("金额", "amt", "not_empty")]))
    assert "用全部记录" in answer and "有 1 条没有填" in answer


def test_overview_describes_the_table_without_a_plan(table):
    table.frame.attrs.update(notes=("「amt」的写法带有 ¥，已读成数字。",), repeated=1)
    answer = table.ask("这份数据有什么问题吗？")
    assert "**8** 行、**4** 列" in answer and "| amt | 金额 | 数字，10 到 80 | 1（12.5%） |" in answer
    assert "有 1 行和别的行完全一样" in answer and "0、1、2 代表什么" in answer and "「金额（amt）」的写法带有 ¥" in answer
    assert "华东：42.5" in table.ask(table.messages[-1].response_metadata["plan_next"][0]["label"], history=table.messages)


@pytest.mark.parametrize("question, expected", [
    ("介绍一下这份数据", True), ("缺失情况怎么样？", True), ("哪些列有空值", True), ("What is this table about?", True),
    ("有多少订单没有填地区", False), ("数据里有多少人", False), ("华东的数据怎么样", False), ("哪个地区缺失最多", False)])
def test_only_questions_about_the_whole_table_get_an_overview(question, expected):
    assert asks_overview(question) == expected
