"""Exercise chat state and report display with the existing analysis tools."""

from pathlib import Path

import pytest
from langchain.messages import AIMessage
from streamlit.testing.v1 import AppTest

from src import agent, table_store
from src.web_progress import Activity, activity_for_update, activity_html, update_prediction_activity
from test_agent import ScriptedModel, call_tool


@pytest.fixture(autouse=True)
def isolated_table_storage(monkeypatch, tmp_path):
    monkeypatch.setattr(table_store, "DATASET_DIRECTORY", tmp_path / "t")


def test_activity_moves_previous_bubbles_into_the_chat_history():
    steps = [Activity("正在检查字段"), Activity("正在绘图", "chart")]
    running = activity_html(steps, running=True)
    archived, scene = running.split('<div class="activity-scene">')
    assert "正在检查字段" in archived and "正在绘图" not in archived
    assert 'class="analyst-workstation"' in scene and 'role="status"' in scene and "正在绘图" in scene
    finished = activity_html(steps, running=False)
    assert "正在检查字段" in finished and "正在绘图" in finished
    assert 'class="analyst-workstation"' not in finished and 'role="status"' not in finished


def test_progress_combines_simultaneous_tool_calls_and_ignores_result_events():
    group = call_tool("group_report", "1", group_column="town", value_column="resale_price")
    histogram = call_tool("distribution_report", "2", value_column="resale_price", bins=5)
    batch = AIMessage(content="", tool_calls=group.tool_calls + histogram.tool_calls)
    bubble, = activity_for_update({"analyst": {"messages": [batch]}})
    assert bubble.label == "同时执行 2 项分析"
    assert "按「town」分组，计算「resale_price」的平均值" in bubble.details[0]
    assert "5 个等宽区间" in bubble.details[1]
    assert not list(activity_for_update({"tools": {"messages": []}}))
    filter_call = call_tool("filter_rows", "3", column_name="market", operator="equals", value="Singapore")
    mixed = AIMessage(content="", tool_calls=group.tool_calls + filter_call.tool_calls)
    step, = activity_for_update({"analyst": {"messages": [mixed]}})
    assert step.label == "筛选数据" and "Singapore" in step.details[0]


def test_prediction_progress_updates_each_stage_in_one_bubble():
    activity = []
    event = {"event": "prediction_progress", "target": "price", "tool_call_id": "model", "folds": 3,
             "rows": 12000, "available_rows": 162691}
    for stage in ("fit", "importance"):
        for fold in (1, 2, 3):
            assert update_prediction_activity(activity, {**event, "stage": stage, "fold": fold})
    assert update_prediction_activity(activity, {**event, "stage": "chart"})
    trained, scored, drawing = activity
    assert "第 3/3 折" in trained.details[0] and "162,691" in trained.details[0]
    assert "第 3/3 折" in scored.details[0]
    assert drawing.label == "正在绘制因素重要性图" and drawing.phase == "chart"


def test_browser_chat_keeps_context_and_resets_on_provider_change(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    model = ScriptedModel([
        call_tool("group_report", "plot", group_column="town", value_column="resale_price"),
        AIMessage(content="BISHAN 的平均转售价最高，为 820,000。"),
        AIMessage(content="820,000。"),
    ])
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: model)
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path, default_timeout=25).run()

    app.chat_input[0].set_value("画一张各区平均转售价图。").run()
    app.run()
    assert not app.exception
    assert len(app.chat_message) == 2
    assert len(app.get("download_button")) == 2
    assert app.session_state.turns[0].reports[0].image.startswith(b"\x89PNG\r\n\x1a\n")
    step, validation = app.session_state.turns[0].activity
    assert step.label == "绘制分组柱状图"
    assert "按「town」分组，计算「resale_price」的平均值" in step.details[0]
    assert validation.label == "正在校验" and any("独立复算" in item for item in validation.details)
    assert any(item.label == "校验结果" for item in app.tabs)
    assert any(item.value == "校验通过" for item in app.success)
    assert any("用 Python 逐组重算了" in item.value for item in app.caption)
    assert any("请求的筛选" in item.value for item in app.text)
    assert any("实际生效的筛选" in item.value for item in app.text)
    assert app.session_state.turns[0].trace["validation"][0]["status"] == "passed"

    app.chat_input[0].set_value("上一轮图里最高的数值是多少？").run()
    app.run()
    assert not app.exception
    assert len(app.chat_message) == 4
    assert any("BISHAN" in message.text for message in model.last_messages)
    assert len(app.get("download_button")) == 2
    assert len(app.session_state.turns[0].activity) == 2
    assert not app.session_state.turns[1].activity

    app.radio[0].set_value("openai").run()
    assert not app.exception
    assert not app.chat_message
    assert any(widget.label == "OpenAI API Key" for widget in app.text_input)


def test_browser_previews_actual_rows_and_records_tool_response(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    model = ScriptedModel([])
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    assert any(expander.label == "预览数据" for expander in app.expander)
    assert len(app.dataframe[0].value) == 6

    app.chat_input[0].set_value("我可以看一下这个数据库吗？").run()
    app.run()
    assert not app.exception
    assert app.dataframe[1].value["town"].tolist() == app.dataframe[0].value["town"].tolist()
    assert not model.prompts
    step, = app.session_state.turns[0].activity
    assert step.label == "预览数据" and "最多 10 行" in step.details[0]
    trace = app.session_state.turns[0].trace
    assert len(trace["dataset"]["sha256"]) == 64
    assert "resale_price" in trace["dataset"]["columns"]
    assert trace["steps"] == [{
        "round": 1, "tool": "dataset_preview", "parameters": {"limit": 10}, "status": "success",
        "result": "Dataset preview ready for display. Showing 6 of 6 rows.",
        "evidence": {"preview": {"rows": 6, "total_rows": 6}},
    }]


def test_preview_shows_the_uploaded_rows_even_if_model_invents_a_table(monkeypatch):
    csv = b"date,product,units_sold\n2025-01-05,A101,45\n2025-01-06,B202,12\n"
    entry = table_store.TableStore(table_store.DATASET_DIRECTORY).save_original("sales.csv", csv)
    invented = "Here is the preview:\n\n| date | product | units_sold |\n| --- | --- | --- |\n| 2024-01-01 | Laptop | 5 |"
    model = ScriptedModel([
        call_tool("dataset_preview", "preview", limit=20),
        call_tool("dataset_preview", "repeat_with_default"),
        AIMessage(content=invented),
    ])
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    app.selectbox[0].set_value(entry.key).run()
    app.chat_input[0].set_value("Let me take a look at the sales records.").run()
    app.run()
    assert not app.exception
    assert len(app.dataframe) == 2
    assert app.dataframe[0].value.equals(app.dataframe[1].value)
    assert app.dataframe[1].value["product"].tolist() == ["A101", "B202"]
    assert all("Laptop" not in item.value for item in app.markdown)

    app.chat_input[0].set_value("can you show me the table now").run()
    app.run()
    assert not app.exception and len(model.prompts) == 3
    assert app.dataframe[0].value.equals(app.dataframe[2].value)
    assert len(app.session_state.turns[-1].trace["steps"]) == 1


def test_browser_cleans_missing_scores_previews_and_averages_one_grade(monkeypatch):
    csv = b"student_id,grade_level,test_score,notes\n101,9,88,\n103,10,75,absent often\n104,10,,\n106,11,95,\n109,10,86.5,\n110,10,78,\n111,10,95,\n"
    entry = table_store.TableStore(table_store.DATASET_DIRECTORY).save_original("test2.csv", csv)
    model = ScriptedModel([])
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    app.selectbox[0].set_value(entry.key).run()

    for question in ("Remove rows where test_score is missing. How many rows remain?",
                     "can you show me the table now", "What is the average test score for grade 10 students?"):
        app.chat_input[0].set_value(question).run()
        app.run()
        assert not app.exception

    cleanup, preview, average = app.session_state.turns
    assert [step["tool"] for step in cleanup.trace["steps"]] == ["drop_missing", "count_rows"]
    assert "**6 rows**" in cleanup.messages[-1].text
    assert cleanup.trace["validation"][-1]["status"] == "passed"
    step, = preview.trace["steps"]
    assert step["tool"] == "dataset_preview" and step["evidence"]["preview"]["rows"] == 6
    assert len(app.dataframe) == 2
    assert [step["tool"] for step in average.trace["steps"]] == ["filter_rows", "aggregate_column"]
    assert "**83.625**" in average.messages[-1].text
    assert average.trace["validation"][-1]["status"] == "passed"
    assert not model.prompts


def test_independent_correlation_expires_previous_filters_but_keeps_cleaning(monkeypatch):
    csv = b"student_id,grade_level,test_score,attendance\n101,9,95,60\n102,10,60,60\n103,10,80,80\n104,10,,90\n105,11,45,100\n"
    entry = table_store.TableStore(table_store.DATASET_DIRECTORY).save_original("observations.csv", csv)
    model = ScriptedModel([
        call_tool("filter_rows", "old", column_name="grade_level", operator="equals", value=10),
        call_tool("relationship_report", "correlation", x_column="attendance", y_column="test_score"),
        AIMessage(content="Here is the relationship between the two fields."),
    ])
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    app.selectbox[0].set_value(entry.key).run()
    for question in (
        "Remove rows where test_score is missing. How many rows remain?",
        "What is the average test score for grade 10 students?",
        "How many of these rows remain?",
        "Is there a relationship between attendance and test_score?",
    ):
        app.chat_input[0].set_value(question).run()
        app.run()
        assert not app.exception

    cleanup, average, followup, correlation = app.session_state.turns
    assert average.trace["analysis_ranges"][0]["rows"] == 2
    assert followup.trace["analysis_ranges"] == average.trace["analysis_ranges"]
    stale_attempt, scatter = correlation.trace["steps"]
    assert stale_attempt["tool"] == "filter_rows" and stale_attempt["status"] == "error"
    assert scatter["evidence"]["pairwise_correlation"]["paired_rows"] == 4
    assert scatter["evidence"]["pairwise_correlation"]["r"] < 0
    assert correlation.trace["input_table"]["rows"] == 4
    assert correlation.trace["analysis_ranges"][0]["filters"] == []
    assert [step["tool"] for step in correlation.trace["working_data"]["after"]] == ["drop_missing"]
    assert correlation.trace["validation"][-1]["status"] == "passed"
    assert any("本轮已结束上轮的临时筛选" in item.value for item in app.caption)


def test_combined_preview_keeps_analysis_without_duplicate_markdown_table(tmp_path):
    csv = tmp_path / "sales.csv"
    csv.write_text("product,units_sold\nA101,45\nB202,12\n", encoding="utf-8")
    model = ScriptedModel([
        call_tool("dataset_preview", "preview"), call_tool("count_rows", "count"),
        AIMessage(content="| product | units_sold |\n| --- | --- |\n| Laptop | 5 |\n\nThere are 2 rows."),
    ])
    result = agent.build_agent(model, csv_path=csv, output_dir=tmp_path).invoke({
        "messages": [{"role": "user", "content": "Show me the sales records and count them."}],
    })
    assert result["messages"][-1].text == "There are 2 rows."
    preview, count = agent.tool_artifacts(result["messages"])
    assert preview["table"]["data"] == [["A101", 45], ["B202", 12]]
    assert count["row_count"]["rows"] == 2


def test_combined_preview_does_not_turn_an_average_into_a_row_value(tmp_path):
    csv = tmp_path / "shipments.csv"
    csv.write_text("parcel,price_cents\nP1,200\nP2,400\n", encoding="utf-8")
    model = ScriptedModel([
        call_tool("dataset_preview", "preview"),
        call_tool("aggregate_column", "mean", value_column="price_cents", statistic="mean"),
        AIMessage(content="The average is 300 cents, and both parcels cost 300 cents each."),
    ])
    result = agent.build_agent(model, csv_path=csv, output_dir=tmp_path).invoke({
        "messages": [{"role": "user", "content": "Let me look at the parcels. What's their typical cost on average?"}],
    })
    answer = result["messages"][-1].text
    assert "mean of price_cents is **300**" in answer and "preview" in answer
    assert "each" not in answer
    preview, _ = agent.tool_artifacts(result["messages"])
    assert preview["table"]["data"] == [["P1", 200], ["P2", 400]]
    checks = result["validation"][-1]["checks"]
    assert any(check["label"] == "预览内容" and check["status"] == "passed" for check in checks)


def test_browser_reports_an_empty_reply_without_claiming_analysis_finished(monkeypatch):
    model = ScriptedModel([AIMessage(content=""), AIMessage(content="\n")])
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    app.chat_input[0].set_value("和什么相关呢").run()
    app.run()
    assert not app.exception
    assert any("本轮没有执行分析" in item.value for item in app.markdown)
    assert all("分析已完成" not in item.value for item in app.markdown)
    assert len(model.prompts) == 2 and app.session_state.turns[0].trace is None


def test_sales_conversation_answers_the_total_and_handles_a_correction(monkeypatch):
    csv = ("region,units_sold\nNorth,45\nSouth,12\nEast,30\nWest,88\nNorth,20\nSouth,15\n"
           "East,50\nWest,8\nNorth,60\nSouth,40\n")
    entry = table_store.TableStore(table_store.DATASET_DIRECTORY).save_original("sales.csv", csv.encode())
    model = ScriptedModel([
        call_tool("dataset_overview", "schema"), AIMessage(content="10 rows and 2 columns."),
    ])
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    app.selectbox[0].set_value(entry.key).run()
    for question in ("Show me a preview of the data", "How many rows are there and what columns do we have?",
                     "What is the total units sold across all records?", "it is not a summary"):
        app.chat_input[0].set_value(question).run()
        app.run()
        assert not app.exception
    turns = app.session_state.turns
    assert [turn.trace["steps"][-1]["tool"] for turn in turns] == [
        "dataset_preview", "dataset_overview", "aggregate_column", "aggregate_column",
    ]
    assert all("**368**" in turn.messages[-1].text and turn.trace["validation"][-1]["status"] == "passed"
               for turn in turns[-2:])


def test_browser_renders_the_filtered_rows_and_the_formula_totals(monkeypatch):
    csv = (
        "category,units_sold,unit_price,discount\nElectronics,45,120,.05\nFurniture,12,85,0\n"
        "Electronics,30,120,.1\nClothing,88,45,.15\nFurniture,20,85,0\nElectronics,15,115,.05\n"
        "Clothing,50,45,.2\nFurniture,8,90,0\nElectronics,60,110,.08\nClothing,40,42,.1\n"
    )
    entry = table_store.TableStore(table_store.DATASET_DIRECTORY).save_original("sales.csv", csv.encode())
    model = ScriptedModel([])
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    app.selectbox[0].set_value(entry.key).run()
    app.chat_input[0].set_value("Only show rows where category is Electronics. What's the average unit price?").run()
    app.run()
    assert not app.exception
    turn, = app.session_state.turns
    assert [step["tool"] for step in turn.trace["steps"]] == ["filter_rows", "dataset_preview", "aggregate_column"]
    assert any(item.value["category"].tolist() == ["Electronics"] * 4 for item in app.dataframe if "category" in item.value)
    assert "**116.25**" in turn.messages[-1].text
    assert turn.trace["validation"][-1]["status"] == "passed"
    assert app.selectbox[0].value == entry.key

    app.chat_input[0].set_value("Which category has the highest total revenue? (revenue = units_sold × unit_price × (1 − discount))").run()
    app.run()
    assert not app.exception
    turn = app.session_state.turns[-1]
    step, = turn.trace["steps"]
    assert step["tool"] == "formula_group_totals"
    assert "**16,080.75** (Electronics)" in turn.messages[-1].text
    assert turn.trace["analysis_ranges"][0]["rows"] == 10
    assert turn.trace["analysis_ranges"][0]["filters"] == []
    assert turn.trace["request_scope"]["expanded_for_comparison"] == {
        "column": "category", "kept_groups": 1, "wide_groups": 3,
    }
    assert any("可比较的分组从 1 个增至 3 个" in item.value for item in app.caption)
    assert [round(row["value"], 2) for row in step["evidence"]["group_summary"]["groups"]] == [16080.75, 6678, 3440]
    assert turn.trace["validation"][-1]["status"] == "passed"
    assert any(item["label"] == "分组比较范围" for item in turn.trace["validation"][-1]["checks"])
    assert not model.prompts


def test_browser_shows_the_mean_and_the_preview_in_the_same_reply(monkeypatch):
    store = table_store.TableStore(table_store.DATASET_DIRECTORY)
    entry = store.save_original("orders.csv", b"warehouse,weight_kg\nEast,2\nEast,6\nWest,100\n")
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: ScriptedModel([]))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    app.selectbox[0].set_value(entry.key).run()
    app.chat_input[0].set_value("只看 warehouse = East，算 weight_kg 的均值并预览数据。").run()
    app.run()
    assert not app.exception
    turn, = app.session_state.turns
    assert [step["tool"] for step in turn.trace["steps"]] == ["filter_rows", "aggregate_column", "dataset_preview"]
    assert "**4**" in turn.messages[-1].text
    assert turn.trace["validation"][-1]["status"] == "passed"
    assert app.dataframe[-1].value["weight_kg"].tolist() == [2, 6]


def test_browser_switches_from_hdb_to_unrelated_uploaded_schemas(monkeypatch):
    model = ScriptedModel([])
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    app.chat_input[0].set_value("Only town = BISHAN. What is the average resale price?").run()
    app.run()
    assert app.session_state.working_table.frame["town"].tolist() == ["BISHAN", "BISHAN"]

    for filename, csv, question, field, values, answer in (
        ("delivery.csv", "Delivery Zone,Transit-Minutes\nEast,8\nWest,999\nEast,12\n",
         "Only delivery_zone = East. Calculate avg transit_minutes and preview the table.",
         "Transit-Minutes", [8, 12], 10),
        ("factory.csv", "车间,工时（分钟）\n甲,9\n乙,700\n甲,15\n",
         "只看 车间 = 甲，算 工时(分钟) 的均值并预览。",
         "工时（分钟）", [9, 15], 12),
        ("service.csv", "Priority_Level,Wait Seconds\n2,20\n1,800\n2,40\n",
         "Only priority-level = 2. Calculate mean Wait Seconds and preview the table.",
         "Wait Seconds", [20, 40], 30),
    ):
        entry = (filename, csv.encode("utf-8"), "text/csv")
        app.file_uploader[0].set_value(entry).run()
        assert not app.exception and not app.session_state.turns
        assert "working_table" not in app.session_state
        app.chat_input[0].set_value(question).run()
        app.run()
        assert not app.exception
        turn, = app.session_state.turns
        assert turn.trace["dataset"]["name"] == filename and "town" not in turn.trace["dataset"]["columns"]
        assert "**%d**" % answer in turn.messages[-1].text
        assert turn.trace["steps"][1]["parameters"]["value_column"] == field
        assert app.dataframe[-1].value[field].tolist() == values
        assert turn.trace["validation"][-1]["status"] == "passed"
    assert not model.prompts


def test_journey_explains_the_relationship_tool_with_its_actual_results(monkeypatch):
    model = ScriptedModel([
        call_tool("rank_relationships", "rank", target_column="resale_price"),
        AIMessage(content="下面是字段关联排名。"),
    ])
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    app.chat_input[0].set_value("哪个字段与转售价关联最强？").run()
    app.run()
    assert not app.exception
    assert any("在 6 行中检查了 3 个候选字段" in item.value for item in app.text)
    assert any("多个候选字段逐一和同一个目标列比较" in item.value for item in app.text)
    numeric, categorical, review = [item.value for item in app.dataframe[1:]]
    assert numeric["Pearson r"].tolist() == ["+0.481", "+0.110"]
    assert categorical["相关比 η"].tolist() == ["0.954"]
    assert any("lease_years_remaining: Pearson r = +0.481" in item.value for item in app.code)
    assert any("部分校验" in item.value for item in app.warning)
    assert any(tab.label == "候选字段审查" for tab in app.tabs)
    assert set(review["字段"]) == {"lease_years_remaining", "floor_area_sqm", "town"}
    assert review["审查结果"].tolist() == ["入选"] * 3
    review_step, calculate_step, *_ = app.session_state.turns[0].activity
    assert review_step.label == "正在审查候选字段" and "入选 3 个" in review_step.details[-1]
    assert calculate_step.label == "比较字段关联强度"


def test_browser_shows_prediction_progress_and_measured_error(monkeypatch):
    csv = "size,price\n" + "".join(f"{index},{index * 5 + 80}\n" for index in range(60))
    entry = table_store.TableStore(table_store.DATASET_DIRECTORY).save_original("prices.csv", csv.encode())
    model = ScriptedModel([
        call_tool("evaluate_prediction", "prediction", target_column="price"),
        AIMessage(content="预测误差低于中位数基准。"),
    ])
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    app.selectbox[0].set_value(entry.key).run()
    app.chat_input[0].set_value("那我可以预测二手售卖的价格吗？").run()
    app.run()
    assert not app.exception
    turn = app.session_state.turns[0]
    step, = turn.trace["steps"]
    assert step["tool"] == "evaluate_prediction" and step["status"] == "success"
    assert any(item.label == "正在训练并验证" and "随机训练/测试切分" in item.details[0] for item in turn.activity)
    assert any(item.value == "训练与测试明细" for item in app.caption)
    assert any("模型 MAE" in item.value and "中位数基准" in item.value for item in app.text)
    assert not turn.reports


@pytest.mark.parametrize("save_in_chat", [False, True])
def test_browser_keeps_temporary_scope_and_saves_only_on_request(monkeypatch, save_in_chat):
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    model = ScriptedModel([
        call_tool("filter_rows", "filter", column_name="town", operator="equals", value="bishan"),
        AIMessage(content="已筛选。"),
    ])
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    original_key = app.selectbox[0].value
    store = table_store.TableStore(table_store.DATASET_DIRECTORY)
    app.chat_input[0].set_value("只保留 Bishan。").run()
    app.run()
    assert not app.exception
    assert set(store.list()) == {original_key}
    assert app.selectbox[0].value == original_key
    assert app.dataframe[0].value["town"].tolist() == ["BISHAN", "BISHAN"]
    assert any("临时分析范围" in item.value for item in app.caption)
    app.chat_input[0].set_value("Show me the current table.").run()
    app.run()
    assert not app.exception
    assert app.dataframe[1].value["town"].tolist() == ["BISHAN", "BISHAN"]
    trace = app.session_state.turns[1].trace
    assert trace["working_data"]["before"][0]["tool"] == "filter_rows"
    assert trace["working_data"]["rows_after"] == trace["input_table"]["rows"] == 2
    assert trace["working_data"]["temporary"]

    fresh = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    assert len(fresh.dataframe[0].value) == 6
    if save_in_chat:
        app.chat_input[0].set_value("把筛选结果保存为新表。").run()
    else:
        next(button for button in app.button if button.label == "保存当前范围为数据版本").click().run()
    app.run()
    assert not app.exception
    filtered_key = app.selectbox[0].value
    catalog = store.list()
    assert set(catalog) == {original_key, filtered_key} and filtered_key != original_key
    saved = catalog[filtered_key]
    assert saved.filter_only and "筛选版" in saved.label
    assert any(item.label == "筛选逻辑与代码" for item in app.expander)
    assert any("filter_frame" in item.value and saved.export_name in item.value for item in app.code)
    restore = next(button for button in app.button if button.label == "恢复原始数据")
    restore.click().run()
    assert not app.exception
    assert app.selectbox[0].value == original_key
    assert len(app.dataframe[0].value) == 6

    fresh.run()
    fresh.selectbox[0].set_value(filtered_key).run()
    assert not fresh.exception
    assert len(fresh.dataframe[0].value) == 2


def test_browser_can_save_a_filter_in_the_same_request(monkeypatch):
    model = ScriptedModel([])
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    store = table_store.TableStore(table_store.DATASET_DIRECTORY)
    original_key = app.selectbox[0].value
    app.chat_input[0].set_value("只看 town = BISHAN，计算 resale_price 的平均值，并保存当前数据表。").run()
    app.run()
    assert not app.exception
    turn, = app.session_state.turns
    assert "820,000" in turn.messages[-1].text and "已保存" in turn.messages[-1].text
    assert app.selectbox[0].value != original_key and len(store.list()) == 2
    assert turn.trace["working_data"]["saved_version"] == store.list()[app.selectbox[0].value].label
    assert not turn.trace["working_data"]["temporary"]


@pytest.mark.parametrize("delete_original", [False, True])
def test_browser_can_delete_an_upload_or_a_saved_version(monkeypatch, delete_original):
    store = table_store.TableStore(table_store.DATASET_DIRECTORY)
    upload = ("sales.csv", b"region,price\nNorth,50\nSouth,100\n", "text/csv")
    unrelated = store.save_original(upload[0], b"region,price\nEast,60\n")
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: ScriptedModel([]))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    demo_key = app.selectbox[0].value
    assert app.button(key="delete_selected_table").proto.disabled

    app.file_uploader[0].set_value(upload).run()
    original = app.selectbox[0].value
    assert original not in {demo_key, unrelated.key}
    app.chat_input[0].set_value("只看 region = North，计算 price 的平均值，并保存当前数据表。").run()
    app.run()
    version = app.selectbox[0].value
    assert store.list()[version].source_key == original
    if delete_original:
        app.selectbox[0].set_value(original).run()

    app.button(key="delete_selected_table").click().run()
    assert any("同时删除" in item.value for item in app.caption) == delete_original
    app.button(key="cancel_table_deletion").click().run()
    assert set(store.list()) == {demo_key, unrelated.key, original, version}
    assert not app.button(key="delete_selected_table").proto.disabled
    app.button(key="delete_selected_table").click().run()
    app.button(key="confirm_table_deletion").click().run()

    assert not app.exception
    assert any("已删除数据表" in item.value for item in app.success)
    assert app.selectbox[0].value == (demo_key if delete_original else original)
    assert not store.path(version).exists()
    assert store.path(original).exists() != delete_original
    assert store.path(unrelated.key).exists()
    app.run()
    assert not app.exception and not store.path(version).exists()
    if delete_original:
        assert not store.path(original).exists()
        app.file_uploader[0].set_value(upload).run()
        assert app.selectbox[0].value == original
        assert store.path(original).exists() and not store.path(version).exists()


@pytest.mark.parametrize("followup", ["那 Furniture 呢？", "那 Furniture 的均价呢？", "What is the average unit price for Furniture?"])
def test_chat_clarifies_category_scope_and_shows_the_actual_scope(monkeypatch, followup):
    store = table_store.TableStore(table_store.DATASET_DIRECTORY)
    entry = store.save_original("sales.csv", b"category,region,unit_price\nElectronics,North,100\nFurniture,North,50\nFurniture,South,500\n")
    model = ScriptedModel([])
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: model)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    app.selectbox[0].set_value(entry.key).run()
    for question in (
        "Only region = North, category is Electronics. What's the average unit price?",
        followup,
    ):
        app.chat_input[0].set_value(question).run()
        app.run()
        assert not app.exception
    first, clarification = app.session_state.turns
    assert clarification.trace is None
    pending = clarification.messages[-1].response_metadata["scope_choice"]
    assert (pending["kept_rows"], pending["wide_rows"]) == (1, 2)
    assert app.session_state.working_table.frame["category"].tolist() == ["Electronics"]
    assert any(button.label == "按所选表的全部范围" for button in app.button)
    next(button for button in app.button if button.label == "沿用刚才的筛选").click().run()
    app.run()
    assert not app.exception
    assert not any(button.label == "按所选表的全部范围" for button in app.button)
    app.chat_input[0].set_value("这些记录有几条？").run()
    app.run()
    assert not app.exception
    first, _, second, third = app.session_state.turns
    assert "**100**" in first.messages[-1].text
    assert "**50**" in second.messages[-1].text
    assert "**1 条**" in third.messages[-1].text
    assert second.trace["request_scope"]["replaced_conditions"][0]["value"] == "Electronics"
    assert second.trace["request_scope"]["clarified_question"] == followup
    scope, = second.trace["analysis_ranges"]
    assert scope["rows"] == 1
    assert [(item["column_name"], item["value"]) for item in scope["filters"]] == [
        ("region", "North"), ("category", "Furniture"),
    ]
    assert all(turn.trace["validation"][-1]["status"] == "passed" for turn in (first, second, third))
    assert third.trace["analysis_ranges"] == second.trace["analysis_ranges"]
    assert any("本轮数据 · sales.csv" in item.value for item in app.caption)
    assert app.selectbox[0].value == entry.key
    assert set(store.list()) == {entry.key, next(key for key, table in store.list().items() if table.is_demo)}
    assert not model.prompts
