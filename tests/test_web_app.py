"""Exercise chat state and report display with prepared query plans."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import agent, table_store
from src.web_progress import Activity, activity_html, update_plan_activity, update_prediction_activity
from test_plan_answer import scripted
from test_query_plan import plan, where

PRICE = {"method": "mean", "value_column": "resale_price"}
BISHAN = where("Bishan", "town", "equals", "BISHAN")


@pytest.fixture(autouse=True)
def isolated_table_storage(monkeypatch, tmp_path):
    monkeypatch.setattr(table_store, "DATASET_DIRECTORY", tmp_path / "t")
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")


def open_app(monkeypatch, *plans, responses=(), table=None):
    """Open the page with prepared plans, and with an uploaded table when one is given as (name, bytes)."""
    model = scripted(list(plans), list(responses))
    monkeypatch.setattr(agent, "build_model", lambda *args, **kwargs: model)
    entry = table_store.TableStore(table_store.DATASET_DIRECTORY).save_original(*table) if table else None
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
    if entry:
        app.selectbox[0].set_value(entry.key).run()
    return app


def ask(app, question):
    app.chat_input[0].set_value(question).run()
    app.run()
    assert not app.exception
    turn = app.session_state.turns[-1]
    assert not turn.error, turn.error
    return turn


def test_activity_moves_previous_bubbles_into_the_chat_history():
    steps = [Activity("正在检查字段"), Activity("正在绘图", "chart")]
    running = activity_html(steps, running=True)
    archived, scene = running.split('<div class="activity-scene">')
    assert "正在检查字段" in archived and "正在绘图" not in archived
    assert 'class="analyst-workstation"' in scene and 'role="status"' in scene and "正在绘图" in scene
    finished = activity_html(steps, running=False)
    assert "正在检查字段" in finished and "正在绘图" in finished
    assert 'class="analyst-workstation"' not in finished and 'role="status"' not in finished


def test_plan_progress_leaves_when_the_answer_is_ready():
    activity = []
    assert update_plan_activity(activity, {"event": "plan_progress", "stage": "read"})
    assert update_plan_activity(activity, {"event": "plan_progress", "stage": "calculate", "detail": "用全部记录"})
    assert activity[-1].details == ("用全部记录",) and all(step.source for step in activity)
    assert not update_plan_activity(activity, {"event": "prediction_progress"})


def test_prediction_progress_updates_each_stage_in_one_bubble():
    activity = []
    event = {"event": "prediction_progress", "target": "price", "folds": 3,
             "rows": 12000, "available_rows": 162691}
    for stage in ("fit", "importance"):
        for fold in (1, 2, 3):
            assert update_prediction_activity(activity, {**event, "stage": stage, "fold": fold})
    trained, scored = activity
    assert "第 3/3 折" in trained.details[0] and "162,691" in trained.details[0]
    assert "第 3/3 折" in scored.details[0]


def test_browser_chat_keeps_context_and_resets_on_provider_change(monkeypatch):
    app = open_app(monkeypatch, plan(**PRICE, group_by="town"), plan(**PRICE, filters=[BISHAN]))
    turn = ask(app, "画一张各区平均转售价图")
    assert len(app.chat_message) == 2 and len(app.get("download_button")) == 2
    assert turn.reports[0].image.startswith(b"\x89PNG\r\n\x1a\n") and "820,000" in turn.messages[-1].text
    assert any(tab.label == "填好的表" for tab in app.tabs)
    assert any("检查通过" in item.value for item in app.caption)
    assert not any(widget.label.startswith("先填表") for widget in app.toggle)

    assert "820,000" in ask(app, "Bishan 的平均转售价是多少").messages[-1].text
    assert len(app.chat_message) == 4 and len(app.get("download_button")) == 3

    app.radio[0].set_value("openai").run()
    assert not app.exception and not app.chat_message
    assert any(widget.label == "OpenAI API Key" for widget in app.text_input)


def test_browser_previews_actual_rows_without_the_model(monkeypatch):
    app = open_app(monkeypatch)
    assert any(expander.label == "预览数据" for expander in app.expander)
    trace = ask(app, "我可以看一下这个数据库吗？").trace
    assert app.main.dataframe[1].value["town"].tolist() == app.main.dataframe[0].value["town"].tolist()
    assert len(trace["dataset"]["sha256"]) == 64 and "resale_price" in trace["dataset"]["columns"]
    assert trace["query_plan"]["plan"]["task"] == "list_rows"


def test_browser_cleans_missing_scores_previews_and_averages_one_grade(monkeypatch):
    csv = b"student_id,grade_level,test_score,notes\n101,9,88,\n103,10,75,absent often\n104,10,,\n106,11,95,\n109,10,86.5,\n110,10,78,\n111,10,95,\n"
    grade = plan(method="mean", value_column="test_score", filters=[where("grade 10", "grade_level", "equals", "10")])
    app = open_app(monkeypatch, grade, table=("test2.csv", csv))
    cleanup = ask(app, "Remove rows where test_score is missing.")
    assert [step["tool"] for step in cleanup.trace["steps"]] == ["drop_missing"] and "**6** records remain" in cleanup.messages[-1].text
    ask(app, "show me the table")
    assert len(app.main.dataframe[1].value) == 6
    assert "**83.63**" in ask(app, "What is the average test score for grade 10 students?").messages[-1].text


def test_follow_up_without_the_condition_keeps_the_cleaning(monkeypatch):
    csv = b"team,score\nA,10\nA,10\nB,40\nB,\n"
    score = {"method": "mean", "value_column": "score"}
    app = open_app(monkeypatch, plan(**score, filters=[where("A", "team", "equals", "A")]), plan(**score, group_by="team"), table=("teams.csv", csv))
    assert "**3**" in ask(app, "去掉重复的行").messages[-1].text
    ask(app, "A 队的平均 score 是多少")
    assert "用到 3 条记录" in ask(app, "每个 team 的平均 score 是多少").messages[-1].text


def test_journey_explains_what_influences_a_number(monkeypatch):
    app = open_app(monkeypatch, plan(task="factors", value_column="resale_price"))
    turn = ask(app, "哪个字段与转售价关联最强？")
    assert "0.95" in turn.messages[-1].text and any(tab.label == "候选字段审查" for tab in app.tabs)
    assert any("在 6 行中检查了 3 个候选字段" in item.value for item in app.text)
    next(button for button in app.button if button.label.startswith("画「town」")).click().run()
    app.run()
    assert not app.exception and app.session_state.turns[-1].reports


def test_browser_shows_prediction_progress_and_measured_error(monkeypatch):
    csv = "size,price\n" + "".join(f"{index},{index * 5 + 80}\n" for index in range(60))
    app = open_app(monkeypatch, plan(task="prediction", value_column="price"), table=("prices.csv", csv.encode()))
    turn = ask(app, "可以预测 price 吗？")
    step, = turn.trace["steps"]
    assert step["tool"] == "evaluate_prediction" and "参考价值" in turn.messages[-1].text
    assert any(item.label == "正在训练并验证" and "随机训练/测试切分" in item.details[0] for item in turn.activity)
    assert any(item.value == "训练与测试明细" for item in app.caption) and not turn.reports


@pytest.mark.parametrize("save_in_chat", [False, True])
def test_browser_keeps_temporary_scope_and_saves_only_on_request(monkeypatch, save_in_chat):
    app = open_app(monkeypatch, plan(task="list_rows", filters=[BISHAN]))
    original_key = app.selectbox[0].value
    store = table_store.TableStore(table_store.DATASET_DIRECTORY)
    ask(app, "只保留 Bishan 的记录")
    assert set(store.list()) == {original_key}
    assert app.selectbox[0].value == original_key
    assert app.main.dataframe[0].value["town"].tolist() == ["BISHAN", "BISHAN"]
    assert any("临时分析范围" in item.value for item in app.caption)
    ask(app, "Show me the current table.")
    assert app.main.dataframe[1].value["town"].tolist() == ["BISHAN", "BISHAN"]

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
    assert len(app.main.dataframe[0].value) == 6

    fresh.run()
    fresh.selectbox[0].set_value(filtered_key).run()
    assert not fresh.exception
    assert len(fresh.dataframe[0].value) == 2


def test_browser_can_save_a_filter_in_the_same_request(monkeypatch):
    app = open_app(monkeypatch, plan(**PRICE, filters=[BISHAN]))
    store = table_store.TableStore(table_store.DATASET_DIRECTORY)
    original_key = app.selectbox[0].value
    turn = ask(app, "只看 Bishan，平均转售价是多少，并保存当前数据表。")
    assert "820,000" in turn.messages[-1].text and "已保存" in turn.messages[-1].text
    assert app.selectbox[0].value != original_key and len(store.list()) == 2
    assert turn.trace["working_data"]["saved_version"] == store.list()[app.selectbox[0].value].label


@pytest.mark.parametrize("delete_original", [False, True])
def test_browser_can_delete_an_upload_or_a_saved_version(monkeypatch, delete_original):
    store = table_store.TableStore(table_store.DATASET_DIRECTORY)
    upload = ("sales.csv", b"region,price\nNorth,50\nSouth,100\n", "text/csv")
    unrelated = store.save_original(upload[0], b"region,price\nEast,60\n")
    app = open_app(monkeypatch, plan(method="mean", value_column="price", filters=[where("North", "region", "equals", "North")]))
    demo_key = app.selectbox[0].value
    assert app.button(key="delete_selected_table").proto.disabled

    app.file_uploader[0].set_value(upload).run()
    original = app.selectbox[0].value
    assert original not in {demo_key, unrelated.key}
    ask(app, "只看 North，price 的平均值是多少，并保存当前数据表。")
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
