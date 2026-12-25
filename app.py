"""Local browser interface for the data analyst agent."""

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import streamlit as st
from langchain.messages import AIMessage, AnyMessage, HumanMessage

from src.agent import (
    MODEL_ERRORS,
    build_analysis_graph,
    build_model,
    default_model_name,
    model_error_message,
    tool_artifacts,
    tool_trace,
)
from src import table_store
from src.column_meanings import remember_meanings
from src.plan_answer import PLAN_TOOL
from src.query_plan import QueryPlan
from src.table_store import SavedTable, TableStore
from src.tools.dataset import DATA_PATH, AnalysisContext, PreparedDataset
from src.tools.preprocessing import missing_mask
from src.tools.candidates import REASONS, STATUS_LABELS, review_counts
from src.web_journey import describe_journey
from src.web_progress import (
    Activity, activity_html, describe_call, update_candidate_activity, update_plan_activity, update_prediction_activity,
)

DEMO_QUESTIONS = {
    "比较各区转售价": "画各区平均转售价的柱状图，哪个区最高？",
    "查看转售价分布": "画转售价的分布直方图。",
    "分析面积与价格": "画房屋面积与转售价的散点图。",
}
DEFAULT_PREVIEW_ROWS = 10
SAVE_TABLE_TARGET = r"(?:(?:当前|这个|这份|筛选后(?:的)?|清洗后(?:的)?)\s*)*(?:数据(?:表)?|范围|结果表|筛选结果|清洗结果|筛选版|清洗版)"
SAVE_TABLE_VERSION = r"\s*(?:为|成)\s*(?:一个)?(?:新(?:的)?(?:版本|数据表|表)|筛选版|清洗版)"
SAVE_TABLE_REQUEST = re.compile(
    rf"(?:请\s*)?(?:保存\s*{SAVE_TABLE_TARGET}(?:{SAVE_TABLE_VERSION})?|(?:保存|另存){SAVE_TABLE_VERSION}"
    rf"|(?:把|将)\s*{SAVE_TABLE_TARGET}\s*保存(?:{SAVE_TABLE_VERSION})?)"
    r"|(?:please\s+)?save\s+(?:(?:this|the|current|filtered|cleaned|working)\s+)*(?:data\s+table|dataset|table|selection)(?:\s+as\s+a\s+new\s+(?:table|version))?",
    re.IGNORECASE,
)
SAVE_TABLE_SUFFIX = re.compile(r"[,，。；;]\s*(?:并且?|然后|再)?\s*|(?:\s+and\s+(?:then\s+)?|并且?|然后|再)", re.IGNORECASE)


TASK_NAMES = {"aggregate": "统计", "list_rows": "列出记录", "distribution_chart": "看分布", "relationship": "看两列的关系", "factors": "看哪些列有影响", "prediction": "预测"}
METHOD_NAMES = {"sum": "总和", "mean": "平均值", "median": "中位数", "min": "最小值", "max": "最大值", "std": "标准差", "count": "数记录", "count_distinct": "数不同的值"}


@dataclass(frozen=True)
class Dataset:
    selected: SavedTable
    original: SavedTable
    frame: pd.DataFrame
    source_frame: pd.DataFrame


@dataclass(frozen=True)
class Report:
    title: str
    filename: str
    image: bytes
    evidence: dict | None = None


@dataclass(frozen=True)
class Turn:
    question: str
    messages: list[AnyMessage] = field(default_factory=list)
    reports: list[Report] = field(default_factory=list)
    trace: dict | None = None
    error: str = ""
    activity: list[Activity] = field(default_factory=list)


def select_dataset(store: TableStore) -> Dataset:
    upload_version = st.session_state.get("upload_widget_version", 0)
    upload = st.file_uploader("上传 CSV", type="csv", key=f"csv_upload_{upload_version}")
    demo = store.save_original(f"{DATA_PATH.name} (synthetic demo)", DATA_PATH.read_bytes(), is_demo=True)
    pending = st.session_state.pop("select_table_next", None)
    fingerprint = (upload.name, sha256(upload.getbuffer()).hexdigest()) if upload is not None else None
    if fingerprint != st.session_state.get("upload_fingerprint"):
        st.session_state.upload_fingerprint = fingerprint
        st.session_state.upload_error = ""
        if upload is not None:
            try:
                pending = store.save_original(upload.name, upload.getvalue()).key
            except (OSError, ValueError, pa.ArrowException):
                st.session_state.upload_error = "无法保存上传的表。请检查 CSV 编码、表头和数据行。"
    if upload_error := st.session_state.get("upload_error"):
        st.error(upload_error)

    entries = store.list()
    keys = sorted(entries, key=lambda key: (key != demo.key, entries[key].name, bool(entries[key].steps), key))
    if pending in entries:
        st.session_state.selected_table = pending
    if st.session_state.get("selected_table") not in entries:
        st.session_state.selected_table = demo.key
    selector, actions = st.columns([5, 1], vertical_alignment="bottom")
    key = selector.selectbox("当前使用的数据表", keys, format_func=lambda key: entries[key].label, key="selected_table")
    selected = entries[key]
    if actions.button("×", help="删除当前选择的数据表", key="delete_selected_table",
                      disabled=key == demo.key, width="stretch"):
        st.session_state.delete_table = (key, store.deletion_versions(selected, entries))
    if confirmation := st.session_state.get("delete_table"):
        if confirmation[0] == key and key != demo.key:
            confirm_table_deletion(store, selected, confirmation[1], demo.key)
        else:
            st.session_state.pop("delete_table")
    if st.session_state.pop("table_deleted", False):
        st.success("已删除数据表。")

    cached = st.session_state.get("loaded_table")
    if cached is not None and cached[0] == key:
        return cached[1]
    original = entries[selected.source_key]
    source_frame = store.read(original)
    frame = source_frame if selected.key == original.key else store.read(selected)
    dataset = Dataset(selected, original, frame, source_frame)
    st.session_state.loaded_table = (key, dataset)
    return dataset


def confirm_table_deletion(store: TableStore, selected: SavedTable, versions: tuple[str, ...], demo_key: str) -> None:
    with st.container(border=True):
        st.warning("永久删除工作台中保存的这张数据表？")
        st.text(selected.label)
        if versions:
            st.caption(f"同时删除基于此表保存的 {len(versions):,} 个筛选版或清洗版。")
        cancel, confirm = st.columns(2)
        if cancel.button("取消", key="cancel_table_deletion", width="stretch"):
            st.session_state.pop("delete_table")
            st.rerun()
        if confirm.button("确认删除", key="confirm_table_deletion", type="primary", width="stretch"):
            st.session_state.pop("delete_table")
            try:
                store.delete(selected.key, versions=versions)
            except ValueError:
                st.error("数据表或其保存的版本已有变化，请重新选择后确认。")
            except OSError:
                st.error("无法完成删除。请检查本地数据文件是否被占用。")
            else:
                if selected.key == selected.source_key:
                    if st.session_state.get("upload_fingerprint") == (selected.name, selected.checksum):
                        st.session_state.upload_widget_version = st.session_state.get("upload_widget_version", 0) + 1
                    st.session_state.select_table_next = demo_key
                else:
                    st.session_state.select_table_next = selected.source_key
                st.session_state.pop("loaded_table", None)
                st.session_state.table_deleted = True
                st.rerun()


def working_table(dataset: Dataset) -> PreparedDataset | None:
    selected = PreparedDataset(dataset.frame, dataset.selected.steps) if dataset.selected.steps else None
    return st.session_state.get("working_table", selected)


def scope_filter_text(conditions) -> str:
    return " · ".join(describe_call("filter_rows", condition).details[0].rstrip("。") for condition in conditions)


def save_working_table(store: TableStore, dataset: Dataset, prepared: PreparedDataset, provider: str) -> SavedTable:
    saved = store.save_prepared(dataset.original, prepared)
    st.session_state.select_table_next = saved.key
    st.session_state.scope = (saved.key, provider)
    st.session_state.pop("working_table", None)
    return saved


def follow_up_note() -> str:
    turns = st.session_state.turns
    if turns and turns[-1].messages and turns[-1].messages[-1].response_metadata.get("plan_context", {}).get("kept"):
        return "后面的问题会继续用这个范围，直到你说看全部或换了条件。"
    return "下一个问题没说清范围时，会先问你。"


def split_save_request(question: str) -> tuple[str, bool]:
    text = question.strip().rstrip("。.!！?？").rstrip()
    if SAVE_TABLE_REQUEST.fullmatch(text):
        return "", True
    for separator in SAVE_TABLE_SUFFIX.finditer(text):
        if SAVE_TABLE_REQUEST.fullmatch(text[separator.end():]):
            return text[:separator.start()].strip(), True
    return question, False


def analyze(
    question: str, dataset: Dataset, store: TableStore, provider: str, model_name: str, api_key: str,
    show_activity: Callable[[list[Activity]], None],
) -> Turn:
    activity: list[Activity] = []
    analysis_question, save_requested = split_save_request(question)
    prepared_before = working_table(dataset)
    chinese = bool(re.search(r"[\u3400-\u9fff]", question))
    try:
        if save_requested and not analysis_question:
            if prepared_before is None or prepared_before.steps == dataset.selected.steps:
                answer = ("当前没有尚未保存的筛选或清洗结果。" if chinese
                          else "There is no unsaved selection or cleaned data in the current scope.")
            else:
                saved = save_working_table(store, dataset, prepared_before, provider)
                answer = (f"已保存「{saved.label}」，可以在侧边栏选择。" if chinese
                          else f"Saved {saved.label}. You can select it in the sidebar.")
            return Turn(question, [HumanMessage(content=question), AIMessage(content=answer)])

        show_activity([Activity("正在查看问题和数据字段")])
        model_name = model_name.strip() or default_model_name(provider)
        model = build_model(provider, model_name, api_key=api_key.strip())
        # The last answer holds everything that a follow-up question needs.
        history = next((turn.messages[-1:] for turn in reversed(st.session_state.turns) if turn.messages), [])
        with TemporaryDirectory(prefix="analyst-") as directory:
            context = AnalysisContext(dataset.source_frame, dataset.original.name, Path(directory).resolve())
            graph = build_analysis_graph(model, context)
            selected = PreparedDataset(dataset.frame, dataset.selected.steps) if dataset.selected.steps else None
            inputs = {"messages": [*history, HumanMessage(content=analysis_question)], "prepared": prepared_before,
                      "selected_version": selected}
            result = inputs
            for mode, event in graph.stream(inputs, stream_mode=["values", "custom"]):
                if mode == "values":
                    result = event
                elif (update_plan_activity(activity, event) or update_candidate_activity(activity, event)
                      or update_prediction_activity(activity, event)):
                    show_activity(activity)
            activity = [step for step in activity if step.source != PLAN_TOOL]
            messages = result["messages"][len(history):]
            reports = []
            for artifact in tool_artifacts(messages):
                if "path" in artifact:
                    path = Path(artifact["path"])
                    reports.append(Report(artifact["title"], path.name, path.read_bytes(), artifact.get("feature_importance")))
        steps = tool_trace(messages)
        prepared_after = result.get("prepared")
        input_table = result.get("input_table")
        input_frame = input_table.frame if input_table is not None else dataset.source_frame
        input_label = dataset.selected.label
        if input_table is not None and input_table.steps != dataset.selected.steps:
            input_label += " · 临时分析范围"
        output_frame = prepared_after.frame if prepared_after is not None else dataset.source_frame
        before_steps = list(prepared_before.steps) if prepared_before is not None else []
        after_steps = list(prepared_after.steps) if prepared_after is not None else []
        temporary = after_steps != list(dataset.selected.steps)
        saved = None
        pending = "plan_choice" in messages[-1].response_metadata
        if save_requested and pending:
            messages[-1] = messages[-1].model_copy(update={"response_metadata": {**messages[-1].response_metadata, "save_requested": True}})
        if result.get("resumed") and history:
            save_requested = save_requested or history[-1].response_metadata.get("save_requested", False)
        if save_requested and not pending:
            if temporary and prepared_after is not None and not prepared_after.frame.empty:
                saved = save_working_table(store, dataset, prepared_after, provider)
                status = f"已保存「{saved.label}」。" if chinese else f"Saved {saved.label}."
            else:
                status = "本轮没有可保存的新版本。" if chinese else "This analysis did not produce a new version to save."
            messages[-1] = messages[-1].model_copy(update={"content": f"{messages[-1].text}\n\n{status}"})
        if saved is None:
            if temporary:
                st.session_state.working_table = prepared_after
            else:
                st.session_state.pop("working_table", None)
        trace = None
        if steps:
            scopes = [
                item["analysis_scope"] for item in tool_artifacts(messages)
                if "analysis_scope" in item
            ]
            if not scopes and after_steps != before_steps:
                scopes = [{"rows": len(output_frame), "steps": after_steps}]
            analysis_ranges = []
            for scope in scopes:
                from_selected = not dataset.selected.steps or scope["steps"][:len(dataset.selected.steps)] == list(dataset.selected.steps)
                item = {
                    "table": dataset.selected.label if from_selected else dataset.original.label,
                    "rows": scope["rows"],
                    "filters": [step["parameters"] for step in scope["steps"] if step["tool"] == "filter_rows"],
                }
                if item not in analysis_ranges:
                    analysis_ranges.append(item)
            trace = {
                "version": 2,
                "dataset": {
                    "name": dataset.original.name,
                    "sha256": dataset.original.checksum,
                    "rows": len(dataset.source_frame),
                    "columns": {name: str(dtype) for name, dtype in dataset.source_frame.dtypes.items()},
                },
                "question": question,
                "model": {"provider": provider, "name": model_name},
                "input_table": {"label": input_label, "rows": len(input_frame), "columns": len(input_frame.columns)},
                "query_plan": result["plan_record"],
                "analysis_ranges": analysis_ranges,
                "steps": steps,
            }
            if evidence := [report.evidence for report in reports if report.evidence is not None]:
                trace["feature_importance"] = evidence
            if before_steps or after_steps or temporary:
                trace["working_data"] = {
                    "before": before_steps,
                    "after": after_steps,
                    "rows_after": len(output_frame),
                    "table_before": dataset.selected.key,
                    "table_after": saved.key if saved else dataset.selected.key,
                    "temporary": temporary and saved is None,
                }
                if saved is not None:
                    trace["working_data"]["saved_version"] = saved.label
        return Turn(question, messages, reports, trace, activity=activity)
    except MODEL_ERRORS as error:
        if isinstance(error, ConnectionError):
            return Turn(question, error="连接不到 Ollama。请启动 Ollama 后重新发送问题。", activity=activity)
        return Turn(question, error=model_error_message(error), activity=activity)
    except ValueError as error:
        return Turn(question, error=f"无法启动分析。{error}", activity=activity)
    except (OSError, pa.ArrowException):
        return Turn(question, error="无法保存数据表或读取报告。请检查本地工作区。", activity=activity)


def show_reading_notes(original: SavedTable) -> None:
    """Say what was changed when the CSV was read, so that nothing is settled behind the user's back."""
    if original.notes:
        with st.expander(f"读表时的整理和提醒 · {len(original.notes)} 条"):
            for note in original.notes:
                st.text(f"• {note}")


def show_columns(frame: pd.DataFrame) -> None:
    """List the columns with the meaning that the agent uses for unclear names, and let the user correct it."""
    meanings = frame.attrs.get("meanings", {})
    table = pd.DataFrame({
        "字段": list(frame.columns), "意思": [meanings.get(name, {}).get("zh", "") for name in frame],
        "空缺": [int(missing_mask(values).sum()) for _, values in frame.items()], "类型": [str(dtype) for dtype in frame.dtypes],
    })
    edited = st.data_editor(table, hide_index=True, width="stretch", disabled=["字段", "空缺", "类型"], key="-".join(["columns", *map(str, frame.columns), *table["意思"]]))
    st.caption("列名看不懂时，可以在“意思”里改成你的说法。如果一列是数字代码，写成“状态，0=已取消，1=已完成”，回答时就不用再问你。之后的回答都会按这里来理解。")
    changed = {name: meaning.strip() for name, meaning, before in zip(table["字段"], edited["意思"].fillna(""), table["意思"]) if meaning.strip() != before}
    if changed:
        kept = {name: value for name, value in meanings.items() if name not in changed}
        remember_meanings(frame, kept | {name: {"zh": meaning, "en": meaning} for name, meaning in changed.items() if meaning})


def show_preview(frame: pd.DataFrame, total_rows: int):
    st.caption(f"显示前 {len(frame):,} 行 · 共 {total_rows:,} 行")
    st.dataframe(frame, hide_index=True, width="stretch")


def show_preparation(dataset: Dataset, store: TableStore):
    entry = dataset.selected
    version_title = "筛选" if entry.filter_only else "清洗"
    with st.expander(f"{version_title}逻辑与代码"):
        st.caption(f"原表 {dataset.original.rows:,} 行 · 当前版本 {entry.rows:,} 行")
        for index, step in enumerate(entry.steps, start=1):
            action = describe_call(step["tool"], step["parameters"])
            st.text(f"{index}. {action.label} · {step['rows_before']:,} → {step['rows_after']:,} 行")
            st.text("\n".join(action.details))
            st.caption(step["detail"])
        script, implementation = store.preparation_code(entry)
        replay_tab, source_tab = st.tabs(["复现脚本", "实际工具代码"])
        with replay_tab:
            st.code(script, language="python")
        with source_tab:
            st.code(implementation, language="python")
        st.download_button(
            f"下载{version_title}版 CSV", dataset.frame.to_csv(index=False).encode("utf-8-sig"),
            entry.export_name, mime="text/csv", key=f"table-csv-{entry.key}", on_click="ignore",
        )


def show_importance_evidence(evidence: dict):
    folds = evidence["folds"]
    with st.expander("因素重要性怎么解读", expanded=True):
        st.write(
            f"用 {evidence['rows']:,} 行做 {folds} 折验证。模型平均绝对误差（MAE）为 "
            f"{evidence['validation_mae']:,.4g}，只猜中位数时为 {evidence['baseline_mae']:,.4g}。"
            f"模型在 {evidence['baseline_wins']}/{folds} 折中误差更低。"
        )
        if evidence["rows"] < evidence.get("available_rows", evidence["rows"]):
            st.caption(f"本次从 {evidence['available_rows']:,} 行有效记录中抽样，抽样种子为 {evidence['sample_seed']}。")
        top = evidence["factors"][0]
        st.text(
            f"打乱「{top['field']}」后，验证误差平均增加 {top['mae_increase']:,.4g}。"
            f"它在 {top['leading_folds']}/{folds} 折中排名第一或并列第一。"
        )
        if top["leading_folds"] < folds:
            st.caption("第一名随验证折变化，具体名次需要更多数据来确认。")
        for factor in evidence["factors"]:
            st.text(f"{factor['field']} · 占比 {factor['share']:.1%} · {factor['positive_folds']}/{folds} 折打乱后误差上升")
        st.caption("占比描述模型在这份数据里的预测依赖。相关字段可能分摊重要性，因果方向和其他数据上的表现需要额外验证。")
        st.caption("占比的分母是逐列打乱后所有正向的误差增量之和。")


def show_candidate_review(review: dict):
    with st.container(border=True):
        method = {"rank_relationships": "关联排名", "feature_importance": "因素重要性",
                  "evaluate_prediction": "预测评估", "predict_value": "单条估算"}[review["method"]]
        st.text(f"{method} · 目标字段 {review['target']}")
        counts = review_counts(review)
        status = f"入选 {counts['included']} · 跳过 {counts['excluded']} · 待确认 {counts['needs_confirmation']}"
        st.caption(f"{review['target_rows']:,} 行有有效目标值 · {status}")
        if review["fields"]:
            kinds = {"numeric": "数值", "categorical": "分类", "date": "日期", "": "—"}
            st.dataframe([
                {"字段": row["field"], "审查结果": STATUS_LABELS[row["status"]], "类型": kinds[row["kind"]],
                 "有效配对行数": row["usable_rows"], "不同取值数": row["distinct_values"],
                 "原因": " ".join(REASONS[code] for code in row["reasons"])}
                for row in review["fields"]
            ], hide_index=True, width="stretch", column_config={"原因": st.column_config.TextColumn(width="large")})
        else:
            st.caption("当前请求没有可审查的候选字段。")
        if counts["needs_confirmation"]:
            st.caption("待确认的字段先没有算进去。如果它适合这次分析，点回答下面的按钮就会算进去再来一次。")


def show_query_plan(record: dict):
    """Show the form that the model filled in, and what the checks found."""
    if plan := record["plan"]:
        plan = QueryPlan(**plan)
        conditions = [describe_call("filter_rows", {"column_name": item.column, "operator": item.operator, "value": item.values or None}).details[0]
                      for item in [*plan.scope, *plan.filters]]
        rows = {
            "要算什么": plan.understanding, "任务": TASK_NAMES.get(plan.task, plan.task), "条件": "\n".join(conditions), "分组": " × ".join(filter(None, [plan.group_by, plan.split_by])),
            "统计方法": METHOD_NAMES[plan.method] if plan.task == "aggregate" else "", "统计哪一列": plan.value_column or "", "对比": "、".join(part.value for part in plan.parts),
            "排序": {"highest_first": "从高到低", "lowest_first": "从低到高"}.get(plan.order, ""), "取前几个": str(plan.limit or ""),
        }
        st.dataframe([{"项目": name, "填写": value} for name, value in rows.items() if value], hide_index=True, width="stretch")
    rejected = [attempt["problems"] for attempt in record["attempts"] if attempt["problems"]]
    if rejected:
        st.caption(f"检查退回过 {len(rejected)} 次，原因如下。")
        for problem in rejected[0]:
            st.text(f"• {problem}")
    elif record["plan"]:
        st.caption("检查通过。列名、取值和条件都能在表里或你的原话里找到。")


def show_execution_record(turn: Turn, trace: dict):
    journey = describe_journey(trace["steps"])
    reviews = [review for step in trace["steps"] if (review := step.get("evidence", {}).get("candidate_review"))]
    with st.expander("查看执行记录"):
        labels = ["分析旅程"]
        if trace["query_plan"]["plan"]:
            labels.append("填好的表")
        if reviews:
            labels.append("候选字段审查")
        labels.append("原始工具数据")
        tabs = dict(zip(labels, st.tabs(labels)))
        with tabs["分析旅程"]:
            st.markdown("**本轮问题**")
            st.text(trace["question"])
            input_table = trace["input_table"]
            st.text(f"起始数据 · {input_table['label']} · {input_table['columns']:,} 列")
            if working := trace.get("working_data"):
                st.caption(f"本轮结束时的工作表有 {working['rows_after']:,} 行。")
                if working.get("temporary"):
                    st.caption("本轮使用临时分析范围，未创建数据版本。")
                if saved := working.get("saved_version"):
                    st.caption(f"已保存 {saved}。")
            for number, step in enumerate(journey, start=1):
                with st.container(border=True):
                    st.markdown(f"**{number}. {step['action']}**")
                    if step["purpose"]:
                        st.text(f"用途 · {step['purpose']}")
                    for detail in step["method"]:
                        st.text(f"做法 · {detail}")
                    for note in step["outcome"]:
                        st.text(note)
                    for table in step["tables"]:
                        st.caption(table["title"])
                        st.dataframe(table["rows"], hide_index=True, width="stretch")
        if "填好的表" in tabs:
            with tabs["填好的表"]:
                show_query_plan(trace["query_plan"])
        if reviews:
            with tabs["候选字段审查"]:
                for review in reviews:
                    show_candidate_review(review)
        with tabs["原始工具数据"]:
            for number, step in enumerate(trace["steps"], start=1):
                st.text(f"{number}. {step['tool']}")
                st.json(step["parameters"], expanded=False)
                st.code(step["result"], language=None, wrap_lines=True)
        st.download_button(
            "下载执行记录 JSON", json.dumps({**trace, "journey": journey}, ensure_ascii=False, indent=2, default=str),
            "analysis-trace.json", mime="application/json",
            key=f"trace-{turn.messages[-1].id}", on_click="ignore",
        )


def show_choices(message: AIMessage) -> str | None:
    """Offer the options of a question back, or the next steps after an answer. Return the one that was clicked."""
    picked = None
    if choice := message.response_metadata.get("plan_choice"):
        for number, option in enumerate(choice["options"], 1):
            if st.button(option["label"], key=f"plan-choice-{message.id}-{number}", width="stretch"):
                picked = option["label"]
        if choice["options"]:
            st.caption("都不合适的话，可以在下方直接打字说明。")
    if steps := message.response_metadata.get("plan_next"):
        with st.container(horizontal=True, key="next_steps"):
            for number, step in enumerate(steps, 1):
                if st.button(step["label"], key=f"plan-next-{message.id}-{number}", icon=":material/arrow_forward:"):
                    picked = step["label"]
    return picked


def show_turn(turn: Turn, *, offer_choices: bool = False) -> str | None:
    with st.chat_message("user", avatar=":material/person:"):
        st.text(turn.question)
    with st.chat_message("assistant", avatar=":material/analytics:"):
        if turn.activity:
            st.html(activity_html(turn.activity, running=False))
        if turn.error:
            st.error(turn.error)
            return None
        answer = turn.messages[-1]
        choice = answer.response_metadata.get("plan_choice") if offer_choices else None
        # The buttons below show the options, so the numbered list would repeat them.
        st.markdown(choice["text"] if choice else answer.text.strip() or "模型没有返回可显示的回复。")
        for artifact in tool_artifacts(turn.messages):
            groups = artifact.get("group_summary")
            if groups and len(groups["groups"]) > 1:  # The answer already names a single group.
                st.dataframe(pd.DataFrame(groups["groups"]).rename(columns={
                    "group": "分组", "value": "统计值", "valid_rows": "参与统计的有效行数",
                }), hide_index=True, width="stretch")
            if ranked := artifact.get("ranked_rows"):
                st.dataframe(pd.DataFrame(ranked["rows"], columns=ranked["columns"]), hide_index=True, width="stretch")
        for report in turn.reports:
            with st.container(border=True):
                with st.container(key=f"report-image-{Path(report.filename).stem}"):
                    st.image(report.image, caption=report.title, width="stretch")
                if report.evidence:
                    show_importance_evidence(report.evidence)
                st.download_button(
                    "下载 PNG", report.image, report.filename, mime="image/png",
                    key=report.filename, on_click="ignore",
                )
        picked = show_choices(answer) if offer_choices else None
        if turn.trace:
            show_execution_record(turn, turn.trace)
        return picked


def main():
    st.set_page_config(page_title="数据分析工作台", page_icon=":material/analytics:", layout="wide")
    st.html(Path(__file__).with_name("web.css"))

    store = TableStore(table_store.DATASET_DIRECTORY)
    with st.sidebar:
        st.subheader("数据源", anchor=False)
        try:
            dataset = select_dataset(store)
        except (OSError, ValueError, pa.ArrowException):
            st.error("无法读取本地数据表。请检查工作区中的数据文件。")
            st.stop()
        st.caption(f"{len(dataset.frame):,} 行 · {len(dataset.frame.columns):,} 列")
        show_reading_notes(dataset.original)
        with st.expander("查看字段"):
            show_columns(dataset.source_frame)

        st.divider()
        st.subheader("分析模型", anchor=False)
        provider = st.radio(
            "模型服务", ("ollama", "openai"),
            index=int(os.getenv("MODEL_PROVIDER") == "openai"),
            format_func={"ollama": "本地 Ollama", "openai": "OpenAI API"}.get,
        )
        model_name = st.text_input("模型名称", value=default_model_name(provider), key=f"model_{provider}")
        api_key = ""
        if provider == "openai":
            api_key = st.text_input(
                "OpenAI API Key", type="password",
                help="留空时读取项目环境中的 OPENAI_API_KEY。",
            )
            st.caption("问题、字段信息和工具结果会发送给 OpenAI。")

        scope = (dataset.selected.key, provider)
        if st.session_state.get("scope") != scope:
            st.session_state.scope = scope
            st.session_state.turns = []
            st.session_state.pop("working_table", None)
        st.divider()
        if st.button("新对话", width="stretch", disabled=not st.session_state.turns):
            st.session_state.turns = []
            st.session_state.pop("working_table", None)
        prepared = working_table(dataset)
        frame = prepared.frame if prepared is not None else dataset.source_frame
        if "working_table" in st.session_state:
            st.caption(f"上轮临时分析范围 · {len(frame):,} 行")
            if prepared is not None:
                active_filters = [step["parameters"] for step in prepared.steps[len(dataset.selected.steps):]
                                  if step["tool"] == "filter_rows"]
                if filters := scope_filter_text(active_filters):
                    st.caption(filters)
                    st.caption(follow_up_note())
            if prepared is not None and st.button("保存当前范围为数据版本", width="stretch"):
                try:
                    save_working_table(store, dataset, prepared, provider)
                except (OSError, ValueError, pa.ArrowException):
                    st.error("无法保存当前范围。请检查本地工作区。")
                else:
                    st.rerun()
            if st.button("清除临时范围", width="stretch"):
                st.session_state.pop("working_table", None)
                st.rerun()
        if dataset.selected.steps and st.button("恢复原始数据", width="stretch"):
            st.session_state.select_table_next = dataset.original.key
            st.session_state.scope = (dataset.original.key, provider)
            st.session_state.pop("working_table", None)
            st.rerun()

    st.title("数据分析工作台", anchor=False)
    st.markdown("用自然语言分析 CSV，生成可下载的图表。")
    with st.expander("预览数据"):
        if "working_table" in st.session_state:
            st.caption("预览上轮的临时分析范围。")
        show_preview(frame.head(DEFAULT_PREVIEW_ROWS), len(frame))
    if dataset.selected.steps:
        show_preparation(dataset, store)

    example = None
    if not st.session_state.turns:
        with st.container(border=True, key="start_here"):
            st.subheader("开始分析", anchor=False)
            st.markdown("选择一个示例，或在下方输入自己的问题。")
            prompts = DEMO_QUESTIONS if dataset.selected.is_demo and not dataset.selected.steps else {
                "查看数据行": "我可以看一下这份数据吗？",
                "看看这张表的情况": "这张表有什么问题？",
            }
            for area, (label, question) in zip(st.columns(len(prompts)), prompts.items()):
                if area.button(label, width="stretch"):
                    example = question

    for turn in st.session_state.turns:
        latest_turn = turn is st.session_state.turns[-1]
        example = show_turn(turn, offer_choices=latest_turn) or example

    question = st.chat_input("输入你的分析问题…") or example
    if question and question.strip():
        question = question.strip()
        with st.chat_message("user", avatar=":material/person:"):
            st.text(question)
        with st.chat_message("assistant", avatar=":material/analytics:"):
            progress_slot = st.empty()

            def show_activity(steps):
                progress_slot.html(activity_html(steps, running=True))

            turn = analyze(question, dataset, store, provider, model_name, api_key, show_activity)
        st.session_state.turns.append(turn)
        st.rerun()


if __name__ == "__main__":
    main()
