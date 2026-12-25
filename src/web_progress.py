"""Turn progress events into short, visible activity messages."""

from dataclasses import dataclass
from html import escape

from src.plan_answer import PLAN_TOOL


@dataclass(frozen=True)
class Activity:
    label: str
    phase: str = "review"
    details: tuple[str, ...] = ()
    source: str = ""  # Steps of the plan itself are not kept with the answer.


PREDICTION_MODELS = {"decision_tree": "单棵决策树", "linear_regression": "线性回归", "ridge": "岭回归", "random_forest": "随机森林"}
FILTER_LABELS = {
    "equals": "等于", "not_equals": "不等于", "in": "属于", "contains": "包含",
    "greater_than": "大于", "at_least": "至少为", "less_than": "小于", "at_most": "至多为", "not_in": "不属于", "in_period": "在",
    "is_empty": "没有填", "not_empty": "已填",
}


def field_label(name) -> str:
    return f"「{name}」" if isinstance(name, str) and name.strip() else "待选字段"


def describe_call(name: str, params: dict) -> Activity | None:
    match name:
        case _ if name == PLAN_TOOL:
            return Activity("按查询计划计算", details=(params["summary"], *params.get("evidence", [])))
        case "filter_rows":
            field, operator, value = field_label(params["column_name"]), params["operator"], params["value"]
            shown = "、".join(map(str, value)) if isinstance(value, list) else "" if value is None else value
            return Activity("筛选数据", details=(f"只保留{field}{FILTER_LABELS[operator]} {shown}".rstrip() + " 的行。",))
        case "drop_missing" | "drop_duplicates":
            fields = "、".join(map(field_label, params["columns"] or []))
            if name == "drop_missing":
                return Activity("清理缺失值", details=(f"删除在{fields}中有空值的行。",))
            return Activity("去除重复行", details=(f"按{fields or '整行'}去重，保留每组首次出现的行。",))
        case "convert_column":
            label = {"number": "数值", "date": "日期", "text": "文本"}[params["data_type"]]
            return Activity("转换字段类型", details=(f"将{field_label(params['column_name'])}转为{label}。",))
        case "add_column":
            return Activity("增加一列", details=(f"{field_label(params['column_name'])}等于 {params['expression']}。",))
        case "rank_relationships":
            detail = f"把其他各列逐一和{field_label(params['target_column'])}比较。数字列用相关系数，分类列用关联强度。"
            return Activity("比较各列的关系", details=(detail,))
        case "feature_importance":
            detail = f"预测{field_label(params['target_column'])}，逐列打乱取值，看预测变差多少。"
            return Activity("计算各列的重要性", details=(detail,))
        case "evaluate_prediction" | "predict_value":
            title = "估算单条记录" if name == "predict_value" else "评估预测误差"
            return Activity(title, details=(f"用留出的记录检验{field_label(params['target_column'])}的预测误差，并与只猜中位数比较。",))
    return None


def update_plan_activity(activity: list[Activity], event: dict) -> bool:
    """Show what happens to the query plan. These steps are only shown while the answer is running."""
    if event.get("event") != "plan_progress":
        return False
    label = {"read": "正在把问题填成查询计划", "calculate": "计划通过检查，正在计算", "draw": "正在画图"}[event["stage"]]
    activity.append(Activity(label, "chart" if event["stage"] == "draw" else "review", (event["detail"],) if event.get("detail") else (), PLAN_TOOL))
    return True


def update_candidate_activity(activity: list[Activity], event: dict) -> bool:
    if event.get("event") != "candidate_review":
        return False
    target = field_label(event["target"])
    label = "正在审查候选字段"
    scope = f"为目标{target}检查有效样本、取值变化和字段用途。"
    if event["stage"] == "start":
        activity.append(Activity(label, details=(scope,)))
    else:
        counts = event["counts"]
        summary = f"入选 {counts['included']} 个，跳过 {counts['excluded']} 个，待确认 {counts['needs_confirmation']} 个。"
        for index in range(len(activity) - 1, -1, -1):
            if activity[index] == Activity(label, details=(scope,)):
                activity[index] = Activity(label, details=(scope, summary))
                break
    return True


def update_prediction_activity(activity: list[Activity], event: dict) -> bool:
    if event.get("event") != "prediction_progress":
        return False
    target = field_label(event["target"])
    match event["stage"]:
        case "fit":
            label = "正在训练并验证"
            method = {"random": "随机训练/测试切分", "chronological": "按时间训练/测试切分"}.get(event.get("split"))
            step = method or f"第 {event['fold']}/{event['folds']} 折"
            model = PREDICTION_MODELS.get(event.get("model"))
            model_detail = f"使用{model}，" if model else ""
            detail = f"{step}。{model_detail}用留出记录评估{target}的预测误差。"
            if event.get("sampled", event["rows"] < event["available_rows"]):
                detail += f"本次从 {event['available_rows']:,} 行有效记录中抽取 {event['rows']:,} 行。"
        case "importance":
            label = "正在计算因素重要性"
            detail = f"第 {event['fold']}/{event['folds']} 折。逐列打乱验证数据，比较误差变化。"
        case "refit":
            label = "正在拟合估算模型"
            detail = f"交叉验证已完成，用选定样本拟合估算模型以预测{target}。"
        case _:
            return False
    step = Activity(label, "review", (detail,), event["event"])
    for index in range(len(activity) - 1, -1, -1):
        item = activity[index]
        if item.source == step.source and item.label == label:
            activity[index] = step
            break
    else:
        activity.append(step)
    return True


WORKSTATION = """
<div class="analyst-workstation" aria-hidden="true">
    <span class="desk-shadow"></span>
    <span class="desk-monitor">
        <span class="desk-screen">
            <i class="screen-grid"></i>
            <span class="screen-bars"><i></i><i></i><i></i><i></i></span>
        </span>
    </span>
    <span class="desk-surface"></span>
    <span class="desk-keyboard"></span>
    <span class="analyst-sleeve sleeve-left"></span>
    <span class="analyst-sleeve sleeve-right"></span>
    <span class="analyst-hand hand-left"></span>
    <span class="analyst-hand hand-right"></span>
    <span class="analyst-shirt"></span>
    <span class="analyst-head">
        <i class="analyst-neck"></i><i class="analyst-hair"></i>
    </span>
    <span class="analyst-chair"></span>
</div>
"""


def activity_html(steps: list[Activity], *, running: bool) -> str:
    def bubble_text(step: Activity) -> str:
        details = "".join(
            f'<span class="activity-detail">{escape(detail)}</span>'
            for detail in getattr(step, "details", ())
        )
        return f'<strong class="activity-label">{escape(step.label)}</strong>{details}'

    archived = steps[:-1] if running else steps
    history = "".join(
        f'<li class="activity-bubble activity-past">{bubble_text(step)}</li>' for step in archived
    )
    if history:
        history = f'<ol class="activity-history">{history}</ol>'

    scene = ""
    state = "settled"
    if running:
        step = steps[-1]
        state = f"running phase-{escape(step.phase)}"
        scene = (
            f'<div class="activity-scene">{WORKSTATION}'
            f'<div class="activity-bubble activity-current" role="status">{bubble_text(step)}</div>'
            '</div>'
        )
    return f'<div class="agent-activity {state}" aria-label="分析进度">{history}{scene}</div>'
