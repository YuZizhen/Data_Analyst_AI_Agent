"""Readable descriptions of recorded tool decisions and results."""

from src.tools.candidates import review_counts
from src.web_progress import PREDICTION_MODELS, describe_call

PURPOSES = {
    "run_query_plan": "先把问题填成固定格式的查询计划，检查通过后由代码计算。",
    "filter_rows": "先确定这次要分析的范围，后续统计才会用到符合条件的记录。",
    "drop_missing": "让后续分析使用指定字段都有值的记录。",
    "drop_duplicates": "按指定的去重标准，避免相同记录被重复计入。",
    "add_column": "把公式算出来的值当成一列，后面的问题就能直接用。",
    "convert_column": "让字段能按数值、日期或文本的规则参与后续操作。",
    "rank_relationships": "回答哪个字段关联更强，需要把多个候选字段逐一和同一个目标列比较。",
    "feature_importance": "比较验证时打乱各个字段带来的误差变化，可以衡量模型更依赖哪些字段做预测。",
    "evaluate_prediction": "用留出的记录衡量预测误差，再与只猜训练集中位数的基准比较。",
    "predict_value": "用给定输入估算一条新记录，并用测试数据报告误差。",
}


def summarize_evidence(evidence: dict) -> tuple[list[str], list[dict]]:
    notes, tables = [], []
    if changes := evidence.get("row_change"):
        notes.append(f"这一步处理前有 {changes['before']:,} 行，处理后有 {changes['after']:,} 行。")
    if ranking := evidence.get("relationship_ranking"):
        notes.append(f"在 {ranking['rows']:,} 行中检查了 {ranking['candidate_count']:,} 个候选字段。")
        if ranking["numeric"]:
            tables.append({"title": "数值字段 · 按 Pearson r 的绝对值排序", "rows": [
                {"字段": row["field"], "Pearson r": f"{row['r']:+.3f}", "有效配对行数": row["rows"]}
                for row in ranking["numeric"]
            ]})
        if ranking["categorical"]:
            tables.append({"title": "分类字段 · 按相关比 η 排序", "rows": [
                {"字段": row["field"], "相关比 η": f"{row['eta']:.3f}", "有效行数": row["rows"], "类别数": row["groups"]}
                for row in ranking["categorical"]
            ]})
        if ranking["skipped_count"] and "candidate_review" not in evidence:
            notes.append(f"有 {ranking['skipped_count']:,} 个字段被跳过，具体原因见原始工具数据。")
        notes.append("两种指标各自在对应的字段类型内比较，结果描述当前样本里的关联。")
    if groups := evidence.get("group_summary"):
        notes.append(f"使用 {groups['rows_used']:,} / {groups['working_rows']:,} 行，共得到 {groups['group_count']:,} 组。")
        tables.append({"title": "分组统计结果", "rows": [
            {"分组": row["group"], "数值": row["value"], "有效行数": row.get("valid_rows")} for row in groups["groups"]
        ]})
    if result := evidence.get("plan_result"):
        notes.append(f"范围内共有 {result['used']:,} 条记录。")
    if count := evidence.get("row_count"):
        notes.append(f"当前范围共有 {count['rows']:,} 条记录，包含字段缺失的记录。")
    if ranked := evidence.get("ranked_rows"):
        notes.append(f"从 {ranked['working_rows']:,} 行中找到 {ranked['rows_with_sort_value']:,} 条可排序记录，显示 {len(ranked['rows']):,} 条。")
    if evaluation := evidence.get("feature_importance") or evidence.get("prediction_evaluation"):
        folds = evaluation["folds"]
        details = evaluation.get("split_details", {"split": "cross_validation"})
        split = {"random": "随机训练/测试切分", "chronological": "按时间训练/测试切分"}.get(details["split"], f"{folds} 折交叉验证")
        model = evaluation.get("model", "random_forest")
        notes.append(
            f"{PREDICTION_MODELS.get(model, model)} · {split} · 使用 {evaluation['rows']:,} 行。"
            f"模型 MAE 为 {evaluation['validation_mae']:,.6g}，中位数基准为 {evaluation['baseline_mae']:,.6g}。"
        )
        if fields := evaluation.get("fields"):
            notes.append(f"输入字段 · {'、'.join(fields)}。")
        params = evaluation.get("model_params", {})
        common = {"max_depth": "最大深度", "min_samples_leaf": "叶节点最少记录", "n_estimators": "树数量", "alpha": "正则化系数"}
        if settings := [f"{label} {params[key]}" for key, label in common.items() if key in params]:
            notes.append(f"模型设置 · {' · '.join(settings)}。")
        if details.get("split_seed") is not None:
            notes.append(f"切分种子为 {details['split_seed']}。填补、编码和缩放参数使用训练集拟合。")
        if details.get("test_size") is not None:
            notes.append(f"请求的测试集占比为 {details['test_size']:.0%}。实际训练和测试行数见下表。")
        if details.get("time_column"):
            notes.append(f"按「{details['time_column']}」切分。训练截至 {details['train_to']}，测试始于 {details['test_from']}。"
                         f"有 {details['invalid_time_rows']:,} 行日期缺失或不可解析。")
        if evaluation.get("sample_seed") is not None:
            notes.append(f"从 {evaluation['available_rows']:,} 行有效记录中随机抽样，抽样种子为 {evaluation['sample_seed']}。")
        if scores := evaluation.get("scores"):
            tables.append({"title": "训练与测试明细", "rows": [
                {"折或切分": row["fold"], "训练行数": row["train_rows"], "测试行数": row["test_rows"],
                 "MAE": row["model_mae"], "基准 MAE": row["baseline_mae"], "RMSE": row["rmse"], "R²": row["r2"]}
                for row in scores
            ]})
        if estimate := evaluation.get("estimate"):
            notes.append(f"单条估计值 {estimate['value']:,.8g}，估价模型使用 {estimate['training_rows']:,} 行训练。")
            if estimate["unseen_categories"]:
                notes.append(f"估价时遇到训练中未见的类别字段 · {'、'.join(estimate['unseen_categories'])}。")
    if importance := evidence.get("feature_importance"):
        folds = importance["folds"]
        tables.append({"title": "图中单列因素的验证结果", "rows": [
            {"因素": row["field"], "占比": f"{row['share']:.1%}", "打乱后误差上升的折数": f"{row['positive_folds']}/{folds}"}
            for row in importance["factors"]
        ]})
    if evidence.get("png_created"):
        notes.append("已生成 PNG 图表。")
    return notes, tables


def describe_journey(steps: list[dict]) -> list[dict]:
    journey = []
    for step in steps:
        name = step["tool"]
        action = describe_call(name, step["parameters"])
        notes, tables = summarize_evidence(step.get("evidence", {}))
        if review := step.get("evidence", {}).get("candidate_review"):
            counts = review_counts(review)
            notes.insert(0, f"候选字段审查 · {counts['included']} 个入选，{counts['excluded']} 个跳过，{counts['needs_confirmation']} 个待确认。")
        journey.append({
            "action": action.label if action else name,
            "purpose": PURPOSES.get(name, ""), "method": list(action.details) if action else [],
            "outcome": notes, "tables": tables,
        })
    return journey
