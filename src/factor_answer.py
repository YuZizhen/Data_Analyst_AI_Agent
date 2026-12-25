"""Answer which columns influence a number, and what that number is likely to be."""

import re
from dataclasses import dataclass

import pandas as pd
from langgraph.config import get_stream_writer

from src.plan_executor import describe_filters, select_all, shown
from src.query_plan import Filter, QueryPlan
from src.tools.dataset import AnalysisError, date_values
from src.tools.importance import feature_importance
from src.tools.predictions import MIN_VALID_ROWS, assess_model
from src.tools.relationships import rank_relationships

IMPORTANCE = re.compile(r"重要性|预测|贡献|占比|\bimportan\w*|\bpredict\w*|\bshares?\b", re.I)
MODELS = {
    "decision_tree": (re.compile(r"决策树|\bdecision tree\b", re.I), "决策树", "a decision tree"),
    "ridge": (re.compile(r"岭回归|\bridge\b", re.I), "岭回归", "ridge regression"),
    "linear_regression": (re.compile(r"线性回归|\blinear(?: regression)?\b", re.I), "线性回归", "linear regression"),
    "random_forest": (re.compile(r"随机森林|\brandom forest\b", re.I), "随机森林", "a random forest"),
}
TEST_SHARE = re.compile(r"(\d{1,2})\s*%\s*(?:的)?(?:数据|记录)?(?:来|做|用来|用于|作为?)*\s*(?:测试|检验|验证)|(?:测试|检验|验证)(?:集)?(?:用|占|留)?\s*(\d{1,2})\s*%|\b(\d{1,2})\s*%\s*(?:for )?test", re.I)
BY_TIME = re.compile(r"按时间(?:先后|顺序)?(?:切|划|分|来)|时间切分|\bchronological", re.I)
CROSS = re.compile(r"交叉(?:验证|检验)|\bcross.?validat", re.I)
TOP_FACTORS = re.compile(r"(?:前|最重要的|\btop )\s*(\d{1,2})", re.I)
DEFAULT_FACTORS = 5


@dataclass(frozen=True)
class FactorResult:
    tool: str
    parameters: dict
    artifact: dict
    text: str
    pending: tuple[str, ...]  # Columns that only count once the user agrees.


def notify(event: dict) -> None:
    """Report progress to the interface. Outside a running graph nobody listens."""
    try:
        writer = get_stream_writer()
    except RuntimeError:
        return
    writer(event)


def pending_columns(review: dict) -> tuple[str, ...]:
    return tuple(row["field"] for row in review["fields"] if row["status"] == "needs_confirmation")


def quoted(name: str, chinese: bool) -> str:
    return f"「{name}」" if chinese else name


def rank_factors(plan: QueryPlan, question: str, frame: pd.DataFrame, chinese: bool) -> FactorResult:
    """Compare every column with the measured one, or share out how much a prediction relies on each."""
    rows = select_all(frame.drop_duplicates() if plan.distinct else frame, [*plan.scope, *plan.filters])
    top = int(number[1]) if (number := TOP_FACTORS.search(question)) else DEFAULT_FACTORS
    top = max(1, min(top, 25))
    if IMPORTANCE.search(question):
        evidence, review = feature_importance(rows, plan.value_column, top, notify=notify, confirmed=set(plan.confirmed))
        artifact = {"feature_importance": evidence, "candidate_review": review}
        return FactorResult("feature_importance", {"target_column": plan.value_column, "top_n": top}, artifact, describe_importance(evidence, chinese), pending_columns(review))
    ranking, review = rank_relationships(rows, plan.value_column, top, confirmed=set(plan.confirmed))
    if not (ranking["numeric"] or ranking["categorical"]):
        raise AnalysisError("No other column can be compared with this one.")
    artifact = {"relationship_ranking": ranking, "candidate_review": review}
    return FactorResult("rank_relationships", {"target_column": plan.value_column}, artifact, describe_ranking(ranking, chinese), pending_columns(review))


def strength(size: float, chinese: bool) -> str:
    level = sum(size >= limit for limit in (.1, .3, .5))
    return (("几乎没有关系", "关系很弱", "关系中等", "关系较强") if chinese else ("practically none", "weak", "moderate", "strong"))[level]


def describe_ranking(ranking: dict, chinese: bool) -> str:
    target = quoted(ranking["target"], chinese)
    lines = []
    if ranking["numeric"]:
        lines.append("**数字列**（相关系数，-1 到 1，越接近 0 越没关系）" if chinese else "**Numeric columns** (correlation from -1 to 1, where 0 means none)")
        for item in ranking["numeric"]:
            words = strength(abs(item["r"]), chinese)
            if abs(item["r"]) >= .1:
                words += ("，它越高，{}往往越{}" if chinese else ", higher values go with {1} {0}").format(target, ("高" if item["r"] > 0 else "低") if chinese else ("higher" if item["r"] > 0 else "lower"))
            lines.append(f"- {quoted(item['field'], chinese)}：{item['r']:+.2f}，{words}" if chinese else f"- {item['field']}: {item['r']:+.2f}, {words}")
    if ranking["categorical"]:
        lines.append(("\n" if lines else "") + ("**分类列**（关联强度，0 到 1）" if chinese else "**Category columns** (strength from 0 to 1)"))
        lines += [f"- {quoted(item['field'], chinese)}：{item['eta']:.2f}，{strength(item['eta'], chinese)}，共 {item['groups']} 类" if chinese
                  else f"- {item['field']}: {item['eta']:.2f}, {strength(item['eta'], chinese)}, {item['groups']} categories" for item in ranking["categorical"]]
    leaders = [f"**{quoted(ranking[kind][0]['field'], chinese)}**" for kind, score in (("numeric", "r"), ("categorical", "eta")) if ranking[kind] and abs(ranking[kind][0][score]) >= .1]
    if chinese:
        opening = f"和{target}关系最大的是 {'，分类里是 '.join(leaders)}。" if leaders else f"没有哪一列和{target}有明显关系。"
        closing = "两种分数算法不同，不能互相比大小。它们只说明一起变化，不说明谁导致谁。"
    else:
        opening = f"The columns most closely related to {target}: {', '.join(leaders)}." if leaders else f"No column is clearly related to {target}."
        closing = "The two scores are calculated differently, so do not compare them. They show what moves together, not what causes what."
    return f"{opening}\n\n" + "\n".join(lines) + f"\n\n{closing}"


def describe_importance(evidence: dict, chinese: bool) -> str:
    target = quoted(evidence["target"], chinese)
    lines = [f"- {quoted(item['field'], chinese)}{'：' if chinese else ': '}{item['share']:.1%}" for item in evidence["factors"]]
    if evidence["other"]["count"]:
        lines.append(f"- 其他 {evidence['other']['count']} 列合计：{evidence['other']['share']:.1%}" if chinese else f"- {evidence['other']['count']} other columns: {evidence['other']['share']:.1%}")
    first = f"**{quoted(evidence['factors'][0]['field'], chinese)}**"  # Bold text that starts with 「 needs a space in front of it.
    accuracy = f"{shown(evidence['validation_mae'])}", f"{shown(evidence['baseline_mae'])}"
    if chinese:
        return (f"预测{target}时，最有用的是 {first}。\n\n" + "\n".join(lines) + f"\n\n做法是把一列打乱，看预测变差多少。模型平均差 {accuracy[0]}，只猜中位数会差 {accuracy[1]}。"
                "这说明模型靠哪些列来猜，不说明改变它们就能改变结果。")
    return (f"{first} helps most to predict {target}.\n\n" + "\n".join(lines) + f"\n\nEach column was shuffled to see how much worse the predictions get. The model is off by {accuracy[0]} on average, "
            f"while always guessing the median is off by {accuracy[1]}. This shows what the model relies on, not what causes the result.")


def predict(plan: QueryPlan, question: str, frame: pd.DataFrame, chinese: bool) -> FactorResult:
    """Test how well the other columns predict a number, and estimate one case when the question describes it."""
    known = [item for item in plan.filters if item.operator == "equals"]
    rows = select_all(frame.drop_duplicates() if plan.distinct else frame, [*plan.scope, *(item for item in plan.filters if item not in known)])
    options = {"model": next((name for name, (pattern, _, _) in MODELS.items() if pattern.search(question)), "random_forest"), "split": "random"}
    if share := TEST_SHARE.search(question):
        options["test_size"] = min(max(int(next(filter(None, share.groups()))), 5), 50) / 100
    dates = [name for name in frame if date_values(frame[name]) is not None]
    if BY_TIME.search(question) and dates:
        options.update(split="chronological", time_column=dates[0])
    elif CROSS.search(question):
        options["split"] = "cross_validation"
    inputs = {item.column: item.values[0] for item in known if item.column != plan.value_column}
    method = "predict_value" if inputs else "evaluate_prediction"
    _, evidence, review = assess_model(rows, plan.value_column, method, notify=notify, confirmed=set(plan.confirmed) | set(inputs), inputs=inputs or None, **options)
    parameters = {"target_column": plan.value_column, **({"inputs": inputs} if inputs else {}), **options}
    return FactorResult(method, parameters, {"prediction_evaluation": evidence, "candidate_review": review}, describe_prediction(evidence, known, chinese),
                        () if inputs else pending_columns(review))


def describe_prediction(evidence: dict, known: list[Filter], chinese: bool) -> str:
    target, error, baseline = quoted(evidence["target"], chinese), shown(evidence["validation_mae"]), shown(evidence["baseline_mae"])
    useful, slight = evidence["validation_mae"] < evidence["baseline_mae"], evidence["validation_mae"] > .9 * evidence["baseline_mae"]
    score = evidence["scores"][0]
    _, zh, en = MODELS[evidence["model"]]
    fields = ("、" if chinese else ", ").join(quoted(name, chinese) for name in evidence["fields"])
    if chinese:
        tested = f"先拿 {score['train_rows']:,} 条记录学习，再用没见过的 {score['test_rows']:,} 条来考它" if evidence["folds"] == 1 else f"把记录分成 {evidence['folds']} 份轮流考它"
        accuracy = f"我用{zh}，{tested}：平均差 **{error}**，只猜中位数平均差 {baseline}"
        verdict = "，只好了一点点，参考价值不大。" if useful and slight else "，所以这个预测有参考价值。" if useful else "，还不如直接猜中位数，**所以这个预测不可靠**。"
        if estimate := evidence.get("estimate"):
            unseen = f"数据里没有出现过{'、'.join(quoted(name, True) for name in estimate['unseen_categories'])}的这个取值，所以更不准。" if estimate["unseen_categories"] else ""
            return f"{describe_filters(known, True)}时，{target}估计是 **{shown(estimate['value'])}**。{unseen}\n\n{accuracy}{verdict}"
        return f"{'可以预测' if useful and not slight else '目前预测不准'}{target}。{accuracy}{verdict}\n\n用到的列：{fields}。想估算某一条，把已知情况告诉我，例如“预测一下……”加上这些列的值。"
    tested = f"learned from {score['train_rows']:,} records and was tested on {score['test_rows']:,} others" if evidence["folds"] == 1 else f"was tested in {evidence['folds']} rounds on records it had not seen"
    accuracy = f"The model, {en}, {tested}. It is off by **{error}** on average, while always guessing the median is off by {baseline}"
    verdict = ", so it helps only a little." if useful and slight else ", so it is of some use." if useful else ". That is no better than guessing, so **do not rely on it**."
    if estimate := evidence.get("estimate"):
        unseen = f" The data has no such value of {', '.join(estimate['unseen_categories'])}, so this is less certain." if estimate["unseen_categories"] else ""
        return f"When {describe_filters(known, False)}, {target} is estimated at **{shown(estimate['value'])}**.{unseen}\n\n{accuracy}{verdict}"
    return f"{target} {'can be predicted to some degree' if useful and not slight else 'cannot be predicted well'}. {accuracy}{verdict}\n\nColumns used: {fields}. To estimate one case, tell me what is known about it."


def explain_failure(error: AnalysisError, plan: QueryPlan, chinese: bool) -> str:
    """Say in plain words why the columns could not be compared or used for a prediction."""
    message, target = str(error), quoted(plan.value_column, chinese)
    if message.startswith("Prediction needs"):
        return f"预测至少要有 {MIN_VALID_ROWS} 条填了{target}的记录，现在不够，所以没有算。" if chinese else f"A prediction needs at least {MIN_VALID_ROWS} records with {target}, and there are fewer."
    if "did not beat" in message or "No column made" in message:
        return f"用现有的列猜不准{target}，还不如直接猜中位数，所以分不出哪列更重要。" if chinese else f"The other columns do not predict {target} better than guessing the median, so none can be called important."
    if "eligible" in message:
        return f"你给出的列里有的不能用来预测{target}，例如编号或取值几乎没有变化的列。换几个已知条件再试。" if chinese else f"Some of the given columns cannot be used to predict {target}. Try other known facts."
    return f"这些记录算不出和{target}的关系，可能是记录太少，或者数值都一样。" if chinese else f"These records do not show a relation to {target}. There may be too few, or the values do not vary."
