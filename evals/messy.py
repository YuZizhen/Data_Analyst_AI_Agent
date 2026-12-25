"""Large invented tables that look like real exports, and questions about them.

Each table has a clean version, which gives the expected answers, and a messy CSV, which is all the agent sees. The mess is what exports
usually bring: abbreviated headers, missing values and their placeholders, amounts and dates written in several ways, labels with stray
spaces or other spellings, repeated rows, codes without a legend, a title line, a total line, and GBK text.

An expected answer may also be the one without the repeated rows, because both readings are reasonable.
`mention` is what a careful reply should also say, such as how many values are missing.
"""

import random
import re
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import pandas as pd

DATA = Path(__file__).parents[1] / "reports" / "evals" / "messy"  # Built when needed, and ignored by Git.
MISSING = "缺失|没有填|空白|没填|missing|blank|no value"


class MessyQuestion(NamedTuple):
    id: str
    split: str
    table: str
    text: str
    kind: str
    expected: tuple[str, ...] = ()
    mention: str = ""


def some(rng, share):
    return rng.random() < share


def day(rng, start=2022, end=2024):
    return pd.Timestamp(rng.randint(start, end), rng.randint(1, 12), rng.randint(1, 28))


def orders(rng):
    """An order export from a Chinese system: short English headers, GBK, and amounts typed by hand."""
    clean, raw = [], []
    for number in range(20_000):
        region = rng.choices(["华东", "华南", "华北", "西南"], [40, 25, 20, 15])[0]
        channel, category = rng.choices(["天猫", "京东", "线下"], [5, 3, 2])[0], rng.choice(["手机", "电脑", "平板", "配件"])
        quantity = rng.randint(1, 9)
        amount = round(quantity * {"手机": 2999, "电脑": 5400, "平板": 2100, "配件": 89}[category] * rng.uniform(.7, 1.1), 2)
        status, created = rng.choices([0, 1, 2], [2, 7, 1])[0], day(rng, 2023, 2024)
        lost_region, lost_amount = some(rng, .03), some(rng, .025)
        customer = f"客户{rng.randint(1, 3000)}"
        clean.append((f"D{number:06}", customer, None if lost_region else region, channel, category, None if lost_amount else amount, quantity, status, created))
        shown_region = rng.choice(["", "-", "未知"]) if lost_region else rng.choices([region, f"{region} ", f"{region}区"], [90, 6, 4])[0]
        shown_amount = rng.choice(["", "N/A", "-"]) if lost_amount else rng.choices([f"{amount}", f"￥{amount:,.2f}", f"{amount:,.2f}"], [6, 2, 2])[0]
        written = rng.choices([f"{created:%Y-%m-%d}", f"{created.year}/{created.month}/{created.day}", f"{created:%Y%m%d}"], [7, 2, 1])[0]
        raw.append((f"D{number:06}", customer, shown_region, channel, category, shown_amount, quantity, status, written, ""))
    for index in rng.sample(range(20_000), 300):
        clean.append(clean[index])
        raw.append(raw[index])
    return (pd.DataFrame(clean, columns=["单号", "客户", "地区", "渠道", "品类", "金额", "数量", "状态", "日期"]),
            pd.DataFrame(raw, columns=["ord_no", "cust_nm", "rgn", "chnl", "cat", "amt", "qty", "sts", "crt_dt", "Unnamed: 9"]), {"encoding": "gbk"})


def staff(rng):
    """An English staff export: department spelled in several cases, salaries with a currency sign, many missing reviews."""
    clean, raw = [], []
    for number in range(6_000):
        department, city = rng.choices(["Sales", "Engineering", "Support", "Finance"], [4, 3, 2, 1])[0], rng.choice(["NYC", "SFO", "CHI", "AUS"])
        salary = rng.randint(45, 180) * 1000 + (30_000 if department == "Engineering" else 0)
        score, hired = rng.randint(1, 5), day(rng, 2015, 2024)
        left = day(rng, 2024, 2024) if some(rng, .2) and hired.year < 2024 else None
        lost_score, lost_salary = some(rng, .35), some(rng, .02)
        gender = rng.choice("MF")
        clean.append((f"E{number}", department, city, None if lost_salary else salary, None if lost_score else score, hired, left, gender))
        raw.append((f"E{number}", rng.choices([department, department.lower(), department.upper() + " "], [8, 1, 1])[0], city,
                    rng.choice(["", "n/a"]) if lost_salary else rng.choice([f"{salary}", f"${salary:,}"]), "" if lost_score else score,
                    f"{hired:%m/%d/%Y}", "" if left is None else f"{left:%m/%d/%Y}", gender))
    return (pd.DataFrame(clean, columns=["id", "dept", "city", "salary", "score", "hired", "left", "gender"]),
            pd.DataFrame(raw, columns=["EMP_ID", "Dept", "loc_cd", "yr_sal", "perf_scr", "hire_dt", "term_dt", "gndr"]), {})


def survey(rng):
    """A questionnaire export: a title line, whole questions as headers, refusals as text, and a total line at the end."""
    clean, raw = [], []
    for number in range(4_000):
        age, city = rng.choice(["18-25", "26-35", "36-45", "46以上"]), rng.choices(["上海", "北京", "成都", "广州"], [4, 3, 2, 2])[0]
        score, spent, again = rng.choices([1, 2, 3, 4, 5], [1, 2, 4, 6, 4])[0], rng.randint(10, 900) * 10, rng.choices(["愿意", "不愿意", "不确定"], [5, 2, 3])[0]
        lost_score, lost_spent, lost_age = some(rng, .06), some(rng, .18), some(rng, .05)
        clean.append((number + 1, None if lost_age else age, city, None if lost_score else score, None if lost_spent else spent, again))
        raw.append((number + 1, "未填写" if lost_age else age, city, "未填写" if lost_score else score,
                    rng.choice(["不愿透露", "未填写"]) if lost_spent else rng.choice([f"{spent}", f"{spent}元"]), again))
    total = sum(row[4] or 0 for row in clean)
    raw.append(("合计", "", "", "", total, ""))
    return (pd.DataFrame(clean, columns=["序号", "年龄段", "城市", "满意度", "消费", "推荐"]),
            pd.DataFrame(raw, columns=["序号", "Q1.您的年龄段是？", "Q2.您所在的城市", "Q3.您对本次服务的整体满意度（1-5分）", "Q4.您平均每月的消费金额（元）",
                                       "Q5.您是否愿意向朋友推荐我们？"]), {"title": "2024年用户满意度调查导出"})


def clinic(rng):
    """Outpatient visits with pinyin initials as headers, ages and fees with units, and a sentinel for unknown ages."""
    clean, raw = [], []
    for _ in range(15_000):
        ward, sex = rng.choices(["内科", "外科", "儿科", "眼科", "皮肤科"], [5, 3, 3, 1, 2])[0], rng.choice("男女")
        age = rng.randint(1, 14) if ward == "儿科" else rng.randint(15, 90)
        fee, visited = round(rng.uniform(20, 900) * (1.6 if ward == "外科" else 1), 1), day(rng, 2024, 2024)
        insured = rng.choices(["职工医保", "居民医保", "自费"], [5, 3, 2])[0]
        lost_age, lost_fee, lost_insured = some(rng, .02), some(rng, .04), some(rng, .05)
        clean.append((visited, ward, sex, None if lost_age else age, None if lost_fee else fee, None if lost_insured else insured))
        raw.append((f"{visited.year}年{visited.month}月{visited.day}日", rng.choices([ward, f" {ward}"], [9, 1])[0], sex, 999 if lost_age else age,
                    rng.choice(["", "NULL"]) if lost_fee else rng.choice([f"{fee}", f"{fee}元"]), rng.choice(["", "未知"]) if lost_insured else insured))
    return (pd.DataFrame(clean, columns=["日期", "科室", "性别", "年龄", "费用", "医保"]),
            pd.DataFrame(raw, columns=["jzrq", "ksmc", "xb", "nl", "fyje", "yblx"]), {"encoding": "gbk"})


def parcels(rng):
    """Marketplace shipments: semicolons, percent signs, Y/N flags with blanks, and two different money columns."""
    clean, raw = [], []
    for number in range(12_000):
        state, kind = rng.choices(["CA", "TX", "NY", "WA"], [4, 3, 2, 1])[0], rng.choice(["Toys", "Books", "Garden"])
        price, shipping = round(rng.uniform(5, 300), 2), round(rng.uniform(2, 25), 2)
        rate, days = rng.choice([0, 5, 10, 20]), rng.randint(1, 12) + (4 if state == "WA" else 0)
        returned = rng.choices(["Y", "N"], [1, 9])[0]
        lost_return, lost_days, sent = some(rng, .1), some(rng, .07), day(rng, 2024, 2024)
        clean.append((state, kind, price, shipping, rate / 100, None if lost_days else days, None if lost_return else returned, sent))
        raw.append((f"S{number}", state, rng.choices([kind, kind.lower(), f"{kind} "], [8, 1, 1])[0], f"${price}", f"${shipping}", f"{rate}%",
                    rng.choice(["", "TBD"]) if lost_days else days, "" if lost_return else returned, f"{sent:%d-%b-%Y}"))
    for index in rng.sample(range(12_000), 150):
        clean.append(clean[index])
        raw.append(raw[index])
    return (pd.DataFrame(clean, columns=["state", "kind", "price", "shipping", "discount", "days", "returned", "sent"]),
            pd.DataFrame(raw, columns=["shpmt_id", "seller_st", "prod_ctgry", "unit_px", "ship_chg", "disc_pct", "dlvry_days", "rtn_flg", "ship_dt"]), {"sep": ";"})


TABLES = {"orders": orders, "staff": staff, "survey": survey, "clinic": clinic, "parcels": parcels}


@lru_cache
def build(name: str) -> tuple[pd.DataFrame, Path]:
    """Return the clean table and the path of its messy CSV."""
    clean, raw, form = TABLES[name](random.Random(name))
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"{name}.csv"
    text = raw.to_csv(index=False, sep=form.get("sep", ","), lineterminator="\n")
    title = form.get("title")
    path.write_bytes((f"{title}{',' * (raw.shape[1] - 1)}\n{text}" if title else text).encode(form.get("encoding", "utf-8")))
    clean["repeated"] = raw.iloc[:len(clean)].duplicated().to_numpy()
    return clean, path


def expected_values(question: MessyQuestion) -> list:
    clean, _ = build(question.table)
    if question.kind == "task":
        return list(question.expected)
    return [eval(expression, {"df": frame, "pd": pd}) for frame in (clean, clean[~clean.repeated]) for expression in question.expected]


def top(group, value, how="sum", ascending=False):
    return f"df.groupby('{group}')['{value}'].{how}().sort_values(ascending={ascending}).index[0]"


DEV = [
    ("orders", "一共卖了多少钱", "number", "df.金额.sum()", MISSING),
    ("orders", "华东的销售额是多少", "number", "df[df.地区=='华东'].金额.sum()"),
    ("orders", "平均每单金额是多少", "number", "df.金额.mean()", MISSING),
    ("orders", "哪个地区卖得最多", "top", top("地区", "金额")),
    ("orders", "各个地区的订单数", "table", "df.地区.value_counts()", MISSING),
    ("orders", "2024 年 3 月卖了多少钱", "number", "df[(df.日期>='2024-03-01')&(df.日期<'2024-04-01')].金额.sum()"),
    ("orders", "天猫比京东多卖了多少", "number", "df[df.渠道=='天猫'].金额.sum()-df[df.渠道=='京东'].金额.sum()"),
    ("orders", "手机占总销售额的比例", "number", "df[df.品类=='手机'].金额.sum()/df.金额.sum()"),
    ("orders", "金额超过两万的订单有多少", "number", "(df.金额>20000).sum()"),
    ("orders", "哪个月的销售额最高", "top", "df.groupby(df.日期.dt.strftime('%Y-%m')).金额.sum().idxmax()"),
    ("orders", "已取消的订单有多少", "ask"),
    ("orders", "退款率是多少", "ask"),
    ("orders", "哪个地区的利润最高", "ask"),
    ("orders", "有多少订单没有填地区", "number", "df.地区.isna().sum()"),
    ("orders", "有多少个不同的客户", "number", "df.客户.nunique()"),
    ("orders", "每个品类平均一单买几件", "table", "df.groupby('品类').数量.mean()"),
    ("staff", "What is the average salary?", "number", "df.salary.mean()", MISSING),
    ("staff", "How many people work in sales?", "number", "(df.dept=='Sales').sum()"),
    ("staff", "Which department pays the most on average?", "top", top("dept", "salary", "mean")),
    ("staff", "Average performance score by department", "table", "df.groupby('dept').score.mean()", MISSING),
    ("staff", "How many people were hired in 2023?", "number", "(df.hired.dt.year==2023).sum()"),
    ("staff", "How many employees have left?", "number", "df.left.notna().sum()"),
    ("staff", "How many people have no performance score?", "number", "df.score.isna().sum()"),
    ("staff", "Median salary of women in engineering", "number", "df[(df.gender=='F')&(df.dept=='Engineering')].salary.median()"),
    ("staff", "How much more do engineers earn than support staff on average?", "number", "df[df.dept=='Engineering'].salary.mean()-df[df.dept=='Support'].salary.mean()"),
    ("staff", "Who is the manager with the biggest team?", "ask"),
    ("survey", "平均满意度是多少", "number", "df.满意度.mean()", MISSING),
    ("survey", "上海用户平均每月花多少钱", "number", "df[df.城市=='上海'].消费.mean()", MISSING),
    ("survey", "愿意推荐的人占多少", "number", "(df.推荐=='愿意').mean()"),
    ("survey", "哪个年龄段的满意度最高", "top", top("年龄段", "满意度", "mean")),
    ("survey", "打 1 分的有多少人", "number", "(df.满意度==1).sum()"),
    ("survey", "一共收了多少份问卷", "number", "len(df)"),
    ("survey", "有多少人没有填消费金额", "number", "df.消费.isna().sum()"),
    ("survey", "男性的满意度怎么样", "ask"),
    ("survey", "每个城市有多少人", "table", "df.城市.value_counts()"),
    # Looser wording, several conditions at once, and calculations that need more than one step.
    ("orders", "2024年比2023年多卖了多少", "number", "df[df.日期.dt.year==2024].金额.sum()-df[df.日期.dt.year==2023].金额.sum()"),
    ("orders", "2023年下半年华南卖了多少", "number", "df[(df.日期.dt.year==2023)&(df.日期.dt.month>6)&(df.地区=='华南')].金额.sum()"),
    ("orders", "客单价最高的渠道是哪个", "top", top("渠道", "金额", "mean")),
    ("orders", "金额最大的 5 单", "rows", "df.金额.sort_values(ascending=False).head(5)"),
    ("orders", "没填金额的订单占多少", "number", "df.金额.isna().mean()"),
    ("orders", "华东和华南加起来卖了多少", "number", "df[df.地区.isin(['华东','华南'])].金额.sum()"),
    ("orders", "除了配件，其他一共卖了多少", "number", "df[df.品类!='配件'].金额.sum()"),
    ("orders", "每个季度卖了多少", "table", "df.groupby(df.日期.dt.to_period('Q').astype(str)).金额.sum()"),
    ("orders", "买得最多的客户是谁", "top", top("客户", "金额")),
    ("orders", "华东各个品类的销售额", "table", "df[df.地区=='华东'].groupby('品类').金额.sum()"),
    ("orders", "状态是 2 的订单有多少", "number", "(df.状态==2).sum()"),
    ("orders", "1万到2万之间的订单有几个", "number", "((df.金额>=10000)&(df.金额<=20000)).sum()"),
    ("orders", "哪个快递公司送得最慢", "ask"),
    ("orders", "线下手机平均每单买几台", "number", "df[(df.渠道=='线下')&(df.品类=='手机')].数量.mean()"),
    ("orders", "京东的销售额占比", "number", "df[df.渠道=='京东'].金额.sum()/df.金额.sum()"),
    ("orders", "手机卖得最差的地区", "top", "df[df.品类=='手机'].groupby('地区').金额.sum().idxmin()"),
    ("staff", "how many women earn over 100k", "number", "((df.gender=='F')&(df.salary>100000)).sum()"),
    ("staff", "What percentage of employees are women?", "number", "(df.gender=='F').mean()"),
    ("staff", "headcount by department", "table", "df.dept.value_counts()"),
    ("staff", "How many people were hired after 2020?", "number", "(df.hired.dt.year>2020).sum()"),
    ("staff", "avg salary of people still working here", "number", "df[df.left.isna()].salary.mean()"),
    ("staff", "highest salary in finance", "number", "df[df.dept=='Finance'].salary.max()"),
    ("staff", "gender pay gap", "number", "df[df.gender=='M'].salary.mean()-df[df.gender=='F'].salary.mean()"),
    ("staff", "How many engineers left in 2024?", "number", "((df.dept=='Engineering')&df.left.notna()).sum()"),
    ("staff", "Which year did we hire the most people?", "top", "str(df.hired.dt.year.value_counts().idxmax())"),
    ("staff", "How many people got a perfect 5 in support", "number", "((df.dept=='Support')&(df.score==5)).sum()"),
    ("staff", "What is the average commute time?", "ask"),
    ("survey", "满意度低于3分的有多少人", "number", "(df.满意度<3).sum()"),
    ("survey", "北京人比上海人平均多花多少", "number", "df[df.城市=='北京'].消费.mean()-df[df.城市=='上海'].消费.mean()"),
    ("survey", "18-25 岁的人里愿意推荐的占多少", "number", "(df[df.年龄段=='18-25'].推荐=='愿意').mean()"),
    ("survey", "花费超过5000的人平均打几分", "number", "df[df.消费>5000].满意度.mean()"),
    ("survey", "大家每月花钱的中位数", "number", "df.消费.median()", MISSING),
    ("survey", "哪个城市花得最少", "top", "df.groupby('城市').消费.mean().idxmin()|df.groupby('城市').消费.sum().idxmin()"),
    ("survey", "有多少人不愿意推荐我们", "number", "(df.推荐=='不愿意').sum()"),
    ("survey", "用户的职业分别是什么", "ask"),
    ("orders", "每个地区每个品类卖了多少", "table", "df.assign(两列=df.地区+' / '+df.品类).groupby('两列').金额.sum()"),
    ("orders", "2024年第一季度华东天猫的手机卖了多少", "number", "df[(df.日期.dt.year==2024)&(df.日期.dt.quarter==1)&(df.地区=='华东')&(df.渠道=='天猫')&(df.品类=='手机')].金额.sum()"),
    ("orders", "消费最高的前三名客户", "table", "df.groupby('客户').金额.sum().nlargest(3)"),
    ("orders", "哪个季度卖得最差", "top", "str(df.groupby(df.日期.dt.to_period('Q')).金额.sum().idxmin())"),
    ("orders", "京东上卖得最好的是什么", "top", "df[df.渠道=='京东'].groupby('品类').金额.sum().idxmax()"),
    ("staff", "What share of the sales team are women?", "number", "(df[df.dept=='Sales'].gender=='F').mean()"),
    ("staff", "Is pay related to performance?", "task", "relationship"),
    ("staff", "Which city has the most engineers?", "top", "df[df.dept=='Engineering'].city.value_counts().idxmax()"),
    ("staff", "average salary by department and gender", "table", "df.assign(both=df.dept+' / '+df.gender).groupby('both').salary.mean()"),
    ("survey", "满意度怎么样", "number", "df.满意度.mean()", MISSING),
    ("survey", "满意度和消费金额有没有关系", "task", "relationship"),
    ("survey", "成都给5分的占多少", "number", "(df[df.城市=='成都'].满意度==5).mean()|(df[(df.城市=='成都')&df.满意度.notna()].满意度==5).mean()"),
    ("orders", "每个地区卖得最好的品类是什么", "table", "(lambda t: t[t.index.isin(t.groupby(t.index.str.split(' / ').str[0]).idxmax())])(df.assign(两列=df.地区+' / '+df.品类).groupby('两列').金额.sum())"),
    ("orders", "买了不止一次的客户有多少", "number", "(df.客户.value_counts()>1).sum()"),
    ("orders", "哪个渠道的手机卖得最好", "top", "df[df.品类=='手机'].groupby('渠道').金额.sum().idxmax()"),
    ("staff", "highest paid department in each city", "table", "(lambda t: t[t.index.isin(t.groupby(t.index.str.split(' / ').str[0]).idxmax())])(df.assign(both=df.city+' / '+df.dept).groupby('both').salary.mean())"),
    ("survey", "每个年龄段有多少人愿意推荐", "table", "df[df.推荐=='愿意'].年龄段.value_counts()"),
]
HOLDOUT = [
    ("clinic", "平均每次看病花多少钱", "number", "df.费用.mean()", MISSING),
    ("clinic", "哪个科室的病人最多", "top", "df.科室.value_counts().idxmax()"),
    ("clinic", "病人的平均年龄是多少", "number", "df.年龄.mean()"),
    ("clinic", "儿科一共收了多少钱", "number", "df[df.科室=='儿科'].费用.sum()"),
    ("clinic", "自费的占多少", "number", "(df.医保=='自费').mean()|(df.医保=='自费').sum()/df.医保.notna().sum()"),
    ("clinic", "五月份有多少人次", "number", "(df.日期.dt.month==5).sum()"),
    ("clinic", "60 岁以上的女性有多少", "number", "((df.年龄>=60)&(df.性别=='女')).sum()|((df.年龄>60)&(df.性别=='女')).sum()"),
    ("clinic", "外科比内科平均贵多少", "number", "df[df.科室=='外科'].费用.mean()-df[df.科室=='内科'].费用.mean()"),
    ("clinic", "各科室的平均费用", "table", "df.groupby('科室').费用.mean()", MISSING),
    ("clinic", "哪个医生看的病人最多", "ask"),
    ("clinic", "有多少条没有填医保类型", "number", "df.医保.isna().sum()"),
    ("clinic", "哪个月收入最高", "top", "df.groupby(df.日期.dt.strftime('%Y-%m')).费用.sum().idxmax()"),
    ("parcels", "What is the average price?", "number", "df.price.mean()"),
    ("parcels", "Which state has the slowest delivery on average?", "top", top("state", "days", "mean")),
    ("parcels", "How many orders were returned?", "number", "(df.returned=='Y').sum()", MISSING),
    ("parcels", "Total shipping cost for toys", "number", "df[df.kind=='Toys'].shipping.sum()"),
    ("parcels", "What share of parcels went out with a 20% discount?", "number", "(df.discount==.2).mean()"),
    ("parcels", "How many parcels have no delivery time yet?", "number", "df.days.isna().sum()"),
    ("parcels", "Average delivery time by state", "table", "df.groupby('state').days.mean()", MISSING),
    ("parcels", "Which carrier is the fastest?", "ask"),
    ("parcels", "How many books were shipped in March 2024?", "number", "((df.kind=='Books')&(df.sent.dt.month==3)).sum()"),
    ("parcels", "Median price of garden products", "number", "df[df.kind=='Garden'].price.median()"),
]


def questions(split: str) -> list[MessyQuestion]:
    bank, prefix = (DEV, "m") if split == "dev" else (HOLDOUT, "h")
    return [MessyQuestion(f"{prefix}{number:03}", split, table, text, kind, tuple(rest[0].split("|") if rest and re.search(r"\|(?:\(|df)", rest[0]) else rest[:1]),
                          rest[1] if len(rest) > 1 else "") for number, (table, text, kind, *rest) in enumerate(bank, 1)]
