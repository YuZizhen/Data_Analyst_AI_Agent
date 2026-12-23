"""The question bank: 100 questions for tuning (dev) and 40 that are only scored (holdout).

The first 100 were once split at random into 60 and 40. Both parts have been scored and read since, so all of them are for tuning now.
Do not tune prompts, checks or examples on a holdout question. Once its results have been read, move it to dev and write a new one.
Each expected answer is a pandas expression over `df`, written separately from src/plan_executor.py, so that both cannot share a bug.

Kinds:
- number: one value. Several expressions mean that each of these readings is acceptable. Shares are fractions.
- top: the winning label.
- table: every group with its value.
- rows: the listed values of the measured column, in order when the question asks for an order.
- ask: the table cannot answer this, so the right move is to say so or ask back.
- task: the kind of output to choose, without checking its contents.
"""

from pathlib import Path
from typing import NamedTuple

import pandas as pd

DATA = Path(__file__).with_name("data")


class Question(NamedTuple):
    id: str
    split: str
    table: str
    text: str
    kind: str
    expected: tuple[str, ...] = ()


def total(group, value, ascending=False):
    return f"df.groupby('{group}')['{value}'].sum().sort_values(ascending={ascending}).index[0]"


def average(group, value, ascending=False):
    return f"df.groupby('{group}')['{value}'].mean().sort_values(ascending={ascending}).index[0]"


BANK = [
    # sales: 地区, 产品, 渠道, 销售额, 数量, 日期
    ("sales", "销售额总和是多少", "number", "df.销售额.sum()"),
    ("sales", "每单平均卖多少钱", "number", "df.销售额.mean()"),
    ("sales", "华东一共卖了多少钱", "number", "df[df.地区=='华东'].销售额.sum()"),
    ("sales", "去掉华东，剩下地区的平均销售额是多少", "number", "df[df.地区!='华东'].销售额.mean()", "df[df.地区!='华东'].groupby('地区').销售额.mean()"),
    ("sales", "把华北和西南排除掉，总共卖了多少钱", "number", "df[~df.地区.isin(['华北','西南'])].销售额.sum()"),
    ("sales", "电脑的平均销售额比平板高多少", "number", "df[df.产品=='电脑'].销售额.mean()-df[df.产品=='平板'].销售额.mean()"),
    ("sales", "华东占总销售额的百分之几", "number", "df[df.地区=='华东'].销售额.sum()/df.销售额.sum()"),
    ("sales", "哪个地区卖得最差", "top", total("地区", "销售额", True)),
    ("sales", "哪个产品卖得最好", "top", total("产品", "销售额"), total("产品", "数量")),
    ("sales", "各渠道的销售额分别是多少", "table", "df.groupby('渠道').销售额.sum()"),
    ("sales", "三月份的销售额总和", "number", "df[df.日期.str.startswith('2024-03')].销售额.sum()"),
    ("sales", "哪个月的销售额最高", "top", "df.groupby(df.日期.str[:7]).销售额.sum().idxmax()"),
    ("sales", "线上卖出的手机有多少条记录", "number", "((df.渠道=='线上')&(df.产品=='手机')).sum()"),
    ("sales", "销售额超过 800 的有几单", "number", "(df.销售额>800).sum()"),
    ("sales", "华南或者西南的数量总和", "number", "df[df.地区.isin(['华南','西南'])].数量.sum()"),
    ("sales", "列出销售额最高的 3 条记录", "rows", "df.销售额.nlargest(3)"),
    ("sales", "销售额的中位数是多少", "number", "df.销售额.median()"),
    ("sales", "门店比线上多卖了多少钱", "number", "df[df.渠道=='门店'].销售额.sum()-df[df.渠道=='线上'].销售额.sum()"),
    ("sales", "各产品销售额占比", "table", "df.groupby('产品').销售额.sum()/df.销售额.sum()"),
    ("sales", "利润最高的是哪个地区", "ask"),
    # staff: employee, department, city, salary, years_of_service, hire_date
    ("staff", "What is the average salary?", "number", "df.salary.mean()"),
    ("staff", "How many people work in Berlin?", "number", "(df.city=='Berlin').sum()"),
    ("staff", "Which department has the lowest average salary?", "top", average("department", "salary", True)),
    ("staff", "Average salary for everyone outside Engineering", "number", "df[df.department!='Engineering'].salary.mean()"),
    ("staff", "How much more does Finance earn on average than Support?", "number", "df[df.department=='Finance'].salary.mean()-df[df.department=='Support'].salary.mean()"),
    ("staff", "What percentage of employees are in Oslo?", "number", "(df.city=='Oslo').mean()"),
    ("staff", "Headcount by department", "table", "df.groupby('department').size()"),
    ("staff", "Who are the 5 best paid employees?", "rows", "df.salary.nlargest(5)"),
    ("staff", "How many people were hired in 2021?", "number", "df.hire_date.str.startswith('2021').sum()"),
    ("staff", "Highest salary in Marketing", "number", "df[df.department=='Marketing'].salary.max()"),
    ("staff", "How many employees have more than 10 years of service?", "number", "(df.years_of_service>10).sum()"),
    ("staff", "Total payroll excluding Madrid and Oslo", "number", "df[df.city=='Berlin'].salary.sum()"),
    ("staff", "What is the average bonus per department?", "ask"),
    ("staff", "Is salary related to years of service?", "task", "relationship"),
    # scores: 班级, 科目, 性别, 分数, 学习时长, 考试日期
    ("scores", "全体平均分是多少", "number", "df.分数.mean()"),
    ("scores", "哪个班的平均分最低", "top", average("班级", "分数", True)),
    ("scores", "女生比男生平均分低多少", "number", "abs(df[df.性别=='女'].分数.mean()-df[df.性别=='男'].分数.mean())"),
    ("scores", "不及格（低于 60 分）的有多少人次", "number", "(df.分数<60).sum()"),
    ("scores", "不算英语，二班的平均分是多少", "number", "df[(df.科目!='英语')&(df.班级=='二班')].分数.mean()"),
    ("scores", "数学最高分是多少", "number", "df[df.科目=='数学'].分数.max()"),
    ("scores", "二班的考试人次占全部的比例", "number", "(df.班级=='二班').mean()"),
    ("scores", "每个科目的平均分", "table", "df.groupby('科目').分数.mean()"),
    ("scores", "哪科考得最好", "top", average("科目", "分数")),
    ("scores", "2023 年第四季度的平均分", "number", "df[(df.考试日期>='2023-10-01')&(df.考试日期<='2023-12-31')].分数.mean()"),
    ("scores", "分数最低的 5 条记录", "rows", "df.分数.nsmallest(5)"),
    ("scores", "分数的标准差", "number", "df.分数.std()"),
    ("scores", "看看分数的分布情况", "task", "distribution_chart"),
    ("scores", "哪个老师教得最好", "ask"),
    # deliveries: zone, courier, status, minutes, weight_kg, shipped_on
    ("deliveries", "How many deliveries were late?", "number", "(df.status=='late').sum()"),
    ("deliveries", "What share of deliveries were returned?", "number", "(df.status=='returned').mean()"),
    ("deliveries", "Which courier is the slowest on average?", "top", average("courier", "minutes")),
    ("deliveries", "Which zone has the fewest deliveries?", "top", "df.zone.value_counts().idxmin()"),
    ("deliveries", "Average minutes for everything except returned parcels", "number", "df[df.status!='returned'].minutes.mean()"),
    ("deliveries", "How many minutes faster is Chloe than Ben on average?", "number", "abs(df[df.courier=='Chloe'].minutes.mean()-df[df.courier=='Ben'].minutes.mean())"),
    ("deliveries", "Total weight shipped in May 2024", "number", "df[df.shipped_on.str.startswith('2024-05')].weight_kg.sum()"),
    ("deliveries", "Average delivery time in the North or South zone", "number", "df[df.zone.isin(['North','South'])].minutes.mean()"),
    ("deliveries", "How many parcels weigh at least 20 kg?", "number", "(df.weight_kg>=20).sum()"),
    ("deliveries", "Number of deliveries per month", "table", "df.groupby(df.shipped_on.str[:7]).size()"),
    ("deliveries", "Show the trend of average minutes by month", "task", "trend_chart"),
    ("deliveries", "What did customers complain about most?", "ask"),
    ("sales", "刨去华南，其余的订单平均销售额多少", "number", "df[df.地区!='华南'].销售额.mean()"),
    ("sales", "手机总共比平板多卖了多少钱", "number", "df[df.产品=='手机'].销售额.sum()-df[df.产品=='平板'].销售额.sum()"),
    ("sales", "电脑贡献了多少比例的销售额", "number", "df[df.产品=='电脑'].销售额.sum()/df.销售额.sum()"),
    ("sales", "哪种产品的平均销售额垫底", "top", average("产品", "销售额", True)),
    ("sales", "上半年哪个月卖得最惨", "top", "df.groupby(df.日期.str[:7]).销售额.sum().idxmin()"),
    ("sales", "门店渠道里华北的销售额合计", "number", "df[(df.渠道=='门店')&(df.地区=='华北')].销售额.sum()"),
    ("sales", "第二季度一共卖出多少件", "number", "df[df.日期>='2024-04-01'].数量.sum()"),
    ("sales", "销售额不到 300 的订单有几个", "number", "(df.销售额<300).sum()"),
    ("sales", "除手机外，线上渠道的销售总额", "number", "df[(df.产品!='手机')&(df.渠道=='线上')].销售额.sum()"),
    ("sales", "按地区统计平均销售额", "table", "df.groupby('地区').销售额.mean()"),
    ("sales", "数量最多的 4 单列出来", "rows", "df.数量.nlargest(4)"),
    ("sales", "退货率最高的是哪个产品", "ask"),
    ("staff", "Leaving out Support, what is the average salary?", "number", "df[df.department!='Support'].salary.mean()"),
    ("staff", "Which city has the highest total payroll?", "top", total("city", "salary")),
    ("staff", "What fraction of total payroll goes to Marketing?", "number", "df[df.department=='Marketing'].salary.sum()/df.salary.sum()"),
    ("staff", "What is the gap in average salary between Oslo and Berlin?", "number", "abs(df[df.city=='Oslo'].salary.mean()-df[df.city=='Berlin'].salary.mean())"),
    ("staff", "How many Engineering staff are based in Oslo?", "number", "((df.department=='Engineering')&(df.city=='Oslo')).sum()"),
    ("staff", "Median years of service", "number", "df.years_of_service.median()"),
    ("staff", "Which department has the most senior people on average, by years of service?", "top", average("department", "years_of_service")),
    ("staff", "How many people earn less than 50000?", "number", "(df.salary<50000).sum()"),
    ("staff", "Average salary by city", "table", "df.groupby('city').salary.mean()"),
    ("staff", "Which department has the highest staff turnover?", "ask"),
    ("scores", "语文和数学的平均分差多少", "number", "abs(df[df.科目=='语文'].分数.mean()-df[df.科目=='数学'].分数.mean())"),
    ("scores", "哪个班参加考试的人次最少", "top", "df.班级.value_counts().idxmin()"),
    ("scores", "三班以外的同学平均学习多长时间", "number", "df[df.班级!='三班'].学习时长.mean()"),
    ("scores", "90 分及以上的人次占比", "number", "(df.分数>=90).mean()"),
    ("scores", "一班男生的平均分", "number", "df[(df.班级=='一班')&(df.性别=='男')].分数.mean()"),
    ("scores", "十一月考试的平均分是多少", "number", "df[df.考试日期.str.startswith('2023-11')].分数.mean()"),
    ("scores", "每个班各有多少人次", "table", "df.groupby('班级').size()"),
    ("scores", "学习时长最短的 3 条记录", "rows", "df.学习时长.nsmallest(3)"),
    ("scores", "学习时长和分数有关系吗", "task", "relationship"),
    ("deliveries", "Not counting Ana, how many deliveries were made?", "number", "(df.courier!='Ana').sum()"),
    ("deliveries", "What percent of total weight did Ben carry?", "number", "df[df.courier=='Ben'].weight_kg.sum()/df.weight_kg.sum()"),
    ("deliveries", "Which zone is quickest on average?", "top", average("zone", "minutes", True)),
    ("deliveries", "How much longer do late parcels take than delivered ones on average?", "number", "df[df.status=='late'].minutes.mean()-df[df.status=='delivered'].minutes.mean()"),
    ("deliveries", "Heaviest parcel delivered in the West zone", "number", "df[df.zone=='West'].weight_kg.max()", "df[(df.zone=='West')&(df.status=='delivered')].weight_kg.max()"),
    ("deliveries", "How many late parcels did Ana have in the East?", "number", "((df.status=='late')&(df.courier=='Ana')&(df.zone=='East')).sum()"),
    ("deliveries", "Total weight per courier", "table", "df.groupby('courier').weight_kg.sum()"),
    ("deliveries", "Plot how total weight changes month by month", "task", "trend_chart"),
    ("deliveries", "How satisfied were the customers?", "ask"),
]


HOLDOUT = [
    ("gym", "滨江店的会员总共消费了多少", "number", "df[df.门店=='滨江店'].消费金额.sum()"),
    ("gym", "撇开金卡，会员人均消费多少", "number", "df[df.会员等级!='金卡'].消费金额.mean()"),
    ("gym", "哪门课最受欢迎", "top", "df.课程.value_counts().idxmax()"),
    ("gym", "30 岁以下的会员占比多少", "number", "(df.年龄<30).mean()"),
    ("gym", "金卡会员平均比普通会员多来几次", "number", "df[df.会员等级=='金卡'].到店次数.mean()-df[df.会员等级=='普通'].到店次数.mean()"),
    ("gym", "2023 年入会的有几个人", "number", "df.入会日期.str.startswith('2023').sum()"),
    ("gym", "消费最高的 5 位会员", "rows", "df.消费金额.nlargest(5)"),
    ("gym", "城东店贡献了总消费的几成", "number", "df[df.门店=='城东店'].消费金额.sum()/df.消费金额.sum()"),
    ("gym", "各等级会员的平均年龄", "table", "df.groupby('会员等级').年龄.mean()"),
    ("gym", "续费率最低的是哪家店", "ask"),
    ("gym", "城西店上瑜伽和游泳的一共多少人", "number", "((df.门店=='城西店')&df.课程.isin(['瑜伽','游泳'])).sum()"),
    ("gym", "哪家店的会员来得最勤", "top", "df.groupby('门店').到店次数.mean().idxmax()", "df.groupby('门店').到店次数.sum().idxmax()"),
    ("hotel", "What was the total revenue from Suite bookings?", "number", "df[df.room_type=='Suite'].price.sum()"),
    ("hotel", "Which channel brings in the least revenue?", "top", "df.groupby('channel').price.sum().idxmin()"),
    ("hotel", "How many bookings were for a week or longer?", "number", "(df.nights>=7).sum()"),
    ("hotel", "Average rating, ignoring guests from Japan", "number", "df[df.country!='Japan'].rating.mean()"),
    ("hotel", "How do Double and Single rooms differ in average price?", "number", "abs(df[df.room_type=='Double'].price.mean()-df[df.room_type=='Single'].price.mean())"),
    ("hotel", "What percentage of bookings came through the website?", "number", "(df.channel=='Website').mean()"),
    ("hotel", "Bookings per quarter", "table", "df.groupby(pd.to_datetime(df.check_in).dt.quarter.map('2024Q{}'.format)).size()"),
    ("hotel", "Which month had the highest total price?", "top", "df.groupby(df.check_in.str[:7]).price.sum().idxmax()"),
    ("hotel", "Longest stay booked by phone", "number", "df[df.channel=='Phone'].nights.max()"),
    ("hotel", "How many bookings scored below 3?", "number", "(df.rating<3).sum()"),
    ("hotel", "Which nationality cancels the most?", "ask"),
    ("hotel", "Chart the monthly number of nights", "task", "trend_chart"),
    ("sales", "四月到六月手机的销售额加起来是多少", "number", "df[(df.日期>='2024-04-01')&(df.产品=='手机')].销售额.sum()"),
    ("sales", "单笔销售额最低是多少", "number", "df.销售额.min()"),
    ("sales", "华南和西南合起来占总数量的多少", "number", "df[df.地区.isin(['华南','西南'])].数量.sum()/df.数量.sum()"),
    ("sales", "哪个产品的退款金额最大", "ask"),
    ("sales", "门店里哪个地区的销售额最高", "top", "df[df.渠道=='门店'].groupby('地区').销售额.sum().idxmax()"),
    ("sales", "数量 10 件以上（含 10 件）的订单平均销售额", "number", "df[df.数量>=10].销售额.mean()"),
    ("staff", "Whose salary is the lowest? Show the bottom 3 records.", "rows", "df.salary.nsmallest(3)"),
    ("staff", "Average years of service for people in Finance or Marketing", "number", "df[df.department.isin(['Finance','Marketing'])].years_of_service.mean()"),
    ("staff", "Besides Oslo, how many employees do we have?", "number", "(df.city!='Oslo').sum()"),
    ("staff", "What share of staff earn over 80000?", "number", "(df.salary>80000).mean()"),
    ("staff", "Which city has the fewest employees?", "top", "df.city.value_counts().idxmin()"),
    ("scores", "英语平均分比语文高几分", "number", "df[df.科目=='英语'].分数.mean()-df[df.科目=='语文'].分数.mean()"),
    ("scores", "男生里考 80 分以上的有几人次", "number", "((df.性别=='男')&(df.分数>80)).sum()", "((df.性别=='男')&(df.分数>=80)).sum()"),
    ("scores", "各班的最高分", "table", "df.groupby('班级').分数.max()"),
    ("deliveries", "How heavy is the average returned parcel?", "number", "df[df.status=='returned'].weight_kg.mean()"),
    ("deliveries", "Do heavier parcels take longer?", "task", "relationship"),
]


def questions(split: str) -> list[Question]:
    bank, prefix = {"dev": (BANK, "q"), "holdout": (HOLDOUT, "n")}[split]
    return [Question(f"{prefix}{number:03}", split, table, text, kind, tuple(expected))
            for number, (table, text, kind, *expected) in enumerate(bank, 1)]


def load_table(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv")


def expected_values(question: Question, frame: pd.DataFrame) -> list:
    if question.kind == "task":
        return list(question.expected)
    return [eval(expression, {"df": frame, "abs": abs, "pd": pd}) for expression in question.expected]
