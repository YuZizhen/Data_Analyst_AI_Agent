"""Create the small fictional tables used by the question bank. Run only to rebuild evals/data."""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).with_name("data")


def main():
    rng = np.random.default_rng(20261223)
    size = 36
    days = pd.date_range("2024-01-03", "2024-06-28", periods=size).strftime("%Y-%m-%d")
    pd.DataFrame({
        "地区": rng.choice(["华东", "华南", "华北", "西南"], size, p=[.35, .25, .25, .15]),
        "产品": rng.choice(["手机", "电脑", "平板"], size), "渠道": rng.choice(["线上", "门店"], size),
        "销售额": rng.integers(10, 95, size) * 10 + rng.integers(0, 10, size), "数量": rng.integers(1, 12, size), "日期": days,
    }).to_csv(DATA / "sales.csv", index=False, encoding="utf-8")
    pd.DataFrame({
        "employee": [f"E{number:03}" for number in range(1, size + 1)],
        "department": rng.choice(["Engineering", "Marketing", "Finance", "Support"], size),
        "city": rng.choice(["Berlin", "Madrid", "Oslo"], size), "salary": rng.integers(380, 990, size) * 100 + rng.integers(0, 100, size),
        "years_of_service": rng.integers(1, 16, size), "hire_date": rng.permutation(pd.date_range("2019-02-01", "2023-11-20", periods=size)).astype("datetime64[D]").astype(str),
    }).to_csv(DATA / "staff.csv", index=False, encoding="utf-8")
    pd.DataFrame({
        "班级": rng.choice(["一班", "二班", "三班"], size), "科目": rng.choice(["数学", "语文", "英语"], size),
        "性别": rng.choice(["男", "女"], size), "分数": rng.integers(41, 100, size), "学习时长": rng.integers(2, 20, size),
        "考试日期": pd.date_range("2023-09-05", "2024-01-20", periods=size).strftime("%Y-%m-%d"),
    }).to_csv(DATA / "scores.csv", index=False, encoding="utf-8")
    pd.DataFrame({
        "zone": rng.choice(["North", "South", "East", "West"], size), "courier": rng.choice(["Ana", "Ben", "Chloe"], size),
        "status": rng.choice(["delivered", "late", "returned"], size, p=[.6, .25, .15]), "minutes": rng.integers(8, 120, size),
        "weight_kg": rng.integers(5, 300, size) / 10, "shipped_on": pd.date_range("2024-03-01", "2024-08-30", periods=size).strftime("%Y-%m-%d"),
    }).to_csv(DATA / "deliveries.csv", index=False, encoding="utf-8")

    # Added for the second holdout, with their own generator so that the tables above stay the same.
    rng = np.random.default_rng(20261224)
    size = 48
    pd.DataFrame({
        "会员编号": [f"M{number:03}" for number in range(1, size + 1)], "门店": rng.choice(["城东店", "城西店", "滨江店"], size, p=[.45, .3, .25]),
        "课程": rng.choice(["瑜伽", "游泳", "动感单车", "力量"], size), "会员等级": rng.choice(["普通", "银卡", "金卡"], size, p=[.5, .3, .2]),
        "消费金额": rng.integers(80, 2400, size), "到店次数": rng.integers(1, 31, size), "年龄": rng.integers(18, 66, size),
        "入会日期": rng.permutation(pd.date_range("2022-07-05", "2024-05-25", periods=size)).astype("datetime64[D]").astype(str),
    }).to_csv(DATA / "gym.csv", index=False, encoding="utf-8")
    pd.DataFrame({
        "booking_id": range(5001, 5001 + size), "room_type": rng.choice(["Single", "Double", "Suite"], size, p=[.4, .45, .15]),
        "channel": rng.choice(["Website", "Phone", "Agency"], size), "country": rng.choice(["France", "Japan", "Brazil", "Canada"], size),
        "nights": rng.integers(1, 10, size), "price": rng.integers(60, 1900, size), "rating": rng.integers(2, 11, size) / 2,
        "check_in": pd.date_range("2024-01-04", "2024-12-22", periods=size).strftime("%Y-%m-%d"),
    }).to_csv(DATA / "hotel.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
