# Agentic Data Analyst

A data analysis agent that fills in a checked form before it calculates, built with **LangChain**, **LangGraph**, **Pandas**, and **Matplotlib**. Ask a question in the browser or CLI to inspect a CSV, prepare the data, and generate downloadable PNG reports.

## What makes it different

- **Form first, then calculation.** The model fills in a fixed-format query plan: which records count, what to calculate, how to group, and the order. It never calculates and never writes a number itself. Pandas does that from the plan.
- **Checks before the calculation.** Code compares the plan with the question and the table: columns and values must exist, and every condition must come from the user's words. A plan that fails gets one correction. If it still fails, the agent asks which reading you mean.
- **Visible reading.** Every answer states “我的理解”, which is written from the plan, so a wrong reading is easy to spot.
- **Traceable and reproducible preparation.** The browser keeps originals and cleaned versions, shows the cleaning code, and exports a replay script. Each analysis record captures the dataset hash, the filled-in plan, the steps, and their results.

## Current functionality

- Calculate sums, averages, medians, extremes, standard deviations, counts, shares, and differences between groups or periods.
- Group by one or two columns, rank, follow a value over time, and list original records.
- Draw bars, lines, pies, histograms, box plots, and scatter plots, and redraw the previous answer in another form.
- Show whether two columns are related, or rank every column by its relation to a number.
- Test how well a number can be predicted, estimate one case, and show which columns the prediction relies on.
- Remove repeated or incomplete rows, convert a column, and add a column from a formula such as `net = amount * (1 - discount)`.
- Answer several questions in one message, and continue from the previous answer.
- Describe a table and its problems, and explain unclear column names and number codes.
- Use an OpenAI API model or a local Ollama model with structured output.

> The included HDB-style CSV contains **fictional synthetic rows for testing**, not real Singapore resale transactions. Replace it with a properly licensed public dataset when ready.

## Quick start

From the repository root:

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Browser interface

Start Ollama for local inference, then launch the interface from the project directory:

```bash
python -m streamlit run app.py
```

Open `http://127.0.0.1:8501`. The sidebar lets you upload a CSV, inspect its fields, and choose Ollama or OpenAI. The demo data and local `qwen3.5:4b` are selected initially unless you have set model defaults. In Ollama mode, enter the exact tag of an installed model. In OpenAI mode, enter an API key or set `OPENAI_API_KEY` in your environment. Try an example question or type one below the conversation. Each report can be downloaded as a PNG from its message.

Open **预览数据** above the chat to inspect the first ten rows without asking a model. You can also ask to see the current dataset in the chat. **查看执行记录** below an answer shows how it came about and offers a JSON download.

The execution record opens to **分析旅程**, which explains the purpose, parameters, and recorded results of each tool step in Chinese. **填好的表** shows the plan that the model filled in and what the checks sent back. **原始工具数据** keeps the exact parameters and outputs.

While an answer is running, an animated analyst types at a workstation and the current action appears in a thought bubble. Each bubble describes the selected analysis, including its fields and parameters. Meaningful steps move into the conversation history, while the initial waiting cue disappears. Browser reduced-motion preferences disable the animations.

The sidebar's **当前使用的数据表** selector lists uploaded originals and explicitly saved versions. Cleaning steps stay for the whole conversation, and “恢复原始数据” in the chat undoes them. A condition such as “只看中国” counts for the question that names it, and follow-up questions keep it or ask. **清除临时范围** returns to the selected table, and a new conversation clears the temporary scope. To keep a version, use **保存当前范围为数据版本** or ask **保存当前数据表** in chat. Saved row-only selections are labeled **筛选版**, while versions with cleaning steps are labeled **清洗版**. The originals and saved versions are stored locally as Parquet under `data/private/datasets/`, which is excluded from Git. The **恢复原始数据** button selects the original table.

For a saved version, open **筛选逻辑与代码** or **清洗逻辑与代码** to see the operations, parameters, row counts, replay script, Python implementations, and CSV download. Run the replay script from the project environment. It writes a separate output file.

Select a table and click **×** beside the selector to remove the app's saved copy after confirmation. Deleting a saved version removes that version. Deleting an uploaded original also removes its saved versions. The built-in demo stays available.

### Try it with the demo CSV

Use the original demo table for each example. Clear the temporary scope after the filtering example to return to all rows.

| Ask in the chat | What to look for |
| --- | --- |
| 我可以看一下这个数据库吗？ | A preview of the active table in the chat. |
| 画各区平均转售价的柱状图，哪个区最高？ | The average per town, a chart, and the filled-in plan under **查看执行记录**. |
| BISHAN 有多少条，然后问：平均转售价是多少 | Two buttons, because the second question does not say which records it covers. |
| 哪些字段与 `resale_price` 的关联最强？ | Numeric and category columns ranked separately, and a review of every candidate column. |

### Command-line interface

#### Local Ollama

Start Ollama and check that the model you want appears in `ollama list`. The agent defaults to `qwen3.5:4b` in Ollama mode. To choose another installed model, pass its exact tag to `--model`.

```bash
python -m src.agent --provider ollama --model qwen3.5:4b --question "Compare average resale price by town and plot the distribution of resale prices."
```

This mode needs no OpenAI API key. It connects to `http://127.0.0.1:11434` by default. Set `OLLAMA_BASE_URL` in `.env` if your Ollama server runs at a different address. The agent requests an 8,192-token Ollama context, which holds the instructions, the columns of the table, and the plan. A wide table is narrowed to the columns that fit the question. `OLLAMA_NUM_CTX` overrides it. Larger contexts use more memory. Ollama manages model storage through its own settings, including `OLLAMA_MODELS`.

#### OpenAI API

Set `OPENAI_API_KEY` in your environment or copy `.env.example` to `.env` and set it there. OpenAI remains the default provider and defaults to `gpt-4o-mini`.

```bash
python -m src.agent --provider openai --model gpt-4o-mini --question "Compare average resale price by town."
```

#### Defaults and data files

Set `MODEL_PROVIDER` to `ollama` or `openai` in `.env` to choose the default for your workspace. Set `OLLAMA_MODEL` or `OPENAI_MODEL` to save a default model for that provider. `--provider` and `--model` take precedence. Omit `--question` for interactive use. Both providers save PNGs under `reports/` by default.

To analyze a different CSV and choose where to save the images:

```bash
python -m src.agent --csv path/to/sales.csv --output-dir reports/sales --question "Plot monthly total revenue."
```

The demo CSV supports group comparisons, histograms, and scatter plots. Time trends need a date column. The interactive CLI keeps the prepared data until you ask to restore the original dataset or exit. Follow-up questions work as in the browser.

### How questions are read

General questions such as “欧拉公式是什么” are answered from the model's own knowledge and marked as such.

Follow-up questions work on the previous answer. After “中国人有多少”, the question “平均工资是多少” does not say whether it still means only those people, so the agent shows both ranges as buttons. Clear wording is not asked about: “他们的平均工资” and “那平均工资呢” keep the range, “所有人的平均工资” drops it, and “那日本呢” replaces the country. A range that you choose stays active until you name another one, and the answer says when it does. Buttons under an answer offer the next step, such as removing the condition or showing the full ranking.

The plan covers sums, averages, counts, grouping by one or two columns, ordering, differences between groups or periods, shares, repeat customers, unusual values, and whether two columns are related. Say “画成图” or name a chart to see any of these drawn. The form follows from the result unless you name one.

Real exports often lack a legend, so the agent explains and asks instead of guessing:

- Short or unclear column names such as `amt` get a meaning from the model, shown as “金额（amt）”. Correct it under “查看字段”.
- For a number code such as status 0, 1, 2, the agent asks once which one “已取消” is. You can also write “状态，0=已取消，1=已完成” as the meaning of the column.
- Every answer says how many records were left out because a value is missing, and offers to leave out repeated rows. Missing values are never filled in.
- “这张表有什么问题” lists every column with its content and gaps, and what to be careful about.
- “去年” means the calendar year when the data covers it. Otherwise the agent asks which year you mean.

To score the agent on the question bank with a local Ollama model:

```bash
python -m evals.run --split dev
```

Add `--bank messy` to use five large invented exports with missing values, abbreviated headers, mixed spellings, repeated rows, and GBK text. They are built on demand in `reports/evals/messy/`. Keep `--split holdout` for a final check, and do not tune the prompt on it.

### Data preparation

Upload a CSV from any domain, including a CSV exported from a database. UTF-8, GBK, and UTF-16 files and comma, semicolon, or tab separators are recognized. A title line above the header, a total line at the end, and empty columns are left out. Amounts such as “￥1,200” become numbers, dates in several styles become one style, placeholders such as “N/A” or “未填写” count as missing, and spellings such as “华东区” and “华东” are merged. The sidebar lists every such change under “读表时的整理和提醒”. The file itself is not changed, and repeated rows are only reported.

Clean or extend the table in plain words. These requests are carried out by code, without the model:

- “去掉重复的行”, “按订单编号去重”
- “删掉没有填年龄的记录”. When several columns have gaps, the agent asks which one matters.
- “把日期转成日期格式”
- “新增一列 单价 = 销售额 / 数量”
- “恢复原始数据”

They can also start a longer request, such as “去掉重复的行，然后算销售额总和”. The original CSV stays read-only, and the execution record keeps every step with its row counts.

### Regression and feature importance

Ask “用决策树预测 `RESALE_PRICE`，留 25% 测试” to test how well the other columns predict a number. Name a decision tree, linear regression, ridge regression, or random forest, which is the default. The test uses a random 80/20 split unless you ask for 交叉验证 or 按时间切分. The answer compares the average error with always guessing the median, and says so when the prediction is not reliable. The execution record keeps the model parameters, columns, row counts, MAE, RMSE, and R². Large tables are sampled to 12,000 usable rows with a fixed seed.

For one case, add what is known, for example “预测面积 90、户型 4 ROOM 的房子的 `RESALE_PRICE`”. The estimate uses only the given columns. The agent does not forecast future periods. It shows the development so far instead.

Ask for the top N factors predicting a numeric column and their shares. The tool trains a random forest with three shuffled validation folds, shuffles each original factor independently, and measures the change in mean absolute error (MAE). The share divides each positive mean increase by the total across all positive factors. The chart shows the top N and groups the rest. Shares describe how this model uses the supplied data. Correlated factors can split or mask importance. Use only candidate fields available when making the prediction.

The tool needs at least 30 working rows with valid targets. It reports validation MAE against a median baseline and counts how many folds beat the baseline. The six-row HDB demo supports descriptive relationship rankings. Use a larger CSV for predictive importance. The browser's **因素重要性怎么解读** panel shows the baseline comparison, the percentage shares, and how stable the rankings were across the folds. These scores describe predictive performance on the supplied data. Establishing causation or generalization requires additional evidence.

## Candidate field review

Before ranking associations, evaluating predictions, or computing feature importance, the agent reviews candidates against the chosen target on the active table. It records how many rows have values in both fields, how many different values remain, and whether each candidate was **入选**, **跳过**, or **待确认**. Constant fields, too few usable rows, and undersized groups for categorical association are examples of reasons to skip a field. High missingness is recorded alongside the decision.

Identifier-like names and exact copies of the target are held for confirmation when otherwise eligible. Predictive importance also screens for common names that suggest the field becomes available after the outcome. These signals are heuristic and only cover some kinds of leakage. In the browser, open **查看执行记录 → 候选字段审查** for the reasons and row counts. The same evidence is in the JSON download. To include one of them, click “把「order_id」也算进去” below the answer.

## How it works

1. `question_shortcuts.py`, `follow_up.py`, and `table_work.py` recognize what needs no model: cleaning, references to the previous answer, and periods such as “去年”.
2. `query_plan.py` lets the model fill in the plan, settles small slips, and checks it against the question and the table.
3. `plan_executor.py` calculates the plan with pandas and words the result. `factor_answer.py` does this for influences and predictions.
4. `plan_answer.py` ties the steps together, and asks back when the reading is open.
5. `plan_charts.py` draws the result with Matplotlib.

`agent.py` runs this as a small LangGraph graph with an `answer` and a `draw` node. The modules under `src/tools/` hold the data loading, preparation, and statistics.

Run tests without making LLM API calls:

```bash
python -m pytest -q
```

## Backlog

1. Replay a recorded plan against a CSV with the matching SHA-256 hash, without calling a model, and compare the results.
2. Draw two groupings as grouped bars, and forecast future periods.

## Safety and reproducibility

- Treat CSVs as read-only inputs. The CLI saves images to the configured report directory. The browser interface prepares downloads using temporary files.
- The model receives the question, schema, and tool results, which can include category labels and statistics. Choose data you are authorized to share with the model provider.
- Keep credentials out of source control.
- Add dataset source/licensing information when switching from synthetic data to public data.

## References

- [LangChain Quickstart](https://docs.langchain.com/oss/python/langchain/quickstart)
- [LangGraph Quickstart](https://docs.langchain.com/oss/python/langgraph/quickstart)
- [LangChain ChatOllama integration](https://docs.langchain.com/oss/python/integrations/chat/ollama)
