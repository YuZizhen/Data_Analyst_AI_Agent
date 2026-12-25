"""LangGraph workflow and CLI for natural-language CSV analysis."""

import argparse
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from httpx import RequestError, Timeout, TimeoutException
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from ollama import ResponseError
from openai import AuthenticationError, OpenAIError
from typing_extensions import NotRequired

from src.factor_answer import notify
from src.plan_answer import answer_question
from src.plan_charts import draw_plan, draw_shares
from src.query_plan import QueryPlan
from src.tools.dataset import DATA_PATH, AnalysisContext, PreparedDataset, load_dataset
from src.tools.preprocessing import apply_step

load_dotenv()

DEFAULT_OUTPUT_DIR = DATA_PATH.parent.parent / "reports"
DEFAULT_OLLAMA_CONTEXT = 8192
MODEL_ERRORS = (OpenAIError, ResponseError, ConnectionError, RequestError)
MODEL_DEFAULTS = {"ollama": ("OLLAMA_MODEL", "qwen3.5:4b"), "openai": ("OPENAI_MODEL", "gpt-4o-mini")}
EVIDENCE = (
    "row_change", "relationship_ranking", "feature_importance", "group_summary", "candidate_review", "prediction_evaluation", "row_count",
    "ranked_rows", "plan_result",
)


class AnalysisInput(MessagesState):
    prepared: NotRequired[PreparedDataset | None]
    selected_version: NotRequired[PreparedDataset | None]


class AnalysisState(AnalysisInput):
    input_table: PreparedDataset | None  # The table that the question starts from, without the filters of the previous one.
    plan_record: dict
    resumed: bool


def default_model_name(provider: str) -> str:
    environment_key, fallback = MODEL_DEFAULTS[provider]
    return os.getenv(environment_key) or fallback


def build_model(provider: str | None = None, model_name: str | None = None, *, api_key: str | None = None):
    """Select a chat model from command-line overrides or environment settings."""
    provider = provider or os.getenv("MODEL_PROVIDER") or "openai"
    if provider not in MODEL_DEFAULTS:
        raise ValueError(f"Unknown model provider {provider!r}. Choose openai or ollama.")
    model_name = model_name or default_model_name(provider)
    if provider == "ollama":
        try:
            context_size = int(os.getenv("OLLAMA_NUM_CTX") or DEFAULT_OLLAMA_CONTEXT)
            if context_size <= 0:
                raise ValueError
        except ValueError as error:
            raise ValueError("OLLAMA_NUM_CTX must be a positive integer.") from error
        return ChatOllama(
            model=model_name,
            base_url=os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434",
            temperature=0,
            reasoning=False,
            num_ctx=context_size,
            client_kwargs={"timeout": Timeout(180, connect=5), "trust_env": False},
        )
    api_key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
    if api_key in {"", "replace-with-your-own-api-key"}:
        raise ValueError("Set OPENAI_API_KEY for OpenAI, or select --provider ollama for a local model.")
    return ChatOpenAI(model=model_name, api_key=api_key, timeout=30)


def build_agent(model=None, *, csv_path: Path = DATA_PATH, output_dir: Path = DEFAULT_OUTPUT_DIR):
    csv_path = Path(csv_path).resolve()
    source = csv_path.name
    if csv_path == DATA_PATH:
        source += " (synthetic demo)"
    context = AnalysisContext(load_dataset(csv_path), source, Path(output_dir).resolve())
    return build_analysis_graph(build_model() if model is None else model, context)


def without_filters(dataset: pd.DataFrame, prepared: PreparedDataset | None, selected: PreparedDataset | None) -> PreparedDataset | None:
    """Keep the selected version and the cleaning of this conversation, but drop the row filters of the previous question."""
    if prepared is None:
        return None
    protected = len(selected.steps) if selected and prepared.steps[:len(selected.steps)] == selected.steps else 0
    kept = [step for at, step in enumerate(prepared.steps) if at < protected or step["tool"] != "filter_rows"]
    if len(kept) == len(prepared.steps):
        return prepared
    result = selected if protected else None
    for step in kept[protected:]:
        result = apply_step(result, dataset, step["tool"], step["parameters"])
    return result


def build_analysis_graph(model, context: AnalysisContext):
    """Answer a question in two steps: read, check and calculate a query plan, then draw the charts that it asks for."""

    def answer(state: AnalysisState):
        prepared = without_filters(context.dataset, state.get("prepared"), state.get("selected_version"))
        return {"input_table": prepared, "resumed": False, **answer_question(state["messages"], prepared, context.dataset, model)}

    def draw(state: AnalysisState):
        messages = []
        for message in reversed(state["messages"]):
            if isinstance(message, HumanMessage):
                break
            if not isinstance(message, ToolMessage) or "chart" not in (message.artifact or {}):
                continue
            wanted = message.artifact["chart"]
            notify({"event": "plan_progress", "stage": "draw"})
            # The answer to one question may clean the table first, so the plan runs on the table without the filters of this answer.
            prepared = without_filters(context.dataset, state.get("prepared"), state.get("selected_version"))
            frame = context.dataset if prepared is None else prepared.frame
            frame.attrs.setdefault("meanings", context.dataset.attrs.get("meanings", {}))
            options = (frame, context.output_dir, context.source, wanted["chinese"])
            if importance := message.artifact.get("feature_importance"):
                image = draw_shares(importance, *options)
            else:
                image = draw_plan(QueryPlan(**wanted["plan"]), *options)
            messages.append(message.model_copy(update={"artifact": {**message.artifact, **image}}))
        return {"messages": messages}

    return (
        StateGraph(AnalysisState, input_schema=AnalysisInput)
        .add_node("answer", answer)
        .add_node("draw", draw)
        .add_edge(START, "answer")
        .add_edge("answer", "draw")
        .add_edge("draw", END)
        .compile()
    )


def print_answer(agent, question: str, prepared: PreparedDataset | None = None, *, history: list[AIMessage] | None = None) -> PreparedDataset | None:
    history = [] if history is None else history
    result = agent.invoke({"messages": [*history, HumanMessage(content=question)], "prepared": prepared})
    messages = result["messages"][len(history):]
    history[:] = [messages[-1]]
    print(f"\nAnswer:\n{messages[-1].text}")
    for artifact in tool_artifacts(messages):
        if groups := artifact.get("group_summary"):
            print(pd.DataFrame(groups["groups"]).to_string(index=False))
        if rows := artifact.get("ranked_rows"):
            print(pd.DataFrame(rows["rows"], columns=rows["columns"]).to_string(index=False))
        if "path" in artifact:
            print(f"\nPNG report — {artifact['title']}\n{artifact['path']}")
    return result.get("prepared")


def tool_artifacts(messages):
    for message in messages:
        if isinstance(message, ToolMessage) and message.artifact:
            yield message.artifact


def tool_trace(messages) -> list[dict]:
    """Record the completed steps in the order in which they ran."""
    calls, steps = {}, []
    for message in messages:
        if isinstance(message, AIMessage):
            calls.update((call["id"], call) for call in message.tool_calls)
        if isinstance(message, ToolMessage) and (call := calls.get(message.tool_call_id)):
            step = {"tool": call["name"], "parameters": call["args"], "result": message.text}
            evidence = {key: message.artifact[key] for key in EVIDENCE if key in (message.artifact or {})}
            if "path" in (message.artifact or {}):
                evidence["png_created"] = True
            steps.append({**step, "evidence": evidence} if evidence else step)
    return steps


def model_error_message(error: Exception) -> str:
    if isinstance(error, AuthenticationError):
        return "OpenAI rejected the API key. Check OPENAI_API_KEY."
    if isinstance(error, ConnectionError):
        return "Could not connect to Ollama. Start Ollama and check OLLAMA_BASE_URL."
    if isinstance(error, TimeoutException):
        return "The Ollama request timed out. Check the server or try a smaller local model."
    if isinstance(error, ResponseError) and error.status_code == 404:
        return f"Ollama could not find the model. Check `ollama list` and the model tag. {error}"
    return f"Model request failed: {error}"


def main():
    parser = argparse.ArgumentParser(description="Analyze a CSV and generate reports in PNG format.")
    parser.add_argument("--provider", choices=("openai", "ollama"), help="Override MODEL_PROVIDER")
    parser.add_argument("--model", help="Override the selected provider's model name or tag")
    parser.add_argument("--csv", type=Path, default=DATA_PATH, help="CSV to analyze")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Report directory")
    parser.add_argument("--question", help="Run a single question instead of opening the interactive prompt")
    args = parser.parse_args()
    try:
        model = build_model(args.provider, args.model)
    except (ValueError, OpenAIError) as error:
        parser.error(str(error))
    try:
        agent = build_agent(model, csv_path=args.csv, output_dir=args.output_dir)
    except (OSError, ValueError) as error:
        parser.error(f"Could not load CSV: {error}")

    if args.question is not None:
        if not args.question.strip():
            parser.error("--question requires a non-empty question.")
        try:
            print_answer(agent, args.question.strip())
        except MODEL_ERRORS as error:
            parser.exit(1, f"{model_error_message(error)}\n")
        return

    print("AI Data Analyst Agent (type 'quit' to exit)")
    prepared, history = None, []
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if question.lower() in {"quit", "exit"}:
            return
        if question:
            try:
                prepared = print_answer(agent, question, prepared, history=history)
            except MODEL_ERRORS as error:
                print(model_error_message(error))


if __name__ == "__main__":
    main()
