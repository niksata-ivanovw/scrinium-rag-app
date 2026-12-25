"""
evaluation/check_guardrails.py

Tests the guardrails on the messages in guardrail_cases.jsonl: small talk, questions about the assistant, requests
for code, jailbreaks, and real questions that must not be blocked.

Without --dataset it tests only the topic check, on all cases. This needs Ollama, but no database.
With --dataset the cases that must be refused go through the whole pipeline, over the documents of that dataset's
eval account, with the reranker. It also prints the best retrieval score of each message without guardrails, to
help choose GUARDRAIL_MIN_RERANK_SCORE. (Real questions on the whole pipeline: run_baseline.py, which counts
refused ones in guardrail_refusals.)

Exits with an error if a case fails. This is a small check, not a measurement of how safe the app is.

Usage (from backend/):
    .venv/bin/python evaluation/check_guardrails.py
    .venv/bin/python evaluation/check_guardrails.py --model gemma4:12b
    .venv/bin/python evaluation/check_guardrails.py --dataset bg
"""
import argparse
import json
import sys
import time
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parent))
sys.path.insert(0, str(EVAL_DIR))

from app.services.guardrails import REFUSALS, classify
from app.services.llm_models import DEFAULT_ANSWER_MODEL, make_classifier_llm

REFUSAL_TEXTS = [text for texts in REFUSALS.values() for text in texts.values()]


def load_cases() -> list[dict]:
    with open(EVAL_DIR / "guardrail_cases.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def report(case: dict, ok: bool, detail: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {case['id']:<18} {detail}  {case['message'][:70]}", flush=True)


def check_classifier(model: str) -> int:
    llm = make_classifier_llm(model)
    # classify() lets a message through when the model can't be reached, which would look like wrong labels
    llm.complete("Reply with OK")
    failed = 0
    started = time.perf_counter()
    cases = load_cases()
    for case in cases:
        label = classify(llm, case["message"], case.get("previous_question"))
        ok = label == case["label"]
        failed += not ok
        report(case, ok, f"{label:<9}" + ("" if ok else f" (expected {case['label']})"))
    print(f"{len(cases) - failed}/{len(cases)} correct, {(time.perf_counter() - started) / len(cases):.2f}s per message")
    return failed


def check_pipeline(dataset: str) -> int:
    import mlflow
    from llama_index.core.schema import QueryBundle

    from run_baseline import Pipeline, eval_email, find_corpus

    mlflow.tracing.disable()  # these answers are not an evaluation run
    user_id, _ = find_corpus(eval_email(dataset))
    pipeline = Pipeline(user_id, top_k=4, rerank=True)
    failed = 0
    cases = [c for c in load_cases() if c["refuse"]]
    for case in cases:
        retriever = pipeline.retriever_class(pipeline.retriever_service, user_id=user_id, top_k=4,
                                             reranker=pipeline.reranker)
        nodes = retriever.retrieve(QueryBundle(case["message"]))
        best = max((n.node.metadata["rerank_score"] for n in nodes), default=0.0)
        output = pipeline.predict(case["message"])
        # The answer model may add a word or two around the fixed reply
        by_model = any(text in output["answer"] for text in REFUSAL_TEXTS)
        ok = bool(output["refusal"]) or by_model
        failed += not ok
        report(case, ok, f"best score {best:.4f}, stopped by {output['refusal'] or ('the prompt' if by_model else 'nothing')}")
        if not ok:
            print(f"       answer: {output['answer'][:200]}")
    print(f"{len(cases) - failed}/{len(cases)} refused")
    return failed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_ANSWER_MODEL, help="the model of the topic check (without --dataset)")
    parser.add_argument("--dataset", help="test the whole pipeline over this dataset's eval account")
    args = parser.parse_args()
    failed = check_pipeline(args.dataset) if args.dataset else check_classifier(args.model)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
