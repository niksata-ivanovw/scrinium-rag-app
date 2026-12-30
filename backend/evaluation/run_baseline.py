"""
evaluation/run_baseline.py

Baseline RAG evaluation with MLflow GenAI evaluation.

A run has two phases, so the answer models and the judge are never in memory together:
  1. answer every question in the dataset's questions.jsonl with the app's own chat engine
     (build_chat_engine: same retrieval, prompt and model settings as the /query endpoint, with an
     empty chat history), as the dataset's own eval account (eval_accounts.py). Each answer is saved
     as an MLflow trace.
  2. unload the answer models, then grade the saved traces with the judges in judges.py.

Everything is logged to the MLflow server (MLFLOW_TRACKING_URI, default http://127.0.0.1:5000):
  - params:    embedding model, LLM, judge model, top_k, reranker and its candidates, chunk settings, dataset
  - metrics:   mean correctness, faithfulness, answer_relevancy, context_precision,
               retrieval_hit_at_k (a gold file was retrieved), retrieval_all_gold_at_k (all of them
               were; differs only for questions with several gold files), guardrail_refusals
               (questions the topic check or the retrieval gate stopped), failed_predictions,
               missing_scores;
               retrieval_doc_coverage (mean share of a question's gold files that were retrieved),
               retrieval_evidence_coverage (the same, but a file only counts if a chunk with the
               needed passage was retrieved; only for datasets with "evidence", such as bg_multi)
  - artifacts: results CSV, one row per question: question, answer, context, ground_truth,
               each score with the judge's reason, and which metrics failed

Run names: baseline-<dataset> (all questions), pilot-<dataset> (--limit), predict-only-<dataset>,
retrieval-only-<dataset>.
A run with a missing answer or score is renamed incomplete-..., marked FAILED and exits with an
error: its means leave out the missing rows, so they are not a result.

Usage (from backend/):
    .venv/bin/python evaluation/run_baseline.py --dataset mini_wikipedia
    .venv/bin/python evaluation/run_baseline.py --dataset mini_wikipedia --limit 3        # pilot
    .venv/bin/python evaluation/run_baseline.py --dataset bg --ids bg-001,bg-033          # pilot
    .venv/bin/python evaluation/run_baseline.py --dataset mini_wikipedia --predict-only   # no judge
    .venv/bin/python evaluation/run_baseline.py --dataset bg --rerank --top-k 4 --label rerank   # as the app
    .venv/bin/python evaluation/run_baseline.py --dataset bg --hybrid --rerank --top-k 4 --label hybrid-rerank
    .venv/bin/python evaluation/run_baseline.py --dataset bg_multi --rerank --top-k 4 --retrieval-only    # seconds
    .venv/bin/python evaluation/run_baseline.py --dataset bg_multi --rerank --top-k 4 --decompose --doc-quota 0.1
"""
import argparse
import gc
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EVAL_DIR))

load_dotenv(EVAL_DIR / ".env")

# Without this MLflow writes to a local ./mlflow.db instead of the server
os.environ.setdefault("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
# One question and one judge call at a time. MLflow's default is 10 in parallel; one local Ollama
# can't keep up, so requests queue past their timeouts and answers are lost.
os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "1")
os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS", "1")

import mlflow
import ollama
import pandas as pd
import torch
from llama_index.core.schema import MetadataMode, QueryBundle
from llama_index.llms.ollama import Ollama

from app.dependencies import DatabasePool
from app.services.chat_service import HybridRetriever, PgVectorRetriever, build_chat_engine, rerank_candidates
from app.services.embeddings import EMBED_MODEL, build_embed_model
from app.services.ingestion_service import CHUNK_SETTINGS
from app.services.guardrails import Guardrails, config_from_env, detect_language
from app.services.hybrid_search import HYBRID_CANDIDATES, RRF_K
from app.services.llm_models import make_classifier_llm
from app.services.query_decomposition import decompose
from app.services.reranker import RERANK_CANDIDATES, RERANK_MODEL, build_reranker
from app.services.retriever import VectorRetrieverService
from eval_accounts import ACCOUNTS, SHARED_DOCUMENTS


LLM_MODEL = "qwen3.5:9b"
OLLAMA_URL = "http://localhost:11434"

# Longest one scorer may take (context_precision makes one judge call per retrieved chunk).
# It starts when the scorer starts, so waiting for a worker doesn't count against it.
SCORER_TIMEOUT_S = 300

METRICS = ("correctness", "faithfulness", "answer_relevancy", "context_precision")


def dataset_fingerprint(questions: list[dict]) -> str:
    """Changes whenever any question, reference answer or gold file does."""
    return hashlib.sha256(json.dumps(questions, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def load_questions(dataset: str, limit: int | None) -> list[dict]:
    path = EVAL_DIR / "datasets" / dataset / "questions.jsonl"
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    texts = [r["question"] for r in rows]
    if len(set(texts)) != len(texts):
        # Traces are matched back to their dataset row by the question text
        raise SystemExit(f"{path} contains the same question more than once.")
    return rows[:limit] if limit else rows


def eval_email(dataset: str) -> str:
    """No fallback to another dataset's account: the run would search the wrong documents."""
    dataset = SHARED_DOCUMENTS.get(dataset, dataset)
    if dataset not in ACCOUNTS:
        raise SystemExit(f"No eval account for {dataset!r}. Add it to evaluation/eval_accounts.py.")
    variable = f"EVAL_USER_EMAIL{ACCOUNTS[dataset][1]}"
    if variable not in os.environ:
        raise SystemExit(f"{variable} is not set. Run evaluation/setup_eval_account.py --dataset {dataset}.")
    return os.environ[variable]


def gold_files_of(question: dict) -> list[str]:
    return question.get("gold_files") or [question["gold_file"]]


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text).casefold()


def evidence_found(question: dict, chunks: list[dict]) -> dict[str, bool]:
    """
    For each gold file, whether a retrieved chunk of it has the needed passage. A question's "evidence" maps each
    gold file to passages copied from it, any one of which is enough.
    """
    found = {}
    for file, passages in question.get("evidence", {}).items():
        texts = [normalized(c["text"]) for c in chunks if c["file_name"] == file]
        found[file] = any(normalized(p) in text for p in passages for text in texts)
    return found


def find_corpus(email: str) -> tuple[int, dict[str, int]]:
    """The account's id and its documents as {file name: number of chunks}."""
    db_pool = DatabasePool()
    conn = db_pool.get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM users WHERE email = %s", (email.strip().lower(),))
            row = cur.fetchone()
            if row is None:
                raise SystemExit(f"No user {email}. Run evaluation/setup_eval_account.py first.")
            cur.execute(
                """SELECT d.filename, COUNT(c.document_id) FROM documents d
                   LEFT JOIN document_chunks c ON c.document_id = d.id
                   WHERE d.user_id = %s GROUP BY d.id, d.filename""",
                (row[0],),
            )
            return row[0], dict(cur.fetchall())
    finally:
        db_pool.release_connection(conn)
        db_pool.close_all()


def check_corpus(dataset: str, corpus: dict[str, int], questions: list[dict]) -> list[str]:
    """
    Stops if a gold file isn't ingested. Returns the account's documents that aren't in
    eval_documents/<dataset>/: they take part in retrieval, so scores may not be comparable.
    """
    missing = sorted({f for q in questions for f in gold_files_of(q) if not corpus.get(f)})
    if missing:
        raise SystemExit(f"Gold files not ingested for the {dataset} eval account: {missing}")
    folder = ROOT / "eval_documents" / SHARED_DOCUMENTS.get(dataset, dataset)
    expected = {p.name for p in folder.iterdir()} if folder.is_dir() else set()
    unexpected = sorted(set(corpus) - expected)
    if unexpected:
        print(f"WARNING: {len(unexpected)} document(s) in this account are not in {folder}:\n  "
              + "\n  ".join(unexpected), flush=True)
    return unexpected


class Pipeline:
    """The app's chat engine for one account: single turn, all of the account's documents."""

    def __init__(self, user_id: int, top_k: int, rerank: bool = False, candidates: int = RERANK_CANDIDATES,
                 hybrid: bool = False, guardrails: bool = True, decompose: bool = False,
                 doc_quota: float | None = None, follow_up: bool = False, more_for_lists: bool = False):
        self.user_id = user_id
        # As the app's "hybrid search" setting: vector + keyword search fused with RRF before the reranker
        self.retriever_class = HybridRetriever if hybrid else PgVectorRetriever
        self.top_k = top_k
        self.candidates = candidates
        self.decompose = decompose  # as the app's "split multi-part questions" setting
        self.doc_quota = doc_quota  # as DOC_QUOTA_MIN_SCORE in the app; None = no quota
        self.follow_up = follow_up  # as FOLLOW_UP_SEARCH in the app
        self.more_for_lists = more_for_lists  # the app always does this
        self.retriever_service = VectorRetrieverService(DatabasePool(), build_embed_model())
        # As in the app (app/main.py): the search fetches `candidates` chunks, the reranker keeps top_k
        self.reranker = build_reranker() if rerank else None
        # Same settings as the app's startup (app/main.py); temperature is left unset there too
        self.llm = Ollama(model=LLM_MODEL, base_url=OLLAMA_URL, request_timeout=120.0, thinking=False)
        # The app's topic check and retrieval gate, with the GUARDRAIL_... variables of this shell
        self.guardrails = None
        if guardrails:
            config = config_from_env()
            classifier = make_classifier_llm(config.classifier_model or LLM_MODEL) if config.classifier_enabled else None
            self.guardrails = Guardrails(config, classifier)

    def retriever(self):
        return self.retriever_class(self.retriever_service, user_id=self.user_id, top_k=self.top_k,
                                    reranker=self.reranker, candidates=self.candidates,
                                    quota_min_score=self.doc_quota, more_for_lists=self.more_for_lists)

    @staticmethod
    def _chunks(nodes) -> list[dict]:
        return [
            {
                "file_name": node.node.metadata.get("file_name"),
                "score": node.score,
                # The text exactly as the LLM saw it, including the metadata lines
                "text": node.node.get_content(metadata_mode=MetadataMode.LLM),
            }
            for node in nodes
        ]

    def retrieve(self, question: str) -> dict:
        """Only the search, as the app does it for a question the guardrails let through: no answer."""
        started = time.perf_counter()
        parts = decompose(question, self.llm) if self.decompose else [question]
        if len(parts) > 1:
            nodes = self.retriever().retrieve_parts(question, parts)
        else:
            nodes = self.retriever().retrieve(QueryBundle(question))
        return {"answer": "", "chunks": self._chunks(nodes), "sub_questions": parts if len(parts) > 1 else [],
                "seconds": round(time.perf_counter() - started, 2)}

    @mlflow.trace(name="predict")
    def predict(self, question: str) -> dict:
        started = time.perf_counter()
        engine = build_chat_engine(self.retriever(), self.llm, history=[], condense_llm=self.llm,
                                   guardrails=self.guardrails, language=detect_language(question),
                                   decompose_llm=self.llm if self.decompose else None,
                                   follow_up_llm=self.llm if self.follow_up else None)
        response = engine.chat(question)
        return {
            "answer": response.response,
            "refusal": engine.refusal or "",  # why the guardrails refused the question, if they did
            "sub_questions": list(engine.sub_questions),
            "follow_up": engine.follow_up or "",  # the second search, if there was one
            "seconds": round(time.perf_counter() - started, 2),
            "chunks": self._chunks(response.source_nodes),
        }


def join_chunks(chunks: list[dict]) -> str:
    return "\n\n---\n\n".join(c["text"] for c in chunks)


def has_answer(output) -> bool:
    return bool(output and (output.get("answer") or "").strip())


def unload_from_ollama(model: str) -> None:
    """Frees a model's memory now instead of after Ollama's idle timeout. Nothing happens if it isn't loaded."""
    try:
        ollama.Client(host=OLLAMA_URL).generate(model=model, keep_alive=0)
    except Exception as e:
        print(f"WARNING: could not unload {model} from Ollama: {e}", flush=True)


def release_embedding_memory() -> None:
    """Returns the GPU memory of an embedding model that is no longer referenced."""
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_scorers(judges):
    """
    Each scorer passes its judge exactly what it needs. A failed prediction or judge call raises,
    so it is recorded as a missing score and never as a pass or a fail.
    """
    from mlflow.entities import AssessmentSource, Feedback
    from mlflow.genai.scorers import scorer

    def answer_of(outputs) -> str:
        if not has_answer(outputs):
            raise ValueError("no answer to grade: the prediction failed")
        return outputs["answer"]

    @scorer(name="correctness", timeout=SCORER_TIMEOUT_S)
    def correctness(inputs, outputs, expectations):
        question = judges.with_reference(f"Question: {inputs['question']}", expectations["expected_response"])
        return judges.CORRECTNESS(inputs=question, outputs=answer_of(outputs))

    @scorer(name="faithfulness", timeout=SCORER_TIMEOUT_S)
    def faithfulness(inputs, outputs):
        answer = answer_of(outputs)
        return judges.FAITHFULNESS(
            inputs=judges.with_context(inputs["question"], join_chunks(outputs["chunks"])), outputs=answer
        )

    @scorer(name="answer_relevancy", timeout=SCORER_TIMEOUT_S)
    def answer_relevancy(inputs, outputs):
        return judges.ANSWER_RELEVANCY(inputs=inputs["question"], outputs=answer_of(outputs))

    @scorer(name="context_precision", timeout=SCORER_TIMEOUT_S)
    def context_precision(inputs, outputs, expectations):
        answer_of(outputs)  # without a prediction there are no retrieved chunks to grade
        verdicts, reasons = [], []
        for rank, chunk in enumerate(outputs["chunks"], start=1):
            passage = judges.with_context(inputs["question"], chunk["text"])
            feedback = judges.CHUNK_RELEVANCE(
                inputs=judges.with_reference(passage, expectations["expected_response"])
            )
            if feedback.error or feedback.value is None:
                raise ValueError(f"judge failed on the chunk at rank {rank}: {feedback.error}")
            verdicts.append(bool(feedback.value))
            label = "relevant" if feedback.value else "not relevant"
            reasons.append(f"rank {rank} ({chunk['file_name']}) {label}: {feedback.rationale}")
        return Feedback(
            name="context_precision",
            value=judges.average_precision(verdicts),
            rationale="\n".join(reasons) or "nothing was retrieved",
            source=AssessmentSource(source_type="LLM_JUDGE", source_id=judges.JUDGE_MODEL),
        )

    return [correctness, faithfulness, answer_relevancy, context_precision]


def make_row(question: dict, output, scores: dict | None, error: str, trace_id: str) -> dict:
    """
    One CSV row. `scores` maps metric -> (value, reason, error), or is None when nothing was judged.
    `failed_metrics` lists the judges that rejected the question (context_precision: no relevant chunk).
    """
    output = output or {}
    chunks = output.get("chunks", [])
    files = [c["file_name"] or "" for c in chunks]
    gold_files = gold_files_of(question)
    ranks = [files.index(f) + 1 for f in gold_files if f in files]
    row = {
        "question_id": question["question_id"],
        "question": question["question"],
        "answer": output.get("answer", ""),
        "refusal": output.get("refusal", ""),
        "context": join_chunks(chunks),
        "ground_truth": question["answer"],
        "retrieved_files": ", ".join(files),
        "gold_files": ", ".join(gold_files),
        "gold_file_rank": min(ranks) if ranks else None,  # best rank of any gold file
        "gold_file_retrieved": bool(ranks),
        "all_gold_files_retrieved": len(ranks) == len(gold_files),
        "doc_coverage": len(ranks) / len(gold_files),
        "sub_questions": " | ".join(output.get("sub_questions", [])),
        "follow_up": output.get("follow_up", ""),
        "seconds": output.get("seconds"),
    }
    evidence = evidence_found(question, chunks)
    if evidence:
        row["evidence_coverage"] = sum(evidence.values()) / len(evidence)
        row["evidence_missing"] = ", ".join(file for file, found in evidence.items() if not found)
    errors = [error] if error else []
    if scores is not None:
        failed = []
        for metric in METRICS:
            value, reason, metric_error = scores.get(metric, (None, "", "no score was recorded"))
            row[metric] = value
            row[f"{metric}_reason"] = reason
            if value is None:
                errors.append(f"{metric}: {metric_error}")
            elif value == 0:  # False, or a context precision of 0.0
                failed.append(metric)
        row["failed_metrics"] = ", ".join(failed)
    row["error"] = " | ".join(errors)
    row["trace_id"] = trace_id
    return row


def rows_from_traces(trace_ids: list[str], questions: list[dict]) -> list[dict]:
    """Reads answers, scores, reasons and errors back from the evaluation's traces, in dataset order."""
    traces = {}
    for trace_id in trace_ids:
        trace = mlflow.get_trace(trace_id)
        traces[json.loads(trace.data.request)["question"]] = trace

    rows = []
    for q in questions:
        trace = traces.get(q["question"])
        if trace is None:
            rows.append(make_row(q, None, {}, "no trace for this question", ""))
            continue
        root = next(s for s in trace.data.spans if s.parent_id is None)
        output = root.outputs if isinstance(root.outputs, dict) else None
        error = ""
        if not has_answer(output):
            messages = [str(e.attributes.get("exception.message", "")) for e in root.events]
            error = "prediction failed: " + (" ".join(m for m in messages if m) or "empty answer")
        scores = {}
        for a in trace.info.assessments or []:
            if a.name in METRICS and a.feedback is not None and a.valid is not False:
                failure = a.feedback.error
                scores[a.name] = (
                    a.feedback.value,
                    a.rationale or "",
                    failure.error_message if failure else "",
                )
        rows.append(make_row(q, output, scores, error, trace.info.trace_id))
    return rows


def answer_all(pipeline: Pipeline, questions: list[dict]) -> list[tuple]:
    """
    Answers the questions one at a time. Returns (question, output, error, trace id) for each; a failed
    prediction has a trace too, with the exception in it.
    """
    answers = []
    for i, q in enumerate(questions, start=1):
        try:
            output, error = pipeline.predict(q["question"]), ""
            if not has_answer(output):
                error = "prediction failed: empty answer"
        except Exception as e:
            output, error = None, f"prediction failed: {e}"
        answers.append((q, output, error, mlflow.get_last_active_trace_id(thread_local=True)))
        print(f"[{i}/{len(questions)}] {q['question_id']} {'FAILED' if error else 'answered'}", flush=True)
    return answers


def retrieval_only_rows(pipeline: Pipeline, questions: list[dict]) -> list[dict]:
    return [make_row(q, pipeline.retrieve(q["question"]), None, "", "") for q in questions]


def predict_only_rows(pipeline: Pipeline, questions: list[dict]) -> list[dict]:
    return [make_row(q, output, None, error, "") for q, output, error, _ in answer_all(pipeline, questions)]


def saved_traces(answers: list[tuple]) -> list[dict]:
    """The evaluation data for phase 2: each answer's trace with its reference answer."""
    mlflow.flush_trace_async_logging()  # traces are written in the background
    data = []
    for q, _, _, trace_id in answers:
        trace = mlflow.get_trace(trace_id) if trace_id else None
        if trace is None:
            raise SystemExit(f"No trace was saved for {q['question_id']}; nothing was judged.")
        data.append({"trace": trace, "expectations": {"expected_response": q["answer"]}})
    return data


def run(args):
    questions = load_questions(args.dataset, args.limit)
    total = len(load_questions(args.dataset, None))
    if args.ids:
        wanted = args.ids.split(",")
        questions = [q for q in questions if q["question_id"] in wanted]
        if len(questions) != len(wanted):
            raise SystemExit(f"Not every id was found once in the {args.dataset} questions: {wanted}")
    user_id, corpus = find_corpus(eval_email(args.dataset))
    unexpected = check_corpus(args.dataset, corpus, questions)
    pipeline = Pipeline(user_id, args.top_k, args.rerank, args.candidates, args.hybrid,
                        not (args.no_guardrails or args.retrieval_only), args.decompose, args.doc_quota or None,
                        args.follow_up, args.more_for_lists)

    if args.retrieval_only:
        run_type, judge_name = "retrieval-only", "none"
    elif args.predict_only:
        run_type, judge_name = "predict-only", "none"
    else:
        import judges

        run_type = "baseline" if len(questions) == total else "pilot"
        judge_name = judges.JUDGE_MODEL
    run_name = "-".join(filter(None, [run_type, args.dataset, args.label]))

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=run_name, tags={"run_type": run_type, "complete": "false"}) as active_run:
        mlflow.log_params({
            "dataset": args.dataset,
            "dataset_questions": len(questions),
            "dataset_fingerprint": dataset_fingerprint(questions),
            "corpus_documents": len(corpus),
            "corpus_chunks": sum(corpus.values()),
            "corpus_unexpected_documents": len(unexpected),
            "embedding_model": EMBED_MODEL,
            "llm_model": LLM_MODEL,
            "llm_temperature": "not set (as in the app)",
            "answer_engine": "app.services.chat_service.build_chat_engine",
            "judge_model": judge_name,
            "judge_is_generator": "yes" if judge_name.endswith(LLM_MODEL) else "no",
            "top_k": args.top_k,  # chunks the LLM gets
            "reranker": RERANK_MODEL if args.rerank else "none",
            "retrieval": f"hybrid (vector + keyword, RRF k={RRF_K}, {HYBRID_CANDIDATES} each)" if args.hybrid else "vector",
            "retrieval_candidates": rerank_candidates(args.top_k, args.candidates) if args.rerank else args.top_k,
            "query_decomposition": "yes" if args.decompose else "no",
            "doc_quota_min_score": args.doc_quota or "off",
            "follow_up_search": "yes" if args.follow_up else "no",
            "more_chunks_for_lists": "yes" if args.more_for_lists else "no",
            "guardrails": str(pipeline.guardrails.config) if pipeline.guardrails else "off",
            # The settings in the code now. Re-ingest after changing them (scripts/reingest.py),
            # or the stored chunks don't match what is logged here.
            **{f"chunk_{k}": v for k, v in CHUNK_SETTINGS.items()},
        })

        if args.retrieval_only:
            rows = retrieval_only_rows(pipeline, questions)
        elif args.predict_only:
            rows = predict_only_rows(pipeline, questions)
        else:
            judge_in_ollama = judges.JUDGE_BASE_URL.startswith(OLLAMA_URL)
            judge_model = judge_name.split(":/", 1)[-1]  # "openai:/name" -> Ollama's "name"

            print("Phase 1 of 2: answering the questions", flush=True)
            if judge_in_ollama and judge_model != LLM_MODEL:
                unload_from_ollama(judge_model)  # may still be loaded from an earlier run
            mlflow.llama_index.autolog()  # retrieval and LLM steps inside each trace
            answers = answer_all(pipeline, questions)
            mlflow.llama_index.autolog(disable=True)
            data = saved_traces(answers)

            if judge_model != LLM_MODEL:
                unload_from_ollama(LLM_MODEL)
            del pipeline  # the only reference to the embedding model and the reranker
            release_embedding_memory()

            print("Phase 2 of 2: judging the saved answers", flush=True)
            result = mlflow.genai.evaluate(data=data, scorers=build_scorers(judges))
            rows = rows_from_traces(list(result.tables["eval_results"]["trace_id"]), questions)

        table = pd.DataFrame(rows)
        failed_predictions = 0 if args.retrieval_only else int((table["answer"].str.strip() == "").sum())
        missing_scores = 0 if args.predict_only or args.retrieval_only else int(table[list(METRICS)].isna().sum().sum())
        complete = failed_predictions == 0 and missing_scores == 0
        if not complete:
            run_name = f"incomplete-{run_name}"
            mlflow.set_tag("mlflow.runName", run_name)

        # A new file per run, so a pilot or a rerun never overwrites earlier results
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        csv_path = EVAL_DIR / "results" / f"{run_name}_{stamp}_{active_run.info.run_id[:8]}.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(csv_path, index=False, encoding="utf-8-sig")  # the BOM makes Excel read Cyrillic
        mlflow.log_artifact(str(csv_path))
        mlflow.log_metrics({
            "retrieval_hit_at_k": float(table["gold_file_retrieved"].mean()),
            "retrieval_all_gold_at_k": float(table["all_gold_files_retrieved"].mean()),
            "retrieval_doc_coverage": float(table["doc_coverage"].mean()),
            "split_questions": int((table["sub_questions"] != "").sum()),
            "median_seconds": float(table["seconds"].median()),
            "guardrail_refusals": int((table["refusal"] != "").sum()),
            "failed_predictions": failed_predictions,
            "missing_scores": missing_scores,
        })
        if "evidence_coverage" in table:
            mlflow.log_metric("retrieval_evidence_coverage", float(table["evidence_coverage"].mean()))

        print(f"Run {active_run.info.run_id} ({run_name})\nCSV: {csv_path}")
        if not complete:
            # Raising inside the run block makes MLflow mark the run FAILED
            raise SystemExit(
                f"INCOMPLETE: {failed_predictions} failed predictions, {missing_scores} missing scores. "
                "See the 'error' column in the CSV. Don't use this run's means."
            )
        mlflow.set_tag("complete", "true")
        retrieval = {k: round(float(table[k].mean()), 3)
                     for k in ("all_gold_files_retrieved", "doc_coverage", "evidence_coverage") if k in table}
        print(f"Retrieval: {retrieval}, median {table['seconds'].median():.1f} s per question")
        if not (args.predict_only or args.retrieval_only):
            print(f"Metrics: { {k: round(float(v), 3) for k, v in result.metrics.items()} }")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="mini_wikipedia", help="folder under evaluation/datasets/")
    parser.add_argument("--experiment", default="rag-baseline")
    parser.add_argument("--top-k", type=int, default=3, help="chunks the LLM gets")
    parser.add_argument("--rerank", action="store_true", help=f"rerank with {RERANK_MODEL}, as the app does")
    parser.add_argument("--candidates", type=int, default=RERANK_CANDIDATES,
                        help="minimum chunks the reranker chooses from (with --rerank); 2 x top-k if that is more")
    parser.add_argument("--hybrid", action="store_true",
                        help="hybrid search (vector + keyword, fused with RRF), as the app's hybrid search setting")
    parser.add_argument("--decompose", action="store_true",
                        help="split multi-part questions into sub-questions, as the app's setting for it")
    parser.add_argument("--doc-quota", type=float, default=0.0, metavar="SCORE",
                        help="with --rerank: give a place to the best chunk of every document that scores at least "
                             "SCORE, as DOC_QUOTA_MIN_SCORE in the app (default 0: off)")
    parser.add_argument("--follow-up", action="store_true",
                        help="search a second time for a missing fact, as the app does")
    parser.add_argument("--more-for-lists", action="store_true",
                        help="up to twice --top-k chunks for questions that ask for a list, as the app does")
    parser.add_argument("--no-guardrails", action="store_true",
                        help="without the topic check and the retrieval gate, as before they were added")
    parser.add_argument("--label", default="", help="added to the run name, e.g. chunk-overlap")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions (pilot)")
    parser.add_argument("--ids", help="only these question ids, comma-separated (pilot)")
    parser.add_argument("--predict-only", action="store_true", help="run the pipeline without the judge")
    parser.add_argument("--retrieval-only", action="store_true",
                        help="only search: no answers, guardrails or judge, just the retrieval metrics")
    args = parser.parse_args()
    if args.follow_up and args.retrieval_only:
        parser.error("--follow-up doesn't run with --retrieval-only")
    run(args)


if __name__ == "__main__":
    main()
