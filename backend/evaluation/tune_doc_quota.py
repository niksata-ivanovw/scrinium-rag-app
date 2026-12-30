"""
evaluation/tune_doc_quota.py

Compares thresholds for the per-document quota (app/services/result_selection.py), numbers of candidates, and
searching with or without question splitting. Every question is searched and reranked once with the most
candidates; all combinations are then computed from those scores, so trying one more costs nothing. No answers,
no judge, nothing is logged to MLflow.

For each dataset it prints doc_coverage and, for datasets with "evidence", evidence_coverage (see run_baseline.py).
For questions with one gold file, doc_coverage is the hit rate, and kept is how often the chunk that ranks first
without the quota is still there (it always should be), with the mean number of the top_k chunks that changed.

Usage (from backend/):
    .venv/bin/python evaluation/tune_doc_quota.py --datasets bg_hard,bg,bg_multi
"""
import argparse

from run_baseline import Pipeline, check_corpus, evidence_found, eval_email, find_corpus, gold_files_of, load_questions

from app.services.hybrid_search import chunk_key
from app.services.query_decomposition import decompose
from app.services.result_selection import select, select_for_parts

THRESHOLDS = (None, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)
CANDIDATES = (8, 12, 20)
RANK = "search_rank"


def search(pipeline: Pipeline, question: str) -> tuple[list[str], list[list]]:
    """The sub-questions, and the reranked chunks for the question and for each of them."""
    parts = decompose(question, pipeline.llm)
    parts = parts if len(parts) > 1 else []
    retriever, results = pipeline.retriever(), []
    for query in [question, *parts]:
        found = retriever.find(query, max(CANDIDATES))
        for rank, source in enumerate(found):
            source.metadata = {**source.metadata, RANK: rank}
        results.append(pipeline.reranker.rerank(query, found, len(found)))
    return parts, results


def choose(question, parts, results, split, candidates, threshold, top_k):
    results = [[s for s in found if s.metadata[RANK] < candidates] for found in results]
    if split and parts:
        return select_for_parts(question, parts, results, top_k, threshold)
    return select(results[0], top_k, threshold)


def measure(rows, split, candidates, threshold, top_k) -> dict:
    coverage, evidence, changed, kept = [], [], [], []
    for q, parts, results in rows:
        chosen = choose(q["question"], parts, results, split, candidates, threshold, top_k)
        base = choose(q["question"], parts, results, False, candidates, None, top_k)
        chunks = [{"file_name": s.file_name, "text": s.content} for s in chosen]
        gold = gold_files_of(q)
        coverage.append(len({c["file_name"] for c in chunks} & set(gold)) / len(gold))
        found = evidence_found(q, chunks)
        if found:
            evidence.append(sum(found.values()) / len(found))
        keys = {chunk_key(s) for s in chosen}
        changed.append(len({chunk_key(s) for s in base} - keys))
        kept.append(chunk_key(base[0]) in keys if base else True)

    def mean(values):
        return sum(values) / len(values) if values else float("nan")

    return dict(doc=mean(coverage), evidence=mean(evidence), changed=mean(changed), kept=mean(kept))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="bg_hard,bg,bg_multi")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--hybrid", action="store_true")
    args = parser.parse_args()

    pipeline = None
    for dataset in args.datasets.split(","):
        questions = load_questions(dataset, None)
        user_id, corpus = find_corpus(eval_email(dataset))
        check_corpus(dataset, corpus, questions)
        if pipeline is None:
            pipeline = Pipeline(user_id, args.top_k, rerank=True, hybrid=args.hybrid, guardrails=False)
        pipeline.user_id = user_id
        rows = [(q, *search(pipeline, q["question"])) for q in questions]
        print(f"\n{dataset}: {sum(bool(parts) for _, parts, _ in rows)} of {len(rows)} questions were split")
        for q, parts, _ in rows:
            if parts:
                print(f"  {q['question_id']}: {' | '.join(parts)}")
        groups = {"one gold file": [r for r in rows if len(gold_files_of(r[0])) == 1],
                  "several gold files": [r for r in rows if len(gold_files_of(r[0])) > 1]}
        for name, group in groups.items():
            if not group:
                continue
            print(f"\n{dataset}, {name} ({len(group)} questions), top_k {args.top_k}")
            print("split  candidates  threshold  doc_coverage  evidence  changed  kept")
            for split in (False, True):
                for candidates in CANDIDATES:
                    for threshold in THRESHOLDS:
                        m = measure(group, split, candidates, threshold, args.top_k)
                        print(f"{'yes' if split else 'no':5}  {candidates:10}  {threshold or 'off':>9}  {m['doc']:12.3f}"
                              f"  {m['evidence']:8.3f}  {m['changed']:7.2f}  {m['kept']:4.2f}")


if __name__ == "__main__":
    main()
