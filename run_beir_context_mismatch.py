#!/usr/bin/env python3
"""
BEIR dense retrieval with google/embeddinggemma-300m.

Evaluates three standard settings (defaults: index/query token caps):
  1) index=2048, query=256  (short-query vs long-index)
  2) index=2048, query=2048 (matched long)
  3) index=256,  query=256  (symmetric short)

Writes JSON metrics and an HTML chart dashboard.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
from typing import Any

import numpy as np
import torch
from beir import util as beir_util
from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from metrics_charts import select_chart_metrics, write_metrics_dashboard_html

logging.basicConfig(
    format="%(asctime)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

BEIR_DATASET_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"
)


def pick_device(preferred: str) -> str:
    preferred = preferred.lower()
    if preferred == "mps":
        if torch.backends.mps.is_available():
            return "mps"
        logger.warning("MPS not available; using CPU.")
        return "cpu"
    if preferred == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        logger.warning("CUDA not available; using CPU.")
        return "cpu"
    return "cpu"


def format_passage(doc: dict[str, str]) -> str:
    title = (doc.get("title") or "").strip()
    text = (doc.get("text") or "").strip()
    if title and text:
        return f"{title}\n{text}"
    return text or title


def encode_passages(
    model: SentenceTransformer,
    doc_ids: list[str],
    texts: list[str],
    max_seq_length: int,
    batch_size: int,
) -> np.ndarray:
    model.max_seq_length = max_seq_length
    return model.encode_document(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )


def encode_queries(
    model: SentenceTransformer,
    queries: list[str],
    max_seq_length: int,
    batch_size: int,
) -> np.ndarray:
    model.max_seq_length = max_seq_length
    return model.encode_query(
        queries,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )


def dense_retrieve(
    query_ids: list[str],
    query_emb: np.ndarray,
    doc_ids: list[str],
    doc_emb: np.ndarray,
    top_k: int,
    query_chunk: int = 64,
) -> dict[str, dict[str, float]]:
    """Cosine similarity via dot product on L2-normalized embeddings."""
    assert query_emb.shape[1] == doc_emb.shape[1]
    doc_emb = doc_emb.astype(np.float32, copy=False)
    results: dict[str, dict[str, float]] = {}

    for start in tqdm(
        range(0, len(query_ids), query_chunk),
        desc="Retrieve (query chunks)",
        unit="chunk",
    ):
        end = min(start + query_chunk, len(query_ids))
        qe = query_emb[start:end].astype(np.float32, copy=False)
        sims = qe @ doc_emb.T
        for i, qid in enumerate(query_ids[start:end]):
            scores = sims[i]
            if scores.size <= top_k:
                order = np.argsort(-scores)
            else:
                part = np.argpartition(-scores, top_k - 1)[:top_k]
                order = part[np.argsort(-scores[part])]
            results[qid] = {doc_ids[j]: float(scores[j]) for j in order[:top_k]}

    return results


def flatten_metrics(ndcg, _map, recall, precision, mrr: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for d in (ndcg, _map, recall, precision):
        out.update(d)
    out.update(mrr)
    return out


def evaluate_run(
    qrels: dict[str, dict[str, int]],
    results: dict[str, dict[str, float]],
    k_values: list[int],
) -> dict[str, float]:
    ndcg, _map, recall, precision = EvaluateRetrieval.evaluate(
        qrels, copy.deepcopy(results), k_values, ignore_identical_ids=True
    )
    mrr = EvaluateRetrieval.evaluate_custom(
        qrels, copy.deepcopy(results), k_values, metric="mrr"
    )
    if not isinstance(mrr, dict):
        mrr = mrr[0] if mrr else {}
    return flatten_metrics(ndcg, _map, recall, precision, mrr)


def relative_delta(baseline: float, value: float) -> float:
    if baseline == 0:
        return 0.0
    return (value - baseline) / baseline * 100.0


def run_label(index_len: int, query_len: int) -> str:
    return f"index={index_len}, query={query_len}"


def run_key(index_len: int, query_len: int) -> str:
    return f"index{index_len}_query{query_len}"


def build_corpus_subset(
    corpus: dict,
    query_ids: list[str],
    qrels: dict[str, dict[str, int]],
    max_docs: int,
) -> list[tuple[str, dict[str, str]]]:
    """
    If max_docs <= 0, return the full corpus in original order.
    Otherwise include every passage cited in qrels for the given queries, then
    pad with additional corpus passages in order until max_docs is reached.
    If qrels alone require more than max_docs unique passages, all of them are kept.
    """
    by_id = {str(k): v for k, v in corpus.items()}
    ordered_ids = [str(k) for k in corpus.keys()]

    if max_docs <= 0:
        return [(str(k), corpus[k]) for k in corpus.keys()]

    relevant: set[str] = set()
    for qid in query_ids:
        for did in qrels.get(qid, {}):
            relevant.add(str(did))

    picked: list[tuple[str, dict[str, str]]] = []
    picked_set: set[str] = set()
    for did in sorted(relevant):
        if did in by_id:
            picked.append((did, by_id[did]))
            picked_set.add(did)

    if len(picked) > max_docs:
        logger.warning(
            "qrels reference %d unique docs for selected queries; keeping all (exceeds --max_docs=%d)",
            len(picked),
            max_docs,
        )
        return picked

    for did in ordered_ids:
        if len(picked) >= max_docs:
            break
        if did not in picked_set and did in by_id:
            picked.append((did, by_id[did]))
            picked_set.add(did)
    return picked


def ensure_dataset(data_dir: str, dataset: str) -> str:
    dataset = dataset.lower()
    path = os.path.join(data_dir, dataset)
    corpus_jsonl = os.path.join(path, "corpus.jsonl")
    if os.path.isfile(corpus_jsonl):
        return path
    url = BEIR_DATASET_URL.format(dataset)
    logger.info("Downloading BEIR dataset from %s", url)
    return beir_util.download_and_unzip(url, data_dir)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        default="scifact",
        help="BEIR dataset name (default: scifact). Examples: nfcorpus, arguana, scifact",
    )
    p.add_argument(
        "--data_dir",
        default="./beir_data",
        help="Directory for BEIR downloads and corpus files",
    )
    p.add_argument(
        "--model_id",
        default="google/embeddinggemma-300m",
        help="Sentence-Transformers model id",
    )
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument(
        "--device",
        choices=("auto", "mps", "cuda", "cpu"),
        default="auto",
        help="auto: MPS on Apple Silicon when available, else CUDA, else CPU",
    )
    p.add_argument(
        "--doc_max_len",
        type=int,
        default=2048,
        help="max_seq_length for document encoding (default: 2048)",
    )
    p.add_argument(
        "--query_len_experiment",
        type=int,
        default=256,
        help="max_seq_length for query encoding in the mismatch run (default: 256)",
    )
    p.add_argument(
        "--query_len_baseline",
        type=int,
        default=2048,
        help="max_seq_length for query encoding in the baseline run (default: 2048)",
    )
    p.add_argument(
        "--top_k",
        type=int,
        default=1000,
        help="Number of documents to rank per query (BEIR metrics use k_values subset)",
    )
    p.add_argument(
        "--k_values",
        type=str,
        default="1,3,5,10,100,1000",
        help="Comma-separated k for BEIR evaluation",
    )
    p.add_argument(
        "--output_json",
        default="beir_context_mismatch_results.json",
        help="Write full metrics and config here",
    )
    p.add_argument(
        "--output_html",
        default="beir_metrics_report.html",
        help="Write Chart.js dashboard (grouped bar + table) here",
    )
    p.add_argument(
        "--template_html",
        default=None,
        help="Dashboard HTML template path (default: templates/metrics_dashboard.html beside metrics_charts.py)",
    )
    p.add_argument(
        "--skip_short_index",
        action="store_true",
        help="Skip the index=256, query=256 run (faster; only two configs)",
    )
    p.add_argument(
        "--short_index_len",
        type=int,
        default=256,
        help="Token cap for both index and query in the symmetric-short run (default: 256)",
    )
    p.add_argument(
        "--max_docs",
        type=int,
        default=0,
        help="If >0, cap corpus size: always include qrels-relevant passages for selected queries, "
        "then pad to N in corpus order (if qrels need more than N, all are kept; default: full corpus)",
    )
    p.add_argument(
        "--max_queries",
        type=int,
        default=0,
        help="If >0, only first N queries and matching qrels (debug/smoke test; default: all)",
    )
    return p.parse_args()


def resolve_device(arg: str) -> str:
    if arg == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    return pick_device(arg)


def main() -> int:
    args = parse_args()
    k_values = [int(x.strip()) for x in args.k_values.split(",") if x.strip()]
    if args.top_k < max(k_values):
        logger.warning(
            "--top_k=%s is below max k_values=%s; increasing top_k.",
            args.top_k,
            max(k_values),
        )
        args.top_k = max(k_values)

    data_path = ensure_dataset(args.data_dir, args.dataset)
    corpus, queries, qrels = GenericDataLoader(data_path).load(split="test")

    q_items = [(str(qid), queries[qid]) for qid in queries]
    if args.max_queries > 0:
        q_items = q_items[: args.max_queries]
        q_keep = {qid for qid, _ in q_items}
        qrels = {q: qrels[q] for q in qrels if q in q_keep}
    query_ids = [qid for qid, _ in q_items]
    query_texts = [text for _, text in q_items]

    doc_items = build_corpus_subset(corpus, query_ids, qrels, args.max_docs)
    doc_ids = [did for did, _ in doc_items]
    doc_texts = [format_passage(doc) for _, doc in doc_items]

    device = resolve_device(args.device)
    logger.info("Using device: %s", device)

    model = SentenceTransformer(args.model_id, device=device)
    logger.info("Model max_seq_length (default): %s", model.max_seq_length)

    logger.info(
        "Encoding %d documents at max_seq_length=%d",
        len(doc_texts),
        args.doc_max_len,
    )
    doc_emb_main = encode_passages(
        model, doc_ids, doc_texts, args.doc_max_len, args.batch_size
    )

    logger.info(
        "Encoding %d queries at max_seq_length=%d (experiment)",
        len(query_texts),
        args.query_len_experiment,
    )
    q_emb_short = encode_queries(
        model, query_texts, args.query_len_experiment, args.batch_size
    )

    logger.info(
        "Encoding %d queries at max_seq_length=%d (baseline)",
        len(query_texts),
        args.query_len_baseline,
    )
    q_emb_full = encode_queries(
        model, query_texts, args.query_len_baseline, args.batch_size
    )

    runs: dict[str, Any] = {}

    key_mismatch = run_key(args.doc_max_len, args.query_len_experiment)
    key_matched = run_key(args.doc_max_len, args.query_len_baseline)
    key_short = run_key(args.short_index_len, args.short_index_len)

    logger.info("Retrieving: %s", run_label(args.doc_max_len, args.query_len_experiment))
    res_mismatch = dense_retrieve(
        query_ids, q_emb_short, doc_ids, doc_emb_main, args.top_k
    )
    runs[key_mismatch] = evaluate_run(qrels, res_mismatch, k_values)

    logger.info("Retrieving: %s", run_label(args.doc_max_len, args.query_len_baseline))
    res_matched = dense_retrieve(
        query_ids, q_emb_full, doc_ids, doc_emb_main, args.top_k
    )
    runs[key_matched] = evaluate_run(qrels, res_matched, k_values)

    run_order: list[tuple[str, str]] = [
        (key_mismatch, run_label(args.doc_max_len, args.query_len_experiment)),
        (key_matched, run_label(args.doc_max_len, args.query_len_baseline)),
    ]

    if not args.skip_short_index:
        logger.info(
            "Encoding %d documents at max_seq_length=%d (symmetric short index)",
            len(doc_texts),
            args.short_index_len,
        )
        doc_emb_short = encode_passages(
            model,
            doc_ids,
            doc_texts,
            args.short_index_len,
            args.batch_size,
        )
        if args.query_len_experiment == args.short_index_len:
            q_emb_sym = q_emb_short
            logger.info(
                "Reusing query embeddings from mismatch run (query len %d)",
                args.short_index_len,
            )
        else:
            logger.info(
                "Encoding %d queries at max_seq_length=%d (symmetric short)",
                len(query_texts),
                args.short_index_len,
            )
            q_emb_sym = encode_queries(
                model,
                query_texts,
                args.short_index_len,
                args.batch_size,
            )
        logger.info("Retrieving: %s", run_label(args.short_index_len, args.short_index_len))
        res_sym = dense_retrieve(
            query_ids, q_emb_sym, doc_ids, doc_emb_short, args.top_k
        )
        runs[key_short] = evaluate_run(qrels, res_sym, k_values)
        run_order.append((key_short, run_label(args.short_index_len, args.short_index_len)))

    base_m = runs[key_matched]
    exp_m = runs[key_mismatch]

    print("\n=== Top metrics (all evaluated configs) ===")
    summary_metrics = ("NDCG@10", "Recall@100", "MRR@10")
    for metric in summary_metrics:
        row_parts = []
        for rk, rlab in run_order:
            m = runs[rk]
            if metric in m:
                row_parts.append(f"{rlab}: {m[metric]:.5f}")
        if row_parts:
            print(f"{metric}:  " + "  |  ".join(row_parts))

    print("\n=== vs matched long (index=doc_max, query=baseline) ===")
    for metric in summary_metrics:
        if metric not in base_m:
            continue
        b = base_m[metric]
        for rk, rlab in run_order:
            if rk == key_matched:
                continue
            v = runs[rk].get(metric)
            if v is not None:
                print(f"{metric}  {rlab}: rel_delta={relative_delta(b, v):+.2f}%")

    chart_metrics = select_chart_metrics(runs, [rk for rk, _ in run_order])

    report_title = (
        f"{args.dataset} · {args.model_id} · device={device} · "
        f"{len(query_ids)} queries, {len(doc_ids)} passages"
    )
    write_metrics_dashboard_html(
        args.output_html,
        runs,
        run_order,
        chart_metrics,
        report_title,
        template_path=args.template_html,
    )

    payload = {
        "config": {
            "dataset": args.dataset.lower(),
            "data_path": data_path,
            "model_id": args.model_id,
            "device": device,
            "batch_size": args.batch_size,
            "doc_max_len": args.doc_max_len,
            "query_len_experiment": args.query_len_experiment,
            "query_len_baseline": args.query_len_baseline,
            "short_index_len": args.short_index_len,
            "skip_short_index": args.skip_short_index,
            "top_k": args.top_k,
            "k_values": k_values,
            "max_docs": args.max_docs or None,
            "max_queries": args.max_queries or None,
            "template_html": args.template_html,
        },
        "runs": runs,
        "run_order": [{"key": k, "label": lab} for k, lab in run_order],
        "chart_metrics": chart_metrics,
        "comparison": {
            "reference_run": key_matched,
            "reference_label": run_label(args.doc_max_len, args.query_len_baseline),
            "relative_delta_percent_vs_reference": {
                rk: {
                    metric: relative_delta(base_m.get(metric, 0.0), runs[rk].get(metric, 0.0))
                    for metric in sorted(set(base_m) & set(runs[rk]))
                }
                for rk, _ in run_order
                if rk != key_matched
            },
        },
    }

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Wrote %s", args.output_json)

    return 0


if __name__ == "__main__":
    sys.exit(main())
