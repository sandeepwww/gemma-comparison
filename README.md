# EmbeddingGemma × BEIR: query context-length mismatch

This repo runs a small [BEIR](https://github.com/beir-cellar/beir) dense-retrieval experiment on your machine using [google/embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m) via [Sentence Transformers](https://www.sbert.net/). By default it evaluates **three** index/query token caps:

1. **index=2048, query=256** — short queries vs long passages  
2. **index=2048, query=2048** — matched long (reference)  
3. **index=256, query=256** — symmetric short  

The main driver is [run_beir_context_mismatch.py](run_beir_context_mismatch.py). The HTML dashboard is built from [metrics_charts.py](metrics_charts.py) and [templates/metrics_dashboard.html](templates/metrics_dashboard.html).

Similarity search uses L2-normalized embeddings and dot product (equivalent to cosine similarity). Retrieval is exact dense search over the full corpus (no FAISS), which is practical for smaller BEIR sets such as SciFact or NFCorpus.

## SciFact (full test) — results

The charts below are **matplotlib exports** from a frozen JSON snapshot, [docs/examples/sample_full_results.json](docs/examples/sample_full_results.json) (EmbeddingGemma-300m, full SciFact corpus and qrels—same numbers as the table). That keeps the README stable without re-running eval on every push. To refresh the PNG/SVG pair after your own run, use [scripts/export_readme_figure.py](scripts/export_readme_figure.py) with your `--output_json` file (see [Output and metrics](#output-and-metrics)).

![Top metrics: NDCG@10, Recall@100, MRR@10](./readme-assets/benchmark-top-metrics.png)

![NDCG at cutoffs k = 1, 3, 5, 10, 100, 1000](./readme-assets/benchmark-ndcg-by-k.png)

| Configuration | NDCG@10 | Recall@100 | MRR@10 |
|---------------|---------|------------|--------|
| index=2048, query=256 | 0.786 | 0.975 | 0.748 |
| index=2048, query=2048 | 0.786 | 0.975 | 0.748 |
| index=256, query=256 | 0.776 | 0.972 | 0.738 |

GitHub does not run Chart.js from the generated HTML report. After a benchmark, open your `--output_html` file locally for the **interactive** dashboard (exact floats, legend, etc.).

## Prerequisites

1. **Python 3.10+** (3.11/3.12 recommended; 3.13 works with current PyTorch wheels on arm64 macOS.)
2. **Hugging Face**
   - Create an access token.
   - Accept the **Gemma** license for `google/embeddinggemma-300m` on the model page.
   - Log in locally: `huggingface-cli login` or set `HF_TOKEN`.

## Setup

```bash
cd gemma-comparison
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Apple Silicon (M2) GPU

With `--device auto` (default), the script uses **MPS** when `torch.backends.mps.is_available()` is true. You can force `--device mps` or `--device cpu`.

If Hugging Face Hub cannot write to its default cache (some sandboxed environments), downloads may fail or fall back oddly; use a normal terminal session and ensure `~/.cache/huggingface` is writable, or set `HF_HOME` to a writable directory.

## Run (full benchmark slice)

Default dataset is **scifact** (downloaded automatically under `--data_dir`).

```bash
python run_beir_context_mismatch.py \
  --dataset scifact \
  --data_dir ./beir_data \
  --device auto \
  --batch_size 8 \
  --output_json results.json \
  --output_html report.html
```

Other small BEIR datasets: e.g. `--dataset nfcorpus`, `--dataset arguana` (see [BEIR datasets](https://github.com/beir-cellar/beir#datasets)).

## Run (smoke test)

Faster sanity check (not comparable to published BEIR numbers). With `--max_docs`, the script **always keeps every passage referenced in qrels** for the selected queries, then pads with more corpus passages up to that limit—so metrics are not trivially zero.

```bash
python run_beir_context_mismatch.py \
  --dataset scifact \
  --data_dir ./beir_data \
  --max_docs 200 \
  --max_queries 10 \
  --batch_size 4 \
  --output_json smoke.json
```

## Optional flags

| Flag | Purpose |
|------|--------|
| `--query_len_experiment` / `--query_len_baseline` | Query `max_seq_length` for the mismatch vs matched-long runs (defaults 256 / 2048). |
| `--doc_max_len` | Document `max_seq_length` for the two long-index runs (default 2048). |
| `--short_index_len` | Token cap for **both** index and query in the symmetric-short run (default 256). |
| `--skip_short_index` | Omit the index=256, query=256 run (only two configs). |
| `--output_html` | Where to write the dashboard (default `beir_metrics_report.html`). |
| `--template_html` | Custom template path (default: `templates/metrics_dashboard.html`). |
| `--k_values` | Comma-separated cutoffs for BEIR metrics (default `1,3,5,10,100,1000`). |
| `--top_k` | Depth of retrieved lists per query (must be ≥ max `k_values`). |

## Output and metrics

The driver prints per-metric rows for **all** evaluated configs, then relative deltas vs the matched-long reference.

**JSON** (`--output_json`) includes `config`, `runs`, `run_order`, `chart_metrics`, and `comparison`.

**HTML** (`--output_html`) is a self-contained page (Chart.js from CDN) with a grouped bar chart and numeric table. To change layout or styles, edit the template; to change which metrics appear or how datasets are built, edit `metrics_charts.py`.

**Regenerate README figures** (optional `matplotlib`; see [requirements-figures.txt](requirements-figures.txt)):

```bash
pip install -r requirements-figures.txt
python scripts/export_readme_figure.py --input-json docs/examples/sample_full_results.json
```

Writes `readme-assets/benchmark-top-metrics.png` (and `.svg`) plus `benchmark-ndcg-by-k.png` (and `.svg`). Pass `--input-json` your evaluation JSON to match a new run.

**Interpreting “similar success rate”:** Decide a threshold in advance (e.g. NDCG@10 within 5% of baseline, or Recall@100 within 2 absolute points). The script reports numbers; it does not assert pass/fail.

## Transformers / model compatibility

EmbeddingGemma is supported by recent `sentence-transformers` and `transformers` releases. If loading fails, upgrade both packages and check the [Gemma / EmbeddingGemma inference guide](https://ai.google.dev/gemma/docs/embeddinggemma/inference-embeddinggemma-with-sentence-transformers).

## License

This repository’s **code** is under the [MIT License](LICENSE). **BEIR** datasets and **Gemma / EmbeddingGemma** model weights are subject to their upstream terms (accept the model license on Hugging Face before downloading).
