# VeriRAG

Grounded question answering over technical documentation. VeriRAG retrieves evidence with BM25 and dense search, reranks it with a cross-encoder trained in this repo, answers with citations, verifies each citation, and declines to answer when the evidence is insufficient.

Implemented in plain Python, with no orchestration frameworks. Evaluated on a hand-labeled benchmark with bootstrap confidence intervals.

## Highlights

- **Hybrid retrieval:** BM25 and dense (FAISS) results fused with reciprocal rank fusion.
- **Trained reranker:** a cross-encoder fine-tuned on hard negatives mined from this system's own retrievers.
- **Cited answers:** every claim points to a source passage.
- **Citation verification:** an entailment model checks that each cited passage supports the claim.
- **Abstention:** the system declines when support is weak. The threshold is tuned on the dev split only.
- **Quality gates in CI:** GitHub Actions re-scores cached outputs and fails the build on a regression.

## Results

Held-out test split: [N] questions ([X]% unanswerable). 95% bootstrap confidence intervals in brackets.

### Retrieval

| System | nDCG@10 | Recall@10 | Recall@5 |
|---|---|---|---|
| BM25 only | [..] [[lo, hi]] | [..] | [..] |
| Dense only | [..] [[lo, hi]] | [..] | [..] |
| Hybrid (RRF) | [..] [[lo, hi]] | [..] | [..] |
| Hybrid + off-the-shelf reranker | [..] [[lo, hi]] | [..] | [..] |
| **Hybrid + trained reranker** | [..] [[lo, hi]] | [..] | [..] |

### Answering, citations and abstention

| Metric | Value |
|---|---|
| Answer accuracy on answered questions | [..]% |
| Coverage (share of questions answered) | [..]% |
| Abstention precision on unanswerable questions | [..]% |
| Citation precision | [..]% |
| Citation recall | [..]% |
| p95 latency per query | [..] s |
| Mean generation tokens per query | [..] |

Paired comparison, trained reranker versus off-the-shelf reranker: [..] wins, [..] losses, p = [..] (paired bootstrap).

All numbers come from `results/` and can be regenerated with the commands below.

## How it works

```text
Question
   |
   +--> BM25 -----------+
   |                    +--> Reciprocal rank fusion --> Cross-encoder reranker
   +--> Dense (FAISS) --+                                         |
                                                                  v
                                             Top-k passages --> Answer with citations
                                                                  |
                                                                  v
                                             Entailment check per citation
                                                                  |
                                                                  v
                                           Support above threshold? --> Answer / Abstain
```

## Repository structure

```text
.
├── src/verirag/
│   ├── data/          # ingestion, cleaning, chunking, stable IDs
│   ├── retrieval/     # bm25.py, dense.py, fusion.py, rerank.py
│   ├── training/      # hard-negative mining, reranker training
│   ├── answering/     # generation, citation parsing, verification, abstention
│   ├── eval/          # metrics, bootstrap, paired tests, scoring scripts
│   └── api/           # FastAPI app
├── configs/
├── scripts/
├── tests/
├── results/           # result files used in this README
├── .github/workflows/
├── Dockerfile
├── requirements.txt
└── README.md
```

## Setup

Tested on Python [3.12], Ubuntu 24.04 (WSL2), CPU only.

```bash
git clone [repo-url] && cd verirag
python3 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt
cp .env.example .env   # add GROQ_API_KEY
```

Generation uses a hosted open-weight model through the Groq API, with a local response cache so reruns do not repeat API calls. All retrieval, reranking and verification models run on CPU.

## Corpus and evaluation set

- **Corpus:** [name], [licence], [N] passages after chunking. Source: [link].
- **Evaluation set:** [N] questions written and labeled by hand, each with verified evidence passages. [X]% are deliberately unanswerable from the corpus.
- **Split:** [N] dev and [N] test questions. All tuning (thresholds, fusion weights) uses dev only. Test is run once for the reported results.
- **Format and annotation guideline:** see `data/README.md` and `docs/annotation_guideline.md`.

## Usage

Build the corpus and indexes:

```bash
python -m verirag.data.prepare
python -m verirag.retrieval.build_indexes
```

Ask a question from the command line:

```bash
python -m verirag.ask "How do I configure [feature]?"
```

Run the API:

```bash
uvicorn verirag.api.main:app --reload
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How do I configure [feature]?"}'
```

Example response:

```json
{
  "answer": "[...]",
  "citations": [{"passage_id": "[...]", "supported": true}],
  "abstained": false,
  "latency_ms": [..]
}
```

Run with Docker:

```bash
docker build -t verirag . && docker run -p 8000:8000 --env-file .env verirag
```

## Evaluation

Reproduce the reported results from the cached outputs, with no API calls:

```bash
python -m verirag.eval.score results/[run_name].jsonl
python -m verirag.eval.compare results/[baseline].jsonl results/[trained].jsonl
```

Re-run retrieval and answering from scratch (needs a Groq key):

```bash
python -m verirag.eval.run --config configs/[config].yaml --split test
```

Metrics are defined in `docs/metrics.md`: nDCG@10, Recall@k, answer accuracy, citation precision and recall, risk-coverage curve and bootstrap intervals ([10,000] resamples, seed [42]).

## Training the reranker

Hard negatives are mined from this system's own BM25 and dense retrievers on the training questions. Training is a standalone script that runs on a free Colab or Kaggle GPU:

```bash
python -m verirag.training.train_reranker --config configs/rerank_train.yaml
```

Base model: [name]. Training data: [N] (query, positive, negatives) groups. Loss: [..]. Epochs: [..]. Training takes about [..] minutes on [GPU]. The model is not committed to git; download it from [link].

## Continuous integration

On every push, GitHub Actions runs the tests, scores the cached result files, and fails if nDCG@10 or citation precision drops below the thresholds in `configs/ci_thresholds.yaml`.

## Limitations

- Single corpus and a [N]-question evaluation set; results may not transfer to other domains.
- 10,000 bootstrap resamples do not compensate for a small test sample; subgroup confidence intervals (particularly for multi-passage questions) may be wide.
- Questions were written by one annotator, so there is no inter-annotator agreement estimate.
- The entailment verifier can accept paraphrases that subtly change meaning; measured false-accept rate: [..]%.
- Generation depends on a hosted model whose behavior can change over time.
- [Add the failures you actually observe.]

## Reproducibility

Dependencies are pinned in `requirements.txt`. Random seeds are set in `configs/`. Result files used in this README are in `results/`.

## License and acknowledgements

Code: [licence]. Corpus: [licence and source]. Built with FAISS, rank-bm25, sentence-transformers and FastAPI.