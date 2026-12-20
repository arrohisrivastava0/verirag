# VeriRAG project rules
Goal: grounded QA over technical docs: BM25 + dense retrieval, RRF fusion, a cross-encoder reranker I train, cited answers, citation verification, abstention. Plain Python, no LangChain/LlamaIndex/LangGraph.
Rules:
1. Never invent or estimate results. Every number in docs or UI comes from a file in results/ produced by a script here; cite the path.
2. No secrets in git or in the frontend. Keys live in .env / server env only.
3. Pin dependencies exactly. Seeds configurable.
4. Check licences of any dataset or model before use and tell me. Say "unverified" if you cannot.
5. Tune only on the dev split. The test split runs once, with --final.
6. Ask before installing anything over 200 MB. Environment: WSL2 Ubuntu 24.04, bash, Python 3.12, CPU only, ~4 GB RAM. CPU torch wheels only. No Docker/Ollama/GPU libs locally.
7. Commit after each milestone. Never force-push or rewrite history.
8. Stop and ask on ambiguity. Explain central components (BM25, fusion, losses, metrics, bootstrap) so I can explain them in interviews; I write the reranker training loop myself.
Phases: 1 corpus+eval set, 2 retrieval baselines, 3 reranker, 4 answering+verification+abstention, 5 API+CI, 6 pixel UI + replay demo, 7 final test run + README.
