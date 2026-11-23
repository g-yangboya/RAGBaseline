# RAG Baselines

This repository runs and evaluates VanillaRAG, TrustRAG, AstuteRAG, InstructRAG, RAGDefender, and RobustRAG Keyword with shared retrieval and answer scoring. Both local and API matrices use `config/baseline.yaml`.

| Path | Purpose |
| --- | --- |
| `run_batch.py`, `run_api.py` | Local and API matrix entry points |
| `config/baseline.yaml` | Models, datasets, retrievers, and experiment conditions |
| `defend/`, `attack/` | Baseline readers, filters, and existing benchmark conditions |
| `preprocess/` | Retrieval bundle preparation and validation |

Run from the repository root with Python 3.10 or later. The core runtime uses PyTorch, Transformers, Sentence Transformers, BEIR, NumPy, scikit-learn, PyYAML, and Loguru. Local generation uses LMDeploy. The API matrix requires the OpenAI SDK and `OPENAI_API_KEY`. Some baselines also require their configured sentence encoders, spaCy pipeline, NLTK data, and ROUGE scorer.

Place datasets and model weights under `assets/`, or configure their paths in the YAML. The default input directory for each dataset is `assets/prepared_data/<dataset>/`. It contains `targets.json`, `main.rankings.json`, and `main.documents.jsonl`. Retrieval inputs must match the configured protocol.

```bash
python run_batch.py --config config/baseline.yaml --dataset nq
python run_api.py --config config/baseline.yaml --dataset nq
```

Each command selects one dataset and runs its configured matrix. To run a single clean condition, use a local copy of the YAML with one model, the `vanillarag` defense, and `poison_counts: [0]`.
