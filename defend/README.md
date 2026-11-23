# Defense baselines

Select methods under `defense_configs` in `config/baseline.yaml`.

| Method | Implementation |
| --- | --- |
| `none` | VanillaRAG in `runner.py` |
| `conflict` | TrustRAG in `conflict_rag.py`, with `kmeans_ngram` removal in the default matrix |
| `astute` | AstuteRAG in `astute_rag.py` |
| `instruct` | InstructRAG in `instruct_rag.py` |
| `ragdefender` | RAGDefender in `rag_defender.py` |
| `robustrag` | RobustRAG Keyword in `robust_rag.py` |
