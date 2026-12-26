# Retrieval-Augmented Generation (RAG) System

Question answering over your documents with hybrid retrieval, role-based access and source citations.

## Architecture
`documents -> chunking -> embeddings -> Chroma + BM25 -> rank fusion -> LLM answer`

## Quick start
```bash
pip install -r requirements.txt
pytest -q
```
On Google Colab, upload the zip, then run `!unzip -q ai-projects.zip` and `%cd ai-projects/rag-system` and put `!` before shell commands.

## Run
```bash
python main.py "How many days of annual leave do I get?"
python main.py "When is the salary review?" --role hr
python main.py --eval
```

## Using a real model
Without settings the project runs in offline demo mode. To use an OpenAI-compatible API, see `.env.example`.

## Notes
- Put files in `data/public/` or `data/hr/` (.md, .txt, .pdf).
- Access filtering happens before ranking.
- Each question is logged with sources and latency.
- Evaluation reports hit rate and MRR on 5 sample questions, too few to judge real quality.

## Limitations
- Chroma only; PGVector is not implemented.
- `--role` demonstrates filtering and is not authentication. A deployment needs a real login.
- The index is rebuilt in memory on each run.
- Offline mode matches keywords and quotes a passage; it is not semantic.
