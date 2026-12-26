import json
import logging
import time
import uuid
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from llm import chat, embed, tokens

log = logging.getLogger("rag")
ROLES = {"employee": ["public"], "hr": ["public", "hr"]}


def load_documents(root="data"):
    """data/<access_level>/<file>. Supports .txt, .md and .pdf."""
    docs = []
    for path in sorted(Path(root).glob("*/*")):
        if path.suffix == ".pdf":
            from pypdf import PdfReader
            text = "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
        elif path.suffix in (".txt", ".md"):
            text = path.read_text(encoding="utf-8")
        else:
            continue
        docs.append({"text": text, "source": path.name, "access": path.parent.name})
    return docs


class RAG:
    def __init__(self, docs, chunk_size=400, overlap=60):
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
        self.chunks = [
            {"text": part, "source": d["source"], "access": d["access"]}
            for d in docs for part in splitter.split_text(d["text"])
        ]
        if not self.chunks:
            raise ValueError("No text found to index")
        self.col = chromadb.EphemeralClient().create_collection(
            f"rag-{uuid.uuid4().hex}", metadata={"hnsw:space": "cosine"})
        self.col.add(
            ids=[str(i) for i in range(len(self.chunks))],
            embeddings=embed([c["text"] for c in self.chunks]),
            metadatas=[{"access": c["access"]} for c in self.chunks])

    def retrieve(self, question, role="employee", k=3, mode="hybrid"):
        """Access filtering happens before ranking, so restricted text never reaches the model."""
        levels = ROLES.get(role, ["public"])
        allowed = [i for i, c in enumerate(self.chunks) if c["access"] in levels]
        if not allowed:
            return []
        rankings = []
        if mode in ("vector", "hybrid"):
            res = self.col.query(query_embeddings=embed([question]),
                                 n_results=min(10, len(allowed)),
                                 where={"access": {"$in": levels}})
            rankings.append([int(i) for i in res["ids"][0]])
        if mode in ("keyword", "hybrid"):
            scores = BM25Okapi([tokens(self.chunks[i]["text"]) or [""] for i in allowed]
                               ).get_scores(tokens(question))
            rankings.append([i for _, i in sorted(zip(scores, allowed), reverse=True)][:10])
        fused = {}
        for ranking in rankings:  # reciprocal rank fusion
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0) + 1 / (60 + rank + 1)
        return [self.chunks[i] for i in sorted(fused, key=fused.get, reverse=True)[:k]]

    def answer(self, question, role="employee"):
        start = time.time()
        hits = self.retrieve(question, role)
        context = "\n\n".join(f"[{h['source']}] {h['text']}" for h in hits)
        text = chat("Answer only from the context and cite the file name. If the answer "
                    f"is not there, say you don't know.\n\nContext:\n{context}\n\n"
                    f"Question: {question}")
        if text is None:  # offline: quote the best matching passage
            q = set(tokens(question))
            best = max(hits, key=lambda h: len(q & set(tokens(h["text"]))), default=None)
            text = (f"[{best['source']}] {best['text']}"
                    if best and q & set(tokens(best["text"])) else "I don't know.")
        sources = sorted({h["source"] for h in hits})
        log.info(json.dumps({"question": question, "role": role, "sources": sources,
                             "latency_ms": round((time.time() - start) * 1000)}))
        return {"answer": text, "sources": sources}


def evaluate(rag, cases, k=3, mode="hybrid"):
    hits, rr = 0, 0.0
    for c in cases:
        found = [h["source"] for h in rag.retrieve(c["question"], c.get("role", "employee"), k, mode)]
        if c["source"] in found:
            hits += 1
            rr += 1 / (found.index(c["source"]) + 1)
    return {f"hit_rate@{k}": hits / len(cases), "mrr": round(rr / len(cases), 3)}
