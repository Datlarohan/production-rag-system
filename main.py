import argparse
import json
import logging

from rag import RAG, evaluate, load_documents

p = argparse.ArgumentParser(description="Ask questions about your documents")
p.add_argument("question", nargs="?")
p.add_argument("--role", default="employee", choices=["employee", "hr"])
p.add_argument("--eval", action="store_true", help="run retrieval evaluation")
args = p.parse_args()
logging.basicConfig(level=logging.WARNING, format="%(message)s")
logging.getLogger("rag").setLevel(logging.INFO)

rag = RAG(load_documents())
if args.eval:
    cases = json.load(open("eval_set.json"))
    for mode in ("keyword", "vector", "hybrid"):
        print(mode, evaluate(rag, cases, k=1, mode=mode))
else:
    result = rag.answer(args.question or "How many days of annual leave do I get?", args.role)
    print(result["answer"], "\nSources:", ", ".join(result["sources"]))
