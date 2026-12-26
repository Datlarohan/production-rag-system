from rag import RAG, evaluate, load_documents


def test_answer_and_access_control():
    rag = RAG(load_documents())
    assert "24 days" in rag.answer("How many days of annual leave?")["answer"]
    assert "salary_bands.md" not in rag.answer("salary review band B2", "employee")["sources"]
    assert "April" in rag.answer("When is the salary review?", "hr")["answer"]
    assert rag.answer("quantum chromodynamics")["answer"] == "I don't know."


def test_retrieval_quality():
    rag = RAG(load_documents())
    cases = [{"question": "How long is the probation period?", "source": "remote_work.md"}]
    assert evaluate(rag, cases)["hit_rate@3"] == 1.0
