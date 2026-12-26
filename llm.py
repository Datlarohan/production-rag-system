"""Model access. Works with any OpenAI-compatible API (OpenAI, Groq, Ollama).
If no model is configured, the project runs in offline demo mode."""
import hashlib
import math
import os
import re

STOP = set("a an and are as at be by can do does for from how i in is it of on or the "
           "to was what when where which who why with many much my our".split())


def tokens(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOP]


def _client():
    from openai import OpenAI
    return OpenAI(base_url=os.getenv("LLM_BASE_URL") or None,
                  api_key=os.getenv("LLM_API_KEY", "ollama"))


def chat(prompt):
    """Return the model's reply, or None in offline mode."""
    model = os.getenv("LLM_MODEL")
    if not model:
        return None
    reply = _client().chat.completions.create(
        model=model, temperature=0, messages=[{"role": "user", "content": prompt}])
    return reply.choices[0].message.content


def embed(texts):
    """Real embeddings if EMBED_MODEL is set, otherwise word hashing (keyword match only)."""
    model = os.getenv("EMBED_MODEL")
    if model:
        return [d.embedding for d in _client().embeddings.create(model=model, input=texts).data]
    vectors = []
    for text in texts:
        v = [0.0] * 512
        for w in tokens(text):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 512] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        vectors.append([x / norm for x in v])
    return vectors
