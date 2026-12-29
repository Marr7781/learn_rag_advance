from pathlib import Path
import requests
import numpy as np

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen3:4b-instruct"

def embed(texts):
    res = requests.post(
        f"{OLLAMA}/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=180,
    )
    res.raise_for_status()
    return np.asarray(res.json()["embeddings"], dtype=np.float32)


def llm(question):
    res = requests.post(
        f"{OLLAMA}/api/chat",
        json={
            "model": LLM_MODEL,
            "stream": False,
            "messages": [{"role": "user", "content": question}],
        },
        timeout=180,
    )
    res.raise_for_status()
    return res.json()["message"]["content"]


question = "sebutkan semua divisi yang ada dan perannya"
chunks = []
docs = Path("docs")
chunk_size = 300
overlap = 100

separators = ['\n## ', '\n### ', '\n\n', '. ']

text = ''

for file in docs.glob('*.md'):
    text = file.read_text()

def splitting(text, separators):
    if len(text) <= chunk_size or not separators:
        return [text]

    chunks = []

    for part in text.split(separators[0]):
        for piece in splitting(part, separators[1:]):
            if chunks and len(chunks[-1]) + len(piece) <= chunk_size:
                chunks[-1] += separators[0] + piece
            else:
                chunks.append(piece)

    return chunks

chunks = splitting(text, separators)

if not chunks:
    raise RuntimeError("No chunks found in docs/")

docs_vector = embed(chunks)           
query_vector = embed([question])[0] 

top_k = 3
scores = docs_vector @ query_vector #[0.2, 0.5, 0.9, 0.1, etc]
top_idx = np.argsort(scores)[-top_k:]

context = [chunks[i] for i in reversed(top_idx)]

prompt = f"""Answer the question using ONLY the context below.
If the answer isn't in the context, say "I dont know".

Context:
{context}

Question: {question}"""

print(f"\n context:\n{context} \n\n llm=\n{llm(prompt)} \n")