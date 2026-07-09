"""
RAG Fundamentals — runnable companion to rag-fundamentals.md (Anthropic version).

This file is intentionally IDENTICAL to rag_fundamentals_azure.py for every
embedding / search / chunking step. The ONLY difference is the final
"generate an answer" step, which uses Anthropic's Claude instead of Azure's
chat model. Compare the two files side by side: everything is the same except
Section 4.

WHY EMBEDDINGS STILL USE AZURE HERE:
    Anthropic's Claude is a *generation* model — it does not produce embeddings.
    RAG always has two separate steps: (1) embed text to search it, and (2) ask
    an LLM to write an answer. So we keep the SAME embedding model as the other
    file (Azure's text-embedding-3-small) and only swap who writes the answer.
    Same concepts, one small change.

HOW TO USE:
    1. Make sure your .env has BOTH the Azure keys (for embeddings) and
       ANTHROPIC_API_KEY (for generation). See the block below.
    2. Scroll to the bottom. Uncomment ONE function call.
    3. Run:  python rag_fundamentals_anthropic.py
    4. Read the output, then comment it back and uncomment the next one.

Required .env entries:
    # used for embeddings (steps that turn text into vectors)
    AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
    AZURE_OPENAI_API_KEY=your-key-here
    AZURE_OPENAI_API_VERSION=2024-08-01-preview
    AZURE_OPENAI_EMBED_DEPLOYMENT=text-embedding-3-small
    # used for generation (the step that writes the answer)
    ANTHROPIC_API_KEY=your-key-here
"""

import os
import re

import numpy as np
import anthropic
from dotenv import load_dotenv
from openai import AzureOpenAI

load_dotenv()

# --- Section 0: setup ------------------------------------------------------
# One client for embeddings (Azure OpenAI) and one for generation (Anthropic).
# They do different jobs — don't mix them up.
embed_client = AzureOpenAI(
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview"),
)
EMBED_MODEL = os.environ["AZURE_OPENAI_EMBED_DEPLOYMENT"]

anthropic_client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY from env
CHAT_MODEL = "claude-sonnet-4-6"


def embed(text):
    """Embed one string -> a numpy vector."""
    resp = embed_client.embeddings.create(model=EMBED_MODEL, input=text)
    return np.array(resp.data[0].embedding)


def embed_many(texts):
    """Embed a list of strings in one call -> list of numpy vectors."""
    resp = embed_client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [np.array(d.embedding) for d in resp.data]


def cosine(a, b):
    """Cosine similarity: 1.0 = same direction, 0.0 = perpendicular."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# --- Shared sample data (used by several sections) -------------------------
# A toy "vector store" of one-sentence docs (Section 3).
DOCS = [
    "Annual leave must be requested at least two weeks in advance.",
    "Employees in Germany receive 30 days of paid annual leave per year.",
    "To reset your password, visit the IT self-service portal.",
    "A doctor's note is required for sick leave over three consecutive days.",
    "The cafeteria serves lunch from 12pm to 2pm.",
]

# A small structured policy document (Sections 5 & 6).
POLICY = """# Annual Leave Policy

## United States
US employees receive 15 days of paid time off per year. PTO covers both
vacation and personal days. Carryover is capped at 5 days.

## Germany
German employees receive 30 days of paid annual leave per year. Unused
leave carries over until March 31 of the following year.

## India
India employees receive 20 days of earned leave per year, credited monthly.
Up to 30 days may be carried over and encashed at year end.
"""


# ===========================================================================
# Section 1 — What *is* an embedding?
# ===========================================================================

# Hand-built toy embedding: three meaning axes, just count keywords.
AXES = {
    "leave": {"leave", "vacation", "holiday", "pto"},
    "money": {"salary", "pay", "bonus", "expense"},
    "tech": {"password", "vpn", "laptop", "login"},
}


def toy_embed(text):
    """Crude 3-dimensional embedding by keyword counting."""
    words = re.findall(r"[a-z]+", text.lower())
    return np.array(
        [sum(w in keywords for w in words) for keywords in AXES.values()],
        dtype=float,
    )


def part1_toy_embedding():
    """Section 1: a crude embedding built by hand (text in, vector out)."""
    print(toy_embed("How many vacation days of leave do I get?"))  # [2. 0. 0.]
    print(toy_embed("What is my paid leave allowance?"))           # [1. 0. 0.]
    print(toy_embed("Please reimburse my laptop expense."))        # [0. 1. 1.]
    print(toy_embed("How do I reset my VPN password?"))            # [0. 0. 2.]


def part1_real_embedding():
    """Section 1: what a real embedding model returns."""
    v = embed("I'd like to take Friday off.")
    print("type:", type(v))
    print("dimensions:", len(v))            # text-embedding-3-small -> 1536
    print("first 8 numbers:", v[:8].round(4))
    print("vector length (norm):", round(float(np.linalg.norm(v)), 4))


# ===========================================================================
# Section 2 — Comparing meaning: cosine similarity
# ===========================================================================

def part2_cosine_similarity():
    """Section 2: cosine on the toy vectors, then on real embeddings."""
    # Hand-built vectors give a perfectly clean result.
    a = toy_embed("How many vacation days of leave do I get?")  # [2, 0, 0]
    b = toy_embed("What is my paid leave allowance?")           # [1, 0, 0]
    c = toy_embed("How do I reset my VPN password?")            # [0, 0, 2]
    print("related (toy):  ", round(cosine(a, b), 3))   # 1.0  -> same direction
    print("unrelated (toy):", round(cosine(a, c), 3))   # 0.0  -> perpendicular

    # A real model: matches meaning, not spelling. Numbers sit in a narrow band.
    base = embed("How many vacation days do I get?")
    related = embed("What is my paid leave allowance?")
    unrelated = embed("How do I reset my VPN password?")
    print("related:  ", round(cosine(base, related), 3))
    print("unrelated:", round(cosine(base, unrelated), 3))


# ===========================================================================
# Section 3 — Searching by meaning: index time vs query time
# ===========================================================================

def part3_semantic_search():
    """Section 3: embed all docs once (index), then rank by similarity (query)."""
    # --- index time: embed all documents once ---
    doc_vecs = embed_many(DOCS)

    # --- query time: embed the question, rank by similarity ---
    def search(query, k=3):
        qv = embed(query)
        scored = [(cosine(qv, dv), d) for d, dv in zip(DOCS, doc_vecs)]
        scored.sort(reverse=True)         # highest similarity first
        return scored[:k]

    for score, d in search("How much holiday do I get in Germany?"):
        print(round(score, 3), "|", d)

    # Why not just keyword search? "holiday" never literally appears.
    print("keyword 'holiday':", [d for d in DOCS if "holiday" in d.lower()])


# ===========================================================================
# Section 4 — From search to RAG: closing the loop
#   *** This is the ONLY section that differs from the Azure file. ***
#   The retrieval is identical; only the LLM that writes the answer changes.
# ===========================================================================

def part4_rag():
    """Section 4: retrieve top-k, stuff into the prompt, generate a grounded answer."""
    doc_vecs = embed_many(DOCS)

    def search(query, k=3):
        qv = embed(query)
        scored = [(cosine(qv, dv), d) for d, dv in zip(DOCS, doc_vecs)]
        scored.sort(reverse=True)
        return scored[:k]

    def answer(query, k=3):
        hits = search(query, k)
        context = "\n".join(f"- {d}" for _, d in hits)
        prompt = (
            "Answer the question using ONLY the context below. "
            "If the context does not contain the answer, say you don't know.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}"
        )
        # Anthropic's Messages API: same idea as Azure chat, different method name.
        resp = anthropic_client.messages.create(
            model=CHAT_MODEL,
            max_tokens=1024,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text

    def answer_no_context(query):
        resp = anthropic_client.messages.create(
            model=CHAT_MODEL,
            max_tokens=1024,
            temperature=0,
            messages=[{"role": "user", "content": query}],
        )
        return resp.content[0].text

    print("--- grounded (RAG) ---")
    print(answer("How much holiday do I get in Germany?"))

    print("\n--- no context: watch it fall back to generic / wrong knowledge ---")
    print(answer_no_context("How much annual leave do I get at Acme Corp in Germany?"))

    print("\n--- answer not in the docs: it should say it doesn't know ---")
    print(answer("What is the parental leave policy?"))


# ===========================================================================
# Section 5 — Chunking: the decision that makes or breaks retrieval
# ===========================================================================

def chunk_fixed(text, size=180):
    """Strategy A: cut every N characters, ignoring structure."""
    return [text[i:i + size] for i in range(0, len(text), size)]


def chunk_by_section(text):
    """Strategy B: split *before* each '## ' heading -> one chunk per section."""
    parts = re.split(r"\n(?=## )", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_with_metadata(text):
    """Capture structured facts about each chunk (here: the country)."""
    out = []
    for c in chunk_by_section(text):
        m = re.match(r"##\s+(.+)", c)
        country = m.group(1).strip() if m else "General"
        out.append({"text": c, "country": country})
    return out


def part5_chunking():
    """Section 5: compare naive fixed-size vs structure-aware chunking."""
    print("=== Strategy A: fixed-size chunks (cuts land mid-section) ===")
    for i, c in enumerate(chunk_fixed(POLICY)):
        print(f"--- chunk {i} ---\n{c!r}\n")

    print("=== Strategy B: by-section chunks (each is self-contained) ===")
    for c in chunk_by_section(POLICY):
        print(f"--- chunk ---\n{c}\n")

    print("=== Same query, both strategies ===")

    def make_search(chunks):
        vecs = embed_many(chunks)

        def _search(query, k=1):
            qv = embed(query)
            scored = sorted(
                ((cosine(qv, v), c) for c, v in zip(chunks, vecs)),
                reverse=True,
            )
            return scored[:k]
        return _search

    q = "How many vacation days do employees in Germany get?"

    print("FIXED-SIZE top hit:")
    for s, c in make_search(chunk_fixed(POLICY))(q):
        print(round(s, 3), "|", c.replace("\n", " "))

    print("\nBY-SECTION top hit:")
    for s, c in make_search(chunk_by_section(POLICY))(q):
        print(round(s, 3), "|", c.replace("\n", " "))

    print("\n=== Metadata captured per chunk ===")
    for ch in chunk_with_metadata(POLICY):
        print(f"[{ch['country']}] {ch['text'][:45]}...")


# ===========================================================================
# Section 6 — Improving retrieval quality: the levers
# ===========================================================================

def part6_retrieval_levers():
    """Section 6: metadata filtering, and always inspecting what was retrieved."""
    # Lever 2: metadata filtering — filter first, then rank.
    records = chunk_with_metadata(POLICY)
    for r in records:
        r["vec"] = embed(r["text"])

    def search_filtered(query, country=None, k=2):
        qv = embed(query)
        pool = [r for r in records if country is None or r["country"] == country]
        scored = sorted(
            ((cosine(qv, r["vec"]), r["text"]) for r in pool),
            reverse=True,
        )
        return scored[:k]

    print("=== Filtered to Germany only ===")
    for s, t in search_filtered("How many days off?", country="Germany"):
        print(round(s, 3), "|", t.replace("\n", " "))

    # Lever 5: always inspect the retrieved chunks before blaming the model.
    doc_vecs = embed_many(DOCS)

    def search(query, k=3):
        qv = embed(query)
        scored = [(cosine(qv, dv), d) for d, dv in zip(DOCS, doc_vecs)]
        scored.sort(reverse=True)
        return scored[:k]

    print("\n=== Inspecting retrieved chunks (debug) ===")
    for score, d in search("How much holiday do I get in Germany?", k=3):
        print(f"  {round(score, 3)}  {d[:70]}")


# ===========================================================================
# Run a section: uncomment ONE, run the file, read the output, repeat.
# ===========================================================================
if __name__ == "__main__":
    #part1_toy_embedding()
    #part1_real_embedding()
    part2_cosine_similarity()
    #part3_semantic_search()
    #part4_rag()
    #part5_chunking()
    #part6_retrieval_levers()
    pass
