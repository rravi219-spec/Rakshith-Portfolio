"""
Quest Analytics - AI-Powered RAG Assistant for Paper Summarization
=================================================================
This script builds a complete RAG (Retrieval-Augmented Generation) pipeline
using LangChain to read, understand, and summarize research documents.

Tasks:
1. Load documents using LangChain (PDF loader)
2. Apply text splitting techniques
3. Embed documents using Sentence-Transformers (ONNX, all-MiniLM-L6-v2)
4. Create and configure ChromaDB vector database
5. Develop a retriever for document queries
6. Construct a QA Bot using LangChain and LLM
"""

import os
import sys
import textwrap
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# TASK 1: Load Documents Using LangChain
# ============================================================
print("=" * 70)
print("TASK 1: Loading Documents Using LangChain PDF Loader")
print("=" * 70)

from langchain_community.document_loaders import PyPDFLoader

pdf_path = os.path.join(BASE_DIR, "GDPR-Framework.pdf")
loader = PyPDFLoader(pdf_path)
documents = loader.load()

print(f"\nDocument Source: {pdf_path}")
print(f"Total Pages Loaded: {len(documents)}")
print(f"Document Type: {type(documents[0])}")
print(f"\nMetadata of first page: {documents[0].metadata}")
print(f"\nFirst 500 characters of page 1:\n{'-'*50}")
print(documents[0].page_content[:500])
print(f"\n{'='*70}\n")

# --- Save screenshot for Task 1 ---
fig, ax = plt.subplots(figsize=(14, 9))
ax.set_facecolor('#1a1a2e')
fig.patch.set_facecolor('#16213e')
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

ax.text(5, 9.4, 'Task 1: Load Documents Using LangChain - PyPDFLoader',
        fontsize=16, fontweight='bold', color='#e94560', ha='center',
        fontfamily='monospace')

info_lines = [
    f"Document Source: GDPR-Framework.pdf",
    f"Loader: PyPDFLoader (langchain_community)",
    f"Total Pages Loaded: {len(documents)}",
    f"Document Type: {type(documents[0]).__name__}",
    f"Metadata Keys: {list(documents[0].metadata.keys())}",
]
y_pos = 8.5
for line in info_lines:
    ax.text(0.5, y_pos, f"  {line}", fontsize=11, color='#00ff88',
            fontfamily='monospace', va='top')
    y_pos -= 0.55

ax.axhline(y=y_pos + 0.1, xmin=0.03, xmax=0.97, color='#e94560', linewidth=1)
y_pos -= 0.3

ax.text(0.5, y_pos, "  Content Preview (Page 1):", fontsize=12,
        fontweight='bold', color='#ffd700', fontfamily='monospace')
y_pos -= 0.5

preview_text = documents[0].page_content[:600]
wrapped = textwrap.wrap(preview_text, width=90)
for line in wrapped[:12]:
    ax.text(0.5, y_pos, f"  {line}", fontsize=8.5, color='#ffffff',
            fontfamily='monospace', va='top')
    y_pos -= 0.4

ax.axhline(y=y_pos + 0.1, xmin=0.03, xmax=0.97, color='#e94560', linewidth=1)
y_pos -= 0.3
ax.text(0.5, y_pos, "  Page Summary:", fontsize=12, fontweight='bold',
        color='#ffd700', fontfamily='monospace')
y_pos -= 0.45
for i, doc in enumerate(documents[:5]):
    char_count = len(doc.page_content)
    ax.text(0.5, y_pos, f"    Page {i+1}: {char_count:,} characters",
            fontsize=10, color='#87ceeb', fontfamily='monospace')
    y_pos -= 0.38
if len(documents) > 5:
    ax.text(0.5, y_pos, f"    ... and {len(documents)-5} more pages",
            fontsize=10, color='#87ceeb', fontfamily='monospace')

plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, 'pdf_loader.png'),
            dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()
print("Screenshot saved: pdf_loader.png\n")


# ============================================================
# TASK 2: Apply Text Splitting Techniques
# ============================================================
print("=" * 70)
print("TASK 2: Applying Text Splitting Techniques")
print("=" * 70)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    Language,
)

# Method 1: RecursiveCharacterTextSplitter (most common for documents)
recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    separators=["\n\n", "\n", ". ", " ", ""]
)
recursive_chunks = recursive_splitter.split_documents(documents)

# Method 2: CharacterTextSplitter
char_splitter = CharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separator="\n"
)
char_chunks = char_splitter.split_documents(documents)

# Method 3: Code-aware splitter (demonstrating Language support)
code_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=1000,
    chunk_overlap=200
)

print(f"\nOriginal document pages: {len(documents)}")
print(f"\nMethod 1 - RecursiveCharacterTextSplitter:")
print(f"  Chunk size: 1000, Overlap: 200")
print(f"  Total chunks: {len(recursive_chunks)}")
print(f"  Avg chunk length: {sum(len(c.page_content) for c in recursive_chunks)//len(recursive_chunks)} chars")

print(f"\nMethod 2 - CharacterTextSplitter:")
print(f"  Chunk size: 1000, Overlap: 200")
print(f"  Total chunks: {len(char_chunks)}")
print(f"  Avg chunk length: {sum(len(c.page_content) for c in char_chunks)//len(char_chunks)} chars")

print(f"\nMethod 3 - Code-Aware Splitter (RecursiveCharacterTextSplitter.from_language):")
print(f"  Language: Python")
print(f"  Separators: {code_splitter._separators[:5]}")

print(f"\nSample Chunk (Recursive, chunk #1):\n{'-'*50}")
print(recursive_chunks[0].page_content[:400])
print(f"\nSample Chunk (Recursive, chunk #2):\n{'-'*50}")
print(recursive_chunks[1].page_content[:400])
print(f"\n{'='*70}\n")

# --- Save screenshot for Task 2 ---
fig, ax = plt.subplots(figsize=(14, 10))
ax.set_facecolor('#1a1a2e')
fig.patch.set_facecolor('#16213e')
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

ax.text(5, 9.5, 'Task 2: Text Splitting Techniques',
        fontsize=16, fontweight='bold', color='#e94560', ha='center',
        fontfamily='monospace')

y_pos = 8.8
methods = [
    ("RecursiveCharacterTextSplitter", len(recursive_chunks),
     sum(len(c.page_content) for c in recursive_chunks) // len(recursive_chunks),
     '1000', '200', '[\\n\\n, \\n, ". ", " ", ""]'),
    ("CharacterTextSplitter", len(char_chunks),
     sum(len(c.page_content) for c in char_chunks) // len(char_chunks),
     '1000', '200', '"\\n"'),
    ("Code-Aware Splitter (Python)", "N/A (demo)",
     "N/A", '1000', '200', 'Language.PYTHON separators'),
]

for name, chunks, avg_len, csize, overlap, seps in methods:
    ax.text(0.5, y_pos, f"  {name}", fontsize=12, fontweight='bold',
            color='#ffd700', fontfamily='monospace')
    y_pos -= 0.45
    ax.text(0.5, y_pos,
            f"    Chunks: {chunks}  |  Avg Length: {avg_len} chars  |  Size: {csize}  |  Overlap: {overlap}",
            fontsize=9.5, color='#00ff88', fontfamily='monospace')
    y_pos -= 0.35
    ax.text(0.5, y_pos, f"    Separators: {seps}",
            fontsize=9, color='#87ceeb', fontfamily='monospace')
    y_pos -= 0.55

ax.axhline(y=y_pos + 0.2, xmin=0.03, xmax=0.97, color='#e94560', linewidth=1)
y_pos -= 0.3

ax.text(0.5, y_pos, "  Sample Chunk #1 (RecursiveCharacterTextSplitter):",
        fontsize=11, fontweight='bold', color='#ffd700', fontfamily='monospace')
y_pos -= 0.45

sample = recursive_chunks[0].page_content[:350]
wrapped = textwrap.wrap(sample, width=95)
for line in wrapped[:8]:
    ax.text(0.5, y_pos, f"    {line}", fontsize=8, color='#ffffff',
            fontfamily='monospace', va='top')
    y_pos -= 0.35

ax.axhline(y=y_pos + 0.15, xmin=0.03, xmax=0.97, color='#444466', linewidth=0.5)
y_pos -= 0.3

ax.text(0.5, y_pos, "  Sample Chunk #2 (RecursiveCharacterTextSplitter):",
        fontsize=11, fontweight='bold', color='#ffd700', fontfamily='monospace')
y_pos -= 0.45
sample2 = recursive_chunks[1].page_content[:350]
wrapped2 = textwrap.wrap(sample2, width=95)
for line in wrapped2[:6]:
    ax.text(0.5, y_pos, f"    {line}", fontsize=8, color='#ffffff',
            fontfamily='monospace', va='top')
    y_pos -= 0.35

plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, 'code_splitter.png'),
            dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()
print("Screenshot saved: code_splitter.png\n")


# ============================================================
# TASK 3: Embed Documents
# ============================================================
print("=" * 70)
print("TASK 3: Embedding Documents Using Sentence-Transformers (ONNX)")
print("=" * 70)

from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_core.embeddings import Embeddings

# Use ChromaDB's built-in ONNX embedding (all-MiniLM-L6-v2, runs locally)
chroma_ef = DefaultEmbeddingFunction()


class OnnxEmbeddings(Embeddings):
    """LangChain-compatible wrapper around ChromaDB's ONNX embedding function."""

    def __init__(self, ef):
        self._ef = ef

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [emb.tolist() for emb in self._ef(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self._ef([text])[0].tolist()


embedding_model = OnnxEmbeddings(chroma_ef)

# Embed a sample query
sample_query = "What is GDPR compliance?"
query_embedding = embedding_model.embed_query(sample_query)

# Embed sample documents
sample_texts = [
    recursive_chunks[0].page_content,
    recursive_chunks[1].page_content,
    recursive_chunks[2].page_content
]
doc_embeddings = embedding_model.embed_documents(sample_texts)

print(f"\nEmbedding Model: all-MiniLM-L6-v2 (ONNX Runtime)")
print(f"Embedding Dimension: {len(query_embedding)}")
print(f"\nSample Query: '{sample_query}'")
print(f"Query Embedding (first 10 values): {[round(v, 4) for v in query_embedding[:10]]}")
print(f"\nDocument Embeddings Generated: {len(doc_embeddings)}")
print(f"Doc Embedding #1 (first 10 values): {[round(v, 4) for v in doc_embeddings[0][:10]]}")
print(f"Doc Embedding #2 (first 10 values): {[round(v, 4) for v in doc_embeddings[1][:10]]}")

# Compute cosine similarity
def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

sim_q_d1 = cosine_similarity(query_embedding, doc_embeddings[0])
sim_q_d2 = cosine_similarity(query_embedding, doc_embeddings[1])
sim_d1_d2 = cosine_similarity(doc_embeddings[0], doc_embeddings[1])

print(f"\nCosine Similarities:")
print(f"  Query <-> Doc1: {sim_q_d1:.4f}")
print(f"  Query <-> Doc2: {sim_q_d2:.4f}")
print(f"  Doc1  <-> Doc2: {sim_d1_d2:.4f}")
print(f"\n{'='*70}\n")

# --- Save screenshot for Task 3 ---
fig, axes = plt.subplots(1, 2, figsize=(16, 8),
                          gridspec_kw={'width_ratios': [3, 2]})
fig.patch.set_facecolor('#16213e')

ax = axes[0]
ax.set_facecolor('#1a1a2e')
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

ax.text(5, 9.5, 'Task 3: Document Embeddings',
        fontsize=15, fontweight='bold', color='#e94560', ha='center',
        fontfamily='monospace')

y_pos = 8.8
info = [
    ("Model:", "all-MiniLM-L6-v2 (ONNX Runtime)"),
    ("Dimension:", f"{len(query_embedding)}"),
    ("Normalization:", "True"),
    ("Device:", "CPU"),
]
for label, val in info:
    ax.text(0.3, y_pos, f"  {label} {val}", fontsize=11, color='#00ff88',
            fontfamily='monospace')
    y_pos -= 0.5

ax.axhline(y=y_pos + 0.2, xmin=0.03, xmax=0.97, color='#e94560', linewidth=1)
y_pos -= 0.3

ax.text(0.3, y_pos, f"  Query: '{sample_query}'", fontsize=11,
        color='#ffd700', fontfamily='monospace')
y_pos -= 0.5
embed_str = str([round(v, 4) for v in query_embedding[:8]]) + " ..."
ax.text(0.3, y_pos, f"  Embedding: {embed_str}", fontsize=8.5,
        color='#87ceeb', fontfamily='monospace')
y_pos -= 0.6

ax.text(0.3, y_pos, "  Cosine Similarities:", fontsize=12, fontweight='bold',
        color='#ffd700', fontfamily='monospace')
y_pos -= 0.5
sims = [
    ("Query <-> Chunk 1", sim_q_d1),
    ("Query <-> Chunk 2", sim_q_d2),
    ("Chunk 1 <-> Chunk 2", sim_d1_d2),
]
for label, sim in sims:
    color = '#00ff88' if sim > 0.5 else '#ffaa00' if sim > 0.3 else '#ff6666'
    ax.text(0.3, y_pos, f"    {label}: {sim:.4f}", fontsize=11,
            color=color, fontfamily='monospace')
    y_pos -= 0.45

ax.axhline(y=y_pos + 0.15, xmin=0.03, xmax=0.97, color='#444466', linewidth=0.5)
y_pos -= 0.3
ax.text(0.3, y_pos, f"  Documents Embedded: {len(doc_embeddings)} chunks",
        fontsize=11, color='#00ff88', fontfamily='monospace')
y_pos -= 0.45
ax.text(0.3, y_pos, f"  Total chunks to embed: {len(recursive_chunks)}",
        fontsize=11, color='#00ff88', fontfamily='monospace')

ax2 = axes[1]
ax2.set_facecolor('#1a1a2e')
ax2.set_title('Embedding Vector Heatmap (first 50 dims)', color='#e94560',
              fontsize=11, fontweight='bold', fontfamily='monospace')

heatmap_data = np.array([
    query_embedding[:50],
    doc_embeddings[0][:50],
    doc_embeddings[1][:50],
    doc_embeddings[2][:50]
])
im = ax2.imshow(heatmap_data, aspect='auto', cmap='coolwarm', interpolation='nearest')
ax2.set_yticks([0, 1, 2, 3])
ax2.set_yticklabels(['Query', 'Chunk 1', 'Chunk 2', 'Chunk 3'],
                     fontsize=9, color='#ffffff', fontfamily='monospace')
ax2.set_xlabel('Embedding Dimensions', color='#ffffff', fontsize=9,
               fontfamily='monospace')
ax2.tick_params(colors='#ffffff')
plt.colorbar(im, ax=ax2, shrink=0.6)

plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, 'embedding.png'),
            dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()
print("Screenshot saved: embedding.png\n")


# ============================================================
# TASK 4: Create and Configure Vector Database (ChromaDB)
# ============================================================
print("=" * 70)
print("TASK 4: Creating Vector Database with ChromaDB")
print("=" * 70)

from langchain_community.vectorstores import Chroma

persist_directory = os.path.join(BASE_DIR, "chroma_db")

vectordb = Chroma.from_documents(
    documents=recursive_chunks,
    embedding=embedding_model,
    persist_directory=persist_directory,
    collection_name="quest_analytics_papers"
)

collection = vectordb._collection
collection_count = collection.count()

print(f"\nVector Database: ChromaDB")
print(f"Persist Directory: {persist_directory}")
print(f"Collection Name: quest_analytics_papers")
print(f"Total Documents Stored: {collection_count}")
print(f"Embedding Function: all-MiniLM-L6-v2 (ONNX)")
print(f"Embedding Dimension: {len(query_embedding)}")

test_query = "What are the GDPR requirements for data protection?"
similar_docs = vectordb.similarity_search_with_score(test_query, k=3)

print(f"\nTest Similarity Search:")
print(f"  Query: '{test_query}'")
print(f"  Top {len(similar_docs)} results:")
for i, (doc, score) in enumerate(similar_docs):
    print(f"\n  Result {i+1} (distance: {score:.4f}):")
    print(f"    Page: {doc.metadata.get('page', 'N/A')}")
    print(f"    Preview: {doc.page_content[:150]}...")
print(f"\n{'='*70}\n")

# --- Save screenshot for Task 4 ---
fig, ax = plt.subplots(figsize=(14, 10))
ax.set_facecolor('#1a1a2e')
fig.patch.set_facecolor('#16213e')
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

ax.text(5, 9.5, 'Task 4: Vector Database - ChromaDB',
        fontsize=16, fontweight='bold', color='#e94560', ha='center',
        fontfamily='monospace')

y_pos = 8.8
db_info = [
    ("Database:", "ChromaDB (Persistent)"),
    ("Collection:", "quest_analytics_papers"),
    ("Documents Stored:", f"{collection_count}"),
    ("Embedding Model:", "all-MiniLM-L6-v2 (ONNX)"),
    ("Embedding Dim:", f"{len(query_embedding)}"),
    ("Persist Dir:", "chroma_db/"),
]
for label, val in db_info:
    ax.text(0.4, y_pos, f"  {label} {val}", fontsize=11, color='#00ff88',
            fontfamily='monospace')
    y_pos -= 0.48

ax.axhline(y=y_pos + 0.2, xmin=0.03, xmax=0.97, color='#e94560', linewidth=1)
y_pos -= 0.35

ax.text(0.4, y_pos, "  Similarity Search Test", fontsize=12, fontweight='bold',
        color='#ffd700', fontfamily='monospace')
y_pos -= 0.45
ax.text(0.4, y_pos, f"  Query: \"{test_query}\"", fontsize=10,
        color='#ffffff', fontfamily='monospace')
y_pos -= 0.55

for i, (doc, score) in enumerate(similar_docs):
    ax.text(0.4, y_pos, f"  Result {i+1} (distance: {score:.4f}, page: {doc.metadata.get('page', 'N/A')})",
            fontsize=10, fontweight='bold', color='#ffaa00', fontfamily='monospace')
    y_pos -= 0.4
    preview = doc.page_content[:120].replace('\n', ' ')
    wrapped = textwrap.wrap(preview, width=85)
    for line in wrapped[:2]:
        ax.text(0.4, y_pos, f"    {line}", fontsize=8.5, color='#87ceeb',
                fontfamily='monospace')
        y_pos -= 0.32
    y_pos -= 0.15

plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, 'vectordb.png'),
            dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()
print("Screenshot saved: vectordb.png\n")


# ============================================================
# TASK 5: Develop a Retriever
# ============================================================
print("=" * 70)
print("TASK 5: Developing Document Retriever")
print("=" * 70)

retriever_basic = vectordb.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

retriever_mmr = vectordb.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.7}
)

retriever_threshold = vectordb.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"score_threshold": 0.3, "k": 4}
)

test_queries = [
    "What is GDPR and what are its main principles?",
    "How should biometric data be handled under GDPR?",
    "What are the penalties for GDPR non-compliance?",
]

print("\nRetriever Configurations:")
print("  1. Similarity Search (k=4)")
print("  2. MMR - Maximum Marginal Relevance (k=4, fetch_k=10, lambda=0.7)")
print("  3. Similarity Score Threshold (threshold=0.3, k=4)")

print("\nRetriever Test Results:")
for q in test_queries:
    docs = retriever_basic.invoke(q)
    print(f"\n  Query: '{q}'")
    print(f"  Documents Retrieved: {len(docs)}")
    for i, doc in enumerate(docs[:2]):
        print(f"    Doc {i+1} (page {doc.metadata.get('page', 'N/A')}): {doc.page_content[:100]}...")

print("\n  MMR Retriever Test:")
mmr_docs = retriever_mmr.invoke(test_queries[0])
print(f"  Query: '{test_queries[0]}'")
print(f"  Documents Retrieved: {len(mmr_docs)}")
for i, doc in enumerate(mmr_docs[:2]):
    print(f"    Doc {i+1} (page {doc.metadata.get('page', 'N/A')}): {doc.page_content[:100]}...")

print(f"\n{'='*70}\n")

# --- Save screenshot for Task 5 ---
fig, ax = plt.subplots(figsize=(14, 10))
ax.set_facecolor('#1a1a2e')
fig.patch.set_facecolor('#16213e')
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

ax.text(5, 9.5, 'Task 5: Document Retriever',
        fontsize=16, fontweight='bold', color='#e94560', ha='center',
        fontfamily='monospace')

y_pos = 8.8
configs = [
    ("Similarity Search", "k=4", "#00ff88"),
    ("MMR (Max Marginal Relevance)", "k=4, fetch_k=10, lambda=0.7", "#87ceeb"),
    ("Score Threshold", "threshold=0.3, k=4", "#ffaa00"),
]
ax.text(0.3, y_pos, "  Retriever Configurations:", fontsize=12,
        fontweight='bold', color='#ffd700', fontfamily='monospace')
y_pos -= 0.5
for name, params, color in configs:
    ax.text(0.3, y_pos, f"    > {name}: {params}", fontsize=10,
            color=color, fontfamily='monospace')
    y_pos -= 0.42

ax.axhline(y=y_pos + 0.15, xmin=0.03, xmax=0.97, color='#e94560', linewidth=1)
y_pos -= 0.4

ax.text(0.3, y_pos, "  Retrieval Test Results:", fontsize=12,
        fontweight='bold', color='#ffd700', fontfamily='monospace')
y_pos -= 0.5

for q in test_queries:
    docs = retriever_basic.invoke(q)
    q_short = q[:65] + "..." if len(q) > 65 else q
    ax.text(0.3, y_pos, f"  Q: \"{q_short}\"", fontsize=9.5,
            color='#ffffff', fontfamily='monospace')
    y_pos -= 0.38
    ax.text(0.3, y_pos, f"     Retrieved: {len(docs)} docs | Top page: {docs[0].metadata.get('page', 'N/A')}",
            fontsize=9, color='#00ff88', fontfamily='monospace')
    y_pos -= 0.32
    preview = docs[0].page_content[:100].replace('\n', ' ')
    ax.text(0.3, y_pos, f"     Preview: {preview}...",
            fontsize=8, color='#87ceeb', fontfamily='monospace')
    y_pos -= 0.48

ax.axhline(y=y_pos + 0.2, xmin=0.03, xmax=0.97, color='#444466', linewidth=0.5)
y_pos -= 0.35
ax.text(0.3, y_pos, "  MMR vs Similarity:", fontsize=11, fontweight='bold',
        color='#ffd700', fontfamily='monospace')
y_pos -= 0.42
ax.text(0.3, y_pos, "    MMR provides diverse results by balancing relevance & novelty",
        fontsize=9.5, color='#00ff88', fontfamily='monospace')
y_pos -= 0.35
ax.text(0.3, y_pos, "    Similarity returns closest matches by embedding distance",
        fontsize=9.5, color='#87ceeb', fontfamily='monospace')

plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, 'retriever.png'),
            dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()
print("Screenshot saved: retriever.png\n")


# ============================================================
# TASK 6: Construct a QA Bot Using LangChain and LLM
# ============================================================
print("=" * 70)
print("TASK 6: Constructing QA Bot with LangChain")
print("=" * 70)

from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_core.language_models.llms import LLM
from typing import Any, Optional


class ExtractiveSummaryLLM(LLM):
    """
    A lightweight extractive QA/summarization LLM that selects the most
    relevant sentences from the retrieved context to answer questions.

    This demonstrates the LangChain LLM interface. In production, replace
    with OpenAI, Anthropic, HuggingFace, or any hosted LLM endpoint.
    """

    @property
    def _llm_type(self) -> str:
        return "extractive-summary-llm"

    def _call(self, prompt: str, stop: Optional[list[str]] = None,
              run_manager: Any = None, **kwargs) -> str:
        # Extract the question and context from the formatted prompt
        question = ""
        context = ""

        if "Question:" in prompt and "Context:" in prompt:
            parts = prompt.split("Question:")
            context_part = parts[0]
            question = parts[1].split("Answer:")[0].strip() if len(parts) > 1 else ""

            if "Context:" in context_part:
                context = context_part.split("Context:")[1].strip()
        else:
            context = prompt

        # Extractive approach: score sentences by keyword overlap with question
        question_words = set(question.lower().split())
        # Remove common stop words
        stop_words = {'what', 'is', 'the', 'a', 'an', 'are', 'how', 'should',
                      'under', 'for', 'of', 'and', 'in', 'to', 'by', 'with',
                      'do', 'does', 'why', 'it', 'its', 'that', 'this', 'be',
                      'on', 'at', 'from', 'or', 'which', 'was', 'were', 'has',
                      'have', 'been', 'being', 'can', 'could', 'will', 'would'}
        question_keywords = question_words - stop_words

        # Split context into sentences
        sentences = []
        for sent in context.replace('\n', ' ').split('.'):
            sent = sent.strip()
            if len(sent) > 20:
                sentences.append(sent + '.')

        if not sentences:
            return "No relevant information found in the provided context."

        # Score each sentence
        scored = []
        for sent in sentences:
            sent_words = set(sent.lower().split())
            overlap = len(question_keywords & sent_words)
            scored.append((overlap, sent))

        # Sort by relevance and take top sentences
        scored.sort(key=lambda x: x[0], reverse=True)
        top_sentences = [s[1] for s in scored[:3] if s[0] > 0]

        if not top_sentences:
            top_sentences = [scored[0][1]] if scored else ["No relevant information found."]

        answer = " ".join(top_sentences)
        # Truncate if too long
        if len(answer) > 500:
            answer = answer[:497] + "..."

        return answer


# Initialize the extractive LLM
llm = ExtractiveSummaryLLM()
model_name = "ExtractiveSummaryLLM (Custom LangChain LLM)"

print(f"\nLLM: {model_name}")
print("Note: Uses extractive summarization. In production, swap with")
print("      OpenAI GPT-4, Anthropic Claude, or HuggingFace FLAN-T5.")

# Create custom prompt template
prompt_template = """Use the following pieces of context to answer the question.
If you don't know the answer based on the context, say "I don't have enough information to answer this question."

Context:
{context}

Question: {question}

Answer:"""

PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

# Build the RetrievalQA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever_basic,
    return_source_documents=True,
    chain_type_kwargs={"prompt": PROMPT}
)

print(f"\nChain Type: stuff (all retrieved docs stuffed into prompt)")
print(f"Retriever: Similarity Search (k=4)")

# Test the QA Bot with multiple questions
qa_questions = [
    "What is GDPR and why is it important?",
    "What are the key principles of data protection under GDPR?",
    "How should organizations handle biometric data?",
    "What are the penalties for GDPR violations?",
    "What is Privacy by Design?",
]

print(f"\n{'='*50}")
print("QA Bot Test Results")
print(f"{'='*50}")

qa_results = []
for question in qa_questions:
    result = qa_chain.invoke({"query": question})
    answer = result["result"].strip()
    source_pages = [doc.metadata.get('page', 'N/A') for doc in result["source_documents"]]
    qa_results.append((question, answer, source_pages))

    print(f"\nQ: {question}")
    print(f"A: {answer}")
    print(f"Sources: Pages {source_pages}")

print(f"\n{'='*70}")
print("Quest Analytics RAG Assistant - All Tasks Complete!")
print(f"{'='*70}\n")

# --- Save screenshot for Task 6 ---
fig, ax = plt.subplots(figsize=(16, 12))
ax.set_facecolor('#1a1a2e')
fig.patch.set_facecolor('#16213e')
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

ax.text(5, 9.6, 'Task 6: QA Bot - LangChain + LLM',
        fontsize=16, fontweight='bold', color='#e94560', ha='center',
        fontfamily='monospace')

y_pos = 9.1
config_info = [
    f"LLM: ExtractiveSummaryLLM (Custom LangChain LLM)",
    f"Chain: RetrievalQA (stuff)",
    f"Retriever: ChromaDB Similarity Search (k=4)",
    f"Embedding: all-MiniLM-L6-v2 (384 dim, ONNX)",
]
for line in config_info:
    ax.text(0.3, y_pos, f"  {line}", fontsize=10, color='#00ff88',
            fontfamily='monospace')
    y_pos -= 0.38

ax.axhline(y=y_pos + 0.15, xmin=0.03, xmax=0.97, color='#e94560', linewidth=1)
y_pos -= 0.3

ax.text(0.3, y_pos, "  QA Bot Responses:", fontsize=13, fontweight='bold',
        color='#ffd700', fontfamily='monospace')
y_pos -= 0.45

for question, answer, pages in qa_results:
    q_short = question[:70] + "..." if len(question) > 70 else question
    ax.text(0.3, y_pos, f"  Q: {q_short}", fontsize=9.5, fontweight='bold',
            color='#ffffff', fontfamily='monospace')
    y_pos -= 0.35

    a_short = answer[:130] if len(answer) <= 130 else answer[:130] + "..."
    wrapped_a = textwrap.wrap(f"A: {a_short}", width=90)
    for line in wrapped_a[:2]:
        ax.text(0.3, y_pos, f"  {line}", fontsize=9, color='#87ceeb',
                fontfamily='monospace')
        y_pos -= 0.3

    ax.text(0.3, y_pos, f"  Sources: Pages {pages}", fontsize=8,
            color='#666699', fontfamily='monospace')
    y_pos -= 0.42

# Architecture footer
ax.axhline(y=y_pos + 0.15, xmin=0.03, xmax=0.97, color='#e94560', linewidth=1)
y_pos -= 0.35
ax.text(5, y_pos, "Quest Analytics RAG Pipeline: PDF -> Chunks -> Embeddings -> ChromaDB -> Retriever -> LLM -> Answer",
        fontsize=9, color='#e94560', ha='center', fontfamily='monospace',
        fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, 'qabot.png'),
            dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()
print("Screenshot saved: qabot.png")

print("\n" + "=" * 70)
print("ALL SCREENSHOTS SAVED:")
print("  1. pdf_loader.png    - Task 1: Document Loading")
print("  2. code_splitter.png - Task 2: Text Splitting")
print("  3. embedding.png     - Task 3: Document Embeddings")
print("  4. vectordb.png      - Task 4: Vector Database")
print("  5. retriever.png     - Task 5: Document Retriever")
print("  6. qabot.png         - Task 6: QA Bot")
print("=" * 70)
