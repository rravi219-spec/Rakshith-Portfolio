"""
Quest Analytics - Enhanced AI-Powered RAG Assistant
====================================================
Features:
1. Web Interface (Gradio)
2. Multi-document support (PDF, DOCX, TXT, HTML)
3. Chat history/memory
4. Document summarization
5. Citation formatting
6. Hybrid search (BM25 + semantic)
7. Query expansion
8. Evaluation metrics
"""

import os
import re
import json
import hashlib
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np

# LangChain imports
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    BSHTMLLoader,
    Docx2txtLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.llms import LLM
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA

# ChromaDB for embeddings
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

# BM25 for hybrid search
from rank_bm25 import BM25Okapi

# NLTK for text processing
import nltk
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)


# =============================================================================
# CONFIGURATION
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_PERSIST_DIR = os.path.join(BASE_DIR, "chroma_db_enhanced")
SUPPORTED_EXTENSIONS = {'.pdf', '.txt', '.html', '.htm', '.docx', '.doc'}


# =============================================================================
# ONNX EMBEDDINGS (LangChain Compatible)
# =============================================================================
class OnnxEmbeddings(Embeddings):
    """LangChain-compatible wrapper around ChromaDB's ONNX embedding function."""

    def __init__(self):
        self._ef = DefaultEmbeddingFunction()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [emb.tolist() for emb in self._ef(texts)]

    def embed_query(self, text: str) -> List[float]:
        return self._ef([text])[0].tolist()


# =============================================================================
# EXTRACTIVE LLM (Custom LangChain LLM)
# =============================================================================
class ExtractiveSummaryLLM(LLM):
    """
    Extractive QA/summarization LLM using keyword-based sentence selection.
    In production, replace with OpenAI, Anthropic Claude, or HuggingFace models.
    """

    @property
    def _llm_type(self) -> str:
        return "extractive-summary-llm"

    def _call(self, prompt: str, stop: Optional[List[str]] = None,
              run_manager: Any = None, **kwargs) -> str:
        question, context = "", ""

        if "Question:" in prompt and "Context:" in prompt:
            parts = prompt.split("Question:")
            context_part = parts[0]
            question = parts[1].split("Answer:")[0].strip() if len(parts) > 1 else ""
            if "Context:" in context_part:
                context = context_part.split("Context:")[1].strip()
        else:
            context = prompt

        # Extract keywords from question
        stop_words = {'what', 'is', 'the', 'a', 'an', 'are', 'how', 'should',
                      'under', 'for', 'of', 'and', 'in', 'to', 'by', 'with',
                      'do', 'does', 'why', 'it', 'its', 'that', 'this', 'be',
                      'on', 'at', 'from', 'or', 'which', 'was', 'were', 'has',
                      'have', 'been', 'being', 'can', 'could', 'will', 'would',
                      'about', 'tell', 'me', 'please', 'explain', 'describe'}
        question_keywords = set(question.lower().split()) - stop_words

        # Split context into sentences
        sentences = []
        for sent in context.replace('\n', ' ').split('.'):
            sent = sent.strip()
            if len(sent) > 20:
                sentences.append(sent + '.')

        if not sentences:
            return "No relevant information found in the provided context."

        # Score sentences by keyword overlap
        scored = []
        for sent in sentences:
            sent_words = set(sent.lower().split())
            overlap = len(question_keywords & sent_words)
            scored.append((overlap, sent))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_sentences = [s[1] for s in scored[:4] if s[0] > 0]

        if not top_sentences:
            top_sentences = [scored[0][1]] if scored else ["No relevant information found."]

        answer = " ".join(top_sentences)
        return answer[:600] if len(answer) > 600 else answer


# =============================================================================
# CHAT MEMORY
# =============================================================================
@dataclass
class ChatMessage:
    role: str  # "user" or "assistant"
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    sources: List[Dict] = field(default_factory=list)


class ChatMemory:
    """Manages conversation history with configurable window size."""

    def __init__(self, max_history: int = 10):
        self.messages: List[ChatMessage] = []
        self.max_history = max_history

    def add_message(self, role: str, content: str, sources: List[Dict] = None):
        msg = ChatMessage(role=role, content=content, sources=sources or [])
        self.messages.append(msg)
        # Trim to max history
        if len(self.messages) > self.max_history * 2:
            self.messages = self.messages[-self.max_history * 2:]

    def get_context_string(self) -> str:
        """Returns formatted conversation history for context."""
        if not self.messages:
            return ""

        context_parts = ["Previous conversation:"]
        for msg in self.messages[-6:]:  # Last 3 exchanges
            prefix = "User" if msg.role == "user" else "Assistant"
            context_parts.append(f"{prefix}: {msg.content[:200]}")

        return "\n".join(context_parts)

    def clear(self):
        self.messages = []

    def to_gradio_format(self) -> List[Tuple[str, str]]:
        """Convert to Gradio chatbot format."""
        result = []
        user_msg = None
        for msg in self.messages:
            if msg.role == "user":
                user_msg = msg.content
            elif msg.role == "assistant" and user_msg is not None:
                result.append((user_msg, msg.content))
                user_msg = None
        return result


# =============================================================================
# MULTI-DOCUMENT LOADER
# =============================================================================
class MultiDocumentLoader:
    """Loads documents from multiple file types."""

    LOADERS = {
        '.pdf': PyPDFLoader,
        '.txt': TextLoader,
        '.html': BSHTMLLoader,
        '.htm': BSHTMLLoader,
        '.docx': Docx2txtLoader,
        '.doc': Docx2txtLoader,
    }

    def __init__(self):
        self.loaded_files: Dict[str, List[Document]] = {}

    def load_file(self, file_path: str) -> Tuple[List[Document], str]:
        """Load a single file and return documents with status message."""
        ext = os.path.splitext(file_path)[1].lower()

        if ext not in self.LOADERS:
            return [], f"Unsupported file type: {ext}"

        try:
            loader_class = self.LOADERS[ext]
            loader = loader_class(file_path)
            documents = loader.load()

            # Add source metadata
            file_name = os.path.basename(file_path)
            for doc in documents:
                doc.metadata['source_file'] = file_name
                doc.metadata['file_type'] = ext

            self.loaded_files[file_path] = documents
            return documents, f"Loaded {len(documents)} pages from {file_name}"

        except Exception as e:
            return [], f"Error loading {file_path}: {str(e)}"

    def load_multiple(self, file_paths: List[str]) -> Tuple[List[Document], List[str]]:
        """Load multiple files."""
        all_docs = []
        messages = []

        for path in file_paths:
            docs, msg = self.load_file(path)
            all_docs.extend(docs)
            messages.append(msg)

        return all_docs, messages

    def get_loaded_summary(self) -> str:
        """Get summary of loaded documents."""
        if not self.loaded_files:
            return "No documents loaded."

        summary = ["Loaded Documents:"]
        for path, docs in self.loaded_files.items():
            name = os.path.basename(path)
            summary.append(f"  - {name}: {len(docs)} pages")

        return "\n".join(summary)


# =============================================================================
# HYBRID SEARCH (BM25 + Semantic)
# =============================================================================
class HybridRetriever:
    """Combines BM25 keyword search with semantic vector search."""

    def __init__(self, vectorstore: Chroma, documents: List[Document],
                 bm25_weight: float = 0.3, semantic_weight: float = 0.7):
        self.vectorstore = vectorstore
        self.documents = documents
        self.bm25_weight = bm25_weight
        self.semantic_weight = semantic_weight

        # Build BM25 index
        tokenized_docs = [self._tokenize(doc.page_content) for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)
        self.doc_map = {i: doc for i, doc in enumerate(documents)}

    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization."""
        return text.lower().split()

    def retrieve(self, query: str, k: int = 4) -> List[Document]:
        """Hybrid retrieval combining BM25 and semantic search."""
        # BM25 scores
        tokenized_query = self._tokenize(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)

        # Normalize BM25 scores
        max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1
        bm25_scores_norm = [s / max_bm25 for s in bm25_scores]

        # Semantic search
        semantic_results = self.vectorstore.similarity_search_with_score(query, k=k*2)

        # Create score map for semantic results
        semantic_scores = {}
        for doc, score in semantic_results:
            # Find matching document by content
            for i, orig_doc in enumerate(self.documents):
                if orig_doc.page_content[:100] == doc.page_content[:100]:
                    # Convert distance to similarity (lower distance = higher similarity)
                    semantic_scores[i] = 1 - min(score, 1)
                    break

        # Combine scores
        combined_scores = []
        for i in range(len(self.documents)):
            bm25_score = bm25_scores_norm[i] * self.bm25_weight
            semantic_score = semantic_scores.get(i, 0) * self.semantic_weight
            combined_scores.append((i, bm25_score + semantic_score))

        # Sort by combined score
        combined_scores.sort(key=lambda x: x[1], reverse=True)

        # Return top k documents
        return [self.doc_map[idx] for idx, _ in combined_scores[:k]]


# =============================================================================
# QUERY EXPANSION
# =============================================================================
class QueryExpander:
    """Expands queries with synonyms and related terms."""

    EXPANSION_RULES = {
        'gdpr': ['general data protection regulation', 'data protection', 'privacy regulation'],
        'data': ['information', 'personal data', 'records'],
        'privacy': ['confidentiality', 'data protection', 'personal information'],
        'compliance': ['adherence', 'conformity', 'regulatory requirements'],
        'biometric': ['fingerprint', 'facial recognition', 'biological data'],
        'consent': ['permission', 'agreement', 'authorization'],
        'breach': ['violation', 'incident', 'data leak'],
        'penalty': ['fine', 'sanction', 'punishment'],
        'rights': ['entitlements', 'privileges', 'data subject rights'],
        'processing': ['handling', 'using', 'collecting'],
    }

    def expand(self, query: str) -> str:
        """Expand query with related terms."""
        query_lower = query.lower()
        expansions = []

        for term, synonyms in self.EXPANSION_RULES.items():
            if term in query_lower:
                expansions.extend(synonyms[:2])  # Add top 2 synonyms

        if expansions:
            expanded = f"{query} (related: {', '.join(set(expansions))})"
            return expanded

        return query

    def get_expanded_terms(self, query: str) -> List[str]:
        """Get list of expanded terms for display."""
        query_lower = query.lower()
        terms = [query]

        for term, synonyms in self.EXPANSION_RULES.items():
            if term in query_lower:
                terms.extend(synonyms[:2])

        return list(set(terms))


# =============================================================================
# CITATION FORMATTER
# =============================================================================
class CitationFormatter:
    """Formats citations with source attribution."""

    @staticmethod
    def format_citation(doc: Document, index: int) -> str:
        """Format a single citation."""
        source = doc.metadata.get('source_file', doc.metadata.get('source', 'Unknown'))
        page = doc.metadata.get('page', 'N/A')

        if isinstance(page, int):
            page = page + 1  # Convert 0-indexed to 1-indexed

        return f"[{index}] {source}, Page {page}"

    @staticmethod
    def format_answer_with_citations(answer: str, source_docs: List[Document]) -> str:
        """Format answer with inline citations and reference list."""
        # Build citation list
        citations = []
        for i, doc in enumerate(source_docs, 1):
            citation = CitationFormatter.format_citation(doc, i)
            citations.append(citation)

        # Add citation references to answer
        formatted_answer = answer

        # Add references section
        if citations:
            formatted_answer += "\n\n**Sources:**\n"
            for citation in citations:
                formatted_answer += f"- {citation}\n"

        return formatted_answer

    @staticmethod
    def extract_quote(doc: Document, query: str, max_length: int = 150) -> str:
        """Extract a relevant quote from the document."""
        content = doc.page_content
        query_words = set(query.lower().split())

        sentences = content.split('.')
        best_sentence = ""
        best_score = 0

        for sent in sentences:
            sent = sent.strip()
            if len(sent) < 20:
                continue
            sent_words = set(sent.lower().split())
            score = len(query_words & sent_words)
            if score > best_score:
                best_score = score
                best_sentence = sent

        if best_sentence:
            if len(best_sentence) > max_length:
                best_sentence = best_sentence[:max_length] + "..."
            return f'"{best_sentence}"'

        return ""


# =============================================================================
# DOCUMENT SUMMARIZER
# =============================================================================
class DocumentSummarizer:
    """Generates summaries of documents."""

    def __init__(self, llm: LLM):
        self.llm = llm

    def summarize_document(self, documents: List[Document], max_chunks: int = 5) -> str:
        """Generate a summary of the document."""
        if not documents:
            return "No documents to summarize."

        # Take representative chunks
        if len(documents) > max_chunks:
            # Sample from beginning, middle, and end
            indices = [0, len(documents)//4, len(documents)//2,
                      3*len(documents)//4, len(documents)-1]
            selected = [documents[i] for i in indices if i < len(documents)]
        else:
            selected = documents

        # Combine content
        combined_content = "\n\n".join([doc.page_content[:500] for doc in selected])

        # Create summary prompt
        prompt = f"""Summarize the following document content in 3-4 sentences:

{combined_content[:2000]}

Summary:"""

        summary = self.llm._call(prompt)
        return summary

    def get_key_topics(self, documents: List[Document]) -> List[str]:
        """Extract key topics from documents."""
        # Simple keyword extraction
        all_text = " ".join([doc.page_content for doc in documents[:10]])
        words = all_text.lower().split()

        # Count word frequencies (excluding common words)
        stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                      'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
                      'would', 'could', 'should', 'may', 'might', 'must', 'shall',
                      'can', 'need', 'dare', 'ought', 'used', 'to', 'of', 'in',
                      'for', 'on', 'with', 'at', 'by', 'from', 'as', 'into',
                      'through', 'during', 'before', 'after', 'above', 'below',
                      'between', 'under', 'again', 'further', 'then', 'once',
                      'and', 'but', 'or', 'nor', 'so', 'yet', 'both', 'either',
                      'neither', 'not', 'only', 'own', 'same', 'than', 'too',
                      'very', 'just', 'also', 'now', 'here', 'there', 'when',
                      'where', 'why', 'how', 'all', 'each', 'every', 'both',
                      'few', 'more', 'most', 'other', 'some', 'such', 'no',
                      'any', 'this', 'that', 'these', 'those', 'it', 'its'}

        word_counts = {}
        for word in words:
            word = re.sub(r'[^a-z]', '', word)
            if len(word) > 3 and word not in stop_words:
                word_counts[word] = word_counts.get(word, 0) + 1

        # Get top topics
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        return [word for word, count in sorted_words[:10]]


# =============================================================================
# EVALUATION METRICS
# =============================================================================
class RAGEvaluator:
    """Evaluates RAG system performance."""

    def __init__(self):
        self.queries_processed = 0
        self.total_retrieval_score = 0
        self.total_answer_length = 0
        self.response_times = []

    def evaluate_retrieval(self, query: str, retrieved_docs: List[Document]) -> Dict:
        """Evaluate retrieval quality."""
        if not retrieved_docs:
            return {"relevance_score": 0, "coverage": 0, "diversity": 0}

        query_words = set(query.lower().split())

        # Relevance: keyword overlap
        relevance_scores = []
        for doc in retrieved_docs:
            doc_words = set(doc.page_content.lower().split())
            overlap = len(query_words & doc_words)
            relevance_scores.append(overlap / max(len(query_words), 1))

        avg_relevance = sum(relevance_scores) / len(relevance_scores)

        # Coverage: unique content
        all_words = set()
        for doc in retrieved_docs:
            all_words.update(doc.page_content.lower().split())
        coverage = len(all_words) / 1000  # Normalize

        # Diversity: unique sources
        sources = set(doc.metadata.get('page', 0) for doc in retrieved_docs)
        diversity = len(sources) / len(retrieved_docs)

        return {
            "relevance_score": round(avg_relevance, 3),
            "coverage": round(min(coverage, 1), 3),
            "diversity": round(diversity, 3)
        }

    def evaluate_answer(self, query: str, answer: str, source_docs: List[Document]) -> Dict:
        """Evaluate answer quality."""
        # Faithfulness: answer words present in sources
        answer_words = set(answer.lower().split())
        source_words = set()
        for doc in source_docs:
            source_words.update(doc.page_content.lower().split())

        if answer_words:
            faithfulness = len(answer_words & source_words) / len(answer_words)
        else:
            faithfulness = 0

        # Answer relevance: overlap with query
        query_words = set(query.lower().split())
        if answer_words:
            answer_relevance = len(answer_words & query_words) / len(query_words) if query_words else 0
        else:
            answer_relevance = 0

        # Completeness: answer length relative to context
        completeness = min(len(answer) / 200, 1)  # Normalize to 200 chars

        return {
            "faithfulness": round(faithfulness, 3),
            "answer_relevance": round(min(answer_relevance * 2, 1), 3),
            "completeness": round(completeness, 3)
        }

    def get_overall_metrics(self, retrieval_metrics: Dict, answer_metrics: Dict) -> Dict:
        """Calculate overall quality score."""
        retrieval_score = (
            retrieval_metrics["relevance_score"] * 0.4 +
            retrieval_metrics["coverage"] * 0.3 +
            retrieval_metrics["diversity"] * 0.3
        )

        answer_score = (
            answer_metrics["faithfulness"] * 0.4 +
            answer_metrics["answer_relevance"] * 0.3 +
            answer_metrics["completeness"] * 0.3
        )

        overall = (retrieval_score + answer_score) / 2

        return {
            "retrieval_quality": round(retrieval_score, 3),
            "answer_quality": round(answer_score, 3),
            "overall_score": round(overall, 3)
        }

    def format_metrics_display(self, retrieval_metrics: Dict, answer_metrics: Dict,
                               overall_metrics: Dict) -> str:
        """Format metrics for display."""
        return f"""
**Evaluation Metrics:**

*Retrieval Quality:*
- Relevance: {retrieval_metrics['relevance_score']:.1%}
- Coverage: {retrieval_metrics['coverage']:.1%}
- Diversity: {retrieval_metrics['diversity']:.1%}

*Answer Quality:*
- Faithfulness: {answer_metrics['faithfulness']:.1%}
- Relevance: {answer_metrics['answer_relevance']:.1%}
- Completeness: {answer_metrics['completeness']:.1%}

*Overall Score: {overall_metrics['overall_score']:.1%}*
"""


# =============================================================================
# ENHANCED RAG ASSISTANT
# =============================================================================
class EnhancedRAGAssistant:
    """Main RAG assistant with all enhanced features."""

    def __init__(self):
        self.embedding_model = OnnxEmbeddings()
        self.llm = ExtractiveSummaryLLM()
        self.document_loader = MultiDocumentLoader()
        self.query_expander = QueryExpander()
        self.citation_formatter = CitationFormatter()
        self.summarizer = DocumentSummarizer(self.llm)
        self.evaluator = RAGEvaluator()
        self.chat_memory = ChatMemory(max_history=10)

        self.vectorstore = None
        self.hybrid_retriever = None
        self.documents = []
        self.chunks = []

        # Text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def load_documents(self, file_paths: List[str]) -> str:
        """Load and index documents."""
        # Load documents
        documents, messages = self.document_loader.load_multiple(file_paths)

        if not documents:
            return "\n".join(messages) + "\nNo documents were loaded."

        self.documents = documents

        # Split into chunks
        self.chunks = self.text_splitter.split_documents(documents)

        # Create vector store
        self.vectorstore = Chroma.from_documents(
            documents=self.chunks,
            embedding=self.embedding_model,
            persist_directory=CHROMA_PERSIST_DIR,
            collection_name="enhanced_rag_collection"
        )

        # Create hybrid retriever
        self.hybrid_retriever = HybridRetriever(
            vectorstore=self.vectorstore,
            documents=self.chunks,
            bm25_weight=0.3,
            semantic_weight=0.7
        )

        status = "\n".join(messages)
        status += f"\n\nTotal chunks created: {len(self.chunks)}"
        status += f"\nVector store ready with {self.vectorstore._collection.count()} embeddings"

        return status

    def query(self, question: str, use_hybrid: bool = True,
              expand_query: bool = True, show_metrics: bool = True) -> Tuple[str, str]:
        """Process a query and return answer with citations."""
        if not self.vectorstore:
            return "Please load documents first.", ""

        # Query expansion
        expanded_query = question
        expansion_info = ""
        if expand_query:
            expanded_query = self.query_expander.expand(question)
            terms = self.query_expander.get_expanded_terms(question)
            if len(terms) > 1:
                expansion_info = f"*Query expanded with: {', '.join(terms[1:])}*\n\n"

        # Add conversation context
        chat_context = self.chat_memory.get_context_string()
        if chat_context:
            expanded_query = f"{chat_context}\n\nCurrent question: {expanded_query}"

        # Retrieve documents
        if use_hybrid and self.hybrid_retriever:
            retrieved_docs = self.hybrid_retriever.retrieve(expanded_query, k=4)
        else:
            retrieved_docs = self.vectorstore.similarity_search(expanded_query, k=4)

        # Build context
        context = "\n\n".join([doc.page_content for doc in retrieved_docs])

        # Create prompt
        prompt = f"""Use the following pieces of context to answer the question.
If you don't know the answer based on the context, say "I don't have enough information."

Context:
{context}

Question: {question}

Answer:"""

        # Get answer
        answer = self.llm._call(prompt)

        # Format with citations
        formatted_answer = expansion_info + self.citation_formatter.format_answer_with_citations(
            answer, retrieved_docs
        )

        # Add quotes from sources
        quotes = []
        for i, doc in enumerate(retrieved_docs[:2], 1):
            quote = self.citation_formatter.extract_quote(doc, question)
            if quote:
                quotes.append(f"[{i}] {quote}")

        if quotes:
            formatted_answer += "\n\n**Key Quotes:**\n" + "\n".join(quotes)

        # Evaluate
        metrics_display = ""
        if show_metrics:
            retrieval_metrics = self.evaluator.evaluate_retrieval(question, retrieved_docs)
            answer_metrics = self.evaluator.evaluate_answer(question, answer, retrieved_docs)
            overall_metrics = self.evaluator.get_overall_metrics(retrieval_metrics, answer_metrics)
            metrics_display = self.evaluator.format_metrics_display(
                retrieval_metrics, answer_metrics, overall_metrics
            )

        # Update chat memory
        sources = [{"file": doc.metadata.get('source_file', 'Unknown'),
                    "page": doc.metadata.get('page', 'N/A')} for doc in retrieved_docs]
        self.chat_memory.add_message("user", question)
        self.chat_memory.add_message("assistant", answer, sources)

        return formatted_answer, metrics_display

    def summarize_loaded_documents(self) -> str:
        """Generate summary of loaded documents."""
        if not self.documents:
            return "No documents loaded to summarize."

        summary = self.summarizer.summarize_document(self.documents)
        topics = self.summarizer.get_key_topics(self.documents)

        result = f"**Document Summary:**\n{summary}\n\n"
        result += f"**Key Topics:** {', '.join(topics)}"

        return result

    def get_chat_history(self) -> List[Tuple[str, str]]:
        """Get chat history in Gradio format."""
        return self.chat_memory.to_gradio_format()

    def clear_chat(self):
        """Clear chat history."""
        self.chat_memory.clear()


# =============================================================================
# GRADIO WEB INTERFACE
# =============================================================================
def create_gradio_interface():
    """Create the Gradio web interface."""
    import gradio as gr

    # Initialize assistant
    assistant = EnhancedRAGAssistant()

    # Load default document if exists
    default_pdf = os.path.join(BASE_DIR, "GDPR-Framework.pdf")
    if os.path.exists(default_pdf):
        assistant.load_documents([default_pdf])

    def upload_files(files):
        """Handle file uploads."""
        if not files:
            return "No files uploaded.", assistant.get_chat_history()

        file_paths = [f.name for f in files]
        status = assistant.load_documents(file_paths)
        return status, assistant.get_chat_history()

    def chat(message, history, use_hybrid, expand_query, show_metrics):
        """Handle chat messages."""
        if not message.strip():
            return "", history, ""

        answer, metrics = assistant.query(
            message,
            use_hybrid=use_hybrid,
            expand_query=expand_query,
            show_metrics=show_metrics
        )

        history.append((message, answer))
        return "", history, metrics

    def summarize():
        """Generate document summary."""
        return assistant.summarize_loaded_documents()

    def clear():
        """Clear chat history."""
        assistant.clear_chat()
        return [], ""

    def get_doc_info():
        """Get loaded document info."""
        return assistant.document_loader.get_loaded_summary()

    # Build interface
    with gr.Blocks(title="Quest Analytics RAG Assistant", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # Quest Analytics - Enhanced RAG Assistant

        **Features:** Multi-document support | Chat memory | Hybrid search | Query expansion |
        Citation formatting | Document summarization | Evaluation metrics
        """)

        with gr.Row():
            with gr.Column(scale=2):
                # Chat interface
                chatbot = gr.Chatbot(
                    label="Chat",
                    height=400,
                    show_copy_button=True
                )

                with gr.Row():
                    msg = gr.Textbox(
                        label="Your Question",
                        placeholder="Ask a question about your documents...",
                        scale=4
                    )
                    submit_btn = gr.Button("Send", variant="primary", scale=1)

                with gr.Row():
                    clear_btn = gr.Button("Clear Chat")
                    summarize_btn = gr.Button("Summarize Documents")

            with gr.Column(scale=1):
                # Settings and info
                gr.Markdown("### Settings")

                use_hybrid = gr.Checkbox(
                    label="Hybrid Search (BM25 + Semantic)",
                    value=True
                )
                expand_query = gr.Checkbox(
                    label="Query Expansion",
                    value=True
                )
                show_metrics = gr.Checkbox(
                    label="Show Evaluation Metrics",
                    value=True
                )

                gr.Markdown("### Document Upload")
                file_upload = gr.File(
                    label="Upload Documents",
                    file_count="multiple",
                    file_types=[".pdf", ".txt", ".html", ".docx"]
                )
                upload_status = gr.Textbox(
                    label="Upload Status",
                    lines=3,
                    interactive=False
                )

                gr.Markdown("### Evaluation Metrics")
                metrics_display = gr.Markdown("")

        with gr.Row():
            summary_output = gr.Markdown(label="Document Summary")

        # Event handlers
        submit_btn.click(
            chat,
            inputs=[msg, chatbot, use_hybrid, expand_query, show_metrics],
            outputs=[msg, chatbot, metrics_display]
        )

        msg.submit(
            chat,
            inputs=[msg, chatbot, use_hybrid, expand_query, show_metrics],
            outputs=[msg, chatbot, metrics_display]
        )

        file_upload.change(
            upload_files,
            inputs=[file_upload],
            outputs=[upload_status, chatbot]
        )

        clear_btn.click(
            clear,
            outputs=[chatbot, metrics_display]
        )

        summarize_btn.click(
            summarize,
            outputs=[summary_output]
        )

    return demo


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Quest Analytics - Enhanced RAG Assistant")
    print("=" * 60)
    print("\nStarting Gradio web interface...")
    print("Features enabled:")
    print("  - Multi-document support (PDF, DOCX, TXT, HTML)")
    print("  - Chat history/memory")
    print("  - Hybrid search (BM25 + Semantic)")
    print("  - Query expansion")
    print("  - Citation formatting")
    print("  - Document summarization")
    print("  - Evaluation metrics")
    print("\nLaunching server...")

    demo = create_gradio_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )
