---
name: agent-memory
description: "Use this skill when implementing memory for AI agents, building RAG systems, working with vector databases, designing knowledge retrieval for agents, or when the user asks about agent memory types, embeddings, semantic search, vector stores, context management, episodic memory, long-term memory for agents, or how agents remember things across conversations."
---

# Agent Memory — Agentic Engineering

## The Four Types of Agent Memory

An agent's memory is not a single thing. It has four distinct layers, each with different scope, persistence, and retrieval mechanism.

```
┌────────────────────────────────────────────────────────┐
│  In-Context Memory      (fast, limited, ephemeral)     │
│  Everything in the current context window              │
├────────────────────────────────────────────────────────┤
│  External Memory        (unlimited, persistent, RAG)   │
│  Vector DB, document stores — retrieved on demand      │
├────────────────────────────────────────────────────────┤
│  Episodic Memory        (structured, searchable)       │
│  Past conversations, actions, outcomes logged to DB    │
├────────────────────────────────────────────────────────┤
│  Semantic/Parametric    (baked into model weights)     │
│  What the model learned during training                │
└────────────────────────────────────────────────────────┘
```

## 1. In-Context Memory

Everything currently in the context window. The agent sees all of it without retrieval.

**Capacity:** 200K tokens (Claude) — ~150,000 words, or ~500 pages of text.

**What goes in context:**
- System prompt (agent identity, instructions, tools)
- Conversation history (user messages + assistant responses)
- Tool call history (what tools were called, what they returned)
- Retrieved documents (from RAG)
- Working memory (scratch notes, intermediate results)

**Managing context window:**
```python
# Context budget allocation (example for a 200K model)
context_budget = {
    "system_prompt":     2_000,   # fixed
    "tools_definition":  3_000,   # fixed
    "retrieved_docs":   20_000,   # RAG results
    "conversation":     50_000,   # recent history
    "working_space":   125_000,   # remaining for agent work
}

# Compress old conversation when approaching limit
def compress_history(messages, max_tokens=50_000):
    total = count_tokens(messages)
    if total <= max_tokens:
        return messages
    
    # Summarize oldest messages
    oldest = messages[:len(messages)//2]
    summary = llm(f"Summarize this conversation history concisely: {oldest}")
    
    # Replace with summary
    return [
        {"role": "system", "content": f"[Earlier conversation summary: {summary}]"},
        *messages[len(messages)//2:]
    ]
```

## 2. External Memory — RAG (Retrieval Augmented Generation)

The agent retrieves relevant information from an external store on demand. Scales to unlimited knowledge.

### The RAG Pipeline

```
Document Ingestion:
Raw docs → Chunking → Embedding → Vector DB

Query Time:
User query → Embed query → Vector search → Top-K chunks → Inject into context → LLM
```

### Chunking Strategy

How you split documents determines retrieval quality.

```python
# Fixed-size chunking (simple but loses context)
def chunk_fixed(text, chunk_size=512, overlap=50):
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i:i + chunk_size])
    return chunks

# Semantic chunking (split on natural boundaries)
def chunk_semantic(text):
    # Split on paragraphs, sections, or sentences
    paragraphs = text.split("\n\n")
    chunks = []
    current = ""
    
    for para in paragraphs:
        if count_tokens(current + para) > 512:
            if current:
                chunks.append(current.strip())
            current = para
        else:
            current += "\n\n" + para
    
    if current:
        chunks.append(current.strip())
    return chunks

# Parent-child chunking (retrieve small, return large)
# Store small chunks for precise retrieval
# Return their parent document for full context
```

**Rules:**
- Chunk size: 256–1024 tokens per chunk (smaller = more precise retrieval, larger = more context)
- Overlap: 10–20% overlap between chunks (prevents losing context at boundaries)
- Metadata: always store with chunk — source, section, page, date, document_id

### Embeddings

Convert text to vectors that capture semantic meaning.

```python
import anthropic

client = anthropic.Anthropic()

def embed(text):
    # Use a dedicated embedding model
    # voyage-3-large is Anthropic's recommended embedding model
    return voyageai.get_embedding(text, model="voyage-3-large")

# Embed at ingestion time (store in vector DB)
for chunk in chunks:
    vector = embed(chunk.text)
    vector_db.insert({
        "id": chunk.id,
        "vector": vector,
        "text": chunk.text,
        "metadata": chunk.metadata,
    })

# Embed at query time (search)
query_vector = embed(user_query)
results = vector_db.search(query_vector, top_k=10)
```

### Vector Databases

| Database | Best For | Hosting |
|----------|----------|---------|
| Pinecone | Managed, production scale | Cloud |
| Weaviate | Rich filtering + vector search | Self-hosted / Cloud |
| Qdrant | High performance, Rust-based | Self-hosted / Cloud |
| pgvector | PostgreSQL extension, simple setup | Self-hosted |
| Chroma | Local development, prototyping | Local |

**pgvector** is the simplest starting point if you already use PostgreSQL:
```sql
-- Enable extension
CREATE EXTENSION vector;

-- Add vector column to existing table
ALTER TABLE documents ADD COLUMN embedding vector(1024);

-- Create index for fast similarity search
CREATE INDEX ON documents USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

-- Search
SELECT id, text, metadata, 1 - (embedding <=> $1) AS similarity
FROM documents
ORDER BY embedding <=> $1
LIMIT 10;
```

### Retrieval Strategies

```python
# 1. Pure semantic search (similarity)
results = vector_db.search(embed(query), top_k=10)

# 2. Hybrid search (semantic + keyword)
semantic_results = vector_db.search(embed(query), top_k=20)
keyword_results = full_text_search(query, limit=20)
results = reciprocal_rank_fusion(semantic_results, keyword_results)

# 3. Filtered search (metadata + semantic)
results = vector_db.search(
    embed(query),
    top_k=10,
    filter={"source": "product_docs", "version": "2.0"},
)

# 4. Re-ranking (LLM scores relevance after retrieval)
candidates = vector_db.search(embed(query), top_k=50)
reranked = llm(f"Rank these documents by relevance to '{query}': {candidates}")
results = reranked[:10]
```

### Injecting Retrieved Context

```python
def build_context_with_rag(query, vector_db, top_k=5):
    results = vector_db.search(embed(query), top_k=top_k)
    
    context_block = "\n\n".join([
        f"[Source: {r.metadata['source']}]\n{r.text}"
        for r in results
    ])
    
    return f"""Use the following context to answer the question.
If the context doesn't contain the answer, say so.

<context>
{context_block}
</context>

Question: {query}"""
```

## 3. Episodic Memory

Logs of past agent actions, decisions, and outcomes. Enables the agent to learn from history.

```python
# Schema
class EpisodicMemory(BaseModel):
    id: UUID
    session_id: UUID
    timestamp: datetime
    user_id: str
    action_type: str      # "tool_call", "decision", "user_feedback"
    action_input: dict
    action_output: dict
    outcome: str          # "success", "failure", "partial"
    context_summary: str  # brief summary of why this happened
    tags: list[str]

# Store every significant agent action
async def log_episode(action, input, output, outcome):
    await db.insert(EpisodicMemory(
        session_id=current_session_id,
        action_type=action,
        action_input=input,
        action_output=output,
        outcome=outcome,
        context_summary=llm(f"Summarize why this action was taken in 1 sentence: {input}"),
    ))

# Retrieve relevant past episodes
def recall_episodes(context, limit=5):
    episodes = vector_db.search(
        embed(context),
        collection="episodic_memory",
        top_k=limit,
    )
    return [ep for ep in episodes if ep.outcome == "success"]
```

## 4. Memory Management in Production

```python
class AgentMemoryManager:
    def __init__(self, vector_db, episodic_db, max_context_tokens=180_000):
        self.vector_db = vector_db
        self.episodic_db = episodic_db
        self.max_context_tokens = max_context_tokens
    
    def build_context(self, query, conversation_history):
        budget = self.max_context_tokens
        
        # 1. Always include: system prompt + tools
        system_tokens = count_tokens(system_prompt) + count_tokens(tools)
        budget -= system_tokens
        
        # 2. Retrieve relevant documents (RAG)
        docs = self.retrieve_docs(query, max_tokens=budget // 4)
        budget -= count_tokens(docs)
        
        # 3. Retrieve relevant past episodes
        episodes = self.recall_relevant_episodes(query, max_tokens=budget // 8)
        budget -= count_tokens(episodes)
        
        # 4. Fit conversation history in remaining budget
        history = self.trim_history(conversation_history, budget)
        
        return {
            "retrieved_docs": docs,
            "past_episodes": episodes,
            "conversation": history,
        }
    
    def retrieve_docs(self, query, max_tokens):
        results = self.vector_db.search(embed(query), top_k=20)
        # Take top results that fit in token budget
        selected = []
        total = 0
        for r in results:
            t = count_tokens(r.text)
            if total + t > max_tokens:
                break
            selected.append(r)
            total += t
        return selected
```

## RAG Quality Checklist

- [ ] Chunk size tuned for content type (code: smaller, prose: larger)
- [ ] Overlap between chunks (10–20%)
- [ ] Metadata stored with every chunk (source, date, section)
- [ ] Hybrid search (semantic + keyword) for better recall
- [ ] Re-ranking for precision on important queries
- [ ] Retrieved context token budget managed explicitly
- [ ] Stale documents purged or updated on source change
- [ ] Retrieval quality measured (precision@K, recall@K)
- [ ] Hallucination rate tracked (agent claims something not in context)
