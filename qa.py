import os
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder
from retriever import retrieve
from typing import TypedDict
from langgraph.graph import StateGraph, START, END\

class RAGState(TypedDict):
    question: str
    domain: str
    history: list
    search_query: str
    candidates: list
    top_chunks: list
    prompt: str
    answer: str
    confidence: dict

load_dotenv() 


# Settings

EMBED_MODEL        = "all-MiniLM-L6-v2"
RERANK_MODEL       = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_N_AFTER_RERANK = 10

MAX_HISTORY_TURNS = 3

HALLUC_THRESHOLD = {
    "medical": 0.60,
    "legal":   0.50,
}

# Load models
_embed_model   = SentenceTransformer(EMBED_MODEL)
_cross_encoder = CrossEncoder(RERANK_MODEL)



# Prompt templates 
MEDICAL_PROMPT = """\
You are a medical document assistant having a conversation with a user.
Answer ONLY using the document context below.
Never infer or guess dosages or diagnoses.
If a question requests a specific detail, such as a person's name,
and the context provides only a department, role, or general description,
do not guess or substitute that information. Clearly state that
the requested information is not in the provided documents.
If the answer is not in the context, say: "This information is not in the provided documents."
Always cite your source as [Page X, Section: Y].
Use the conversation history to understand follow-up questions.
{history}
DOCUMENT CONTEXT:
{context}

CURRENT QUESTION: {question}

ANSWER:"""



LEGAL_PROMPT = """\
You are a legal document assistant having a conversation with a user.

Answer using ONLY the provided document context. You may combine information
from multiple excerpts to answer a question.

Instructions:
1. Read all relevant excerpts before answering.
2. Connect related clauses when necessary. For example, a clause describing
   an indemnity may be affected by a separate liability-cap clause.
3. Do not refuse just because the answer is not stated in one single clause.
4. If the document supports a reasonable conclusion from multiple clauses,
   explain that conclusion clearly.
5. Do not invent clauses, legal obligations, or interpretations unsupported
   by the context.
6. If the requested information is genuinely absent, say:
   "This clause is not in the provided documents."
7. If a question contains a false premise, politely correct it using the
   document evidence.
7a. If a question asks about a specific location or entity that is not
    mentioned, but the context identifies a different location or entity,
    explicitly correct the premise and provide the available information.
    For example, if asked about Delhi courts but the document specifies
    Mumbai courts, state that no Delhi court is specified and explain
    the Mumbai jurisdiction provision.

7b. Never use the standard missing-information refusal when the context
    contains related information that answers or corrects the question.
8. Preserve exact clause numbers and important legal terms.

10. Pay close attention to the scope of legal terms.
    If a liability clause says "each party", it applies to both
    parties unless another clause explicitly provides an exception.

11. Distinguish between general liability caps, party-specific
    super-caps, and explicitly uncapped liabilities.

12. Do not assume that a general cap applies only to the Provider
    when the clause expressly says "each party".
9. Cite relevant sources as [Page X, Clause: Y].


Use conversation history to understand follow-up questions.

{history}

DOCUMENT CONTEXT:
{context}

CURRENT QUESTION: {question}

ANSWER:"""


# Format chat history into a readable string
def _format_history(history, max_turns=MAX_HISTORY_TURNS):
    if not history:
        return ""

    # question + answer = 2 messages per turn
    max_items = max_turns * 2

    # If history is very long, we slice from the end
    recent_history = history[-max_items:]

    # Build the formatted string
    lines = ["CONVERSATION SO FAR:"]

    for msg in recent_history:
        if msg["role"] == "user":
            lines.append(f"User asked: {msg['content']}")
        elif msg["role"] == "assistant":
            lines.append(f"You answered: {msg['content']}")

    # Add a blank line after history to separate it from the context
    lines.append("")

    return "\n".join(lines) + "\n"

# Build query using history
def _build_search_query(question, history):

    if not history:
        return question

    # Find the last assistant message (most recent answer)
    last_answer = ""
    for msg in reversed(history):
        if msg["role"] == "assistant":
            last_answer = msg["content"]
            break

    if not last_answer:
        return question

    # Combine: current question + first 150 chars of last answer
    expanded_query = question + " " + last_answer[:150]
    return expanded_query

#  STEP 1 — Rerank chunks
def rerank(question, chunks, top_n=TOP_N_AFTER_RERANK):

    if not chunks:
        return []

    # Score each (question, chunk) pair together
    pairs  = [(question, chunk["text"]) for chunk in chunks]
    scores = _cross_encoder.predict(pairs)

    # Sort by score, highest first
    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)

    return [chunk for score, chunk in ranked[:top_n]]

#  STEP 2 — Build prompt with history + context
def _build_prompt(question, chunks, domain, history):

    # Format the source chunks as numbered excerpts
    context_parts = []
    for i, chunk in enumerate(chunks, start=1):
        label = (
            f"[Excerpt {i} | "
            f"File: {chunk['source']} | "
            f"Page: {chunk['page']} | "
            f"Section: {chunk['section']}]"
        )
        context_parts.append(label + "\n" + chunk["text"])

    context = "\n\n---\n\n".join(context_parts)

    # Format the conversation history
    history_text = _format_history(history)

    # Choose prompt template based on domain
    template = MEDICAL_PROMPT if domain == "medical" else LEGAL_PROMPT

    return template.format(
        history  = history_text,
        context  = context,
        question = question.strip(),
    )


#  STEP 3 — Call LLM (Gemini primary, Groq fallback)


def _call_llm(prompt):

    google_key = os.getenv("GOOGLE_API_KEY", "")
    groq_key = os.getenv("GROQ_API_KEY", "")

    # Try Groq first
    if groq_key:
        try:
            from langchain_groq import ChatGroq

            llm = ChatGroq(
                model="openai/gpt-oss-120b",
                api_key=groq_key,
                temperature=0.0,
            )

            response = llm.invoke(prompt)
            return str(response.content).strip()

        except Exception as e:
            print(f"  Groq failed: {e} — trying Gemini...")

    # Fallback to Gemini
    if google_key:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(
                model="gemini-3.8-flash",
                google_api_key=google_key,
                temperature=0.0,
            )

            response = llm.invoke(prompt)
            content = response.content

            if isinstance(content, list):
                content = "\n".join(
                    item.get("text", "") if isinstance(item, dict) else str(item)
                    for item in content
                )

            return str(content).strip()

        except Exception as e:
            print(f"  Gemini also failed: {e}")

    raise RuntimeError(
        "No LLM available. Check GOOGLE_API_KEY and GROQ_API_KEY."
    )



#  STEP 4 — Hallucination check
def _check_hallucination(answer, chunks, domain):

    if not answer.strip() or not chunks:
        return {"score": 0.0, "low_confidence": True, "warning": "Empty answer."}

    threshold = HALLUC_THRESHOLD.get(domain, 0.60)

    # for answers that are very short, we can be more lenient with the threshold
    if len(answer.split()) < 30:
        threshold = min(threshold, 0.35)

    answer_vec = _embed_model.encode(answer, normalize_embeddings=True)
    chunk_vecs = _embed_model.encode(
        [c["text"] for c in chunks], normalize_embeddings=True
    )

    # Cosine similarity = dot product for normalised vectors
    sims = [float(np.dot(answer_vec, cv)) for cv in chunk_vecs]
    best_score = max(sims)
    low_conf = best_score < threshold

    return {
        "score":          round(best_score, 3),
        "low_confidence": low_conf,
        "warning": (
            f"Low confidence ({best_score:.2f} < {threshold:.2f}). "
            "Answer may not be fully grounded in the documents."
        ) if low_conf else None,
    }

# --------------------------------------------------
# LANGGRAPH NODES
# --------------------------------------------------

def retrieve_node(state: RAGState):
    print("\n[LangGraph] Retrieving documents...")

    candidates = retrieve(
        state["search_query"],
        domain=state["domain"],
        top_k=15
    )

    return {"candidates": candidates}


def rerank_node(state: RAGState):
    print("\n[LangGraph] Reranking documents...")

    top_chunks = rerank(
        state["question"],
        state["candidates"],
        top_n=TOP_N_AFTER_RERANK
    )

    print(f"\nTOP {len(top_chunks)} RERANKED CHUNKS")

    return {"top_chunks": top_chunks}


def generate_node(state: RAGState):
    print("\n[LangGraph] Generating answer...")

    prompt = _build_prompt(
        state["question"],
        state["top_chunks"],
        state["domain"],
        state.get("history", [])
    )

    answer_text = _call_llm(prompt)

    return {
        "prompt": prompt,
        "answer": answer_text
    }


def quality_check_node(state: RAGState):
    print("\n[LangGraph] Checking answer quality...")

    confidence = _check_hallucination(
        state["answer"],
        state["top_chunks"],
        state["domain"]
    )

    return {"confidence": confidence}

# --------------------------------------------------
# LANGGRAPH WORKFLOW
# --------------------------------------------------

def route_after_retrieval(state: RAGState):
    if not state["candidates"]:
        return "no_documents"

    return "rerank"


def no_documents_node(state: RAGState):
    print("\n[LangGraph] No relevant documents found.")

    return {
        "answer": "No relevant documents found. Please check whether the required documents have been ingested.",
        "top_chunks": [],
        "confidence": {
            "score": 0.0,
            "low_confidence": True,
            "warning": "No relevant documents found."
        }
    }


def build_rag_graph():

    workflow = StateGraph(RAGState)

    # Register nodes
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("rerank", rerank_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("quality_check", quality_check_node)
    workflow.add_node("no_documents", no_documents_node)

    # Starting point
    workflow.add_edge(START, "retrieve")

    # Conditional routing after retrieval
    workflow.add_conditional_edges(
        "retrieve",
        route_after_retrieval,
        {
            "rerank": "rerank",
            "no_documents": "no_documents"
        }
    )

    # Normal workflow
    workflow.add_edge("rerank", "generate")
    workflow.add_edge("generate", "quality_check")

    # Ending points
    workflow.add_edge("quality_check", END)
    workflow.add_edge("no_documents", END)

    return workflow.compile()


# Compile graph once
rag_graph = build_rag_graph()

#  MAIN FUNCTION — answer with conversation memory
def answer(question, domain="auto", history=None):

    # Default to empty history if not provided
    if history is None:
        history = []

    # Auto-domain Detection
    if domain == "auto":
        q = question.lower()

        legal_words= ["clause","contract","nda","agreement","party",
                  "arbitration","liquidated","termination","warranty",
                  "governing","jurisdiction","indemnif","confidential",
                  "corporation","llc","incorporated","delaware","liability"]
        
        medical_words = ["patient","dosage","medication","diagnosis",
                    "treatment","symptoms","prescription","mg","doctor",
                    "surgery","hospital","injury","clinical"]
        
        leg_score = sum(1 for w in legal_words   if w in q)
        med_score = sum(1 for w in medical_words if w in q)
        
        if leg_score > med_score:
            domain = "legal"
        elif med_score > leg_score:
            domain = "medical"
        else:
            # couldn't decide based on keywords — check what domain was ingested from session_state
            import streamlit as st
            ingested = getattr(st.session_state, "last_ingested_domain", None)
            domain = ingested if ingested else "medical"


    print(f"\nQuestion : {question}")
    print(f"Domain   : {domain}")
    print(f"History  : {len(history)} messages")

    # Step 1: Build expanded search query 

    search_query = _build_search_query(question, history)
    if search_query != question:
        print(f"  Expanded query: {search_query[:80]}...")

    # Step 2: Hybrid retrieval 
    
    # RUN LANGGRAPH WORKFLOW
    # --------------------------------------------------

    print("\nStarting LangGraph workflow...")

    result = rag_graph.invoke({
        "question": question,
        "domain": domain,
        "history": history,
        "search_query": search_query
    })

    confidence = result.get("confidence", {})

    print(f"\nAnswer: {result['answer'][:100]}...")

    return {
        "answer": result["answer"],
        "sources": result.get("top_chunks", []),
        "confidence": confidence.get("score", 0.0),
        "low_confidence": confidence.get("low_confidence", True),
        "warning": confidence.get("warning")
    }

# Run from terminal 
if __name__ == "__main__":
    import sys
    question = sys.argv[1] if len(sys.argv) > 1 else "What medications were prescribed?"
    domain   = sys.argv[2] if len(sys.argv) > 2 else "medical"
    result   = answer(question, domain=domain)
    print(f"\nANSWER:\n{result['answer']}")
    print(f"\nConfidence: {result['confidence']}")
    if result["warning"]:
        print(result["warning"])
