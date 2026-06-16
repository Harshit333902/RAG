import streamlit as st
import os
import shutil
import time
from dotenv import load_dotenv

# Suppress deprecation warnings
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_community.document_loaders import TextLoader
import glob as globlib
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

CHROMA_PATH = "chroma"
DATA_PATH = "data/books"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

# ─── Page Config ───
st.set_page_config(
    page_title="📚 RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    .main-header p {
        margin: 0.5rem 0 0 0;
        opacity: 0.85;
        font-size: 1rem;
        font-weight: 300;
    }

    /* Chat messages */
    .user-msg {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem 1.25rem;
        border-radius: 18px 18px 4px 18px;
        margin: 0.5rem 0;
        max-width: 80%;
        margin-left: auto;
        font-size: 0.95rem;
        box-shadow: 0 2px 12px rgba(102, 126, 234, 0.2);
    }
    .bot-msg {
        background: #f0f2f6;
        color: #1a1a2e;
        padding: 1rem 1.25rem;
        border-radius: 18px 18px 18px 4px;
        margin: 0.5rem 0;
        max-width: 80%;
        font-size: 0.95rem;
        border: 1px solid #e0e3eb;
    }
    .source-tag {
        display: inline-block;
        background: rgba(102, 126, 234, 0.1);
        color: #667eea;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
        font-size: 0.75rem;
        margin-top: 0.5rem;
        font-weight: 500;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    [data-testid="stSidebar"] .stButton button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
        width: 100%;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    [data-testid="stSidebar"] .stButton button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }

    /* Status badges */
    .status-ready {
        background: rgba(46, 213, 115, 0.15);
        color: #2ed573;
        padding: 0.4rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
    }
    .status-missing {
        background: rgba(255, 107, 107, 0.15);
        color: #ff6b6b;
        padding: 0.4rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
    }

    /* Empty state */
    .empty-state {
        text-align: center;
        padding: 4rem 2rem;
        color: #a0a0b0;
    }
    .empty-state .emoji {
        font-size: 4rem;
        margin-bottom: 1rem;
    }
    .empty-state h3 {
        color: #555;
        font-weight: 600;
    }
    .empty-state p {
        font-size: 0.95rem;
        max-width: 400px;
        margin: 0 auto;
    }
</style>
""", unsafe_allow_html=True)


# ─── Helper Functions ───

def is_db_ready():
    """Check if ChromaDB has been created."""
    return os.path.exists(CHROMA_PATH) and len(os.listdir(CHROMA_PATH)) > 0


def build_database(progress_placeholder):
    """Build the Chroma database with batching for rate limits."""
    # Load documents
    progress_placeholder.info("📄 Loading documents...")
    documents = []
    for filepath in globlib.glob(os.path.join(DATA_PATH, "*.md")):
        loader = TextLoader(filepath, encoding="utf-8")
        documents.extend(loader.load())

    # Split text
    progress_placeholder.info("✂️ Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=100,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)

    # Clear old DB
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

    embedding_function = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    # Process in batches
    BATCH_SIZE = 80
    total_batches = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE
    progress_bar = progress_placeholder.progress(0, text=f"Embedding batch 1/{total_batches}...")

    # First batch
    first_batch = chunks[:BATCH_SIZE]
    db = Chroma.from_documents(first_batch, embedding_function, persist_directory=CHROMA_PATH)
    progress_bar.progress(1 / total_batches, text=f"✅ Batch 1/{total_batches} done")

    # Remaining batches
    for i in range(BATCH_SIZE, len(chunks), BATCH_SIZE):
        batch_num = (i // BATCH_SIZE) + 1
        batch = chunks[i:i + BATCH_SIZE]

        # Countdown timer
        for sec in range(60, 0, -1):
            progress_bar.progress(
                (batch_num - 1) / total_batches,
                text=f"⏳ Rate limit cooldown: {sec}s — then batch {batch_num}/{total_batches}"
            )
            time.sleep(1)

        progress_bar.progress(batch_num / total_batches, text=f"🔄 Embedding batch {batch_num}/{total_batches}...")
        db.add_documents(batch)
        progress_bar.progress(batch_num / total_batches, text=f"✅ Batch {batch_num}/{total_batches} done")

    progress_placeholder.success(f"✅ Database built! {len(chunks)} chunks indexed.")
    return True


def query_rag(query_text: str, max_retries: int = 3):
    """Query the RAG database and return response + sources. Retries on rate limit."""
    embedding_function = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    # Search (with retry for embeddings)
    for attempt in range(max_retries):
        try:
            results = db.similarity_search_with_relevance_scores(query_text, k=3)
            break
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                wait_time = 30 * (attempt + 1)
                st.warning(f"⏳ Rate limited on embedding. Retrying in {wait_time}s... (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait_time)
                if attempt == max_retries - 1:
                    raise
            else:
                raise

    if len(results) == 0 or results[0][1] < 0.3:
        return "I couldn't find relevant information in the documents to answer that question.", []

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)

    # Call Gemini (with retry)
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    for attempt in range(max_retries):
        try:
            response_text = model.invoke(prompt).content
            break
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                wait_time = 30 * (attempt + 1)
                st.warning(f"⏳ Rate limited on chat. Retrying in {wait_time}s... (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait_time)
                if attempt == max_retries - 1:
                    raise
            else:
                raise

    sources = list(set([doc.metadata.get("source", "Unknown") for doc, _score in results]))
    return response_text, sources


# ─── Sidebar ───

with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    # Database status
    if is_db_ready():
        st.markdown('<span class="status-ready">● Database Ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-missing">● No Database</span>', unsafe_allow_html=True)

    st.markdown("")

    # Build DB button
    if st.button("🔨 Build / Rebuild Database", use_container_width=True):
        with st.container():
            progress = st.empty()
            try:
                build_database(progress)
                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")

    st.markdown("---")
    st.markdown("### 📖 About")
    st.markdown(
        "This chatbot uses **RAG** (Retrieval-Augmented Generation) "
        "to answer questions from your documents using **Gemini AI**."
    )
    st.markdown("")
    st.markdown("**Powered by:**")
    st.markdown("• LangChain + ChromaDB")
    st.markdown("• Google Gemini 2.0 Flash")
    st.markdown("• Streamlit")

    st.markdown("---")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ─── Main Content ───

st.markdown("""
<div class="main-header">
    <h1>🤖 RAG Document Chatbot</h1>
    <p>Ask questions about your documents — powered by Gemini AI & LangChain</p>
</div>
""", unsafe_allow_html=True)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
if not st.session_state.messages:
    st.markdown("""
    <div class="empty-state">
        <div class="emoji">💬</div>
        <h3>Start a conversation</h3>
        <p>Ask any question about the documents in your knowledge base. Make sure the database is built first!</p>
    </div>
    """, unsafe_allow_html=True)
else:
    for message in st.session_state.messages:
        if message["role"] == "user":
            st.markdown(f'<div class="user-msg">{message["content"]}</div>', unsafe_allow_html=True)
        else:
            sources_html = ""
            if message.get("sources"):
                sources_html = "<br>" + " ".join(
                    [f'<span class="source-tag">📄 {os.path.basename(s)}</span>' for s in message["sources"]]
                )
            st.markdown(
                f'<div class="bot-msg">{message["content"]}{sources_html}</div>',
                unsafe_allow_html=True
            )

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    if not is_db_ready():
        st.error("⚠️ Please build the database first using the sidebar button.")
    else:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.markdown(f'<div class="user-msg">{prompt}</div>', unsafe_allow_html=True)

        # Get response
        with st.spinner("🔍 Searching documents & generating answer..."):
            try:
                response, sources = query_rag(prompt)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "sources": sources
                })
            except Exception as e:
                response = f"Error: {str(e)}"
                sources = []
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "sources": []
                })

        # Display response
        sources_html = ""
        if sources:
            sources_html = "<br>" + " ".join(
                [f'<span class="source-tag">📄 {os.path.basename(s)}</span>' for s in sources]
            )
        st.markdown(
            f'<div class="bot-msg">{response}{sources_html}</div>',
            unsafe_allow_html=True
        )
