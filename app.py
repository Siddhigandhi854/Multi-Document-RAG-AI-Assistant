import streamlit as st
import os
from pathlib import Path
from dotenv import load_dotenv

# Set page layout to wide and configure titles
st.set_page_config(
    page_title="Multi-Document RAG AI Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling for dashboard aesthetics
st.markdown("""
<style>
    /* Gradient primary headers */
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #4F46E5 0%, #06B6D4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #94A3B8;
        margin-bottom: 2rem;
    }
    /* Stat cards styling */
    .metric-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1);
    }
    .metric-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .metric-lbl {
        font-size: 0.85rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 0.25rem;
    }
    /* Source citations styling */
    .citation-box {
        border-left: 4px solid #6366F1;
        background-color: #0F172A;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.8rem;
    }
    .citation-title {
        font-weight: 600;
        color: #818CF8;
        font-size: 0.95rem;
        margin-bottom: 0.4rem;
    }
    .citation-score {
        font-size: 0.8rem;
        color: #34D399;
        background-color: rgba(52, 211, 153, 0.1);
        padding: 2px 6px;
        border-radius: 4px;
        float: right;
    }
    .citation-text {
        font-size: 0.9rem;
        color: #CBD5E1;
        line-height: 1.5;
    }
</style>
""", unsafe_allow_html=True)

# Import local pipeline modules
from src.config import Config
from src.ingestion import ingest_document, IngestionError
from src.chunking import split_documents
from src.embeddings import get_embeddings_model
from src.vector_store import VectorStoreManager
from src.retrieval import retrieve_context
from src.conversation import format_chat_history, condense_query
from src.llm import LLMManager, MissingAPIKeyError
from src.prompts import RAG_SYSTEM_PROMPT, RAG_USER_TEMPLATE

# Initialize session state variables
if "messages" not in st.session_state:
    st.session_state.messages = []

if "retrieval_count" not in st.session_state:
    st.session_state.retrieval_count = 0

# Initialize singleton managers
@st.cache_resource
def get_vector_mgr():
    return VectorStoreManager()

vector_mgr = get_vector_mgr()

# LLM Manager initialization with dynamic sidebar API key fallback override
if "api_key" not in st.session_state:
    st.session_state.api_key = Config.GEMINI_API_KEY or ""

llm_mgr = LLMManager(api_key=st.session_state.api_key)

# ----------------- SIDEBAR: Controls & Configurations -----------------
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/brain.png", width=64)
    st.title("Control Panel")
    
    # 1. API Key Fallback Entry
    api_key_input = st.text_input(
        "Google Gemini API Key",
        value=st.session_state.api_key,
        type="password",
        help="Provide a Gemini API Key. If left empty, the application will check for GEMINI_API_KEY in the .env file."
    )
    if api_key_input != st.session_state.api_key:
        st.session_state.api_key = api_key_input
        llm_mgr.update_api_key(api_key_input)
        get_embeddings_model().update_api_key(api_key_input)
        st.success("API key updated!")
        
    st.divider()

    # 2. File Upload Interface
    st.subheader("Ingest Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, or TXT files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )
    
    # Handle uploaded files
    if uploaded_files:
        current_chunks = vector_mgr.get_all_chunks()
        indexed_sources = {c["metadata"]["source"] for c in current_chunks}
        
        new_docs_loaded = 0
        for uploaded_file in uploaded_files:
            file_name = uploaded_file.name
            
            # Skip if already processed in this session
            if file_name in indexed_sources:
                continue
                
            with st.spinner(f"Ingesting {file_name}..."):
                try:
                    file_bytes = uploaded_file.read()
                    # Ingest
                    documents = ingest_document(file_bytes, file_name)
                    # Split
                    chunks = split_documents(documents)
                    # Vector Index
                    vector_mgr.add_chunks(chunks)
                    new_docs_loaded += 1
                    st.toast(f"Successfully indexed {file_name} ({len(chunks)} chunks)", icon="✅")
                except IngestionError as ie:
                    st.error(f"Ingestion failed for {file_name}: {str(ie)}")
                except Exception as e:
                    st.error(f"Unexpected error indexing {file_name}: {str(e)}")
                    
        if new_docs_loaded > 0:
            st.rerun()

    st.divider()

    # 3. Document Registry & Management
    st.subheader("Manage Documents")
    all_chunks = vector_mgr.get_all_chunks()
    
    # Map chunks to retrieve distinct document details
    doc_registry = {}
    for c in all_chunks:
        meta = c["metadata"]
        src = meta["source"]
        if src not in doc_registry:
            doc_registry[src] = {
                "file_type": meta.get("file_type", "unknown"),
                "chunk_count": 0,
                "pages": set()
            }
        doc_registry[src]["chunk_count"] += 1
        if meta.get("page"):
            doc_registry[src]["pages"].add(meta["page"])

    if not doc_registry:
        st.info("No documents currently indexed.")
    else:
        for doc_name, info in list(doc_registry.items()):
            page_info = f"{len(info['pages'])} pages" if info['pages'] else "1 page/doc"
            col1, col2 = st.columns([4, 1])
            with col1:
                st.write(f"📄 **{doc_name}** ({info['file_type'].upper()}, {page_info}, {info['chunk_count']} chunks)")
            with col2:
                if st.button("🗑️", key=f"del_{doc_name}", help=f"Remove {doc_name} from index"):
                    with st.spinner(f"Removing {doc_name}..."):
                        vector_mgr.remove_document(doc_name)
                        st.toast(f"Removed {doc_name}", icon="🗑️")
                        st.rerun()
                        
        if st.button("Clear All Index", type="secondary", use_container_width=True):
            vector_mgr.clear_store()
            st.toast("Cleared vector database", icon="🧹")
            st.rerun()

    st.divider()

    # 4. Search Parameters Tuning
    st.subheader("Retrieval Tuning")
    top_k = st.slider(
        "Top-K retrieved chunks",
        min_value=1,
        max_value=10,
        value=Config.DEFAULT_TOP_K,
        help="Number of document chunks to retrieve and inject into the prompt."
    )
    similarity_threshold = st.slider(
        "Similarity Threshold",
        min_value=0.0,
        max_value=1.0,
        value=Config.DEFAULT_SIMILARITY_THRESHOLD,
        step=0.05,
        help="Minimum similarity score required to route context to the LLM. Higher threshold = higher precision but may return no answer."
    )

# ----------------- MAIN AREA: Dashboard & Chat -----------------

st.markdown('<div class="main-header">Multi-Document RAG AI Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Grounded document intelligence assistant with semantic retrieval and source citations</div>', unsafe_allow_html=True)

# Main Dashboard Statistics Grid
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-val">{len(doc_registry)}</div>
        <div class="metric-lbl">Documents Indexed</div>
    </div>
    """, unsafe_allow_html=True)
with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-val">{len(all_chunks)}</div>
        <div class="metric-lbl">Total Chunks</div>
    </div>
    """, unsafe_allow_html=True)
with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-val">{st.session_state.retrieval_count}</div>
        <div class="metric-lbl">Questions Answered</div>
    </div>
    """, unsafe_allow_html=True)
with col4:
    vector_store_status = "ACTIVE" if vector_mgr.db else "EMPTY"
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-val">{vector_store_status}</div>
        <div class="metric-lbl">Vector Store Status</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# Render Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # If there are sources attached to assistant response, render them
        if msg.get("role") == "assistant" and msg.get("sources"):
            with st.expander("Show Supporting Sources"):
                for idx, src in enumerate(msg["sources"]):
                    page_lbl = f", Page {src['page']}" if src.get('page') else ""
                    st.markdown(f"""
                    <div class="citation-box">
                        <div class="citation-title">
                            📄 [{idx+1}] {src['source']}{page_lbl}
                            <span class="citation-score">Sim Score: {src['score']:.3f}</span>
                        </div>
                        <div class="citation-text">"{src['text']}"</div>
                    </div>
                    """, unsafe_allow_html=True)

# Chat Input Box
if user_query := st.chat_input("Ask a question about the uploaded documents..."):
    # 1. Show user message
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    # 2. Process query
    with st.chat_message("assistant"):
        response_container = st.empty()
        
        # Check API key configuration
        if not llm_mgr.is_configured():
            err_msg = "⚠️ Google Gemini API Key is missing. Please configure it in the sidebar or set it in your .env file."
            response_container.error(err_msg)
            st.session_state.messages.append({"role": "assistant", "content": err_msg})
        elif not vector_mgr.db:
            info_msg = "ℹ️ Please upload and index documents in the sidebar before asking questions."
            response_container.info(info_msg)
            st.session_state.messages.append({"role": "assistant", "content": info_msg})
        else:
            # Rephrase follow-up query using memory
            with st.spinner("Analyzing conversation history..."):
                history_str = format_chat_history(st.session_state.messages[:-1]) # exclude current question
                # Helper callback for rephraser
                llm_call = lambda sys, usr, temp: llm_mgr.generate(sys, usr, temp)
                standalone_query = condense_query(user_query, history_str, llm_call)
            
            # Print condensed query to trace/log in streamlit expander for interview demo purposes
            if standalone_query != user_query:
                st.info(f"🔍 **Optimized Query for Search:** \"{standalone_query}\"")
                
            # Perform similarity search
            st.session_state.retrieval_count += 1
            retrieved_chunks, has_context = retrieve_context(
                standalone_query,
                vector_mgr,
                top_k=top_k,
                threshold=similarity_threshold
            )
            
            # 3. Grounded Answer Generation
            if not has_context:
                # Bypass the LLM entirely if retrieved chunk similarities do not meet the threshold
                no_context_answer = "I could not find enough relevant information in the uploaded documents to answer your question."
                response_container.markdown(no_context_answer)
                
                # Still show low-relevance chunks inside debugging expander if any exist
                if retrieved_chunks:
                    with st.expander("Inspect Checked Chunks (Below Similarity Threshold)"):
                        for idx, chunk in enumerate(retrieved_chunks):
                            page_lbl = f", Page {chunk['page']}" if chunk.get('page') else ""
                            st.markdown(f"""
                            <div class="citation-box" style="border-left-color: #EF4444;">
                                <div class="citation-title">
                                    📄 [{idx+1}] {chunk['source']}{page_lbl}
                                    <span class="citation-score" style="color: #EF4444; background-color: rgba(239, 68, 68, 0.1);">Sim Score: {chunk['score']:.3f}</span>
                                </div>
                                <div class="citation-text">"{chunk['text']}"</div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": no_context_answer,
                    "sources": []
                })
            else:
                # Build context injection block
                context_block = ""
                for idx, chunk in enumerate(retrieved_chunks):
                    page_lbl = f", Page {chunk['page']}" if chunk.get('page') else ""
                    context_block += f"[{idx+1}] Source: {chunk['source']}{page_lbl}\nContent: {chunk['text']}\n\n"
                
                # Format prompts
                system_prompt = RAG_SYSTEM_PROMPT
                user_prompt = RAG_USER_TEMPLATE.format(context=context_block, question=user_query)
                
                # Stream the response
                full_response = ""
                try:
                    response_stream = llm_mgr.generate_stream(system_prompt, user_prompt, temperature=0.2)
                    for chunk in response_stream:
                        full_response += chunk
                        response_container.markdown(full_response + "▌")
                    
                    response_container.markdown(full_response)
                    
                    # Display supporting sources in expander
                    with st.expander("Show Supporting Sources"):
                        for idx, src in enumerate(retrieved_chunks):
                            page_lbl = f", Page {src['page']}" if src.get('page') else ""
                            st.markdown(f"""
                            <div class="citation-box">
                                <div class="citation-title">
                                    📄 [{idx+1}] {src['source']}{page_lbl}
                                    <span class="citation-score">Sim Score: {src['score']:.3f}</span>
                                </div>
                                <div class="citation-text">"{src['text']}"</div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": full_response,
                        "sources": retrieved_chunks
                    })
                except Exception as e:
                    response_container.error(f"❌ Error generating response: {str(e)}")
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": f"An error occurred while generating the answer: {str(e)}"
                    })
                    
        st.write("")
