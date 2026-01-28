import streamlit as st
import tempfile
import os
import chromadb
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Page Config
st.set_page_config(page_title="AI Resume Matcher", layout="wide")
st.title("🤖 AI Resume Matcher (Vector Search Edition)")
st.markdown("Upload resumes and paste a Job Description to find the best match using **Vector Embeddings**.")

# 2. Setup Vector DB & Embeddings (Runs locally, no API key needed)
@st.cache_resource
def get_embedding_model():
    # Uses a small, fast local model (downloaded once)
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

embedding_model = get_embedding_model()

# Initialize ChromaDB client (In-memory for speed)
# We use a persistent client to allow resetting easily in this demo
chroma_client = chromadb.PersistentClient(path="./chroma_db") 

# 3. Sidebar: Input
with st.sidebar:
    st.header("1. Upload Resumes")
    uploaded_files = st.file_uploader("Upload PDF Resumes", type=["pdf"], accept_multiple_files=True)
    
    st.header("2. Process")
    if st.button("Analyze Resumes"):
        if not uploaded_files:
            st.error("Please upload files first!")
        else:
            with st.spinner("Embedding Resumes..."):
                documents = []
                for uploaded_file in uploaded_files:
                    # Save temp file because PyPDFLoader needs a path
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                        temp_file.write(uploaded_file.read())
                        temp_path = temp_file.name

                    # Load PDF
                    loader = PyPDFLoader(temp_path)
                    docs = loader.load()
                    
                    # Add metadata (filename) so we know whose resume it is
                    for doc in docs:
                        doc.metadata["source"] = uploaded_file.name
                        documents.append(doc)
                    
                    # Clean up temp file
                    os.remove(temp_path)

                # Split text into chunks (better for vector search)
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                splits = text_splitter.split_documents(documents)

                # Create/Reset Vector DB Collection
                # We use a simple collection name "resumes"
                try:
                    chroma_client.delete_collection("resumes")
                except:
                    pass # Collection didn't exist
                
                collection = chroma_client.create_collection("resumes")
                
                # Add to Vector DB (LangChain wrapper makes this easy)
                vectorstore = Chroma.from_documents(
                    documents=splits,
                    embedding=embedding_model,
                    collection_name="resumes",
                    client=chroma_client # Use our local client
                )
                
                st.success(f"Successfully embedded {len(uploaded_files)} resumes!")
                st.session_state['db_ready'] = True

# 4. Main Area: Search
st.header("3. Job Description Match")
job_description = st.text_area("Paste Job Description (JD) here:", height=200)

if st.button("Find Top Candidates"):
    if 'db_ready' not in st.session_state:
        st.error("Please process resumes in the sidebar first.")
    elif not job_description:
        st.error("Please enter a job description.")
    else:
        # Re-connect to the DB
        vectorstore = Chroma(
            client=chroma_client,
            collection_name="resumes",
            embedding_function=embedding_model
        )
        
        # Perform Similarity Search
        # k=3 means get top 3 matches
        results = vectorstore.similarity_search_with_score(job_description, k=1)
        
        st.subheader("🏆 Top Matches")
        for i, (doc, score) in enumerate(results):
            # ChromaDB returns distance (lower is better). Let's convert to similarity score.
            # 0 is perfect match, 1 is distinct. 
            similarity_score = 1 - score 
            
            with st.expander(f"Rank {i+1}: {doc.metadata.get('source', 'Unknown')} (Score: {similarity_score:.4f})"):
                st.write(f"**Snippet:** ...{doc.page_content[:400]}...")
                st.caption("Based on semantic similarity to the JD.")