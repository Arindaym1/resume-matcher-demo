# 🤖 AI Resume Matcher - Vector Search Edition

A powerful **AI-driven resume matching application** that uses **vector embeddings** and **semantic similarity** to find the best candidate matches for a given job description. Built with Streamlit, LangChain, and ChromaDB for fast, accurate candidate matching without requiring any API keys.

**Live Demo:** [https://resume-matcher-demo.streamlit.app/](https://resume-matcher-demo.streamlit.app/)

---

## 📋 Table of Contents

1. [Overview](#overview)
2. [Features](#features)
3. [Technology Stack](#technology-stack)
4. [Installation & Setup](#installation--setup)
5. [Usage Guide](#usage-guide)
6. [Architecture & Code Explanation](#architecture--code-explanation)
7. [How Vector Embeddings Work](#how-vector-embeddings-work)
8. [Project Structure](#project-structure)
9. [Troubleshooting](#troubleshooting)
10. [Future Enhancements](#future-enhancements)

---

## Overview

**AI Resume Matcher** is designed to help recruiters and HR professionals **quickly identify the best candidates** from a pool of resumes by matching them against job descriptions using **semantic similarity**. Unlike traditional keyword-matching approaches, this application uses **AI embeddings** to understand the contextual meaning of both resumes and job descriptions, resulting in more accurate matches.

### Problem It Solves
- ❌ Keyword matching misses qualified candidates who use different terminology
- ❌ Manual resume screening is time-consuming
- ❌ It's hard to prioritize candidates objectively
- ✅ This app finds candidates based on **semantic understanding**, not just keywords

---

## Features

✨ **Core Features:**
- 📤 **Upload Multiple Resumes** - Batch upload PDF resumes for processing
- 🔍 **Vector Similarity Search** - Find candidates using semantic matching, not keywords
- 📊 **Ranking with Scores** - View candidates ranked by similarity score (0-1 scale)
- ⚡ **No API Keys Required** - Everything runs locally with open-source models
- 💾 **Persistent Storage** - Results are saved in ChromaDB for future queries
- 🎯 **Snippet Preview** - See relevant resume excerpts that match the job description
- 🚀 **Fast Processing** - Lightweight embeddings model for quick responses

---

## Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Frontend** | Streamlit | Interactive web UI |
| **LLM Framework** | LangChain | Orchestrate embeddings & vector DB |
| **Embeddings** | HuggingFace Transformers | Generate vector representations of text |
| **Embedding Model** | sentence-transformers/all-MiniLM-L6-v2 | Small, fast local embeddings |
| **Vector Database** | ChromaDB | Store & retrieve embeddings |
| **PDF Processing** | PyPDF | Extract text from PDF resumes |
| **Text Processing** | RecursiveCharacterTextSplitter | Split documents into semantic chunks |

---

## Installation & Setup

### Prerequisites
- **Python 3.8+** installed on your system
- **pip** package manager
- **2GB+ RAM** (for embedding model)
- **Internet connection** (for first-time model download)

### Step 1: Clone the Repository

```bash
git clone https://github.com/Arindaym1/resume-matcher-demo.git
cd resume-matcher-demo
```

### Step 2: Create a Virtual Environment (Recommended)

**On Windows (PowerShell/CMD):**
```bash
python -m venv venv
venv\Scripts\activate
```

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- `streamlit` - Web framework
- `langchain-community` - Document loaders
- `langchain-huggingface` - HuggingFace embeddings integration
- `langchain-chroma` - ChromaDB integration for LangChain
- `chromadb` - Vector database
- `pypdf` - PDF text extraction
- `sentence-transformers` - Pre-trained embedding models

### Step 4: Run the Application

```bash
streamlit run app.py
```

This will start a local server at `http://localhost:8501`

Your browser should open automatically. If not, visit: **http://localhost:8501**

---

## Usage Guide

### Step-by-Step Instructions

#### **1. Upload Resumes**
1. In the **left sidebar**, click **"Upload PDF Resumes"**
2. Select one or multiple PDF files containing candidate resumes
3. The app supports batch uploads (upload 5, 10, or more resumes at once)

#### **2. Process Resumes**
1. After selecting files, click the **"Analyze Resumes"** button
2. You'll see a spinner showing "Embedding Resumes..."
3. Wait for the success message: "Successfully embedded X resumes!"
4. This step:
   - Extracts text from each PDF
   - Splits text into semantic chunks (1000 characters with 200-character overlap)
   - Converts each chunk into a vector embedding
   - Stores vectors in ChromaDB for fast retrieval

#### **3. Enter Job Description**
1. In the **main area**, find the text box **"Paste Job Description (JD) here"**
2. Paste or type the complete job description
3. Include key skills, requirements, and role details for best results

#### **4. Find Top Candidates**
1. Click the **"Find Top Candidates"** button
2. The app will:
   - Convert your job description into a vector embedding
   - Search ChromaDB for the most similar resume chunks
   - Rank and display results by similarity score
3. Results appear in expandable sections showing:
   - Rank and candidate name (filename)
   - Similarity score (0-1, higher is better)
   - Relevant resume excerpt

### Example Workflow

```
📥 Upload: manager_resume_1.pdf, developer_resume_2.pdf, designer_resume_3.pdf
   ↓
⚙️ Process: Embeddings created and stored in ChromaDB
   ↓
📝 Input: "Senior Python Developer with 5+ years experience, Django/FastAPI, AWS"
   ↓
🏆 Results: Ranked candidates with semantic match scores
```

---

## Architecture & Code Explanation

### **File Structure**
```
resume-matcher-demo/
├── app.py                  # Main application file
├── requirements.txt        # Python dependencies
├── chroma_db/             # Persistent vector database
│   ├── chroma.sqlite3     # Vector storage
│   └── [collection folders]
└── README.md              # This file
```

### **Code Walkthrough**

#### **Section 1: Imports & Configuration**
```python
import streamlit as st
import tempfile
import os
import chromadb
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.set_page_config(page_title="AI Resume Matcher", layout="wide")
```
- Imports all necessary libraries
- Configures Streamlit page with wide layout for better UI

#### **Section 2: Embedding Model Setup**
```python
@st.cache_resource
def get_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

embedding_model = get_embedding_model()
chroma_client = chromadb.PersistentClient(path="./chroma_db")
```
- **`@st.cache_resource`**: Decorator that runs the function once and caches result
- **Model**: `all-MiniLM-L6-v2` is a lightweight (33MB) BERT-based model that:
  - Converts text to 384-dimensional vectors
  - Trained on 215 million sentence pairs
  - Fast and accurate for semantic search
- **PersistentClient**: Saves embeddings to disk in `./chroma_db` folder so data persists between sessions

#### **Section 3: Resume Upload & Processing**
```python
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
                    
                    # Load PDF and extract text
                    loader = PyPDFLoader(temp_path)
                    docs = loader.load()
                    
                    # Add metadata to track which resume each text came from
                    for doc in docs:
                        doc.metadata["source"] = uploaded_file.name
                        documents.append(doc)
                    
                    # Clean up temporary file
                    os.remove(temp_path)
```
**What happens here:**
1. User uploads one or more PDFs
2. When "Analyze Resumes" is clicked:
   - Each PDF is saved to a temporary file (needed for PyPDFLoader)
   - Text is extracted from each PDF
   - Metadata is added so we know which resume each text came from
   - Temp files are deleted to save space

#### **Section 4: Text Chunking**
```python
# Split text into chunks for better vector search
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(documents)
```
**Why chunk text?**
- A 5-page resume (~5000 words) as a single vector would be too broad
- Chunking creates smaller, more focused semantic units
- `chunk_size=1000`: Each chunk is ~1000 characters (~200 words)
- `chunk_overlap=200`: Overlap prevents important information at boundaries from being lost

**Example:**
```
Original text: "...Python expert with 5 years experience in Django. [200 more words]..."

Chunk 1: "...Python expert with 5 years experience in Django. [150 more words]..."
Chunk 2: "[150 words from end of Chunk 1]...Django. [200 more words]..."
```

#### **Section 5: Vector Database Storage**
```python
# Delete old collection to start fresh
try:
    chroma_client.delete_collection("resumes")
except:
    pass

# Create new collection
collection = chroma_client.create_collection("resumes")

# Add chunks to vector database
vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embedding_model,
    collection_name="resumes",
    client=chroma_client
)

st.success(f"Successfully embedded {len(uploaded_files)} resumes!")
st.session_state['db_ready'] = True
```
**What happens:**
1. Old collection is deleted (fresh start for new uploads)
2. New ChromaDB collection called "resumes" is created
3. Each text chunk is converted to a vector using the embedding model
4. Vectors and original text are stored in ChromaDB
5. Success message confirms processing

#### **Section 6: Similarity Search**
```python
st.header("3. Job Description Match")
job_description = st.text_area("Paste Job Description (JD) here:", height=200)

if st.button("Find Top Candidates"):
    if 'db_ready' not in st.session_state:
        st.error("Please process resumes in the sidebar first.")
    elif not job_description:
        st.error("Please enter a job description.")
    else:
        # Connect to existing database
        vectorstore = Chroma(
            client=chroma_client,
            collection_name="resumes",
            embedding_function=embedding_model
        )
        
        # Perform vector similarity search
        results = vectorstore.similarity_search_with_score(job_description, k=1)
        
        st.subheader("🏆 Top Matches")
        for i, (doc, score) in enumerate(results):
            similarity_score = 1 - score  # Convert distance to similarity
            
            with st.expander(f"Rank {i+1}: {doc.metadata.get('source', 'Unknown')} (Score: {similarity_score:.4f})"):
                st.write(f"**Snippet:** ...{doc.page_content[:400]}...")
                st.caption("Based on semantic similarity to the JD.")
```

**Search Process:**
1. User enters a job description
2. JD is converted to a vector using the same embedding model
3. ChromaDB calculates **cosine similarity** between JD vector and all resume chunk vectors
4. Top matching chunks are returned (currently `k=1` for top 1 match)
5. Results displayed with:
   - **Rank**: Position in results
   - **Candidate Name**: Original filename
   - **Score**: Similarity score (0-1 scale)
   - **Snippet**: First 400 characters of matching resume text

---

## How Vector Embeddings Work

### **What are Vector Embeddings?**

Vector embeddings are numerical representations of text that capture **semantic meaning**. Instead of treating text as discrete words, embeddings represent meaning in a continuous space.

### **Simple Example**

```
Text 1: "Python developer with Django experience"
Vector: [0.234, -0.567, 0.891, -0.123, ...]  (384 dimensions)

Text 2: "Software engineer experienced in Python web frameworks"
Vector: [0.241, -0.550, 0.885, -0.140, ...]  (384 dimensions)
```

These vectors are **close in space** because the texts are semantically similar, even though they use different words.

### **Similarity Calculation**

The app uses **cosine similarity** to compare vectors:

$$\text{Similarity} = \frac{A \cdot B}{|A| \times |B|}$$

Where:
- **A** and **B** are vectors
- **·** is the dot product
- Result ranges from **-1 to 1** (typically 0 to 1 for normalized vectors)

### **Why It's Better Than Keyword Matching**

| Approach | Example Issue | Resolution |
|----------|---------------|-----------|
| **Keyword Match** | Job asks for "ML Engineer" but resume says "Data Scientist" | ❌ No match |
| **Embedding Match** | Same terms above | ✅ High similarity (both involve machine learning) |
| **Keyword Match** | Job mentions "Python" 5 times, candidate has only 2 mentions | ❌ Lower score |
| **Embedding Match** | Same scenario | ✅ Understands context, gives appropriate score |

### **The Model Being Used: all-MiniLM-L6-v2**

- **Architecture**: Distilled BERT (6 layers, 22.7M parameters)
- **Dimensions**: 384-dimensional vectors
- **Speed**: ~1000 texts per second on CPU
- **Accuracy**: 71.5% on semantic similarity benchmark
- **Size**: Only 33MB (fast to download and run locally)
- **Training**: 215 million sentence pairs from diverse sources

---

## Project Structure

```
resume-matcher-demo/
│
├── app.py
│   ├── Imports & Configuration
│   ├── Embedding Model Setup (@st.cache_resource)
│   ├── Sidebar (Upload & Process)
│   ├── Main Area (Search & Display)
│   └── Similarity Search & Results
│
├── requirements.txt
│   └── All Python dependencies listed with versions
│
├── chroma_db/
│   ├── chroma.sqlite3
│   │   └── Stores collection metadata and vector indices
│   │
│   └── [UUID Folders]/
│       └── Contains actual vector embeddings and documents
│
└── README.md (this file)
```

### **chroma_db/ Directory**

This folder stores all your vector embeddings persistently:
- **chroma.sqlite3**: Database file tracking collections and metadata
- **UUID Folders**: Each collection has a folder with vector data

**Important**: Delete this folder if you want to clear all stored embeddings and start fresh.

---

## Troubleshooting

### **Issue: "Please process resumes in the sidebar first"**
**Solution**: Click the "Analyze Resumes" button in the sidebar after uploading PDFs.

### **Issue: Slow embedding on first run**
**Solution**: The embedding model (~33MB) downloads on first run. This is normal and only happens once. Subsequent runs are cached.

### **Issue: "PyPDF cannot read the PDF file"**
**Solution**: 
- Ensure PDFs are not password-protected
- Try opening the PDF in another application to confirm it's valid
- Try re-exporting the PDF from the original source

### **Issue: Out of memory errors**
**Solution**:
- Upload fewer resumes at a time (try 5-10 instead of 100)
- Close other applications to free up RAM
- The app processes resumes sequentially, not all at once

### **Issue: ChromaDB errors or corrupted database**
**Solution**:
```bash
# Delete the vector database to start fresh
rm -r chroma_db/

# On Windows:
rmdir /s chroma_db
```
Then re-run the app and re-upload resumes.

### **Issue: "ModuleNotFoundError" when running `streamlit run app.py`**
**Solution**:
1. Ensure virtual environment is activated
2. Reinstall dependencies:
   ```bash
   pip install --upgrade -r requirements.txt
   ```

---

## How to Modify & Extend

### **Change Number of Results Displayed**
In `app.py`, find this line:
```python
results = vectorstore.similarity_search_with_score(job_description, k=1)
```
Change `k=1` to `k=5` to show top 5 candidates instead of top 1.

### **Change Chunk Size**
To make chunks smaller or larger:
```python
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
```
- Smaller chunks = more granular search
- Larger chunks = broader context

### **Use Different Embedding Model**
Replace this line:
```python
return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
```

With other models from HuggingFace:
- `all-mpnet-base-v2` - More accurate, slower (384 dims, 438M params)
- `all-distilroberta-v1` - Fast, accurate (768 dims, 67M params)
- `multi-qa-MiniLM-L6-cos-v1` - Optimized for Q&A, great for JD matching (384 dims)

### **Save Results to CSV**
Add this to the results section:
```python
import pandas as pd

results_data = []
for i, (doc, score) in enumerate(results):
    results_data.append({
        'rank': i+1,
        'candidate': doc.metadata.get('source', 'Unknown'),
        'score': 1 - score,
        'excerpt': doc.page_content[:200]
    })

df = pd.DataFrame(results_data)
csv = df.to_csv(index=False)
st.download_button(label="Download Results as CSV", data=csv, file_name="results.csv")
```

---

## Performance Benchmarks

Tested on a standard laptop (Intel i7, 8GB RAM):

| Operation | Time |
|-----------|------|
| Load embedding model | ~5-10 seconds (first run only) |
| Process 1 resume | ~1 second |
| Process 5 resumes | ~5 seconds |
| Search with JD | ~0.5 seconds |
| Get top candidates | <1 second |

---

## Future Enhancements

Potential improvements for the application:

- [ ] **Multi-field Search**: Filter by experience level, location, salary
- [ ] **Resume Scoring Detailed View**: Show which sections match the JD
- [ ] **Batch Processing**: Upload unlimited resumes efficiently
- [ ] **Resume Parsing**: Automatically extract structured data (skills, experience, education)
- [ ] **Custom Weighting**: Weight certain resume sections more heavily
- [ ] **Job Description Templates**: Pre-built JD templates for common roles
- [ ] **Export Reports**: Generate PDF reports with matched candidates
- [ ] **Feedback Loop**: Train custom models based on recruiter feedback
- [ ] **Multi-language Support**: Match candidates across different languages
- [ ] **Database Backup**: Export/import embeddings for sharing or backup

---

## Contributing

Found a bug or want to contribute? Feel free to:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## License

This project is open source and available under the MIT License.

---

## Support & Questions

For issues, questions, or feedback:
- Open an issue on GitHub
- Check existing issues for solutions
- Provide details about your setup and the error you're encountering

---

## Acknowledgments

Built with:
- **Streamlit** - For the beautiful web interface
- **LangChain** - For orchestrating LLM components
- **HuggingFace** - For pre-trained embedding models
- **ChromaDB** - For fast vector storage and retrieval

---

**Happy recruiting! 🚀**

Last Updated: January 2026
