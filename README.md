# 🚀 Custom RAG Engine with C++ Vector Database

A high-performance Retrieval-Augmented Generation (RAG) system built from scratch to eliminate LLM hallucinations by grounding answers in factual documents. This project bridges the gap between Python-based cutting-edge NLP/LLM engineering and highly optimized data structures written in C++.

## 🌟 Key Features

- **Custom C++ Vector Database**: Features an optimized memory-efficient Vector Database implemented in C++. It supports **Exact KNN Search** and approximate similarity search using **Locality-Sensitive Hashing (LSH)** based on Cosine Similarity.
- **Python `pybind11` Extension**: The C++ Vector DB is natively exposed to Python using `pybind11`, allowing seamless integration and blazingly fast execution without Python's GIL bottlenecks during vector search.
- **Local LLM Integration**: Uses Hugging Face `transformers` and `SentenceTransformers` to generate dense vector embeddings (`all-MiniLM-L6-v2`) and synthethize answers using a lightweight local LLM (`TinyLlama`).
- **End-to-End Pipeline**: A fully contained, modular pipeline capable of ingesting PDF/TXT documents, chunking text, generating embeddings, inserting into the custom Vector DB, and retrieving the context to query the LLM.

## 🛠️ Tech Stack

- **Backend / Vector DB**: C++14, `pybind11`, CMake
- **Algorithms**: Exact K-Nearest Neighbors (KNN), Locality-Sensitive Hashing (LSH)
- **Frontend / Pipeline**: Python 3.9+
- **Machine Learning**: `PyTorch`, `transformers`, `sentence-transformers`

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Shivam-ray-06/rag-engine-custom-vector-db.git
   cd rag-engine-custom-vector-db
   ```

2. **Create a Python virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Python dependencies:**
   ```bash
   pip install pybind11 sentence-transformers PyPDF2 transformers torch numpy
   ```

4. **Build the C++ Vector DB extension:**
   ```bash
   cd vector_db_cpp
   pip install -e .
   cd ..
   ```

## 🚀 Usage

Run the main demo script to see the RAG pipeline in action:

```bash
python main.py
```

The script will:
1. Initialize the C++ Vector Database.
2. Ingest a sample text document about a fictional planet.
3. Compute embeddings and index them using LSH.
4. Query the LLM with user questions, retrieving relevant context dynamically.

## 🧠 Why Build a Custom Vector DB?

While tools like Chroma, Pinecone, or FAISS are fantastic, building a Vector Database from scratch proves a deep understanding of the underlying mathematics (Cosine Similarity, L2 Distance) and data structures (LSH, HNSW) that power modern AI systems. It demonstrates the ability to write highly optimized, low-level C++ code and interface it with high-level Python AI frameworks.
