import sys
import os

# Add parent directory to path to ensure vector_db can be imported if it's built there
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import vector_db
except ImportError:
    print("Warning: Custom vector_db not found. Make sure you compiled it with 'pip install -e .'")
    vector_db = None

from rag_engine.parser import DocumentParser
from rag_engine.embedder import Embedder
from rag_engine.llm import LLMClient

class RAGEngine:
    def __init__(self, use_exact_search: bool = False):
        self.parser = DocumentParser()
        self.embedder = Embedder()
        self.llm = LLMClient()
        self.use_exact_search = use_exact_search
        
        # We will initialize the VectorDB after loading the first model, so we know the dim
        dim = self.embedder.dimension
        print(f"Initializing Vector Database with dimension {dim}...")
        if vector_db is not None:
            self.vdb = vector_db.VectorDB(dim, num_tables=5, num_hashes_per_table=8)
        else:
            raise RuntimeError("vector_db C++ extension is not installed.")
            
        # Keep track of text chunks by ID
        self.chunks_map = {}

    def ingest_document(self, filepath: str):
        print(f"Ingesting {filepath}...")
        chunks = self.parser.parse_file(filepath)
        
        print(f"Parsed {len(chunks)} chunks. Generating embeddings...")
        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.embed_texts(texts)
        
        print(f"Inserting into Vector DB...")
        for i, chunk in enumerate(chunks):
            chunk_id = chunk["id"]
            self.chunks_map[chunk_id] = chunk["text"]
            self.vdb.add_vector(chunk_id, embeddings[i])
            
        print(f"Ingestion complete. Total vectors in DB: {self.vdb.size()}")

    def query(self, user_query: str, top_k: int = 3) -> str:
        print(f"Querying: '{user_query}'")
        
        # 1. Embed query
        query_emb = self.embedder.embed_query(user_query)
        
        # 2. Search Vector DB
        if self.use_exact_search:
            results = self.vdb.exact_search(query_emb, top_k)
        else:
            results = self.vdb.search(query_emb, top_k)
            
        print(f"Found {len(results)} relevant chunks.")
        for res_id, score in results:
            print(f" - {res_id} (score: {score:.4f})")
            
        if not results:
            return "No relevant context found."
            
        # 3. Construct context
        context_parts = []
        for res_id, score in results:
            context_parts.append(self.chunks_map[res_id])
        context = "\n---\n".join(context_parts)
        
        # 4. Generate answer
        print("Generating answer with LLM...")
        answer = self.llm.generate_answer(context, user_query)
        return answer
