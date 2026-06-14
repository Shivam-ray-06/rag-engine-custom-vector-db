import os
from rag_engine.pipeline import RAGEngine

def main():
    print("=== Custom RAG Engine ===")
    
    # 1. Initialize engine
    # Setting use_exact_search=False uses our LSH implementation!
    engine = RAGEngine(use_exact_search=False)
    
    # 2. Create a sample document
    sample_dir = "data"
    os.makedirs(sample_dir, exist_ok=True)
    sample_file = os.path.join(sample_dir, "space_facts.txt")
    
    with open(sample_file, "w") as f:
        f.write("""The planet Zephyr-9 is known for its rings made entirely of crystallized honey.
It was discovered in the year 2142 by Dr. Aris Thorne.
The core of Zephyr-9 is composed of solid diamond, which causes it to emit a faint blue glow.
The atmosphere is mostly helium, making the local flora float in the air.
""")
        
    # 3. Ingest document
    engine.ingest_document(sample_file)
    
    print("\n--------------------------\n")
    
    # 4. Ask questions
    questions = [
        "What are the rings of Zephyr-9 made of?",
        "Who discovered Zephyr-9 and when?",
        "Why does Zephyr-9 emit a blue glow?"
    ]
    
    for q in questions:
        print(f"\n[User]: {q}")
        answer = engine.query(q)
        print(f"[RAG]: {answer}")

if __name__ == "__main__":
    main()
