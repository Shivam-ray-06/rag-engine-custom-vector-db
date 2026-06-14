import torch
from transformers import pipeline

class LLMClient:
    def __init__(self, model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
        """
        Initializes the local LLM using HuggingFace Transformers pipeline.
        TinyLlama is used by default for fast, local inference on CPU/Mac.
        """
        print(f"Loading LLM '{model_name}'...")
        # device_map="auto" tries to use MPS (Apple Silicon) if available, else CPU
        try:
            self.generator = pipeline(
                "text-generation",
                model=model_name,
                device_map="auto",
                dtype=torch.float16 if torch.backends.mps.is_available() else torch.float32
            )
            print("LLM loaded successfully.")
        except Exception as e:
            print(f"Failed to load LLM: {e}")
            print("Falling back to CPU only...")
            self.generator = pipeline(
                "text-generation",
                model=model_name,
                device=-1 # CPU
            )
            print("LLM loaded on CPU.")

    def generate_answer(self, context: str, query: str) -> str:
        """
        Generates an answer using the provided context and user query.
        """
        prompt = f"""<|system|>
You are a helpful AI assistant. Answer the user's question based ONLY on the provided context. If the answer is not in the context, say "I don't know based on the provided text."
Context:
{context}
</s>
<|user|>
{query}
</s>
<|assistant|>
"""
        
        # Generate output
        outputs = self.generator(
            prompt,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_k=50,
            top_p=0.95,
        )
        
        # Extract assistant's response
        generated_text = outputs[0]["generated_text"]
        
        # We only want the part after <|assistant|>
        try:
            response = generated_text.split("<|assistant|>")[1].strip()
        except IndexError:
            response = generated_text
            
        return response
