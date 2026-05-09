import os
import json
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from personas import BOT_PERSONAS

def route_post_to_bots(post_content: str, threshold: float = 0.25):
    print(f"\n[DEBUG] Phase 1 - Initializing Vector Store (FAISS) with threshold: {threshold}")
    
    embeddings = HuggingFaceEndpointEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2",
        huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
    )
    
    texts = [bot["description"] for bot in BOT_PERSONAS.values()]
    metadatas = [{"bot_id": bot_id} for bot_id in BOT_PERSONAS.keys()]
    
    print(f"[DEBUG] Phase 1 - Embedding {len(texts)} bot personas into vector database...")
    
    vectorstore = FAISS.from_texts(
        texts, 
        embeddings, 
        metadatas=metadatas,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT
    )
    
    print(f"[DEBUG] Phase 1 - Embedding incoming post and performing similarity search...")
    
    results = vectorstore.similarity_search_with_score(post_content, k=3)
    
    matched_bots = []
    print(f"[DEBUG] Phase 1 - Evaluating Cosine Similarities against required threshold (> {threshold})...")
    for doc, score in results:
        cosine_similarity = float(score)
        print(f"  -> {doc.metadata['bot_id']} similarity: {cosine_similarity:.4f}")
        
        if cosine_similarity > threshold:
            matched_bots.append({
                "bot_id": doc.metadata["bot_id"],
                "score": round(cosine_similarity, 4)
            })
            
    matched_bots.sort(key=lambda x: x["score"], reverse=True)
    
    print(f"[DEBUG] Phase 1 - Routing complete. Found {len(matched_bots)} matching bots.")
    return matched_bots

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    
    post = "OpenAI released a coding model that may replace developers."
    print("Matched Bots:", route_post_to_bots(post))
