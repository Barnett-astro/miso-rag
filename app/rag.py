import os
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv
from typing import List

load_dotenv()

client_ai = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(
    name="interviews",
    metadata={"hnsw:space": "cosine"}
)

def get_embedding(text: str) -> list:
    result = client_ai.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )
    return result.embeddings[0].values

def add_interview(interview_id: str, content: str, metadata: dict):
    embedding = get_embedding(content)
    collection.add(
        ids=[interview_id],
        embeddings=[embedding],
        documents=[content],
        metadatas=[metadata]
    )
    return {"status": "ok", "id": interview_id}

def search_interviews(query: str, n_results: int = 3) -> list:
    count = collection.count()
    if count == 0:
        return []
    query_embedding = get_embedding(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, count)
    )
    if not results["documents"][0]:
        return []
    output = []
    for i, doc in enumerate(results["documents"][0]):
        output.append({
            "content": doc,
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        })
    return output

def ask_with_rag(question: str, filter_tags: List[str] = []) -> str:
    relevant = search_interviews(question, n_results=5)
    if not relevant:
        return "当前知识库还没有访谈记录，请先上传访谈内容。"
    if filter_tags:
        filtered = [r for r in relevant if any(tag in r["metadata"].get("tags", "") for tag in filter_tags)]
        if filtered:
            relevant = filtered
    context = "\n\n---\n\n".join([
        f"访谈记录（商家：{r['metadata'].get('merchant_id','未知')} · "
        f"行业：{r['metadata'].get('industry','未知')} · "
        f"阶段：{r['metadata'].get('stage','未知')} · "
        f"情绪：{r['metadata'].get('emotion_score','未知')}/10 · "
        f"相关度：{1 - r['distance']:.0%}）\n{r['content']}"
        for r in relevant
    ])
    prompt = f"""你是商家运营分析专家。根据以下访谈记录回答问题。

访谈记录：
{context}

问题：{question}

要求：
- 直接基于访谈内容回答，不要编造
- 如果多条记录都相关，综合分析并指出共性
- 提及具体商家 ID 和数据支撑结论
- 回答简洁，重点突出"""
    response = client_ai.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )
    return response.text

def get_stats() -> dict:
    return {"total_interviews": collection.count()}
