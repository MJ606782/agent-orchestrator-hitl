import uuid
from datetime import datetime
import chromadb


class LongTermMemory:
    """Persistent vector store for cross-task execution plans and lessons learned."""

    def __init__(self, persist_dir: str = "chroma_db") -> None:
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name="execution_plans",
            metadata={"hnsw:space": "cosine"},
        )

    def save_experience(self, goal: str, plan_summary: str, final_answer: str) -> None:
        """Embed and persist a completed workflow run for future semantic retrieval."""
        doc_text = (
            f"Past Goal: {goal}\n"
            f"Execution Plan:\n{plan_summary}\n"
            f"Outcome Summary:\n{final_answer[:800]}"
        )
        self.collection.add(
            ids=[f"exp-{uuid.uuid4().hex[:8]}"],
            documents=[doc_text],
            metadatas=[
                {
                    "goal": goal[:200],
                    "timestamp": datetime.now().isoformat(),
                }
            ],
        )

    def recall_similar(self, goal: str, top_k: int = 2) -> list[str]:
        """Retrieve top-k past runs semantically similar to the incoming user goal."""
        total_records = self.collection.count()
        if total_records == 0:
            return []

        results = self.collection.query(
            query_texts=[goal],
            n_results=min(top_k, total_records),
        )
        return results.get("documents", [[]])[0]