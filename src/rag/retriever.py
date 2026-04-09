"""
RAG Pipeline for Gita Guru LLM
Retrieves relevant Gita verses based on user queries.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

try:
    from sentence_transformers import SentenceTransformer
    from sentence_transformers import CrossEncoder
    import chromadb
    from chromadb.config import Settings
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install sentence-transformers chromadb")
    raise

# Configuration
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
COLLECTION_NAME = "gita_verses"

# Paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
VECTOR_STORE_DIR = PROCESSED_DATA_DIR / "vector_store"


@dataclass
class RetrievalResult:
    """A single retrieval result."""
    verse_ref: str
    text: str
    metadata: Dict[str, Any]
    score: float


class GitaRetriever:
    """Retrieves relevant Gita verses for a given query."""
    
    def __init__(
        self,
        vector_store_dir: Optional[Path] = None,
        embedding_model: str = EMBEDDING_MODEL,
        collection_name: str = COLLECTION_NAME,
        reranker_model: Optional[str] = None,
    ):
        """Initialize the retriever."""
        self.vector_store_dir = vector_store_dir or VECTOR_STORE_DIR
        self.collection_name = collection_name
        self.reranker_model = reranker_model
        
        # Load embedding model
        print(f"Loading embedding model: {embedding_model}")
        self.encoder = SentenceTransformer(embedding_model)
        
        # Connect to vector store
        print(f"Connecting to vector store: {self.vector_store_dir}")
        self.client = chromadb.PersistentClient(
            path=str(self.vector_store_dir),
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_collection(self.collection_name)
        print(
            f"Loaded collection '{self.collection_name}' with "
            f"{self.collection.count()} documents"
        )

        self.reranker = None
        if self.reranker_model:
            print(f"Loading reranker model: {self.reranker_model}")
            self.reranker = CrossEncoder(self.reranker_model)
        
        # Load verse lookup for full verse data
        lookup_path = PROCESSED_DATA_DIR / "verse_lookup.json"
        if lookup_path.exists():
            with open(lookup_path, 'r', encoding='utf-8') as f:
                self.verse_lookup = json.load(f)
        else:
            self.verse_lookup = {}
    
    def retrieve(
        self,
        query: str,
        k: int = 5,
        filter_type: Optional[str] = None,
        include_chapters: Optional[List[int]] = None,
        initial_k: Optional[int] = None,
        use_reranker: bool = False,
    ) -> List[RetrievalResult]:
        """
        Retrieve relevant verses for a query.
        
        Args:
            query: User's question or problem description
            k: Number of results to return
            filter_type: Filter by type ('translation', 'commentary', 'sanskrit', 'life_situation')
            include_chapters: Only include verses from these chapters
            
        Returns:
            List of RetrievalResult objects
        """
        # Build filter
        where_filter = None
        if filter_type:
            where_filter = {"type": filter_type}
        
        fetch_k = initial_k or (k * 2)
        # Query the collection with the same encoder used for indexing.
        # Using query_texts can make Chroma pick its default embedder (e.g., 384-d),
        # causing dimension mismatch against BGE indexed vectors (1024-d).
        query_embedding = self.encoder.encode(
            [query], show_progress_bar=False
        ).tolist()
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=fetch_k,  # Get more results for dedup / reranking
            include=["documents", "metadatas", "distances"],
            where=where_filter
        )
        
        # Process results
        retrieval_results = []
        seen_verses = set()
        
        pre_results: List[RetrievalResult] = []
        for doc, meta, dist in zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        ):
            verse_ref = meta.get('verse_ref', '')
            
            # Optional chapter filter
            if include_chapters and meta.get('chapter'):
                if meta['chapter'] not in include_chapters:
                    continue
            
            # Deduplicate by verse reference (keep best match per verse)
            if verse_ref and verse_ref in seen_verses:
                continue
            if verse_ref:
                seen_verses.add(verse_ref)
            
            pre_results.append(RetrievalResult(
                verse_ref=verse_ref or meta.get('type', 'unknown'),
                text=doc,
                metadata=meta,
                score=1 - dist  # Convert distance to similarity score
            ))

        if use_reranker and self.reranker and pre_results:
            pairs = [[query, r.text] for r in pre_results]
            rerank_scores = self.reranker.predict(pairs)
            for r, score in zip(pre_results, rerank_scores):
                r.score = float(score)
            pre_results = sorted(pre_results, key=lambda x: x.score, reverse=True)

        for r in pre_results:
            if len(retrieval_results) >= k:
                break
            retrieval_results.append(r)

        return retrieval_results
    
    def retrieve_with_context(
        self,
        query: str,
        k: int = 5,
        filter_type: str = "translation",
        use_reranker: bool = False,
        initial_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Retrieve verses and format them as context for the LLM.
        
        Returns a dictionary with:
        - verses: List of relevant verses with full data
        - context_text: Formatted text for LLM prompt
        - life_situations: Matched life situations
        """
        # Get relevant documents
        results = self.retrieve(
            query,
            k=k,
            filter_type=filter_type,
            use_reranker=use_reranker,
            initial_k=initial_k,
        )
        
        # Collect unique verse references
        verse_refs = set()
        life_situations = []
        
        for result in results:
            if result.metadata.get('type') == 'life_situation':
                life_situations.append({
                    'situation_id': result.metadata.get('situation_id'),
                    'key_verses': result.metadata.get('key_verses', '').split(',')
                })
            else:
                verse_refs.add(result.verse_ref)
        
        # Get full verse data
        verses = []
        for ref in verse_refs:
            # Parse verse reference (e.g., "BG 2.47" -> "2.47")
            clean_ref = ref.replace("BG ", "")
            if clean_ref in self.verse_lookup:
                verses.append(self.verse_lookup[clean_ref])
        
        # Build context text
        context_parts = []
        for verse in verses[:k]:
            verse_text = f"\n--- {verse.get('chapter', '?')}.{verse.get('verse', '?')} ---\n"
            verse_text += f"Sanskrit: {verse.get('sanskrit', 'N/A')}\n"
            verse_text += f"Transliteration: {verse.get('transliteration', 'N/A')}\n"
            
            # Add first available translation
            translations = verse.get('translations', {})
            if translations:
                first_trans = list(translations.values())[0]
                verse_text += f"Translation: {first_trans}\n"
            
            context_parts.append(verse_text)
        
        context_text = "\n".join(context_parts)
        
        return {
            "verses": verses,
            "context_text": context_text,
            "life_situations": life_situations,
            "retrieval_results": results
        }
    
    def get_verses_for_situation(self, situation_id: str) -> List[Dict]:
        """Get verses recommended for a specific life situation."""
        situations_path = PROCESSED_DATA_DIR / "life_situations.json"
        
        with open(situations_path, 'r', encoding='utf-8') as f:
            situations = json.load(f)
        
        if situation_id not in situations:
            return []
        
        key_verses = situations[situation_id].get('key_verses', [])
        verses = []
        
        for ref in key_verses:
            if ref in self.verse_lookup:
                verses.append(self.verse_lookup[ref])
        
        return verses


def format_context_for_prompt(retrieval_result: Dict[str, Any]) -> str:
    """Format retrieval results as context for the LLM prompt."""
    context = "Here are relevant verses from the Bhagavad Gita:\n\n"
    
    for i, verse in enumerate(retrieval_result.get('verses', [])[:5], 1):
        chapter = verse.get('chapter', '?')
        verse_num = verse.get('verse', '?')
        
        context += f"**Verse {chapter}.{verse_num}**\n"
        context += f"Sanskrit: {verse.get('sanskrit', '')}\n"
        context += f"Transliteration: {verse.get('transliteration', '')}\n"
        
        translations = verse.get('translations', {})
        if translations:
            trans = list(translations.values())[0]
            context += f"Meaning: {trans}\n"
        
        context += "\n"
    
    return context


# Example usage
if __name__ == "__main__":
    # Initialize retriever
    retriever = GitaRetriever()
    
    # Test queries
    test_queries = [
        "I am anxious about my job interview tomorrow",
        "How do I deal with the death of my father?",
        "I feel lost and don't know my purpose in life",
        "I'm so angry at my coworker, how do I control myself?"
    ]
    
    for query in test_queries:
        print("\n" + "="*60)
        print(f"Query: {query}")
        print("="*60)
        
        result = retriever.retrieve_with_context(query, k=3)
        
        print(f"\nFound {len(result['verses'])} relevant verses:")
        for verse in result['verses']:
            print(f"  - {verse['chapter']}.{verse['verse']}")
        
        print("\nFormatted context:")
        print(format_context_for_prompt(result))
