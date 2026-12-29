"""
Vector Store Builder for Gita Guru LLM
Creates embeddings and builds a searchable vector database from Gita verses.

This runs on CPU - no GPU required!
"""

import json
import argparse
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

try:
    from sentence_transformers import SentenceTransformer
    import chromadb
    from chromadb.config import Settings
    from tqdm import tqdm
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install sentence-transformers chromadb tqdm")
    raise

# Configuration
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
COLLECTION_NAME = "gita_verses"

# Paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
VECTOR_STORE_DIR = PROCESSED_DATA_DIR / "vector_store"


@dataclass
class GitaDocument:
    """A document for the vector store."""
    id: str
    text: str
    metadata: Dict[str, Any]


def _sanitize_model_name(model_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", model_name).strip("_").lower()


def _split_semantic_chunks(text: str, max_chars: int = 700) -> List[str]:
    """
    Simple semantic-ish chunker: sentence-group chunks up to max_chars.
    Keeps sentence boundaries instead of fixed-size/random chunking.
    """
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    chunks: List[str] = []
    buf = ""
    for sentence in sentences:
        if not sentence:
            continue
        candidate = (buf + " " + sentence).strip() if buf else sentence
        if len(candidate) <= max_chars:
            buf = candidate
        else:
            if buf:
                chunks.append(buf)
            if len(sentence) > max_chars:
                # Fallback for very long sentences
                for i in range(0, len(sentence), max_chars):
                    chunks.append(sentence[i:i + max_chars])
                buf = ""
            else:
                buf = sentence
    if buf:
        chunks.append(buf)
    return chunks


def load_processed_data() -> tuple[List[Dict], Dict, List[Dict]]:
    """Load processed Gita data."""
    verses_path = PROCESSED_DATA_DIR / "gita_verses.json"
    situations_path = PROCESSED_DATA_DIR / "life_situations.json"
    chapters_path = PROCESSED_DATA_DIR / "chapter_summaries.json"
    
    with open(verses_path, 'r', encoding='utf-8') as f:
        verses = json.load(f)
    
    with open(situations_path, 'r', encoding='utf-8') as f:
        situations = json.load(f)
    
    with open(chapters_path, 'r', encoding='utf-8') as f:
        chapters = json.load(f)
    
    return verses, situations, chapters


def create_documents_from_verses(
    verses: List[Dict],
    chunking_strategy: str = "verse",
    semantic_chunk_size: int = 700,
) -> List[GitaDocument]:
    """
    Create searchable documents from verses.
    Each verse becomes multiple documents for better retrieval:
    1. Sanskrit + transliteration
    2. Each translation
    3. Commentaries
    """
    documents = []
    
    for verse in verses:
        verse_ref = f"BG {verse['chapter']}.{verse['verse']}"
        
        # Document 1: Sanskrit verse with transliteration
        sanskrit_text = f"{verse_ref}\n"
        sanskrit_text += f"Sanskrit: {verse.get('sanskrit', '')}\n"
        sanskrit_text += f"Transliteration: {verse.get('transliteration', '')}\n"
        if verse.get('word_meanings'):
            sanskrit_text += f"Word meanings: {verse.get('word_meanings', '')}"
        
        documents.append(GitaDocument(
            id=f"{verse['id']}_sanskrit",
            text=sanskrit_text,
            metadata={
                "chapter": verse['chapter'],
                "verse": verse['verse'],
                "verse_ref": verse_ref,
                "type": "sanskrit",
                "source": "original"
            }
        ))
        
        # Document 2+: Each translation
        for author, translation in verse.get('translations', {}).items():
            if translation and len(translation.strip()) > 10:
                if chunking_strategy == "semantic":
                    chunks = _split_semantic_chunks(
                        translation, max_chars=semantic_chunk_size)
                    if not chunks:
                        chunks = [translation]
                    for idx, chunk in enumerate(chunks):
                        doc_text = f"{verse_ref} ({author})\n{chunk}"
                        documents.append(GitaDocument(
                            id=f"{verse['id']}_trans_{author.replace(' ', '_')[:20]}_c{idx}",
                            text=doc_text,
                            metadata={
                                "chapter": verse['chapter'],
                                "verse": verse['verse'],
                                "verse_ref": verse_ref,
                                "type": "translation",
                                "author": author,
                                "source": "translation",
                                "chunking_strategy": "semantic",
                                "chunk_index": idx,
                            }
                        ))
                else:
                    doc_text = f"{verse_ref} ({author})\n{translation}"
                    documents.append(GitaDocument(
                        id=f"{verse['id']}_trans_{author.replace(' ', '_')[:20]}",
                        text=doc_text,
                        metadata={
                            "chapter": verse['chapter'],
                            "verse": verse['verse'],
                            "verse_ref": verse_ref,
                            "type": "translation",
                            "author": author,
                            "source": "translation",
                            "chunking_strategy": "verse",
                        }
                    ))
        
        # Document 3+: Commentaries (if any)
        for author, commentary in verse.get('commentaries', {}).items():
            if commentary and len(commentary.strip()) > 50:
                # Truncate very long commentaries
                commentary_text = commentary[:2000] if len(commentary) > 2000 else commentary
                if chunking_strategy == "semantic":
                    chunks = _split_semantic_chunks(
                        commentary_text, max_chars=semantic_chunk_size)
                    if not chunks:
                        chunks = [commentary_text]
                    for idx, chunk in enumerate(chunks):
                        doc_text = f"{verse_ref} Commentary by {author}\n{chunk}"
                        documents.append(GitaDocument(
                            id=f"{verse['id']}_comm_{author.replace(' ', '_')[:20]}_c{idx}",
                            text=doc_text,
                            metadata={
                                "chapter": verse['chapter'],
                                "verse": verse['verse'],
                                "verse_ref": verse_ref,
                                "type": "commentary",
                                "author": author,
                                "source": "commentary",
                                "chunking_strategy": "semantic",
                                "chunk_index": idx,
                            }
                        ))
                else:
                    doc_text = f"{verse_ref} Commentary by {author}\n{commentary_text}"
                    documents.append(GitaDocument(
                        id=f"{verse['id']}_comm_{author.replace(' ', '_')[:20]}",
                        text=doc_text,
                        metadata={
                            "chapter": verse['chapter'],
                            "verse": verse['verse'],
                            "verse_ref": verse_ref,
                            "type": "commentary",
                            "author": author,
                            "source": "commentary",
                            "chunking_strategy": "verse",
                        }
                    ))
    
    return documents


def create_documents_from_situations(situations: Dict) -> List[GitaDocument]:
    """Create documents from life situation mappings for better retrieval."""
    documents = []
    
    for situation_id, data in situations.items():
        # Create a searchable text from the situation
        text = f"Life situation: {data['description']}\n"
        text += f"Related keywords: {', '.join(data['keywords'])}\n"
        text += f"Key Gita verses: {', '.join(data['key_verses'])}\n"
        text += f"Primary chapters: {', '.join(map(str, data['chapters']))}"
        
        documents.append(GitaDocument(
            id=f"situation_{situation_id}",
            text=text,
            metadata={
                "type": "life_situation",
                "situation_id": situation_id,
                "description": data['description'],
                "key_verses": ",".join(data['key_verses']),
                "keywords": ",".join(data['keywords'])
            }
        ))
    
    return documents


def create_documents_from_chapters(chapters: List[Dict]) -> List[GitaDocument]:
    """Create documents from chapter summaries."""
    documents = []
    
    for chapter in chapters:
        text = f"Bhagavad Gita Chapter {chapter['chapter']}: {chapter['name']}\n"
        text += f"Translation: {chapter['translation']}\n\n"
        text += f"Summary: {chapter['summary']}\n\n"
        text += f"Key themes: {', '.join(chapter['key_themes'])}"
        
        documents.append(GitaDocument(
            id=f"chapter_{chapter['chapter']}",
            text=text,
            metadata={
                "type": "chapter_summary",
                "chapter": chapter['chapter'],
                "name": chapter['name'],
                "translation": chapter['translation'],
                "themes": ",".join(chapter['key_themes'])
            }
        ))
    
    return documents


def build_vector_store(
    documents: List[GitaDocument],
    persist_dir: Path,
    embedding_model: str = EMBEDDING_MODEL,
    collection_name: str = COLLECTION_NAME,
    passage_prefix: str = "",
):
    """Build ChromaDB vector store from documents.

    passage_prefix: optional string prepended to each passage before embedding.
        Set to "Represent this passage for retrieval: " when you want to build
        a "symmetric" BGE index that expects the same instruction at query time.
        Leave empty for the default BGE asymmetric setup (query prefix only).
    """
    print("\n" + "="*60)
    print("BUILDING VECTOR STORE")
    print("="*60)

    # Initialize embedding model (runs on CPU)
    print(f"\nLoading embedding model: {embedding_model}")
    print("(This runs on CPU - no GPU needed)")
    if passage_prefix:
        print(f"Doc-side passage prefix: {passage_prefix!r}")
    encoder = SentenceTransformer(embedding_model, device="cpu")
    
    # Initialize ChromaDB
    print(f"\nInitializing ChromaDB at: {persist_dir}")
    persist_dir.mkdir(parents=True, exist_ok=True)
    
    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=Settings(anonymized_telemetry=False)
    )
    
    # Delete existing collection if exists
    try:
        client.delete_collection(collection_name)
        print(f"Deleted existing collection: {collection_name}")
    except:
        pass
    
    # Create new collection
    collection = client.create_collection(
        name=collection_name,
        metadata={"description": "Bhagavad Gita verses, translations, and commentaries"}
    )
    
    # Process in batches
    batch_size = 100
    total_batches = (len(documents) + batch_size - 1) // batch_size
    
    print(f"\nEmbedding {len(documents)} documents in {total_batches} batches...")
    
    for i in tqdm(range(0, len(documents), batch_size), desc="Processing batches"):
        batch = documents[i:i+batch_size]
        
        # Extract data
        ids = [doc.id for doc in batch]
        texts = [doc.text for doc in batch]
        metadatas = [doc.metadata for doc in batch]
        
        # Generate embeddings (optionally with BGE passage prefix)
        encode_inputs = (
            [f"{passage_prefix}{t}" for t in texts] if passage_prefix else texts
        )
        embeddings = encoder.encode(encode_inputs, show_progress_bar=False).tolist()
        
        # Add to collection
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
    
    print(f"\n✓ Vector store built with {collection.count()} documents")
    return client, collection, encoder


def test_retrieval(collection, encoder, query: str, k: int = 5):
    """Test retrieval with a sample query."""
    print(f"\n🔍 Test query: '{query}'")
    print("-" * 50)

    # Use the same embedding model used during indexing to avoid
    # collection/query embedding dimension mismatches.
    query_embedding = encoder.encode([query], show_progress_bar=False).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=k,
        include=["documents", "metadatas", "distances"]
    )
    
    for i, (doc, meta, dist) in enumerate(zip(
        results['documents'][0],
        results['metadatas'][0],
        results['distances'][0]
    )):
        print(f"\n{i+1}. [{meta.get('verse_ref', meta.get('type'))}] (distance: {dist:.3f})")
        print(f"   {doc[:200]}...")
    
    return results


def main():
    """Main function to build the vector store."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--embedding_model",
        type=str,
        default=EMBEDDING_MODEL,
        help="SentenceTransformer embedding model",
    )
    parser.add_argument(
        "--chunking_strategy",
        type=str,
        default="verse",
        choices=["verse", "semantic"],
        help="Verse-level chunks or semantic sentence-group chunks",
    )
    parser.add_argument(
        "--semantic_chunk_size",
        type=int,
        default=700,
        help="Max characters per semantic chunk",
    )
    parser.add_argument(
        "--collection_name",
        type=str,
        default="",
        help="Optional custom Chroma collection name",
    )
    parser.add_argument(
        "--passage_prefix",
        type=str,
        default="",
        help=(
            "Optional string prepended to every passage before embedding. "
            "Use 'Represent this passage for retrieval: ' to build a "
            "symmetric BGE index that pairs with the same instruction on "
            "the query side."
        ),
    )
    args = parser.parse_args()

    print("\n" + "="*60)
    print("🙏 GITA GURU LLM - VECTOR STORE BUILDER")
    print("="*60)
    
    # Check if processed data exists
    if not (PROCESSED_DATA_DIR / "gita_verses.json").exists():
        print("\n✗ Processed data not found!")
        print("Run this first: python src/data_processing/collect_gita_data.py")
        return
    
    # Load data
    print("\nLoading processed data...")
    verses, situations, chapters = load_processed_data()
    print(f"  - {len(verses)} verses")
    print(f"  - {len(situations)} life situations")
    print(f"  - {len(chapters)} chapter summaries")
    
    # Create documents
    print("\nCreating documents...")
    all_documents = []
    
    verse_docs = create_documents_from_verses(
        verses,
        chunking_strategy=args.chunking_strategy,
        semantic_chunk_size=args.semantic_chunk_size,
    )
    all_documents.extend(verse_docs)
    print(f"  - {len(verse_docs)} verse documents")
    
    situation_docs = create_documents_from_situations(situations)
    all_documents.extend(situation_docs)
    print(f"  - {len(situation_docs)} situation documents")
    
    chapter_docs = create_documents_from_chapters(chapters)
    all_documents.extend(chapter_docs)
    print(f"  - {len(chapter_docs)} chapter documents")
    
    print(f"\nTotal documents: {len(all_documents)}")
    
    # Build vector store
    prefix_suffix = "_ppfx" if args.passage_prefix else ""
    effective_collection_name = args.collection_name or (
        f"{COLLECTION_NAME}_{args.chunking_strategy}_"
        f"{_sanitize_model_name(args.embedding_model)}{prefix_suffix}"
    )
    print(f"\nCollection name: {effective_collection_name}")
    client, collection, encoder = build_vector_store(
        all_documents,
        VECTOR_STORE_DIR,
        embedding_model=args.embedding_model,
        collection_name=effective_collection_name,
        passage_prefix=args.passage_prefix,
    )
    
    # Test queries
    print("\n" + "="*60)
    print("TESTING RETRIEVAL")
    print("="*60)
    
    test_queries = [
        "I am feeling anxious about my job interview",
        "How to deal with anger and frustration",
        "My father passed away and I can't stop grieving",
        "What is my purpose in life",
        "How to find inner peace"
    ]
    
    for query in test_queries:
        test_retrieval(collection, encoder, query, k=3)
    
    print("\n" + "="*60)
    print("✓ VECTOR STORE READY!")
    print("="*60)
    print(f"\nVector store saved to: {VECTOR_STORE_DIR}")
    print("\nNext steps:")
    print("  1. Run: python app/gradio_app.py")


if __name__ == "__main__":
    main()
