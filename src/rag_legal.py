"""
Legal RAG - Unified Retrieval-Augmented Generation for Legal Documents

This module provides indexing and retrieval for:
- Statutory provisions (FSS Act, IPC, CrPC, etc.)
- Legal precedents (case law)

The agent uses only the search() method. Indexing is done separately.
"""

from typing import List, Optional, Literal
from pydantic import BaseModel
import os
import re
import uuid
import asyncio
from openai import AsyncOpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue
)


class LegalDocument(BaseModel):
    """Schema for a legal document (provision or precedent)."""
    doc_type: Literal["provision", "precedent"]
    content: str
    metadata: dict
    # metadata examples:
    # provision: {"act_name": "FSS Act 2006", "section": "59", "title": "Penalty for unsafe food"}
    # precedent: {"citation": "Pyare Lal v. State", "court": "Supreme Court", "year": 1963, "holding": "..."}


class SearchResult(BaseModel):
    """Schema for a search result."""
    doc_type: Literal["provision", "precedent"]
    content: str
    metadata: dict
    score: float


class LegalRAG:
    """
    Unified RAG for legal database - provisions and precedents together.
    
    Usage:
        rag = LegalRAG(config)
        
        # Indexing (done separately, not by agent)
        await rag.index_documents(documents)
        
        # Retrieval (used by agent)
        results = await rag.search("food adulteration penalty")
    """
    
    def __init__(self, config: dict = None):
        """
        Initialize the Legal RAG.
        
        Args:
            config: {
                "collection_name": "legal_db",
                "embedding_model": "text-embedding-3-large",
                "embedding_dim": 3072,
                "qdrant_host": "localhost",
                "qdrant_port": 6333
            }
        """
        self.config = config or {
            "collection_name": "legal_db",
            "embedding_model": "text-embedding-3-large",
            "embedding_dim": 3072,
            "qdrant_host": "localhost",
            "qdrant_port": 6333
        }
        
        # Initialize clients
        self._client: Optional[QdrantClient] = None
        self._openai: Optional[AsyncOpenAI] = None
        self._initialized = False
    
    def _ensure_initialized(self):
        """Ensure clients are initialized."""
        if not self._initialized:
            self._client = QdrantClient(
                host=self.config.get("qdrant_host", "localhost"),
                port=self.config.get("qdrant_port", 6333)
            )
            self._openai = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            self._initialized = True
    
    async def _get_embedding(self, text: str) -> List[float]:
        """Generate embedding for text using OpenAI."""
        self._ensure_initialized()
        response = await self._openai.embeddings.create(
            model=self.config.get("embedding_model", "text-embedding-3-large"),
            input=text
        )
        return response.data[0].embedding
    
    async def _get_embeddings_batch(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        """Generate embeddings for multiple texts in batches."""
        self._ensure_initialized()
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = await self._openai.embeddings.create(
                model=self.config.get("embedding_model", "text-embedding-3-large"),
                input=batch
            )
            all_embeddings.extend([d.embedding for d in response.data])
        
        return all_embeddings
    
    def _ensure_collection(self):
        """Create collection if it doesn't exist."""
        self._ensure_initialized()
        collection_name = self.config.get("collection_name", "legal_db")
        
        collections = self._client.get_collections().collections
        exists = any(c.name == collection_name for c in collections)
        
        if not exists:
            self._client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=self.config.get("embedding_dim", 3072),
                    distance=Distance.COSINE
                )
            )
            print(f"Created collection: {collection_name}")
        
        return collection_name
    
    # =========================================================================
    # INDEXING METHODS (NOT USED BY AGENT - Used for building the database)
    # =========================================================================
    
    async def index_documents(self, documents: List[LegalDocument], batch_size: int = 50) -> dict:
        """
        Index legal documents into the vector database.
        
        Args:
            documents: List of LegalDocument objects
            batch_size: Number of documents to process at once
                
        Returns:
            dict: {"indexed": count, "errors": errors}
        """
        collection_name = self._ensure_collection()
        indexed = 0
        errors = []
        
        # Process in batches
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            
            try:
                # Generate embeddings for batch
                texts = [doc.content for doc in batch]
                embeddings = await self._get_embeddings_batch(texts)
                
                # Create points
                points = []
                for j, (doc, embedding) in enumerate(zip(batch, embeddings)):
                    point_id = str(uuid.uuid4())
                    points.append(PointStruct(
                        id=point_id,
                        vector=embedding,
                        payload={
                            "doc_type": doc.doc_type,
                            "content": doc.content,
                            **doc.metadata
                        }
                    ))
                
                # Upsert to Qdrant
                self._client.upsert(
                    collection_name=collection_name,
                    points=points
                )
                indexed += len(batch)
                print(f"Indexed {indexed}/{len(documents)} documents...")
                
            except Exception as e:
                errors.append({"batch": i, "error": str(e)})
                print(f"Error indexing batch {i}: {e}")
        
        return {"indexed": indexed, "errors": errors}
    
    async def build_index(self) -> dict:
        """
        Build or rebuild the vector index.
        
        Returns:
            dict: {"status": "success", "documents": count}
        """
        self._ensure_initialized()
        collection_name = self.config.get("collection_name", "legal_db")
        
        try:
            info = self._client.get_collection(collection_name)
            return {
                "status": "success",
                "documents": info.points_count,
                "vectors_count": info.vectors_count
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}
    
    async def delete_collection(self) -> bool:
        """
        Delete the entire collection and start fresh.
        
        Returns:
            bool: True if successful
        """
        self._ensure_initialized()
        collection_name = self.config.get("collection_name", "legal_db")
        
        try:
            self._client.delete_collection(collection_name)
            print(f"Deleted collection: {collection_name}")
            return True
        except Exception as e:
            print(f"Error deleting collection: {e}")
            return False
    
    # =========================================================================
    # RETRIEVAL METHODS (USED BY AGENT)
    # =========================================================================
    
    async def search(
        self,
        query: str,
        doc_type: Optional[Literal["provision", "precedent", "all"]] = "all",
        k: int = 5
    ) -> List[SearchResult]:
        """
        Search the unified legal database.
        
        Args:
            query: Natural language search query
            doc_type: Filter by document type ("provision", "precedent", "all")
            k: Maximum number of results to return
        
        Returns:
            List of SearchResult objects
        """
        self._ensure_initialized()
        collection_name = self.config.get("collection_name", "legal_db")
        
        # Check if collection exists
        try:
            collections = self._client.get_collections().collections
            if not any(c.name == collection_name for c in collections):
                print(f"Collection '{collection_name}' not found. Returning empty results.")
                return []
        except Exception as e:
            print(f"Error checking collection: {e}")
            return []
        
        # Generate query embedding
        query_embedding = await self._get_embedding(query)
        
        # Build filter if doc_type specified
        search_filter = None
        if doc_type and doc_type != "all":
            search_filter = Filter(
                must=[
                    FieldCondition(
                        key="doc_type",
                        match=MatchValue(value=doc_type)
                    )
                ]
            )
        
        # Search
        results = self._client.search(
            collection_name=collection_name,
            query_vector=query_embedding,
            query_filter=search_filter,
            limit=k
        )
        
        # Convert to SearchResult objects
        search_results = []
        for hit in results:
            payload = hit.payload
            search_results.append(SearchResult(
                doc_type=payload.get("doc_type", "provision"),
                content=payload.get("content", ""),
                metadata={k: v for k, v in payload.items() if k not in ["doc_type", "content"]},
                score=hit.score
            ))
        
        return search_results
    
    async def get_document_by_id(self, doc_id: str) -> Optional[LegalDocument]:
        """
        Retrieve a specific document by its ID.
        
        Args:
            doc_id: Unique document identifier
            
        Returns:
            LegalDocument if found, None otherwise
        """
        self._ensure_initialized()
        collection_name = self.config.get("collection_name", "legal_db")
        
        try:
            points = self._client.retrieve(
                collection_name=collection_name,
                ids=[doc_id]
            )
            
            if points:
                payload = points[0].payload
                return LegalDocument(
                    doc_type=payload.get("doc_type", "provision"),
                    content=payload.get("content", ""),
                    metadata={k: v for k, v in payload.items() if k not in ["doc_type", "content"]}
                )
        except Exception as e:
            print(f"Error retrieving document: {e}")
        
        return None
    
    # =========================================================================
    # UTILITY METHODS
    # =========================================================================
    
    async def get_collection_stats(self) -> dict:
        """
        Get statistics about the indexed collection.
        
        Returns:
            dict: Collection statistics
        """
        self._ensure_initialized()
        collection_name = self.config.get("collection_name", "legal_db")
        
        try:
            info = self._client.get_collection(collection_name)
            
            # Count by doc_type
            provisions_count = self._client.count(
                collection_name=collection_name,
                count_filter=Filter(
                    must=[FieldCondition(key="doc_type", match=MatchValue(value="provision"))]
                )
            ).count
            
            precedents_count = self._client.count(
                collection_name=collection_name,
                count_filter=Filter(
                    must=[FieldCondition(key="doc_type", match=MatchValue(value="precedent"))]
                )
            ).count
            
            return {
                "total_documents": info.points_count,
                "provisions": provisions_count,
                "precedents": precedents_count,
                "collection_name": collection_name,
                "vector_size": info.config.params.vectors.size
            }
        except Exception as e:
            return {"error": str(e)}
    
    def is_initialized(self) -> bool:
        """Check if the RAG system is properly initialized."""
        return self._initialized and self._client is not None


# =============================================================================
# DOCUMENT PARSING UTILITIES
# =============================================================================

def parse_legal_act(
    text: str,
    act_name: str = "Food Safety and Standards Act, 2006",
    act_short: str = "FSS Act 2006"
) -> List[LegalDocument]:
    """
    Parse a legal act text file into LegalDocument chunks.
    
    Splits by sections (### markers) while preserving context.
    
    Args:
        text: Full text of the legal act
        act_name: Full name of the act
        act_short: Short name for metadata
        
    Returns:
        List of LegalDocument objects
    """
    documents = []
    
    # Split by section headers (### Section X. Title.-)
    section_pattern = r'###\s+(\d+[\w]*)\.\s+([^-\n]+)-?\n'
    
    # Find all sections
    sections = re.split(r'(?=###\s+\d)', text)
    
    for section_text in sections:
        section_text = section_text.strip()
        if not section_text:
            continue
        
        # Extract section number and title
        header_match = re.match(r'###\s+(\d+[\w]*)\.\s+([^-\n]+)', section_text)
        
        if header_match:
            section_num = header_match.group(1).strip()
            section_title = header_match.group(2).strip().rstrip('.-')
            
            # Clean content
            content = section_text.strip()
            
            # Skip very short sections
            if len(content) < 50:
                continue
            
            documents.append(LegalDocument(
                doc_type="provision",
                content=content,
                metadata={
                    "act_name": act_name,
                    "act_short": act_short,
                    "section": section_num,
                    "title": section_title
                }
            ))
    
    # Also add chapter summaries
    chapter_pattern = r'##\s+Chapter\s+([IVX]+)\s*\n+##\s+([^\n]+)'
    chapters = re.findall(chapter_pattern, text)
    
    for chapter_num, chapter_title in chapters:
        # Find chapter content (between this chapter and next)
        chapter_start = text.find(f"## Chapter {chapter_num}")
        next_chapter = text.find("## Chapter", chapter_start + 1)
        
        if next_chapter == -1:
            chapter_content = text[chapter_start:chapter_start + 500]
        else:
            chapter_content = text[chapter_start:min(chapter_start + 1000, next_chapter)]
        
        documents.append(LegalDocument(
            doc_type="provision",
            content=f"Chapter {chapter_num}: {chapter_title.strip()}\n\n{chapter_content[:500]}...",
            metadata={
                "act_name": act_name,
                "act_short": act_short,
                "section": f"Chapter {chapter_num}",
                "title": chapter_title.strip(),
                "is_chapter_summary": True
            }
        ))
    
    return documents


def parse_definitions_section(
    text: str,
    act_name: str = "Food Safety and Standards Act, 2006",
    act_short: str = "FSS Act 2006"
) -> List[LegalDocument]:
    """
    Parse the definitions section into individual definition documents.
    
    Args:
        text: Full text of the legal act
        act_name: Full name of the act
        act_short: Short name for metadata
        
    Returns:
        List of LegalDocument objects for definitions
    """
    documents = []
    
    # Find definitions section
    def_start = text.find("### 3. Definitions")
    if def_start == -1:
        return documents
    
    # Find end of definitions (next section)
    def_end = text.find("###", def_start + 10)
    if def_end == -1:
        def_end = def_start + 10000
    
    definitions_text = text[def_start:def_end]
    
    # Parse individual definitions - pattern: (letter)"term" means...
    def_pattern = r'\(([a-z]{1,2})\)"([^"]+)"([^(]+?)(?=\([a-z]{1,2}\)"|$)'
    
    matches = re.findall(def_pattern, definitions_text, re.DOTALL)
    
    for letter, term, definition in matches:
        content = f'Section 3({letter}): "{term}" - {definition.strip()}'
        
        documents.append(LegalDocument(
            doc_type="provision",
            content=content,
            metadata={
                "act_name": act_name,
                "act_short": act_short,
                "section": f"3({letter})",
                "title": f"Definition: {term}",
                "is_definition": True,
                "defined_term": term
            }
        ))
    
    return documents


# =============================================================================
# GLOBAL INSTANCE MANAGEMENT
# =============================================================================

_rag_instance: Optional[LegalRAG] = None


def get_rag_instance() -> Optional[LegalRAG]:
    """Get the global RAG instance."""
    return _rag_instance


def initialize_rag(config: dict = None) -> LegalRAG:
    """
    Initialize the global RAG instance.
    
    Args:
        config: RAG configuration dictionary
        
    Returns:
        LegalRAG: The initialized instance
    """
    global _rag_instance
    _rag_instance = LegalRAG(config)
    return _rag_instance
