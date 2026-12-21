import os
import json
from typing import List, Dict, Optional
import logging
from vector_embeddings import VectorEmbeddingSystem
from groq_llm import GroqLLMService, create_groq_service
from config import Config
from rag.models import ModelRegistry
from rag.llm.factory import create_llm_provider
from rag.pipeline.base import Pipeline, PipelineContext
from rag.pipeline.expander import LLMQueryExpander, NoOpQueryExpander
from rag.pipeline.retriever import Retriever
from rag.pipeline.reranker import CrossEncoderReranker, NoOpReranker
import warnings

# --- NEW IMPORT ---
# Try to import the CrossEncoder for reranking
try:
    from sentence_transformers import CrossEncoder  # type: ignore
    RERANKER_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    RERANKER_AVAILABLE = False
# --- END NEW IMPORT ---

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class RAGSystem:
    def __init__(self, vector_store_path="vector_store", use_groq=True, groq_model=None):
        """
        Initialize the RAG (Retrieval-Augmented Generation) system.
        
        Args:
            vector_store_path: Path to the vector store directory
            use_groq: Whether to use Groq LLM for response generation
            groq_model: Specific Groq model to use (optional)
        """
        self.vector_store_path = vector_store_path
        self.embedding_system = VectorEmbeddingSystem()

        # Load the vector store
        if not self.embedding_system.load_vector_store():
            logger.error("Failed to load vector store. Please generate embeddings first.")
            raise FileNotFoundError("Vector store not found. Run vector_embeddings.py first.")

        # Strategy: the provider is Groq when requested and available, else the template.
        self.llm = create_llm_provider("groq" if use_groq else "template",
                                       Config, model=groq_model or Config.GROQ_MODEL)

        # Reranker model is loaded once per process via the shared registry.
        self._reranker_model = ModelRegistry.get_cross_encoder()
        self._build_pipeline()

        logger.info("RAG system initialized successfully")

    # --- compatibility properties (previously plain attributes) ---
    @property
    def use_groq(self) -> bool:
        return self.llm.is_llm_backed

    @property
    def groq_service(self):
        return getattr(self.llm, "service", None)

    @property
    def reranker(self):
        """The CrossEncoder model, or None when reranking is disabled."""
        return self._reranker_model

    @reranker.setter
    def reranker(self, model) -> None:
        self._reranker_model = model
        self._build_pipeline()

    def _build_pipeline(self) -> None:
        """Assemble expander -> retriever -> reranker (Null Objects when disabled)."""
        self._expander = LLMQueryExpander(self.llm) if self.llm.is_llm_backed else NoOpQueryExpander()
        self._reranker = CrossEncoderReranker(self._reranker_model) if self._reranker_model else NoOpReranker()
        self.pipeline = Pipeline([self._expander, Retriever(self.embedding_system), self._reranker])

    def generate_query_variations(self, query: str, variation_count: int = 3) -> List[str]:
        """
        PRE-RETRIEVAL: Multi-Query Expansion powered by the LLM provider.
        Returns a deduplicated list of queries including the original.
        """
        return self.llm.expand_query(query, variation_count)

    def retrieve_relevant_documents(self, query: str, k: int = 5) -> List[Dict]:
        """
        Retrieve and rerank relevant documents for a given query by running the
        pipeline: query expansion -> vector retrieval -> reranking.
        """
        logger.info(f"Searching for: '{query}'")
        ctx = self.pipeline.run(PipelineContext(query=query, k=k))
        return ctx.results

    def format_context(self, results: List[Dict]) -> str:
        """
        Format retrieved documents into a context string.
        
        Args:
            results: List of search results
            
        Returns:
            Formatted context string
        """
        if not results:
            return "No relevant information found."
        
        context_parts = []
        for i, result in enumerate(results, 1):
            title = result.get('title', 'Unknown Title')
            url = result.get('url', 'Unknown URL')
            chunk_text = result.get('chunk_text', '')
            
            # Use rerank_score if available, else similarity_score
            score = result.get('rerank_score', result.get('similarity_score', 0))
            score_type = "Rerank Score" if 'rerank_score' in result else "Relevance Score"
            
            context_part = f"[Source {i}]\n"
            context_part += f"Title: {title}\n"
            context_part += f"URL: {url}\n"
            context_part += f"{score_type}: {score:.3f}\n"
            context_part += f"Content: {chunk_text}\n"
            context_part += "-" * 50 + "\n"
            
            context_parts.append(context_part)
        
        return "\n".join(context_parts)
    
    def generate_response(self, query: str, context: str) -> str:
        """
        Generate a response using the retrieved context.
        Delegates to the configured LLMProvider (Groq or the template fallback).
        
        Args:
            query: User query
            context: Retrieved context
            
        Returns:
            Generated response
        """
        if "No relevant information found" in context:
            return f"I couldn't find specific information about '{query}' in the NIT Kurukshetra website. Please try rephrasing your question or ask about different topics like academics, admissions, departments, or facilities."
        
        return self.llm.generate_answer(query, context, Config.MAX_RESPONSE_TOKENS)

    def answer_query(self, query: str, k: int = 10) -> Dict:
        """
        Answer a user query using the RAG system.
        
        Args:
            query: User query
            k: Number of documents to retrieve
            
        Returns:
            Dictionary containing the answer and metadata
        """
        try:
            logger.info(f"Starting query processing for: '{query}'")
            
            # Check if vector store is loaded
            if not self.embedding_system.metadata:
                return {
                    "query": query,
                    "response": "Vector store is not loaded. Please ensure embeddings have been generated first.",
                    "sources": [],
                    "num_sources": 0
                }
            
            # Retrieve relevant documents (now with reranking)
            logger.info("Retrieving relevant documents...")
            results = self.retrieve_relevant_documents(query, k)
            
            # Format context
            logger.info("Formatting context...")
            context = self.format_context(results)
            
            # Generate response
            logger.info("Generating response...")
            response = self.generate_response(query, context)
            
            return {
                "query": query,
                "response": response,
                "sources": [
                    {
                        "title": r.get('title', 'Unknown'),
                        "url": r.get('url', 'Unknown'),
                        # Use rerank_score if available, else similarity_score
                        "score": r.get('rerank_score', r.get('similarity_score', 0)),
                        "score_type": "rerank" if 'rerank_score' in r else "similarity",
                        "content_preview": r.get('chunk_text', '')[:200] + "..." if len(r.get('chunk_text', '')) > 200 else r.get('chunk_text', '')
                    }
                    for r in results
                ],
                "num_sources": len(results)
            }
            
        except Exception as e:
            error_msg = str(e) if str(e).strip() else f"Error of type {type(e).__name__}"
            logger.error(f"Error processing query '{query}': {error_msg}")
            
            return {
                "query": query,
                "response": f"Sorry, I encountered an error while processing your query: {error_msg}. Please try a different question or check if the vector store is properly set up.",
                "sources": [],
                "num_sources": 0
            }
    
    def get_system_stats(self) -> Dict:
        """Get statistics about the RAG system."""
        stats = self.embedding_system.get_stats()
        
        # Add LLM provider and reranker information
        stats.update({
            "groq_enabled": self.llm.is_llm_backed,
            "groq_model": self.llm.model if self.llm.is_llm_backed else None,
            "groq_available": self.llm.is_llm_backed,
            "reranker_enabled": self._reranker.enabled
        })
        
        return stats
    
    def interactive_mode(self):
        """Run the RAG system in interactive mode."""
        print("\n" + "="*60)
        print("🤖 NIT Kurukshetra RAG Assistant")
        print("="*60)
        print("Ask questions about NIT Kurukshetra!")
        print("Examples:")
        print("• What are the admission requirements?")
        print("• Tell me about the computer science department")
        print("• What facilities are available?")
        print("• How to apply for courses?")
        print("\nType 'quit' or 'exit' to stop.")
        
        # Show system status
        if self.llm.is_llm_backed:
            print(f"🧠 Powered by Groq LLM ({self.llm.model})")
        else:
            print("📝 Using template-based responses")
        
        if self._reranker.enabled:
            print("✨ Reranking enabled (for better accuracy)")
        else:
            print("⚠️  Reranking disabled (falling back to standard search)")
            
        print("="*60)
        
        while True:
            try:
                query = input("\n❓ Your question: ").strip()
                
                if query.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                
                if not query:
                    print("Please enter a question.")
                    continue
                
                print("\n🔍 Searching and Reranking...")
                result = self.answer_query(query)
                
                print(f"\n💬 Answer:")
                print("-" * 40)
                print(result['response'])
                
                if result['sources']:
                    print(f"\n📚 Sources ({result['num_sources']}):")
                    for i, source in enumerate(result['sources'][:3], 1):  # Show top 3
                        score_type = "Rerank Score" if source['score_type'] == 'rerank' else "Score"
                        print(f"{i}. {source['title']} ({score_type}: {source['score']:.3f})")
                        print(f"   URL: {source['url']}")
                        print(f"   Preview: {source['content_preview']}")
                        print()
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")


def main():
    """Main function to run the RAG system."""
    try:
        # Check Groq configuration
        if not Config.validate_groq_config():
            print("\n⚠️  Groq LLM will not be available. The system will use template-based responses.")
            use_groq = False
        else:
            use_groq = True
        
        # Initialize RAG system
        rag = RAGSystem(use_groq=use_groq)
        
        # Show system stats
        stats = rag.get_system_stats()
        print(f"📊 System Statistics:")
        print(f"   Total chunks: {stats['total_chunks']}")
        print(f"   Unique documents: {stats['unique_documents']}")
        print(f"   Total words: {stats['total_words']}")
        print(f"   Embedding Model: {stats['model_name']}")
        print(f"   Groq LLM: {'✅ Enabled' if stats['groq_enabled'] and stats['groq_available'] else '❌ Disabled'}")
        if stats['groq_model']:
            print(f"   Groq Model: {stats['groq_model']}")
        # --- NEW STAT ---
        print(f"   Reranker:   {'✅ Enabled' if stats['reranker_enabled'] else '❌ Disabled'}")
        
        # Run interactive mode
        rag.interactive_mode()
        
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("Please run the following commands first:")
        print("1. python scraper.py")
        print("2. python vector_embeddings.py")
    except Exception as e:
        logger.error(f"Error initializing RAG system: {e}")


if __name__ == "__main__":
    main()
