"""
Enhanced RAG Pipeline with keyword-based search improvements.

This module extends the basic RAG pipeline with keyword enhancement
for better search accuracy on domain-specific queries.
"""
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime
import numpy as np

from app.rag_pipeline import RAGPipeline
from app.keyword_enhancer import KeywordEnhancer
from app.database import DatabaseManager
from app.config import settings
from app.logging_config import get_logger, log_performance
from app.exceptions import RAGPipelineError, ModelNotInitializedError

logger = get_logger(__name__)


class EnhancedRAGPipeline(RAGPipeline):
    """
    Enhanced RAG Pipeline with keyword-based search improvements.
    
    Extends the base RAG pipeline with:
    - Keyword-based query enhancement
    - Multiple search strategies
    - Weighted result combination
    - Domain-specific optimizations for contract documents
    """
    
    def __init__(self, database_manager: Optional[DatabaseManager] = None):
        """
        Initialize Enhanced RAG Pipeline.
        
        Args:
            database_manager: Optional database manager instance
        """
        super().__init__(database_manager)
        self.keyword_enhancer = KeywordEnhancer()
        logger.info("Enhanced RAG Pipeline initialized with keyword enhancement")
    
    def search_context_enhanced(self, file_id: str, query: str, 
                              top_k: Optional[int] = None) -> List[str]:
        """
        Enhanced context search using multiple keyword-enhanced queries.
        
        This method:
        1. Creates multiple query variants with keyword enhancement
        2. Performs search with each variant
        3. Combines and deduplicates results
        4. Returns top-k most relevant chunks
        
        Args:
            file_id: File identifier to search within
            query: User's question/query
            top_k: Number of top chunks to return
            
        Returns:
            List of relevant text chunks ordered by relevance
        """
        if not self._models_initialized:
            raise ModelNotInitializedError("RAG Pipeline models")
        
        if top_k is None:
            top_k = settings.top_k
        
        start_time = datetime.utcnow()
        
        try:
            logger.info(f"Enhanced context search: file_id={file_id}, query='{query[:50]}...', top_k={top_k}")
            
            # Create multiple query variants
            query_variants = self.keyword_enhancer.create_multiple_search_queries(query)
            logger.debug(f"Created {len(query_variants)} query variants")
            
            # Collect results from all variants
            all_results = []
            
            for i, (variant_query, weight) in enumerate(query_variants):
                logger.debug(f"Searching with variant {i+1}: '{variant_query[:50]}...' (weight: {weight})")
                
                try:
                    # Search with this variant
                    variant_results = self._search_single_query(file_id, variant_query, top_k * 2)
                    
                    # Apply weight to scores and add to results
                    for chunk_text, score in variant_results:
                        weighted_score = score * weight
                        all_results.append((chunk_text, weighted_score, i))
                        
                except Exception as e:
                    logger.warning(f"Search failed for variant {i+1}: {e}")
                    continue
            
            # Combine and deduplicate results
            combined_results = self._combine_search_results(all_results, top_k)
            
            # Extract just the text chunks
            context_chunks = [chunk_text for chunk_text, _ in combined_results]
            
            total_time = (datetime.utcnow() - start_time).total_seconds()
            logger.info(f"Enhanced search completed: {len(context_chunks)} chunks ({total_time:.3f}s)")
            
            # Log performance
            log_performance(
                "enhanced_context_search",
                total_time,
                file_id=file_id,
                query_length=len(query),
                query_variants=len(query_variants),
                total_results=len(all_results),
                final_chunks=len(context_chunks)
            )
            
            return context_chunks
            
        except Exception as e:
            total_time = (datetime.utcnow() - start_time).total_seconds()
            logger.error(f"Enhanced search failed: {e} ({total_time:.3f}s)")
            
            # Fallback to basic search
            logger.info("Falling back to basic search")
            return super().search_context(file_id, query, top_k)
    
    def _search_single_query(self, file_id: str, query: str, top_k: int) -> List[Tuple[str, float]]:
        """
        Perform search with a single query variant.
        
        Args:
            file_id: File identifier
            query: Query text
            top_k: Number of results to return
            
        Returns:
            List of (chunk_text, score) tuples
        """
        try:
            # Create embedding for query
            query_embedding = self.embedding_model.encode(query)
            
            # Search in vector store
            search_results = self.vector_store.search(file_id, query_embedding, top_k)
            
            return search_results
            
        except Exception as e:
            logger.warning(f"Single query search failed: {e}")
            return []
    
    def _combine_search_results(self, all_results: List[Tuple[str, float, int]], 
                               top_k: int) -> List[Tuple[str, float]]:
        """
        Combine and deduplicate search results from multiple queries.
        
        Args:
            all_results: List of (chunk_text, weighted_score, variant_index) tuples
            top_k: Number of final results to return
            
        Returns:
            List of (chunk_text, final_score) tuples, deduplicated and sorted
        """
        # Group results by chunk text and combine scores
        chunk_scores = {}
        
        for chunk_text, score, variant_idx in all_results:
            if chunk_text in chunk_scores:
                # Take maximum score for duplicate chunks
                chunk_scores[chunk_text] = max(chunk_scores[chunk_text], score)
            else:
                chunk_scores[chunk_text] = score
        
        # Sort by score and return top-k
        sorted_results = sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)
        
        logger.debug(f"Combined {len(all_results)} results into {len(sorted_results)} unique chunks")
        
        return sorted_results[:top_k]
    
    def process_question_enhanced(self, file_id: str, question: str) -> str:
        """
        Enhanced question processing with keyword-based improvements.
        
        Args:
            file_id: File identifier to search within
            question: User's question
            
        Returns:
            Generated answer text
        """
        start_time = datetime.utcnow()
        
        try:
            logger.info(f"Enhanced question processing: file_id={file_id}")
            
            # Analyze question for keyword enhancement
            enhanced_query, matched_rules = self.keyword_enhancer.enhance_query(question)
            
            if matched_rules:
                logger.info(f"Applied keyword rules: {', '.join(matched_rules)}")
            
            # Search for relevant context using enhanced method
            context = self.search_context_enhanced(file_id, question)
            
            if not context:
                logger.warning(f"No relevant context found for question in file {file_id}")
                return "Извините, я не смог найти релевантную информацию в документе для ответа на ваш вопрос."
            
            # Generate answer with context
            answer = self.generate_answer(question, context)
            
            total_time = (datetime.utcnow() - start_time).total_seconds()
            logger.info(f"Enhanced question processing completed ({total_time:.3f}s)")
            
            # Log performance
            log_performance(
                "enhanced_question_processing",
                total_time,
                file_id=file_id,
                question_length=len(question),
                matched_rules=len(matched_rules),
                context_chunks=len(context),
                answer_length=len(answer)
            )
            
            return answer
            
        except Exception as e:
            total_time = (datetime.utcnow() - start_time).total_seconds()
            logger.error(f"Enhanced question processing failed: {e} ({total_time:.3f}s)")
            
            # Fallback to basic processing
            logger.info("Falling back to basic question processing")
            return super().process_question(file_id, question)
    
    def analyze_query_keywords(self, query: str) -> Dict[str, Any]:
        """
        Analyze query for keyword patterns and enhancement opportunities.
        
        Args:
            query: User query to analyze
            
        Returns:
            Dictionary with analysis results
        """
        try:
            # Get enhanced query and matched rules
            enhanced_query, matched_rules = self.keyword_enhancer.enhance_query(query)
            
            # Get contract-specific terms
            contract_terms = self.keyword_enhancer.get_contract_specific_terms(query)
            
            # Get query variants
            query_variants = self.keyword_enhancer.create_multiple_search_queries(query)
            
            analysis = {
                "original_query": query,
                "enhanced_query": enhanced_query,
                "matched_rules": matched_rules,
                "contract_terms": contract_terms,
                "query_variants": len(query_variants),
                "enhancement_applied": enhanced_query != query,
                "keyword_rules_available": len(self.keyword_enhancer.rules)
            }
            
            logger.debug(f"Query analysis completed: {len(matched_rules)} rules matched")
            return analysis
            
        except Exception as e:
            logger.error(f"Query analysis failed: {e}")
            return {
                "original_query": query,
                "error": str(e)
            }
    
    def get_enhancement_status(self) -> Dict[str, Any]:
        """
        Get status of keyword enhancement system.
        
        Returns:
            Dictionary with enhancement system status
        """
        try:
            base_status = super().get_pipeline_status()
            
            enhancement_status = {
                "keyword_enhancer_loaded": True,
                "keyword_rules": self.keyword_enhancer.get_rules_summary(),
                "enhancement_features": [
                    "Multiple query variants",
                    "Keyword-based boosting",
                    "Contract-specific terms",
                    "Weighted result combination"
                ]
            }
            
            # Combine with base status
            base_status.update(enhancement_status)
            return base_status
            
        except Exception as e:
            logger.error(f"Failed to get enhancement status: {e}")
            return {
                "keyword_enhancer_loaded": False,
                "error": str(e)
            }