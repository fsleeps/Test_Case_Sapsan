"""
Keyword Enhancement module for improving RAG search with domain-specific keywords.

This module provides keyword-based query enhancement to improve search accuracy
for specific types of questions about contracts and legal documents.
"""
import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from app.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class KeywordRule:
    """Represents a keyword rule for query enhancement."""
    keywords: List[str]  # Keywords to match in query
    boost_terms: List[str]  # Terms to add/boost in search
    description: str  # Description of the rule
    weight: float = 1.0  # Weight for boosting


class KeywordEnhancer:
    """
    Enhances search queries with domain-specific keywords for better retrieval.
    
    This class identifies specific types of questions and adds relevant keywords
    to improve semantic search accuracy for legal/contract documents.
    """
    
    def __init__(self):
        """Initialize with predefined keyword rules."""
        self.rules = self._initialize_rules()
    
    def _initialize_rules(self) -> List[KeywordRule]:
        """Initialize predefined keyword rules for contract documents."""
        return [
            # Contract identification rules
            KeywordRule(
                keywords=["номер", "дата", "договор", "договора"],
                boost_terms=["договор", "номер", "дата", "от", "№", "PC-P"],
                description="Contract number and date identification",
                weight=2.0
            ),
            
            # Contract subject rules
            KeywordRule(
                keywords=["предмет", "договора", "предмет договора"],
                boost_terms=["ПРЕДМЕТ ДОГОВОРА", "предмет договора", "предмет", "обязуется", "услуга", "услугу", "разработке программного обеспечения", "разработка"],
                description="Contract subject identification",
                weight=2.5
            ),
            
            # Penalty and sanctions rules
            KeywordRule(
                keywords=["штрафные", "санкции", "штраф", "пени", "поставщик"],
                boost_terms=["штрафы, пени или иные санкции", "штрафы", "пени", "санкции", "нарушение договорных обязательств", "поставщик", "письменном виде известит", "взыскать"],
                description="Penalty sanctions for supplier",
                weight=2.5
            ),
            
            KeywordRule(
                keywords=["штрафные", "санкции", "штраф", "пени", "покупатель", "заказчик"],
                boost_terms=["штрафы, пени или иные санкции", "штрафы", "пени", "санкции", "нарушение договорных обязательств", "покупатель", "заказчик", "письменном виде известит", "взыскать"],
                description="Penalty sanctions for buyer",
                weight=2.5
            ),
            
            # General contract terms
            KeywordRule(
                keywords=["условия", "договор", "обязательства"],
                boost_terms=["условия", "договор", "обязательства", "сторона", "стороны"],
                description="General contract terms",
                weight=1.5
            ),
            
            # Payment terms
            KeywordRule(
                keywords=["оплата", "платеж", "стоимость", "цена"],
                boost_terms=["оплата", "платеж", "стоимость", "цена", "рублей", "сумма"],
                description="Payment terms",
                weight=1.5
            ),
            
            # Delivery and performance
            KeywordRule(
                keywords=["поставка", "выполнение", "срок", "сроки"],
                boost_terms=["поставка", "выполнение", "срок", "сроки", "исполнение"],
                description="Delivery and performance terms",
                weight=1.5
            ),
            
            # Parties identification
            KeywordRule(
                keywords=["исполнитель", "заказчик", "поставщик", "покупатель"],
                boost_terms=["исполнитель", "заказчик", "поставщик", "покупатель", "сторона"],
                description="Contract parties identification",
                weight=1.5
            )
        ]
    
    def enhance_query(self, query: str) -> Tuple[str, List[str]]:
        """
        Enhance query with relevant keywords based on detected patterns.
        
        Args:
            query: Original user query
            
        Returns:
            Tuple of (enhanced_query, matched_rules_descriptions)
        """
        query_lower = query.lower()
        matched_rules = []
        boost_terms = set()
        
        logger.debug(f"Analyzing query for keyword enhancement: '{query}'")
        
        # Check each rule
        for rule in self.rules:
            if self._matches_rule(query_lower, rule):
                matched_rules.append(rule.description)
                # Add boost terms with weight consideration
                for term in rule.boost_terms:
                    boost_terms.add(term)
                
                logger.debug(f"Matched rule: {rule.description}")
        
        # Create enhanced query
        if boost_terms:
            # Add boost terms to original query
            enhanced_query = query + " " + " ".join(boost_terms)
            logger.info(f"Query enhanced with {len(boost_terms)} boost terms from {len(matched_rules)} rules")
        else:
            enhanced_query = query
            logger.debug("No keyword rules matched, using original query")
        
        return enhanced_query, matched_rules
    
    def _matches_rule(self, query_lower: str, rule: KeywordRule) -> bool:
        """
        Check if query matches a specific keyword rule.
        
        Args:
            query_lower: Lowercase query text
            rule: Keyword rule to check
            
        Returns:
            True if rule matches, False otherwise
        """
        # Check if any combination of keywords appears in query
        keyword_matches = 0
        for keyword in rule.keywords:
            if keyword.lower() in query_lower:
                keyword_matches += 1
        
        # Rule matches if at least 2 keywords match, or 1 keyword for specific cases
        if len(rule.keywords) <= 2:
            return keyword_matches >= 1
        else:
            return keyword_matches >= 2
    
    def get_contract_specific_terms(self, query: str) -> List[str]:
        """
        Extract contract-specific terms that should be prioritized in search.
        
        Args:
            query: User query
            
        Returns:
            List of contract-specific terms found in query
        """
        contract_terms = [
            "договор", "номер", "дата", "предмет", "штраф", "санкции", "пени",
            "исполнитель", "заказчик", "поставщик", "покупатель", "оплата",
            "поставка", "срок", "обязательства", "условия", "PC-P"
        ]
        
        query_lower = query.lower()
        found_terms = []
        
        for term in contract_terms:
            if term in query_lower:
                found_terms.append(term)
        
        return found_terms
    
    def create_multiple_search_queries(self, original_query: str) -> List[Tuple[str, float]]:
        """
        Create multiple search queries with different keyword combinations.
        
        This allows for multiple search attempts with different keyword emphasis.
        
        Args:
            original_query: Original user query
            
        Returns:
            List of tuples (query_variant, weight)
        """
        queries = [(original_query, 1.0)]  # Original query with base weight
        
        # Enhanced query with all relevant keywords
        enhanced_query, matched_rules = self.enhance_query(original_query)
        if enhanced_query != original_query:
            queries.append((enhanced_query, 1.5))
        
        # Contract-specific terms query
        contract_terms = self.get_contract_specific_terms(original_query)
        if contract_terms:
            terms_query = " ".join(contract_terms)
            queries.append((terms_query, 1.2))
        
        # Specific patterns for common questions
        query_lower = original_query.lower()
        
        if "номер" in query_lower and "договор" in query_lower:
            queries.append(("договор номер PC-P дата", 2.0))
        
        if "предмет" in query_lower and "договор" in query_lower:
            queries.append(("ПРЕДМЕТ ДОГОВОРА разработке программного обеспечения", 2.5))
        
        if "штраф" in query_lower or "санкци" in query_lower:
            if "поставщик" in query_lower:
                queries.append(("штрафы, пени или иные санкции письменном виде известит поставщик", 2.5))
            elif "покупатель" in query_lower or "заказчик" in query_lower:
                queries.append(("штрафы, пени или иные санкции письменном виде известит покупатель заказчик", 2.5))
            else:
                queries.append(("штрафы, пени или иные санкции нарушение договорных обязательств", 2.2))
        
        logger.debug(f"Created {len(queries)} query variants for search")
        return queries
    
    def add_custom_rule(self, keywords: List[str], boost_terms: List[str], 
                       description: str, weight: float = 1.0) -> None:
        """
        Add a custom keyword rule.
        
        Args:
            keywords: Keywords to match in query
            boost_terms: Terms to add/boost in search
            description: Description of the rule
            weight: Weight for boosting
        """
        rule = KeywordRule(
            keywords=keywords,
            boost_terms=boost_terms,
            description=description,
            weight=weight
        )
        self.rules.append(rule)
        logger.info(f"Added custom keyword rule: {description}")
    
    def get_rules_summary(self) -> Dict[str, int]:
        """
        Get summary of available keyword rules.
        
        Returns:
            Dictionary with rule statistics
        """
        return {
            "total_rules": len(self.rules),
            "contract_rules": len([r for r in self.rules if "contract" in r.description.lower()]),
            "penalty_rules": len([r for r in self.rules if "penalty" in r.description.lower()]),
            "general_rules": len([r for r in self.rules if "general" in r.description.lower()])
        }