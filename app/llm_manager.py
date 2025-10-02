"""
LLM Manager for handling Qwen model initialization and text generation.
"""

import logging
from typing import List, Optional
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from app.config import settings

logger = logging.getLogger(__name__)


class LLMManager:
    """
    Manages the Qwen LLM model for generating answers based on document context.
    
    This class handles:
    - Loading the Qwen/Qwen2.5-7B-Instruct-AWQ model with AWQ quantization
    - Creating prompts with context in Russian
    - Generating answers with optimal parameters
    - Error handling during model operations
    """
    
    def __init__(self):
        """Initialize LLM Manager."""
        self.model = None
        self.tokenizer = None
        self.device = None
        self.generation_config = None
        self._is_initialized = False
    
    def initialize_model(self) -> None:
        """
        Load the Qwen model through Hugging Face Transformers.
        
        Loads the model with AWQ quantization support and configures
        optimal generation parameters for Russian language responses.
        
        Raises:
            Exception: If model loading fails
        """
        try:
            logger.info(f"Loading LLM model: {settings.model_name}")
            
            # Determine device
            if torch.cuda.is_available():
                self.device = "cuda"
                logger.info("Using GPU for LLM inference")
            else:
                self.device = "cpu"
                logger.warning("GPU not available, using CPU for LLM inference")
            
            # Load tokenizer
            logger.info("Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                settings.model_name,
                trust_remote_code=True,
                padding_side="left"
            )
            
            # Set pad token if not exists
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model with AWQ quantization support
            logger.info("Loading model with AWQ quantization...")
            self.model = AutoModelForCausalLM.from_pretrained(
                settings.model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
                # AWQ quantization is handled automatically by the model name
            )
            
            if self.device == "cpu":
                self.model = self.model.to(self.device)
            
            # Configure generation parameters
            self.generation_config = GenerationConfig(
                max_new_tokens=512,
                temperature=0.7,
                top_p=0.9,
                top_k=50,
                do_sample=True,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            
            self._is_initialized = True
            logger.info("LLM model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load LLM model: {e}", exc_info=True)
            self._is_initialized = False
            raise Exception(f"Model loading failed: {str(e)}")
    
    def create_prompt(self, question: str, context: List[str]) -> str:
        """
        Create a prompt with context in Russian language.
        
        Args:
            question: User's question in Russian
            context: List of relevant text chunks from the document
            
        Returns:
            Formatted prompt string for the model
        """
        # Join context chunks
        context_text = "\n\n".join(context) if context else "Контекст не найден."
        
        # Create Russian language prompt
        prompt = f"""<|im_start|>system
Ты - полезный ассистент, который отвечает на вопросы по документам на русском языке. 
Используй только информацию из предоставленного контекста для ответа на вопрос.
Если в контексте нет информации для ответа на вопрос, честно скажи об этом.
Отвечай четко, информативно и на русском языке.<|im_end|>
<|im_start|>user
Контекст из документа:
{context_text}

Вопрос: {question}<|im_end|>
<|im_start|>assistant"""
        
        return prompt
    
    def generate(self, prompt: str) -> str:
        """
        Generate answer using the loaded model.
        
        Args:
            prompt: Formatted prompt string
            
        Returns:
            Generated answer text
            
        Raises:
            Exception: If model is not initialized or generation fails
        """
        if not self._is_initialized:
            raise Exception("Model is not initialized. Call initialize_model() first.")
        
        try:
            logger.debug("Generating answer...")
            
            # Tokenize input
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048,  # Leave room for generation
                padding=True
            ).to(self.device)
            
            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    generation_config=self.generation_config,
                    use_cache=True
                )
            
            # Decode response
            generated_text = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            ).strip()
            
            # Clean up the response
            answer = self._clean_response(generated_text)
            
            logger.debug(f"Generated answer length: {len(answer)} characters")
            return answer
            
        except Exception as e:
            logger.error(f"Failed to generate answer: {e}", exc_info=True)
            raise Exception(f"Answer generation failed: {str(e)}")
    
    def _clean_response(self, response: str) -> str:
        """
        Clean up the generated response.
        
        Args:
            response: Raw generated text
            
        Returns:
            Cleaned response text
        """
        # Remove common artifacts
        response = response.strip()
        
        # Remove potential repetitive patterns
        lines = response.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            if line and line not in cleaned_lines[-3:]:  # Avoid recent repetitions
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines).strip()
    
    @property
    def is_initialized(self) -> bool:
        """Check if the model is initialized and ready for use."""
        return self._is_initialized
    
    def get_model_info(self) -> dict:
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary with model information
        """
        if not self._is_initialized:
            return {"status": "not_initialized"}
        
        return {
            "status": "initialized",
            "model_name": settings.model_name,
            "device": self.device,
            "torch_dtype": str(self.model.dtype) if self.model else None,
            "vocab_size": len(self.tokenizer) if self.tokenizer else None
        }