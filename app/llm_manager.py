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
    Manages the LLM model for generating answers based on document context.
    
    This class handles:
    - Loading LLM model
    - Creating prompts with context in Russian
    - Generating answers with optimal parameters
    - Error handling during model operations
    """
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = None
        self.generation_config = None
        self._is_initialized = False
    
    def initialize_model(self) -> None:
        """
        Load the LLM model through Hugging Face Transformers.
        
        Raises:
            Exception: If model loading fails
        """
        try:
            logger.info(f"Loading LLM model: {settings.model_name}")
            
            # Determine device with detailed GPU information
            if torch.cuda.is_available():
                self.device = "cuda"
                gpu_count = torch.cuda.device_count()
                current_device = torch.cuda.current_device()
                gpu_name = torch.cuda.get_device_name(current_device)
                gpu_memory = torch.cuda.get_device_properties(current_device).total_memory / 1024**3
                
                logger.info(f"🚀 GPU DETECTED - Using GPU for LLM inference")
                logger.info(f"   Device: {gpu_name}")
                logger.info(f"   Memory: {gpu_memory:.1f}GB")
                logger.info(f"   CUDA Version: {torch.version.cuda}")
                logger.info(f"   Available GPUs: {gpu_count}")
                
                # Set memory fraction to avoid OOM
                torch.cuda.set_per_process_memory_fraction(0.9)
            else:
                self.device = "cpu"
                logger.warning("⚠️  GPU NOT AVAILABLE - Falling back to CPU")
                logger.warning("   This will be significantly slower for inference")
                logger.info("   To enable GPU: Install CUDA-enabled PyTorch")
            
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
            
            # Load LLM model 
            logger.info("Loading the LLM model...")
            
            if self.device == "cuda":
                # GPU loading with device_map
                self.model = AutoModelForCausalLM.from_pretrained(
                    settings.model_name,
                    dtype=torch.float16,
                    device_map="auto",
                    trust_remote_code=True,
                    low_cpu_mem_usage=True,
                )
            else:
                # CPU loading without device_map
                self.model = AutoModelForCausalLM.from_pretrained(
                    settings.model_name,
                    dtype=torch.float32,
                    trust_remote_code=True,
                    low_cpu_mem_usage=True,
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
        
        prompt = f"""<|im_start|>system
Ты - полезный ассистент, который отвечает на вопросы по документам на русском языке. 
Используй только информацию из предоставленного контекста для ответа на вопрос.
Если в контексте нет информации для ответа на вопрос, ответь "Не нашел информации в документе".
Отвечай готовым результатом — без рассуждений и без описания процесса мышления.<|im_end|>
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
        lines = [line.strip() for line in response.split('\n')]
        cleaned_lines = []
        
        for line in lines:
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
            "dtype": str(self.model.dtype) if self.model else None,
            "vocab_size": len(self.tokenizer) if self.tokenizer else None
        }