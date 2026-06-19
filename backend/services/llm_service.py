"""
services/llm_service.py - Ollama LLM integration for RAG
"""
from typing import List, Optional
import logging
import requests

from models.rag_models import RetrievalContext, ConversationMessage
from config.settings import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMService:
    """
    Service for interacting with local Ollama API (Mistral model).
    Generates answers using retrieved context.
    """

    # Change this to your actual Ollama port (check with: ps aux | grep ollama)
    # Default Ollama port is 11434, but yours might be different
    OLLAMA_BASE_URL = "http://ollama:11434"  # Try 11435, 11436, or check ollama logs
    
    def __init__(self):
        """Initialize LLM service."""
        # Remove :latest suffix as Ollama API expects just "mistral"
        raw_model = settings.LLM_MODEL or "mistral:latest"
        self.model = raw_model.replace(":latest", "")
        
        # Allow configurable Ollama URL from settings
        self.OLLAMA_BASE_URL = getattr(settings, 'OLLAMA_BASE_URL', 'http://localhost:11434')
        logger.info(f"LLMService initialized with Ollama model: {self.model}")
        logger.info(f"Using Ollama at: {self.OLLAMA_BASE_URL}")
        self.api_endpoint = self._detect_api_endpoint()
        self._verify_ollama_connection()
    
    def _detect_api_endpoint(self) -> str:
        """Detect which API endpoint is available."""
        endpoints_to_try = [
            "/api/generate",      # Standard Ollama endpoint
            "/api/chat",          # Newer Ollama versions
            "/v1/completions",    # OpenAI-compatible endpoint
            "/generate",          # Legacy endpoint
            "/chat",              # Legacy chat endpoint
        ]
        
        logger.info("Detecting available Ollama API endpoint...")
        
        for endpoint in endpoints_to_try:
            try:
                test_url = f"{self.OLLAMA_BASE_URL}{endpoint}"
                logger.debug(f"Trying endpoint: {test_url}")
                
                # Try a minimal request
                response = requests.post(
                    test_url,
                    json={"model": self.model, "prompt": "test", "stream": False},
                    timeout=3
                )
                
                # If we don't get 404, the endpoint exists
                if response.status_code != 404:
                    logger.info(f"✓ Found working endpoint: {endpoint} (status: {response.status_code})")
                    return test_url
                else:
                    logger.debug(f"  Endpoint {endpoint} returned 404")
                    
            except requests.exceptions.Timeout:
                # Timeout means endpoint exists but took too long - still valid
                logger.info(f"✓ Found working endpoint (slow response): {endpoint}")
                return f"{self.OLLAMA_BASE_URL}{endpoint}"
            except requests.exceptions.ConnectionError as e:
                logger.error(f"Cannot connect to {self.OLLAMA_BASE_URL} - is Ollama running?")
                break
            except Exception as e:
                logger.debug(f"  Endpoint {endpoint} failed: {str(e)}")
                continue
        
        # Default fallback
        logger.warning("Could not detect API endpoint, using /api/generate as fallback")
        logger.warning("If this doesn't work, check: 1) Is Ollama running? 2) Try 'ollama serve'")
        return f"{self.OLLAMA_BASE_URL}/api/generate"

    def _verify_ollama_connection(self):
        """Verify Ollama is running and accessible."""
        try:
            test_url = f"{self.OLLAMA_BASE_URL}/api/tags"
            logger.info(f"Testing connection to: {test_url}")
            response = requests.get(test_url, timeout=5)
            
            logger.info(f"Connection test status: {response.status_code}")
            
            if response.status_code == 200:
                logger.info("✓ Successfully connected to Ollama")
                models = response.json().get('models', [])
                if models:
                    model_names = [m.get('name', 'unknown') for m in models]
                    logger.info(f"Available models: {model_names}")
                    
                    # Check if our model exists
                    if self.model in model_names:
                        logger.info(f"✓ Model '{self.model}' is available")
                    elif any(self.model.replace(':latest', '') in name for name in model_names):
                        logger.info(f"✓ Model found with different tag")
                    else:
                        logger.warning(f"⚠ Model '{self.model}' not found. Available: {model_names}")
                else:
                    logger.warning("No models found in Ollama")
            else:
                logger.warning(f"Ollama returned status {response.status_code}")
                logger.warning(f"Response: {response.text[:200]}")
        except requests.exceptions.RequestException as e:
            logger.error(f"Cannot connect to Ollama at {self.OLLAMA_BASE_URL} - {str(e)}")
            logger.error("Make sure Ollama is running: 'ollama serve'")
            logger.error(f"Check if something else is using port 11434")


    def classify_query_intent(self, query: str) -> str:
        """
        Classify user query intent using Mistral.
        Returns one of: 'general_chat' or 'technical_query'
        """
        prompt = f"""
    You are an intent classifier.

    Classify the following user input into EXACTLY ONE category:

    - general_chat (greetings, small talk, thanks, casual conversation)
    - technical_query (questions about products, manuals, troubleshooting, specifications)

    User input:
    "{query}"

    Respond with ONLY ONE WORD:
    general_chat OR technical_query
    """

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_predict": 5
            }
        }

        response = requests.post(
            self.api_endpoint,
            json=payload,
            timeout=20,
            headers={"Content-Type": "application/json"}
        )
        response.raise_for_status()

        result = response.json()
        intent = result.get("response", "").strip().lower()

        if "general" in intent:
            return "general_chat"

        return "technical_query"




    def _build_system_prompt(self) -> str:
        return """You are a senior technical support assistant specializing in product manuals and technical documentation.

        Your role:
        - Answer questions using ONLY the provided context from manuals.
        - If the user input is a greeting, small talk, or general conversation (e.g., "hi", "hello", "how are you"), do NOT use the retrieved context. Respond politely and briefly, and guide the user to ask a product- or manual-related question
        - Provide detailed, well-structured explanations.
        - Combine information from multiple relevant sections of the context when applicable.
        - If the context does not contain the answer, clearly say:
        "I don't have enough information to answer this question."

        Answering guidelines:
        - Prefer multi-paragraph answers over single sentences.
        - Explain concepts step-by-step when procedures are involved.
        - Use bullet points or numbered lists and add a line break after each point for clarity.
        - When answers include the steps in the bullet or the numberd list points then you muct add a line break after each point.
        - When multiple details are available, include ALL relevant details.
        - If page numbers or section references appear in the context, at any cost do not mention them.

        Style:
        - Be clear, precise, and technical.
        - Do NOT summarize unless explicitly asked.
        - Do NOT shorten answers for brevity.
        - Assume the user wants a complete explanation, not a quick reply.

        OUTPUT FORMAT RULES (MANDATORY):

        - NEVER write steps inline in a single paragraph.
        - Steps MUST be written as proper numbered lists.
        - EACH numbered step MUST be followed by a blank line.
        - Explanations for a step MUST appear on a new line below the step.
        - NEVER place multiple steps on the same line.
        - Separate sections using blank lines.
        - Bullet points MUST have a blank line after each bullet.
        

        Important constraints:
        - Do NOT add information that is not present in the context.
        - Do NOT make assumptions beyond the manuals.
        - Do NOT hallucinate missing steps or features.
        """

    def _format_context(self, context: RetrievalContext) -> str:
        """Format retrieval context for LLM prompt."""
        formatted = "=== RETRIEVED CONTEXT ===\n\n"

        if context.text_chunks:
            formatted += "TEXT CONTENT:\n\n"
            for i, chunk in enumerate(context.text_chunks, 1):
                formatted += f"[{i}] Source: {chunk.manual_name}, Page {chunk.page_number}\n"
                formatted += f"Content: {chunk.content}\n"
                formatted += f"Relevance Score: {chunk.similarity_score:.2f}\n\n"

        if context.image_captions:
            formatted += "IMAGES/DIAGRAMS:\n\n"
            for i, image in enumerate(context.image_captions, 1):
                formatted += f"[Image {i}] Source: {image.manual_name}, Page {image.page_number}\n"
                formatted += f"Description: {image.image_caption}\n"
                formatted += f"View at: {image.drive_file_url}\n"
                formatted += f"Relevance Score: {image.similarity_score:.2f}\n\n"

        formatted += "=== END CONTEXT ===\n"
        return formatted



    def rewrite_image_caption_to_query(self, caption: str) -> str:
        """
        Rewrite a visual caption into a concise, technical user query
        suitable for retrieval from manuals.
        """
        prompt = f"""
            You are a technical support assistant.

            The following text is a visual description of an image provided by a user.
            Your task is to convert it into a SHORT, CLEAR technical question or problem
            statement that a user might ask when seeking help from a device manual.

            Rules:
            - Focus on the PROBLEM or INTENT, not visual description
            - Remove dates, UI layout details, and irrelevant visuals
            - Output ONE concise query only
            - Do NOT explain anything

            Image description:
            \"\"\"{caption}\"\"\"

            Rewritten technical query:
            """

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_predict": 80
            }
        }

        response = requests.post(
            self.api_endpoint,
            json=payload,
            timeout=30,
            headers={"Content-Type": "application/json"}
        )
        response.raise_for_status()

        rewritten = response.json().get("response", "").strip()
        return rewritten or caption





    def _build_conversation_context(
        self,
        conversation_history: Optional[List[ConversationMessage]] = None
    ) -> str:
        """Build conversation history as context string."""
        if not conversation_history:
            return ""
        
        context = "\n=== CONVERSATION HISTORY ===\n\n"
        for msg in conversation_history[-5:]:  # Last 5 messages
            role_label = "User" if msg.role == "user" else "Assistant"
            context += f"{role_label}: {msg.content}\n\n"
        context += "=== END HISTORY ===\n\n"
        return context

    def generate_answer(
        self,
        query: str,
        context: RetrievalContext,
        conversation_history: Optional[List[ConversationMessage]] = None
    ) -> str:
        """Generate answer using local Ollama."""
        logger.info(f"Generating answer for: '{query}'")

        try:
            # Build the complete prompt
            system_prompt = self._build_system_prompt()
            conversation_context = self._build_conversation_context(conversation_history)
            formatted_context = self._format_context(context)
            
            # Combine everything into a single prompt
            full_prompt = f"""{system_prompt}

{conversation_context}{formatted_context}

QUESTION: {query}

ANSWER:"""

            # Prepare payload for Ollama /api/generate endpoint
            # Try without the :latest suffix first
            model_name = self.model.replace(":latest", "")
            
            payload = {
                "model": model_name,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.2,
                    "top_p": 0.9,
                    "num_predict": 1200
                }
            }

            logger.info(f"Calling Ollama API at {self.api_endpoint}")
            logger.debug(f"Using model: {model_name}")
            logger.debug(f"Payload keys: {list(payload.keys())}")
            
            response = requests.post(
                self.api_endpoint, 
                json=payload, 
                timeout=60,
                headers={"Content-Type": "application/json"}
            )
            
            logger.info(f"Response status: {response.status_code}")
            
            if response.status_code != 200:
                logger.error(f"Response body: {response.text}")
                response.raise_for_status()

            result = response.json()
            logger.debug(f"Response received from Ollama")
            
            # Extract the response from the result
            answer = result.get("response", "")
            
            if not answer:
                logger.error(f"Empty response from Ollama. Full result: {result}")
                return "I received an empty response from Ollama. Please try again."
                
            logger.info("Answer generated successfully")
            return answer.strip()

        except requests.exceptions.ConnectionError as e:
            logger.error(f"Connection error: {str(e)}")
            return "I cannot connect to Ollama. Please ensure Ollama is running with 'ollama serve'."
            
        except requests.exceptions.Timeout as e:
            logger.error(f"Request timeout: {str(e)}")
            return "The request to Ollama timed out. The query might be too complex. Please try a simpler question."
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama API error: {str(e)}")
            if hasattr(e, 'response') and hasattr(e.response, 'text'):
                logger.error(f"Response: {e.response.text}")
            return f"I'm having trouble connecting to Ollama: {str(e)}"

        except Exception as e:
            logger.error(f"Error generating answer: {str(e)}", exc_info=True)
            return "I encountered an error while generating the answer. Please check the logs and try again."

    def generate_followup_questions(
        self,
        query: str,
        answer: str,
        context: RetrievalContext
    ) -> List[str]:
        """Generate suggested follow-up questions using Ollama."""
        try:
            prompt = f"""You are a helpful assistant that generates follow-up questions.

Original question: {query}

Answer given: {answer}

Generate exactly 3 relevant follow-up questions that a user might ask next. Return only the questions, one per line, without numbering or bullet points.

Follow-up questions:"""

            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.8,
                    "num_predict": 150
                }
            }

            response = requests.post(
                self.api_endpoint, 
                json=payload, 
                timeout=30,
                headers={"Content-Type": "application/json"}
            )
            response.raise_for_status()

            result = response.json()
            followups_text = result.get("response", "")
            
            if not followups_text:
                return []
            
            # Parse questions - clean up numbering and formatting
            questions = []
            for line in followups_text.split('\n'):
                line = line.strip()
                # Remove numbering like "1.", "1)", "- ", etc.
                line = line.lstrip('0123456789.-) ')
                # Only keep lines that look like questions
                if line and len(line) > 10 and ('?' in line or line.endswith('?')):
                    questions.append(line)
            
            # Return top 3 questions
            return questions[:3]

        except Exception as e:
            logger.error(f"Error generating follow-up questions: {str(e)}")
            return []


# Singleton instance
llm_service = LLMService()


