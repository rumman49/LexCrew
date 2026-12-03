"""Unified Multi-Provider LLM Switcher (Groq, Gemini, Ollama)."""
from typing import Optional
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from app.core.config import settings


import re
import threading

# Output-token caps learned from Groq "Request too large ... Limit N, Requested M" errors, per model.
# A key on the on-demand tier can have a per-minute output limit below GROQ_MAX_TOKENS; once seen, every
# later call for that model asks for a size that fits instead of failing.
_token_caps: dict = {}
_caps_lock = threading.Lock()
_LIMIT_RE = re.compile(r"Request too large for model `([^`]+)`.*?Limit\s+(\d+),\s*Requested\s+(\d+)", re.S)


def learn_token_limit(error: Exception) -> bool:
    """Records the limit from a Groq 'request too large' error. True if a smaller retry can succeed."""
    m = _LIMIT_RE.search(str(error))
    if not m:
        return False
    model, limit = m.group(1), int(m.group(2))
    cap = max(256, int(limit * 0.9))
    with _caps_lock:
        if _token_caps.get(model) == cap:
            return False                      # already using it: a retry would fail the same way
        _token_caps[model] = cap
    return True


def call_llm(payload, provider: Optional[str] = None, model_name: Optional[str] = None, tools=None):
    """llm.invoke(payload) that survives a provider's output-token limit: on a 'request too large' error the
    limit is learned and the call is retried once with a model built for it. `tools` binds tools first."""
    def build():
        llm = get_llm(provider=provider, model_name=model_name)
        return llm.bind_tools(tools) if tools else llm
    try:
        return build().invoke(payload)
    except Exception as e:
        if not learn_token_limit(e):
            raise
        return build().invoke(payload)


def required_qwen_model(requested: Optional[str] = None) -> str:
    """Return a Qwen 2.5 7B/8B tag: the requested or configured one if it is qwen2.5 7b/8b, else qwen2.5:7b."""
    for cand in (requested, settings.OLLAMA_MODEL):
        if cand and re.match(r"^qwen2\.5(-instruct)?:(7|8)b", cand.strip().lower()):
            return cand.strip()
    return "qwen2.5:7b"


def get_llm(provider: Optional[str] = None, model_name: Optional[str] = None) -> BaseChatModel:
    """Returns initialized LangChain ChatModel instance with fallback handling."""
    # Hard requirement: every generation uses local Ollama with Qwen 2.5 (7B/8B). Requested provider/model are ignored.
    selected_provider = "ollama"
    model_name = required_qwen_model(model_name)

    if selected_provider == "groq":
        target_model = model_name if (model_name and model_name.lower() != "groq") else "qwen/qwen3.8-27b"
        if not settings.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is not set in environment or .env file.")

        return ChatGroq(
            groq_api_key=settings.GROQ_API_KEY,
            model_name=target_model,
            temperature=0.1,
            max_tokens=min(settings.GROQ_MAX_TOKENS, _token_caps.get(target_model, settings.GROQ_MAX_TOKENS)),
            max_retries=settings.GROQ_MAX_RETRIES,
            timeout=settings.GROQ_TIMEOUT_SECONDS,
        )

    elif selected_provider == "gemini":
        target_model = model_name if (model_name and model_name.lower() != "gemini") else "gemini-flash-latest"
        if not settings.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is not set in environment or .env file.")
        return ChatGoogleGenerativeAI(
            google_api_key=settings.GEMINI_API_KEY,
            model=target_model,
            temperature=0.1
        )

    elif selected_provider == "ollama":
        target_model = model_name if (model_name and model_name.lower() != "ollama") else (settings.OLLAMA_MODEL or "qwen3:1:1.7b")
        return ChatOllama(
            base_url=settings.OLLAMA_BASE_URL,
            model=target_model,
            temperature=0.1,
            keep_alive=settings.OLLAMA_KEEP_ALIVE,
            num_predict=settings.OLLAMA_NUM_PREDICT,
            num_ctx=4096,
        )


    else:
        raise ValueError(f"Unsupported LLM provider: {selected_provider}. Allowed: 'groq', 'gemini', 'ollama'")

