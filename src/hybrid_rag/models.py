"""Factories for LangChain model objects (kept separate so tests can inject fakes)."""
from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from .config import Settings, get_api_key


def create_embeddings(settings: Settings, api_key: str | None = None) -> Embeddings:
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=get_api_key(api_key),
    )


def create_chat_model(settings: Settings, api_key: str | None = None) -> BaseChatModel:
    return ChatGoogleGenerativeAI(
        model=settings.chat_model,
        google_api_key=get_api_key(api_key),
        timeout=settings.request_timeout_s,
        max_retries=2,
    )
