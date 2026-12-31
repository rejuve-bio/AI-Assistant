from dotenv import load_dotenv
import openai
import time
import os
import logging
import json
import re
from typing import Any, Dict, List, Optional
from sentence_transformers import SentenceTransformer
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from app.lib.token_tracker import record_llm_usage


logger = logging.getLogger(__name__)

load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"
GEMINI_EMBEDDING_MODEL = "models/text-embedding-004"
JSON_CODEBLOCK_MARKER = "```json"
api = os.getenv("OPENAI_API_KEY")
gemini_api = os.getenv("GEMINI_API_KEY")


# Function to generate OpenAI embeddings
def openai_embedding_model(batch):
    openai.api_key = api
    embeddings = []
    batch_size = 1000
    sleep_time = 10

    for i in range(0, len(batch), batch_size):
        batch_segment = batch[i : i + batch_size]
        logger.info(
            f"Embedding batch {i // batch_size + 1} of {len(batch) // batch_size + 1}"
        )

        try:
            response = openai.embeddings.create(
                model=EMBEDDING_MODEL, input=batch_segment
            )
            batch_embeddings = [data.embedding for data in response.data]
            embeddings.extend(batch_embeddings)

        except Exception as e:
            logger.error(f"An unexpected error occurred: {e}")
            time.sleep(sleep_time)

    return embeddings


# Function to generate gemini embeddings
def gemini_embedding_model(batch):
    embeddings = []
    batch_size = 1000
    sleep_time = 10

    for i in range(0, len(batch), batch_size):
        batch_segment = batch[i : i + batch_size]
        logger.info(
            f"Embedding batch {i // batch_size + 1} of {len(batch) // batch_size + 1}"
        )

        try:
            embeddings_model = GoogleGenerativeAIEmbeddings(
                model="models/text-embedding-004",
                google_api_key=gemini_api
            )
            response = embeddings_model.embed_documents(batch)
            embeddings.extend(response["embedding"])

        except Exception as e:
            logger.error(f"An unexpected error occurred: {e}")
            time.sleep(sleep_time)

    return embeddings


# Load the SentenceTransformer model once at module level
model = SentenceTransformer("all-MiniLM-L6-v2")

# Function to generate sentence transformers embeddings
def sentence_transformer_embedding_model(batch):
    return model.encode(batch, convert_to_numpy=True).tolist()


# Function to generate embeddings via a locally-hosted Ollama embedding model
def local_embedding_model(batch):
    host = os.getenv("LOCAL_EMBEDDING_HOST")
    model_name = os.getenv("LOCAL_EMBEDDING_MODEL", "mxbai-embed-large:latest")
    client = openai.OpenAI(base_url=f"{host}/v1", api_key="local")
    embeddings = []
    batch_size = 1000

    for i in range(0, len(batch), batch_size):
        batch_segment = batch[i : i + batch_size]
        logger.info(
            f"Embedding batch {i // batch_size + 1} of {len(batch) // batch_size + 1}"
        )
        try:
            response = client.embeddings.create(model=model_name, input=batch_segment)
            batch_embeddings = [data.embedding for data in response.data]
            embeddings.extend(batch_embeddings)
        except Exception as e:
            logger.error(f"An unexpected error occurred: {e}")

    return embeddings


def get_embedding_vector_size(embedding_fn):
    if embedding_fn == openai_embedding_model:
        return 1536
    elif embedding_fn == gemini_embedding_model:
        return 768
    elif embedding_fn == sentence_transformer_embedding_model:
        return 384
    elif embedding_fn == local_embedding_model:
        return int(os.getenv("LOCAL_EMBEDDING_SIZE", 1024))
    else:
        raise ValueError("Unknown embedding function")


def get_llm_model(model_provider, model_version=None):
    if model_provider == "openai":
        openai_api_key = os.getenv("OPENAI_API_KEY")
        if not openai_api_key:
            raise ValueError("OpenAI API key not found")
        return OpenAIModel(
            openai_api_key, model_provider, model_version or "gpt-3.5-turbo"
        )

    elif model_provider == "gemini":
        gemini_api_key = os.getenv("GEMINI_API_KEY")
        if not gemini_api_key:
            raise ValueError("Gemini API key not found")
        return GeminiModel(
            gemini_api_key, model_provider, model_version or "gemini-pro"
        )

    elif model_provider == "local_model":
        return LocalModel(
            model_name=model_version or os.getenv("LOCAL_MODEL", "gemma4")
        )

    elif model_provider == "ollama":
        return OllamaModel(
            model_name=model_version or os.getenv("OLLAMA_MODEL", "qwen2.5:14b")
        )

    else:
        raise ValueError("Invalid model type in configuration")


_CHANNEL_LEAK_RE = re.compile(r"<\|?channel\|?>.*?<\|?channel\|?>\s*", re.DOTALL | re.IGNORECASE)


def _strip_channel_leak(content: Optional[str]) -> Optional[str]:
    if not content:
        return content
    return _CHANNEL_LEAK_RE.sub("", content, count=1)


_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]*\|>")


def _sanitize_tool_arguments(value):
    if isinstance(value, dict):
        return {
            _SPECIAL_TOKEN_RE.sub("", k).strip() if isinstance(k, str) else k: _sanitize_tool_arguments(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_tool_arguments(v) for v in value]
    if isinstance(value, str):
        cleaned = _SPECIAL_TOKEN_RE.sub("", value).strip()
        if cleaned.startswith(":"):
            cleaned = cleaned[1:].strip()
        return cleaned
    return value


def _parse_openai_tool_calls(message) -> Dict[str, Any]:

    tool_calls = []
    for tc in (message.tool_calls or []):
        try:
            arguments = _sanitize_tool_arguments(json.loads(tc.function.arguments))
        except (json.JSONDecodeError, TypeError):
            arguments = {}
        tool_calls.append({"id": tc.id, "name": tc.function.name, "arguments": arguments})
    return {"tool_calls": tool_calls, "content": _strip_channel_leak(message.content)}


class LLMInterface:
    def generate(self, prompt: str, **kwargs) -> Dict[str, Any]:
        raise NotImplementedError("Subclasses must implement the generate method")

    def generate_with_tools(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        raise NotImplementedError("Subclasses must implement generate_with_tools")


def _record_openai_usage(provider: Optional[str], model_name: Optional[str], response: Any) -> None:
    """Extract and record token counts from an OpenAI-compatible response object."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    record_llm_usage(
        provider=provider,
        model_name=model_name,
        input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        total_tokens=getattr(usage, "total_tokens", None),
    )


def record_gemini_response_usage(
    provider: Optional[str], model_name: Optional[str], response: Any
) -> None:
    """Extract and record token counts from LangChain or Google GenAI response metadata."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return
    if isinstance(meta, dict):
        in_tok = meta.get("input_tokens") or meta.get("prompt_token_count") or 0
        out_tok = meta.get("output_tokens") or meta.get("candidates_token_count") or 0
        tot_tok = meta.get("total_tokens")
        if tot_tok is None:
            tot_tok = meta.get("total_token_count")
    else:
        in_tok = getattr(meta, "input_tokens", None)
        if in_tok is None:
            in_tok = getattr(meta, "prompt_token_count", 0) or 0
        out_tok = getattr(meta, "output_tokens", None)
        if out_tok is None:
            out_tok = getattr(meta, "candidates_token_count", 0) or 0
        tot_tok = getattr(meta, "total_tokens", None)
        if tot_tok is None:
            tot_tok = getattr(meta, "total_token_count", None)
    record_llm_usage(
        provider=provider,
        model_name=model_name,
        input_tokens=in_tok or 0,
        output_tokens=out_tok or 0,
        total_tokens=tot_tok,
    )


class LocalModel(LLMInterface):
    def __init__(self, model_name: str = None):
        self.model_name = model_name or os.getenv("LOCAL_MODEL", "gemma4")
        self.model_provider = "local_model"
        host = os.getenv("LOCAL_MODEL_HOST")
        api_key = os.getenv("LOCAL_MODEL_API_KEY", "")
        self.client = openai.OpenAI(
            base_url=f"{host}/v1",
            api_key=api_key
        )
        logger.info(f"LocalModel initialized: {self.model_name} at {host}")

    def generate(self, prompt: str, system_prompt=None, **kwargs) -> Dict[str, Any]:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0,
            max_tokens=1000,
        )
        _record_openai_usage(self.model_provider, self.model_name, response)
        content = response.choices[0].message.content
        json_content = self._extract_json_from_codeblock(content)
        try:
            return json.loads(json_content)
        except json.JSONDecodeError:
            return json_content

    def generate_with_tools(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        response = self.client.chat.completions.create(
            model=self.model_name, messages=messages, tools=tools,
            tool_choice="auto", temperature=0,
        )
        _record_openai_usage(self.model_provider, self.model_name, response)
        return _parse_openai_tool_calls(response.choices[0].message)

    def _extract_json_from_codeblock(self, content: str) -> str:
        start = content.find(JSON_CODEBLOCK_MARKER)
        end = content.rfind("```")
        if start != -1 and end != -1:
            return content[start + 7 : end].strip()
        return content


class OllamaModel(LLMInterface):
    def __init__(self, model_name: str = None):
        self.model_name = model_name or os.getenv("OLLAMA_MODEL", "qwen2.5:14b")
        self.model_provider = "ollama"
        host = os.getenv("OLLAMA_HOST")
        self.client = openai.OpenAI(
            base_url=f"{host}/v1",
            api_key="ollama"
        )
        logger.info(f"OllamaModel initialized: {self.model_name} at {host}")

    def generate(self, prompt: str, system_prompt=None, **kwargs) -> Dict[str, Any]:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0,
            max_tokens=1000,
        )
        _record_openai_usage(self.model_provider, self.model_name, response)
        content = response.choices[0].message.content
        json_content = self._extract_json_from_codeblock(content)
        try:
            return json.loads(json_content)
        except json.JSONDecodeError:
            return json_content

    def generate_with_tools(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        response = self.client.chat.completions.create(
            model=self.model_name, messages=messages, tools=tools,
            tool_choice="auto", temperature=0,
        )
        _record_openai_usage(self.model_provider, self.model_name, response)
        return _parse_openai_tool_calls(response.choices[0].message)

    def _extract_json_from_codeblock(self, content: str) -> str:
        start = content.find(JSON_CODEBLOCK_MARKER)
        end = content.rfind("```")
        if start != -1 and end != -1:
            return content[start + 7 : end].strip()
        return content


class GeminiModel(LLMInterface):
    def __init__(self, api_key: str, model_provider, model_name="gemini-2.5-flash"):
        self.model = ChatGoogleGenerativeAI(
            model=model_name,
            api_key=api_key,
            temperature=0,
        )
        self.model_provider = model_provider
        self.model_name = model_name

    def generate(self, prompt: str, system_prompt=None, top_k=1) -> Dict[str, Any]:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.model.invoke(messages)
        record_gemini_response_usage(self.model_provider, self.model_name, response)
        content = getattr(response, "content", response)
        json_content = self._extract_json_from_codeblock(content)
        try:
            return json.loads(json_content)
        except json.JSONDecodeError:
            return json_content

    def generate_with_tools(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        response = self.model.bind_tools(tools).invoke(messages)
        record_gemini_response_usage(self.model_provider, self.model_name, response)
        tool_calls = [
            {"id": tc.get("id"), "name": tc.get("name"), "arguments": tc.get("args") or {}}
            for tc in (response.tool_calls or [])
        ]
        content = getattr(response, "content", None) or None
        return {"tool_calls": tool_calls, "content": content}

    def _extract_json_from_codeblock(self, content: str) -> str:
        start = content.find(JSON_CODEBLOCK_MARKER)
        end = content.rfind("```")
        if start != -1 and end != -1:
            return content[start + 7 : end].strip()
        return content


class OpenAIModel(LLMInterface):
    def __init__(self, api_key: str, model_provider, model_name: str = "gpt-3.5-turbo"):
        self.api_key = api_key
        self.model_name = model_name
        self.model_provider = model_provider
        openai.api_key = self.api_key

    def generate(self, prompt: str, system_prompt=None) -> Dict[str, Any]:
        if system_prompt:
            response = openai.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_tokens=1000,
            )
        else:
            response = openai.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=1000,
            )
        _record_openai_usage(self.model_provider, self.model_name, response)
        content = response.choices[0].message.content
        json_content = self._extract_json_from_codeblock(content)
        try:
            return json.loads(json_content)
        except json.JSONDecodeError:
            return json_content

    def generate_with_tools(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        response = openai.chat.completions.create(
            model=self.model_name, messages=messages, tools=tools,
            tool_choice="auto", temperature=0,
        )
        _record_openai_usage(self.model_provider, self.model_name, response)
        return _parse_openai_tool_calls(response.choices[0].message)

    def _extract_json_from_codeblock(self, content: str) -> str:
        start = content.find(JSON_CODEBLOCK_MARKER)
        end = content.rfind("```")
        if start != -1 and end != -1:
            json_content = content[start + 7 : end].strip()
            return json_content
        else:
            return content
