#!/usr/bin/env python3
"""Local text-only memory API for benchmark add/search calls.

The hash backend is dependency-free. The m2a-text backend uses the project's
M2A stores/agents in text-only mode and exposes the same HTTP contract.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import os
import re
import signal
import sqlite3
import sys
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator, Optional


TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]+")
DEFAULT_DB_PATH = "memory_api.db"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_HASH_DIM = 4096
DEFAULT_M2A_CONFIG = "config.text_only.toml"
DEFAULT_M2A_DATA_DIR = "memory_api_m2a_data"


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class ReadWriteLock:
    """Allow concurrent readers while keeping writers exclusive."""

    def __init__(self) -> None:
        self._condition = threading.Condition(threading.Lock())
        self._readers = 0
        self._writer_active = False
        self._writers_waiting = 0

    @contextmanager
    def read_lock(self) -> Iterator[None]:
        with self._condition:
            while self._writer_active or self._writers_waiting:
                self._condition.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._condition:
                self._readers -= 1
                if self._readers == 0:
                    self._condition.notify_all()

    @contextmanager
    def write_lock(self) -> Iterator[None]:
        with self._condition:
            self._writers_waiting += 1
            try:
                while self._writer_active or self._readers:
                    self._condition.wait()
                self._writer_active = True
            finally:
                self._writers_waiting -= 1
        try:
            yield
        finally:
            with self._condition:
                self._writer_active = False
                self._condition.notify_all()


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def timestamp_to_iso(timestamp: Optional[Any]) -> str:
    return timestamp_to_datetime(timestamp).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def timestamp_to_datetime(timestamp: Optional[Any]) -> dt.datetime:
    if timestamp is None or timestamp == "":
        return dt.datetime.now(dt.timezone.utc)

    try:
        value = float(timestamp)
    except (TypeError, ValueError) as exc:
        raise ApiError(400, "messages[].timestamp must be a Unix timestamp in milliseconds") from exc

    # The contract says milliseconds, but accepting seconds makes manual tests easier.
    seconds = value / 1000.0 if abs(value) > 100_000_000_000 else value
    return dt.datetime.fromtimestamp(seconds, tz=dt.timezone.utc)


def stable_memory_id(user_id: str, session_id: str, request_id: str, message_index: int) -> str:
    raw = "\0".join([user_id, session_id, request_id, str(message_index)])
    return "mem_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24]


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def make_sparse_vector(text: str, dim: int) -> dict[int, float]:
    tokens = tokenize(text)
    features: dict[int, float] = {}

    def add_feature(feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest, "big") % dim
        features[bucket] = features.get(bucket, 0.0) + weight

    for token in tokens:
        add_feature("u:" + token, 1.0)

    for left, right in zip(tokens, tokens[1:]):
        add_feature("b:" + left + " " + right, 1.25)

    return features


def vector_norm(vector: Any) -> float:
    if isinstance(vector, dict):
        return math.sqrt(sum(float(v) * float(v) for v in vector.values()))
    return math.sqrt(sum(float(v) * float(v) for v in vector))


def cosine_similarity(query_vector: Any, doc_vector: Any, query_norm: float, doc_norm: float) -> float:
    if query_norm == 0.0 or doc_norm == 0.0:
        return 0.0

    if isinstance(query_vector, dict) and isinstance(doc_vector, dict):
        if len(query_vector) > len(doc_vector):
            query_vector, doc_vector = doc_vector, query_vector
        dot = sum(float(value) * float(doc_vector.get(key, 0.0)) for key, value in query_vector.items())
    else:
        if len(query_vector) != len(doc_vector):
            return 0.0
        dot = sum(float(a) * float(b) for a, b in zip(query_vector, doc_vector))

    return dot / (query_norm * doc_norm)


class EmbeddingBackend:
    name = "base"

    def embed_many(self, texts: list[str]) -> list[Any]:
        raise NotImplementedError

    def serialize(self, vector: Any) -> str:
        if isinstance(vector, dict):
            return json.dumps({str(k): v for k, v in vector.items()}, separators=(",", ":"))
        return json.dumps(vector, separators=(",", ":"))

    def deserialize(self, raw: str) -> Any:
        value = json.loads(raw)
        if isinstance(value, dict):
            return {int(k): float(v) for k, v in value.items()}
        return value


class HashEmbeddingBackend(EmbeddingBackend):
    name = "hash"

    def __init__(self, dim: int = DEFAULT_HASH_DIM):
        self.dim = dim

    def embed_many(self, texts: list[str]) -> list[dict[int, float]]:
        return [make_sparse_vector(text, self.dim) for text in texts]


class OpenAIEmbeddingBackend(EmbeddingBackend):
    name = "openai"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 15.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        body = json.dumps({"input": texts, "model": self.model, "encoding_format": "float"}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        request = urllib.request.Request(
            self.base_url + "/embeddings",
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"embedding request failed: {exc}") from exc

        data = sorted(payload.get("data", []), key=lambda item: item.get("index", 0))
        if len(data) != len(texts):
            raise RuntimeError("embedding response count does not match request count")
        return [item["embedding"] for item in data]


@dataclass
class MemoryRow:
    memory_id: str
    display_content: str
    searchable_content: str
    created_at: str
    vector_backend: str
    vector_json: str
    vector_norm: float


class MemoryDatabase:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        parent = os.path.dirname(os.path.abspath(self.db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    message_index INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    raw_content TEXT NOT NULL,
                    display_content TEXT NOT NULL,
                    searchable_content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    vector_backend TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    vector_norm REAL NOT NULL,
                    ingested_at TEXT NOT NULL,
                    UNIQUE(request_id, message_index)
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_user ON memories(user_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_session ON memories(session_id)")

    def upsert_rows(self, rows: list[dict[str, Any]]) -> None:
        with self.lock:
            with self._connect() as conn:
                conn.executemany(
                    """
                    INSERT INTO memories (
                        id, request_id, user_id, session_id, message_index, role,
                        raw_content, display_content, searchable_content, created_at,
                        vector_backend, vector_json, vector_norm, ingested_at
                    ) VALUES (
                        :id, :request_id, :user_id, :session_id, :message_index, :role,
                        :raw_content, :display_content, :searchable_content, :created_at,
                        :vector_backend, :vector_json, :vector_norm, :ingested_at
                    )
                    ON CONFLICT(request_id, message_index) DO UPDATE SET
                        id = excluded.id,
                        user_id = excluded.user_id,
                        session_id = excluded.session_id,
                        role = excluded.role,
                        raw_content = excluded.raw_content,
                        display_content = excluded.display_content,
                        searchable_content = excluded.searchable_content,
                        created_at = excluded.created_at,
                        vector_backend = excluded.vector_backend,
                        vector_json = excluded.vector_json,
                        vector_norm = excluded.vector_norm,
                        ingested_at = excluded.ingested_at
                    """,
                    rows,
                )

    def fetch_by_user(self, user_id: str) -> list[MemoryRow]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, display_content, searchable_content, created_at,
                       vector_backend, vector_json, vector_norm
                FROM memories
                WHERE user_id = ?
                ORDER BY rowid ASC
                """,
                (user_id,),
            ).fetchall()

        return [
            MemoryRow(
                memory_id=row["id"],
                display_content=row["display_content"],
                searchable_content=row["searchable_content"],
                created_at=row["created_at"],
                vector_backend=row["vector_backend"],
                vector_json=row["vector_json"],
                vector_norm=float(row["vector_norm"]),
            )
            for row in rows
        ]


class MemoryService:
    def __init__(self, db: MemoryDatabase, embedding: EmbeddingBackend, min_score: float = 0.0):
        self.db = db
        self.embedding = embedding
        self.min_score = min_score

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "backend": "hash",
            "embedding_backend": self.embedding.name,
        }

    def add(self, payload: dict[str, Any]) -> dict[str, Any]:
        request_id = require_str(payload, "request_id")
        user_id = require_str(payload, "user_id")
        session_id = require_str(payload, "session_id")
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ApiError(400, "messages must be a non-empty array")

        prepared: list[dict[str, Any]] = []
        embedding_inputs: list[str] = []
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                raise ApiError(400, "messages[] entries must be objects")
            role = require_str(message, "role", path=f"messages[{index}].role")
            content = require_str(message, "content", path=f"messages[{index}].content")
            created_at = timestamp_to_iso(message.get("timestamp"))
            display_content = f"[{created_at}] {role}: {content}"
            searchable_content = "\n".join(
                [
                    f"user_id: {user_id}",
                    f"session_id: {session_id}",
                    f"role: {role}",
                    f"time: {created_at}",
                    content,
                ]
            )
            prepared.append(
                {
                    "id": stable_memory_id(user_id, session_id, request_id, index),
                    "request_id": request_id,
                    "user_id": user_id,
                    "session_id": session_id,
                    "message_index": index,
                    "role": role,
                    "raw_content": content,
                    "display_content": display_content,
                    "searchable_content": searchable_content,
                    "created_at": created_at,
                    "ingested_at": utc_now_iso(),
                }
            )
            embedding_inputs.append(searchable_content)

        vectors = self.embedding.embed_many(embedding_inputs)
        rows = []
        for row, vector in zip(prepared, vectors):
            row = dict(row)
            row["vector_backend"] = self.embedding.name
            row["vector_json"] = self.embedding.serialize(vector)
            row["vector_norm"] = vector_norm(vector)
            rows.append(row)

        self.db.upsert_rows(rows)
        return {
            "success": True,
            "request_id": request_id,
            "user_id": user_id,
            "session_id": session_id,
        }

    def search(self, payload: dict[str, Any]) -> dict[str, Any]:
        query = require_str(payload, "query")
        user_id = require_str(payload, "user_id")
        top_k = require_positive_int(payload, "top_k")
        options = payload.get("options")
        query_text = build_query_text(query, options)

        query_vector = self.embedding.embed_many([query_text])[0]
        query_norm = vector_norm(query_vector)
        rows = self.db.fetch_by_user(user_id)

        scored: list[tuple[float, MemoryRow]] = []
        for row in rows:
            if row.vector_backend == self.embedding.name:
                doc_vector = self.embedding.deserialize(row.vector_json)
                doc_norm = row.vector_norm
            elif self.embedding.name == "hash":
                # Hash mode can recover rows written by another backend because it
                # does not need an external model.
                doc_vector = self.embedding.embed_many([row.searchable_content])[0]
                doc_norm = vector_norm(doc_vector)
            else:
                continue

            score = cosine_similarity(query_vector, doc_vector, query_norm, doc_norm)
            if score > self.min_score:
                scored.append((score, row))

        scored.sort(key=lambda item: item[0], reverse=True)
        data = [
            {
                "id": row.memory_id,
                "content": row.display_content,
                "score": round(float(score), 6),
                "created_at": row.created_at,
            }
            for score, row in scored[:top_k]
        ]
        return {"data": data}


@dataclass
class M2ATextContext:
    raw_store: Any
    semantic_store: Any
    image_manager: Any
    chat_agent: Any = None
    rw_lock: ReadWriteLock = field(default_factory=ReadWriteLock)


class M2ATextMemoryService:
    """Text-only M2A backend exposed through the benchmark add/search contract."""

    def __init__(
        self,
        config_path: str,
        data_dir: str,
        update_mode: str = "agent",
    ):
        if update_mode not in {"direct", "agent", "both"}:
            raise ValueError("update_mode must be one of: direct, agent, both")
        self.config_path = config_path
        self.data_dir = data_dir
        self.update_mode = update_mode
        self.contexts: dict[str, M2ATextContext] = {}
        self.contexts_lock = threading.Lock()

    def health(self) -> dict[str, Any]:
        status = self._configuration_status()
        return {
            "ok": True,
            "backend": "m2a-text",
            "text_only": True,
            "update_mode": self.update_mode,
            **status,
        }

    def add(self, payload: dict[str, Any]) -> dict[str, Any]:
        request_id = require_str(payload, "request_id")
        user_id = require_str(payload, "user_id")
        session_id = require_str(payload, "session_id")
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ApiError(400, "messages must be a non-empty array")

        ctx = self._get_context(user_id)
        with ctx.rw_lock.write_lock():
            for index, message in enumerate(messages):
                if not isinstance(message, dict):
                    raise ApiError(400, "messages[] entries must be objects")
                role = require_str(message, "role", path=f"messages[{index}].role")
                content = require_str(message, "content", path=f"messages[{index}].content")
                event_time = timestamp_to_datetime(message.get("timestamp"))
                raw_msg_id = None

                if self.update_mode in {"agent", "both"}:
                    if ctx.chat_agent is None:
                        raise ApiError(500, "M2A agent context is not initialized")
                    from agent.config import TIME_FMT

                    chat_text = f"({role}, {event_time.strftime(TIME_FMT)}) {content}"
                    ctx.chat_agent.chat(user_text=chat_text, timestamp=event_time, role=role)
                    if ctx.chat_agent.raw_messages:
                        raw_msg_id = ctx.chat_agent.raw_messages[-1].msg_id

                if self.update_mode in {"direct", "both"}:
                    raw_msg_id = self._direct_add_memory(
                        ctx=ctx,
                        request_id=request_id,
                        session_id=session_id,
                        message_index=index,
                        role=role,
                        content=content,
                        event_time=event_time,
                        existing_raw_msg_id=raw_msg_id,
                    )

        return {
            "success": True,
            "request_id": request_id,
            "user_id": user_id,
            "session_id": session_id,
        }

    def search(self, payload: dict[str, Any]) -> dict[str, Any]:
        query = require_str(payload, "query")
        user_id = require_str(payload, "user_id")
        top_k = require_positive_int(payload, "top_k")
        query_text = build_query_text(query, payload.get("options"))

        ctx = self._get_context(user_id)
        with ctx.rw_lock.read_lock():
            memories = ctx.semantic_store.hybrid_search(query_text=query_text, top_k=top_k)
            data = []
            for memory in memories:
                item = {
                    "id": str(memory.memory_id),
                    "content": self._memory_content(memory),
                }
                created_at = self._memory_created_at(ctx, memory)
                if created_at:
                    item["created_at"] = created_at
                data.append(item)
        return {"data": data}

    def _direct_add_memory(
        self,
        ctx: M2ATextContext,
        request_id: str,
        session_id: str,
        message_index: int,
        role: str,
        content: str,
        event_time: dt.datetime,
        existing_raw_msg_id: Optional[int] = None,
    ) -> int:
        from agent.stores import RawMessage, SemanticMemory

        raw_msg_id = existing_raw_msg_id
        if raw_msg_id is None:
            raw_msg = RawMessage(
                msg_id=None,
                timestamp=event_time,
                role=role,
                text=content,
                image_path=None,
            )
            raw_msg_id = ctx.raw_store.append(raw_msg)

        created_at = event_time.isoformat(timespec="minutes")
        text = (
            f"request_id: {request_id}\n"
            f"session_id: {session_id}\n"
            f"message_index: {message_index}\n"
            f"role: {role}\n"
            f"time: {created_at}\n"
            f"content: {content}"
        )
        ctx.semantic_store.add(
            SemanticMemory(
                text=text,
                image_caption=None,
                image_path=None,
                evidence_ids=[[raw_msg_id, raw_msg_id]],
            )
        )
        return raw_msg_id

    def _get_context(self, user_id: str) -> M2ATextContext:
        scope = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:32]
        with self.contexts_lock:
            if scope in self.contexts:
                return self.contexts[scope]
            ctx = self._create_context(scope)
            self.contexts[scope] = ctx
            return ctx

    def _create_context(self, scope: str) -> M2ATextContext:
        cfg = self._load_valid_config()
        cfg = copy.deepcopy(cfg)
        user_dir = Path(self.data_dir) / scope
        user_dir.mkdir(parents=True, exist_ok=True)
        cfg.memory.raw_db_path = str(user_dir / "raw.db")
        cfg.memory.semantic_db_path = str(user_dir / "semantic.db")
        cfg.memory.reuse_db = True
        cfg.memory.text_only = True

        if self.update_mode == "direct":
            from agent.stores import ImageManager, RawMessageStore, SemanticStore

            image_manager = ImageManager()
            raw_store = RawMessageStore(db_path=cfg.memory.raw_db_path, reuse=True)
            semantic_store = SemanticStore(
                db_path=cfg.memory.semantic_db_path,
                re_use=True,
                text_embedder_config=cfg.text_embedding,
                multimodal_embedder_config=cfg.multimodal_embedding,
                text_only=True,
            )
            return M2ATextContext(raw_store=raw_store, semantic_store=semantic_store, image_manager=image_manager)

        from agent.agents.chat_agent import ChatAgent
        from agent.m2a import M2ASystem

        system = M2ASystem(config=cfg)
        chat_agent = ChatAgent(
            memory_manager=system.memory_manager,
            raw_store=system.raw_store,
            llm=system.llm,
            image_manager=system.image_manager,
            update_memory=True,
            update_only=True,
            config=cfg.chat_agent,
        )
        chat_agent.init_conversation(self._update_system_prompt())
        return M2ATextContext(
            raw_store=system.raw_store,
            semantic_store=system.semantic_store,
            image_manager=system.image_manager,
            chat_agent=chat_agent,
        )

    def _load_valid_config(self) -> Any:
        missing, error, cfg = self._load_config_status()
        if error:
            raise ApiError(503, error)
        if missing:
            raise ApiError(503, "M2A text-only config is incomplete: fill " + ", ".join(missing))
        return cfg

    def _configuration_status(self) -> dict[str, Any]:
        missing, error, _cfg = self._load_config_status()
        status = {
            "config_path": self.config_path,
            "configured": not missing and error is None,
        }
        if missing:
            status["missing"] = missing
        if error:
            status["config_error"] = error
        return status

    def _load_config_status(self) -> tuple[list[str], Optional[str], Any]:
        try:
            from agent.config import M2AConfig
        except Exception as exc:
            return [], f"M2A dependencies are not importable: {exc}", None

        if not os.path.exists(self.config_path):
            return [self.config_path], None, None

        try:
            cfg = M2AConfig.from_file(self.config_path)
        except Exception as exc:
            return [], f"Failed to load {self.config_path}: {exc}", None

        missing = []
        if self.update_mode in {"agent", "both"}:
            missing += self._missing_config_fields(
                "llm",
                {
                    "model": cfg.llm.model,
                    "base_url": cfg.llm.base_url,
                    "api_key": cfg.llm.api_key,
                },
            )
        missing += self._missing_config_fields(
            "text_embedding",
            {
                "model": cfg.text_embedding.model,
                "base_url": cfg.text_embedding.base_url,
                "api_key": cfg.text_embedding.api_key,
            },
        )
        if getattr(cfg.text_embedding, "dim", 0) <= 0:
            missing.append("text_embedding.dim")
        return missing, None, cfg

    @staticmethod
    def _missing_config_fields(section: str, values: dict[str, Any]) -> list[str]:
        missing = []
        for key, value in values.items():
            if value is None or (isinstance(value, str) and not value.strip()):
                missing.append(f"{section}.{key}")
        return missing

    @staticmethod
    def _update_system_prompt() -> str:
        return """
You are a text-only M2A memory update agent.

You will receive benchmark memory chunks as ordinary text messages. Update the
long-term memory so that later search requests can retrieve accurate facts from
the conversation. Do not use image fields or image tokens. Resolve relative time
expressions using the timestamp attached to each message. When no tool call is
needed, respond with an empty string.
"""

    @staticmethod
    def _memory_content(memory: Any) -> str:
        parts = []
        if memory.text:
            parts.append(memory.text)
        if memory.image_caption:
            parts.append("Image caption: " + memory.image_caption)
        return "\n".join(parts).strip()

    @staticmethod
    def _memory_created_at(ctx: M2ATextContext, memory: Any) -> Optional[str]:
        try:
            if not memory.evidence_ids:
                return None
            start = memory.evidence_ids[0][0]
            messages = ctx.raw_store.fetch_by_ids([[start, start]])
            if not messages:
                return None
            return messages[0].timestamp.isoformat(timespec="milliseconds").replace("+00:00", "Z")
        except Exception:
            return None


def require_str(payload: dict[str, Any], key: str, path: Optional[str] = None) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ApiError(400, f"{path or key} must be a non-empty string")
    return value


def require_positive_int(payload: dict[str, Any], key: str) -> int:
    value = payload.get(key)
    if isinstance(value, bool):
        raise ApiError(400, f"{key} must be a positive integer")
    try:
        value_int = int(value)
    except (TypeError, ValueError) as exc:
        raise ApiError(400, f"{key} must be a positive integer") from exc
    if value_int <= 0:
        raise ApiError(400, f"{key} must be a positive integer")
    return value_int


def build_query_text(query: str, options: Any) -> str:
    if options is None:
        return query
    if not isinstance(options, list) or not all(isinstance(option, str) for option in options):
        raise ApiError(400, "options must be an array of strings when provided")
    if not options:
        return query
    return query + "\nOptions:\n" + "\n".join(options)


def json_response(handler: BaseHTTPRequestHandler, status: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
    handler.send_header("Access-Control-Allow-Headers", "Content-Type,Authorization")
    handler.end_headers()
    handler.wfile.write(body)


def make_handler(service: Any) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "M2AMemoryAPI/1.0"

        def do_OPTIONS(self) -> None:
            json_response(self, 200, {})

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                json_response(self, 200, service.health())
                return
            json_response(self, 404, {"error": "not found"})

        def do_POST(self) -> None:
            try:
                payload = self._read_json()
                path = self.path.rstrip("/")
                if path in ("/add", "/v1/add"):
                    json_response(self, 200, service.add(payload))
                elif path in ("/search", "/v1/search"):
                    json_response(self, 200, service.search(payload))
                else:
                    json_response(self, 404, {"error": "not found"})
            except ApiError as exc:
                json_response(self, exc.status, {"error": exc.message})
            except Exception as exc:  # Keep benchmark clients from seeing HTML errors.
                json_response(self, 500, {"error": str(exc)})

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write("%s - - [%s] %s\n" % (self.address_string(), self.log_date_time_string(), fmt % args))

        def _read_json(self) -> dict[str, Any]:
            length_raw = self.headers.get("Content-Length")
            if not length_raw:
                raise ApiError(400, "missing JSON body")
            try:
                length = int(length_raw)
            except ValueError as exc:
                raise ApiError(400, "invalid Content-Length") from exc
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError as exc:
                raise ApiError(400, "request body must be valid JSON") from exc
            if not isinstance(payload, dict):
                raise ApiError(400, "request body must be a JSON object")
            return payload

    return Handler


def build_embedding_backend(args: argparse.Namespace) -> EmbeddingBackend:
    if args.embedding_backend == "hash":
        return HashEmbeddingBackend(dim=args.hash_dim)

    openai_backend = OpenAIEmbeddingBackend(
        base_url=args.embedding_base_url,
        api_key=args.embedding_api_key,
        model=args.embedding_model,
        timeout=args.embedding_timeout,
    )

    if args.embedding_backend == "openai":
        return openai_backend

    try:
        openai_backend.embed_many(["healthcheck"])
        return openai_backend
    except Exception as exc:
        print(f"Embedding service unavailable ({exc}); falling back to hash backend.", file=sys.stderr)
        return HashEmbeddingBackend(dim=args.hash_dim)


def build_service(args: argparse.Namespace) -> Any:
    if args.backend == "m2a-text":
        return M2ATextMemoryService(
            config_path=args.config,
            data_dir=args.m2a_data_dir,
            update_mode=args.m2a_update_mode,
        )

    embedding = build_embedding_backend(args)
    database = MemoryDatabase(args.db_path)
    return MemoryService(database, embedding, min_score=args.min_score)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the benchmark add/search memory API.")
    parser.add_argument(
        "--backend",
        choices=["hash", "m2a-text"],
        default=os.environ.get("M2A_MEMORY_API_BACKEND", "hash"),
        help="hash is a dependency-free baseline; m2a-text uses the text-only M2A pipeline.",
    )
    parser.add_argument("--host", default=os.environ.get("M2A_MEMORY_API_HOST", DEFAULT_HOST))
    parser.add_argument("--port", type=int, default=int(os.environ.get("M2A_MEMORY_API_PORT", DEFAULT_PORT)))
    parser.add_argument("--db-path", default=os.environ.get("M2A_MEMORY_API_DB", DEFAULT_DB_PATH))
    parser.add_argument(
        "--embedding-backend",
        choices=["auto", "hash", "openai"],
        default=os.environ.get("M2A_MEMORY_API_EMBEDDING_BACKEND", "auto"),
        help="auto tries the OpenAI-compatible endpoint first and falls back to hash.",
    )
    parser.add_argument(
        "--embedding-base-url",
        default=os.environ.get("M2A_TEXT_EMBEDDING_BASE_URL", "http://localhost:8010/v1"),
    )
    parser.add_argument("--embedding-api-key", default=os.environ.get("M2A_TEXT_EMBEDDING_API_KEY", "EMPTY"))
    parser.add_argument("--embedding-model", default=os.environ.get("M2A_TEXT_EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    parser.add_argument("--embedding-timeout", type=float, default=15.0)
    parser.add_argument("--hash-dim", type=int, default=DEFAULT_HASH_DIM)
    parser.add_argument(
        "--min-score",
        type=float,
        default=float(os.environ.get("M2A_MEMORY_API_MIN_SCORE", "0.0")),
        help="Only return memories with score greater than this value.",
    )
    parser.add_argument("--config", default=os.environ.get("M2A_CONFIG", DEFAULT_M2A_CONFIG))
    parser.add_argument("--m2a-data-dir", default=os.environ.get("M2A_MEMORY_API_M2A_DATA_DIR", DEFAULT_M2A_DATA_DIR))
    parser.add_argument(
        "--m2a-update-mode",
        choices=["direct", "agent", "both"],
        default=os.environ.get("M2A_MEMORY_API_M2A_UPDATE_MODE", "agent"),
        help="direct indexes submitted chunks; agent uses M2A LLM memory updates; both does both.",
    )
    return parser.parse_args(argv)


class BenchmarkHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    service = build_service(args)
    handler = make_handler(service)
    server = BenchmarkHTTPServer((args.host, args.port), handler)

    def stop_server(signum: int, _frame: Any) -> None:
        print(f"Received signal {signum}; shutting down.", file=sys.stderr)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop_server)
    signal.signal(signal.SIGINT, stop_server)

    print(
        f"Serving memory API on http://{args.host}:{args.port} "
        f"(backend={args.backend})",
        flush=True,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
