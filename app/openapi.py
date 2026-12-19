from typing import Any, Dict, Type

from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi
from pydantic import BaseModel
from pydantic.json_schema import models_json_schema

from app.schemas.query import V1QueryRequest
from app.schemas.socket import (
    SocketErrorEvent,
    SocketJoinRoomPayload,
    SocketQuestionPayload,
    SocketResponseEvent,
    SocketUpdateEvent,
)
from app.schemas.threads import (
    RecordThreadRunRequest,
    RenameThreadRequest,
    ThreadContextUpdateRequest,
)

API_TITLE = "Rejuve.Bio AI Assistant API"
API_VERSION = "1.0.0"

API_DESCRIPTION = """
Backend HTTP and real-time Socket.IO API for the Rejuve.Bio AI Assistant.

## Authentication
All endpoints (except `GET /`) require a valid HS256 JWT in the `Authorization` header:
`Authorization: Bearer <token>` (raw `<token>` without the `Bearer` prefix is also accepted by legacy clients).
Missing or invalid tokens return HTTP `403` with `{"text": "Token is missing!"}` or `{"text": "Token is invalid!"}`.

## Rate limits and token usage
SlowAPI limits each client IP to **200 HTTP requests per minute** by default. Exceeding this limit returns HTTP `429` with an `error` field.

An optional per-user token quota resets at midnight UTC. Check `GET /v1/usage` for the daily limit and remaining tokens.
Both fields are null when the quota is disabled. Once the quota is reached, `POST /v1/query` returns HTTP `429` with a `text` field.
`POST /query` and `GET /faq?context=hypothesis` return HTTP `429` with an `error` field.
Socket.IO questions emit an `error` event when the quota is reached.

## Real-Time Socket.IO Protocol (`/socket.io/`)
In addition to HTTP routes, the server exposes a Socket.IO ASGI endpoint mounted at `/socket.io/` (`app/socket_manager.py`).

### Connection & Authentication
- **Path:** `/socket.io/`
- **Header:** `Authorization: Bearer <token>` during the Socket.IO handshake. Invalid or missing tokens reject the connection (`connect` returns `false`).
- On connect, the client is automatically joined to its personal room `{user_id}` and receives a `response` event: `{"message": "Connected successfully"}`.

### Client -> Server Events
| Event | Payload Schema | Behavior |
| --- | --- | --- |
| `connect` | Handshake `Authorization` header | Authenticates JWT, saves session, auto-joins `{user_id}`, emits `response`. |
| `disconnect` | — | Leaves `{user_id}` room and cleans up session. |
| `join_room` | `SocketJoinRoomPayload` (`{"thread_id": "..."}`) | Joins room `{user_id}:{thread_id}` (or `{user_id}` if omitted) and emits `response`. |
| `question` | `SocketQuestionPayload` (`{"question": "...", "thread_id": "..."}`) | Send both fields. The server joins the thread room, checks the quota and thread lock, then streams updates and a final response. |

### Server -> Client Events
| Event | Payload Schema | When Emitted |
| --- | --- | --- |
| `response` | `SocketResponseEvent` | Acknowledges `connect` and `join_room`. Question replies have `status: "completed"`. If the thread is busy, the nested `response.status` is `"busy"`. |
| `update` | `SocketUpdateEvent` | Intermediate progress/status updates streamed while processing a `question`. |
| `error` | `SocketErrorEvent` | Missing question or thread ID, exhausted daily token quota, or processing exceptions. |
""".strip()

TAGS_METADATA = [
    {
        "name": "Threads v1",
        "description": "Thread lifecycle, message history, context, and status updates for runs and Galaxy installations.",
    },
    {
        "name": "Query & Files v1",
        "description": "Threads v1 file upload and proposal-oriented query endpoints.",
    },
    {
        "name": "Usage v1",
        "description": "Daily token usage and quota for the authenticated user.",
    },
    {
        "name": "Legacy",
        "description": "Deprecated pre-v1 endpoints retained for backward compatibility.",
    },
    {
        "name": "Health",
        "description": "Service liveness check.",
    },
]

_EXTRA_SCHEMAS: list[Type[BaseModel]] = [
    V1QueryRequest,
    ThreadContextUpdateRequest,
    RecordThreadRunRequest,
    RenameThreadRequest,
    SocketJoinRoomPayload,
    SocketQuestionPayload,
    SocketUpdateEvent,
    SocketResponseEvent,
    SocketErrorEvent,
]

_PUBLIC_OPERATIONS = {("/", "get")}
_REQUIRED_FORM_IDS = {
    ("delete", "/delete_content"): "content_id",
    ("get", "/audio/summary"): "content_id",
    ("get", "/audio/query"): "query_id",
}


def schema_ref(model: Type[BaseModel]) -> Dict[str, str]:
    """Returns an OpenAPI $ref pointing to a model registered in components.schemas."""
    return {"$ref": f"#/components/schemas/{model.__name__}"}


def json_request_body(
    model: Type[BaseModel],
    description: str,
    required: bool = True,
) -> Dict[str, Any]:
    """Builds an OpenAPI requestBody block for handlers reading raw `await request.json()`."""
    return {
        "requestBody": {
            "required": required,
            "description": description,
            "content": {
                "application/json": {
                    "schema": schema_ref(model),
                }
            },
        }
    }


def _strip_authorization_header_param(operation: Dict[str, Any]) -> None:
    params = operation.get("parameters")
    if not params:
        return
    filtered = [
        p for p in params
        if not (p.get("in") == "header" and p.get("name", "").lower() == "authorization")
    ]
    if filtered:
        operation["parameters"] = filtered
    else:
        operation.pop("parameters", None)


def _document_query_form(body: dict, schemas: dict) -> None:
    body["required"] = True
    content = body["content"]
    ref = content["multipart/form-data"]["schema"]["$ref"]
    form = schemas[ref.rsplit("/", 1)[-1]]

    def nonempty(field: str) -> dict:
        return {"required": [field], "properties": {field: {"type": "string", "minLength": 1}}}

    prompts = [nonempty(key) for key in ("question", "query", "json_query")]
    turn = {**nonempty("thread_id"), "anyOf": [*prompts, nonempty("resume")]}
    # _dispatch_query returns upload results before checking the thread ID for file-only calls.
    upload = {
        "required": ["uploaded_files"],
        "properties": {"uploaded_files": {"type": "array", "minItems": 1}},
        "not": {"anyOf": prompts},
    }
    form["anyOf"] = [turn, upload]
    fields = {key: value for key, value in form["properties"].items() if key != "uploaded_files"}
    content["application/x-www-form-urlencoded"] = {
        "schema": {"type": "object", **turn, "properties": {**fields, **turn["properties"]}}
    }


def _document_legacy_form(method: str, path: str, operation: dict, schemas: dict) -> None:
    body = operation.get("requestBody")
    if not body:
        return

    if (method, path) == ("post", "/query"):
        _document_query_form(body, schemas)

    # The handlers accept missing form values so they can return their own HTTP 400.
    field = _REQUIRED_FORM_IDS.get((method, path))
    if field:
        body["required"] = True
        ref = body["content"]["application/x-www-form-urlencoded"]["schema"]["$ref"]
        form = schemas[ref.rsplit("/", 1)[-1]]
        form["required"] = [field]
        form["properties"][field] = {"type": "string", "minLength": 1}

    # Browser clients cannot send a GET body. Keep the wire format for other clients.
    if method == "get":
        operation["x-legacy-form"] = operation.pop("requestBody")


def _register_extra_schemas(openapi_schema: Dict[str, Any]) -> None:
    components = openapi_schema.setdefault("components", {})
    schemas = components.setdefault("schemas", {})
    _, generated = models_json_schema(
        [(m, "validation") for m in _EXTRA_SCHEMAS],
        ref_template="#/components/schemas/{model}",
    )
    for name, definition in generated.get("$defs", {}).items():
        schemas.setdefault(name, definition)


def _socketio_extension() -> Dict[str, Any]:
    return {
        "path": "/socket.io/",
        "auth": {
            "header": "Authorization",
            "format": "Bearer <jwt>",
        },
        "rooms": ["{user_id}", "{user_id}:{thread_id}"],
        "client_events": {
            "connect": {"description": "Authenticate via HTTP Authorization header and join {user_id} room."},
            "disconnect": {"description": "Leave user room on disconnect."},
            "join_room": {"payload": schema_ref(SocketJoinRoomPayload)},
            "question": {"payload": schema_ref(SocketQuestionPayload)},
        },
        "server_events": {
            "response": {"payload": schema_ref(SocketResponseEvent)},
            "update": {"payload": schema_ref(SocketUpdateEvent)},
            "error": {
                "payload": schema_ref(SocketErrorEvent),
                "description": "Invalid question, exhausted daily token quota, or processing failure.",
            },
        },
    }


def configure_openapi(app: FastAPI) -> None:
    """Attaches a customized OpenAPI schema generator with BearerAuth, extra schemas, and Socket.IO metadata."""

    def custom_openapi() -> Dict[str, Any]:
        if app.openapi_schema:
            return app.openapi_schema

        openapi_schema = get_openapi(
            title=API_TITLE,
            version=API_VERSION,
            description=API_DESCRIPTION,
            tags=TAGS_METADATA,
            routes=app.routes,
        )

        _register_extra_schemas(openapi_schema)

        components = openapi_schema.setdefault("components", {})
        security_schemes = components.setdefault("securitySchemes", {})
        security_schemes["BearerAuth"] = {
            "type": "http",
            "scheme": "bearer",
            "bearerFormat": "JWT",
            "description": "HS256 JWT containing `user_id`. Passed in the `Authorization` header.",
        }

        for path, path_item in openapi_schema.get("paths", {}).items():
            for method, operation in path_item.items():
                if not isinstance(operation, dict):
                    continue
                _strip_authorization_header_param(operation)
                if operation.get("deprecated"):
                    _document_legacy_form(method, path, operation, components["schemas"])
                if (path, method.lower()) in _PUBLIC_OPERATIONS:
                    operation["security"] = []
                else:
                    operation["security"] = [{"BearerAuth": []}]

        openapi_schema["x-socketio"] = _socketio_extension()

        app.openapi_schema = openapi_schema
        return app.openapi_schema

    app.openapi = custom_openapi

