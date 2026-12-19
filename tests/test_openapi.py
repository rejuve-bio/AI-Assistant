import json
import re
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from fastapi import FastAPI
from fastapi.routing import APIRoute
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def openapi_spec():
    saved_app_modules = {
        k: v for k, v in sys.modules.items() if k == "app" or k.startswith("app.")
    }
    for k in list(saved_app_modules):
        sys.modules.pop(k, None)

    pkg = types.ModuleType("app")
    pkg.__path__ = [str(REPO_ROOT / "app")]
    sys.modules["app"] = pkg

    try:
        with patch("pymongo.MongoClient"), patch("redis.from_url"):
            from app.openapi import (
                API_DESCRIPTION,
                API_TITLE,
                API_VERSION,
                TAGS_METADATA,
                configure_openapi,
            )
            from app.routes import main_router

            app = FastAPI(
                title=API_TITLE,
                version=API_VERSION,
                description=API_DESCRIPTION,
                openapi_tags=TAGS_METADATA,
            )
            app.include_router(main_router)
            configure_openapi(app)
            yield app.openapi(), main_router
    finally:
        for k in [name for name in sys.modules if name == "app" or name.startswith("app.")]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_app_modules)


def test_all_router_endpoints_present_in_openapi(openapi_spec):
    spec, main_router = openapi_spec
    paths = spec["paths"]

    expected = {
        (route.path, method.lower())
        for route in main_router.routes
        if isinstance(route, APIRoute)
        for method in route.methods
        if method not in {"HEAD", "OPTIONS"}
    }
    actual = {
        (path, method.lower())
        for path, item in paths.items()
        for method in item
        if method.lower() in {"get", "post", "put", "patch", "delete"}
    }
    assert expected == actual


def test_usage_parameters_and_daily_breakdown(openapi_spec):
    spec, _ = openapi_spec
    usage = spec["paths"]["/v1/usage"]["get"]
    days = next(p for p in usage["parameters"] if p["name"] == "days")
    assert days["in"] == "query" and not days["required"]
    assert days["schema"]["default"] == 30
    assert days["schema"]["minimum"] == 1
    assert days["schema"]["maximum"] == 365

    responses = usage["responses"]
    assert {"200", "403", "422", "502"} <= responses.keys()
    schema = responses["200"]["content"]["application/json"]["schema"]
    assert schema["$ref"] == "#/components/schemas/UserTokenUsageResponse"
    models = spec["components"]["schemas"]
    fields = models["UserTokenUsageResponse"]["properties"]
    for name in ("daily_limit", "remaining_tokens"):
        assert {option["type"] for option in fields[name]["anyOf"]} == {"integer", "null"}
    assert fields["today"]["$ref"] == "#/components/schemas/DailyTokenUsage"
    assert fields["history"]["items"] == fields["today"]
    by_model = models["DailyTokenUsage"]["properties"]["by_model"]
    assert by_model["additionalProperties"]["$ref"] == "#/components/schemas/ModelTokenUsage"


def test_quota_response_formats(openapi_spec):
    spec, _ = openapi_spec
    paths = spec["paths"]
    for path, method in [("/query", "post"), ("/faq", "get")]:
        response = paths[path][method]["responses"]["429"]
        schema = response["content"]["application/json"]["schema"]
        assert schema["$ref"] == "#/components/schemas/LegacyErrorResponse"

    response = paths["/v1/query"]["post"]["responses"]["429"]
    variants = response["content"]["application/json"]["schema"]["anyOf"]
    assert {variant["$ref"] for variant in variants} == {
        "#/components/schemas/TextErrorResponse",
        "#/components/schemas/LegacyErrorResponse",
    }
    socket_error = spec["x-socketio"]["server_events"]["error"]
    assert "daily token quota" in socket_error["description"]


def test_bearer_security_applied_except_health_check(openapi_spec):
    spec, _ = openapi_spec
    assert "BearerAuth" in spec["components"]["securitySchemes"]

    for path, item in spec["paths"].items():
        for method, op in item.items():
            if not isinstance(op, dict):
                continue
            if (path, method.lower()) == ("/", "get"):
                assert op["security"] == []
            else:
                assert op["security"] == [{"BearerAuth": []}]
            for param in op.get("parameters", []):
                assert not (
                    param.get("in") == "header"
                    and param.get("name", "").lower() == "authorization"
                )


def test_get_operations_have_no_request_body(openapi_spec):
    spec, _ = openapi_spec
    for path, item in spec["paths"].items():
        if "get" in item:
            assert "requestBody" not in item["get"], f"GET {path} must not have requestBody"


def test_legacy_query_requires_a_thread_except_for_uploads(openapi_spec):
    spec, _ = openapi_spec
    body = spec["paths"]["/query"]["post"]["requestBody"]
    assert body["required"]
    for media_type, entry in body["content"].items():
        validator = Draft202012Validator({**entry["schema"], "components": spec["components"]})
        for field in ("question", "query", "resume", "json_query"):
            validator.validate({"thread_id": "thread-1", field: "value"})
            assert not validator.is_valid({field: "value"})
        assert not validator.is_valid({"thread_id": "thread-1"})
        upload = {"uploaded_files": ["document.pdf"]}
        assert validator.is_valid(upload) == (media_type == "multipart/form-data")
        assert not validator.is_valid({**upload, "question": "Summarize this"})


def test_delete_content_requires_form_id(openapi_spec):
    spec, _ = openapi_spec
    body = spec["paths"]["/delete_content"]["delete"]["requestBody"]
    assert body["required"]
    schema = body["content"]["application/x-www-form-urlencoded"]["schema"]
    validator = Draft202012Validator({**schema, "components": spec["components"]})
    validator.validate({"content_id": "doc-1"})
    validator.validate({"content_id": "doc-1", "content_type": "web"})
    for invalid in ({}, {"content_id": None}, {"content_id": ""}):
        assert not validator.is_valid(invalid)


@pytest.mark.parametrize("path, field", [("/audio/summary", "content_id"), ("/audio/query", "query_id")])
def test_legacy_audio_form_and_response_types(openapi_spec, path, field):
    spec, _ = openapi_spec
    operation = spec["paths"][path]["get"]
    body = operation["x-legacy-form"]
    assert body["required"]
    schema = body["content"]["application/x-www-form-urlencoded"]["schema"]
    validator = Draft202012Validator({**schema, "components": spec["components"]})
    validator.validate({field: "id-1"})
    assert not validator.is_valid({})
    responses = operation["responses"]
    assert set(responses["200"]["content"]) == {"audio/mpeg"}
    assert responses["200"]["content"]["audio/mpeg"]["schema"]["format"] == "binary"
    assert "application/json" in responses["400"]["content"]


def test_all_schema_refs_resolve(openapi_spec):
    spec, _ = openapi_spec
    defined = set(spec["components"]["schemas"].keys())
    referenced = set(re.findall(r'"#/components/schemas/([^"]+)"', json.dumps(spec)))
    missing = referenced - defined
    assert not missing, f"Unresolved schema refs: {missing}"


def test_v1_request_bodies_and_legacy_deprecation(openapi_spec):
    spec, _ = openapi_spec
    paths = spec["paths"]

    v1_query_ct = paths["/v1/query"]["post"]["requestBody"]["content"]
    assert "application/json" in v1_query_ct
    assert "multipart/form-data" in v1_query_ct

    assert "application/json" in paths["/v1/threads/{thread_id}/context"]["put"]["requestBody"]["content"]
    assert "application/json" in paths["/v1/threads/{thread_id}/messages"]["post"]["requestBody"]["content"]
    assert "application/json" in paths["/v1/threads/{thread_id}"]["patch"]["requestBody"]["content"]

    legacy_paths = [p for p in paths if not p.startswith("/v1/") and p != "/"]
    for path in legacy_paths:
        for method, op in paths[path].items():
            if isinstance(op, dict):
                assert op.get("deprecated") is True, f"{method.upper()} {path} should be deprecated"


def test_record_message_requires_one_run_or_install(openapi_spec):
    spec, _ = openapi_spec
    operation = spec["paths"]["/v1/threads/{thread_id}/messages"]["post"]
    schema = operation["requestBody"]["content"]["application/json"]["schema"]
    validator = Draft202012Validator({**schema, "components": spec["components"]})
    run = {"type": "run", "kind": "galaxy", "id": "run-1"}
    files = {"type": "files", "files": [{"id": "output-1"}]}
    install = {"type": "install", "id": "install-1", "status": "installing"}

    for parts in ([run], [run, files], [install]):
        validator.validate({"parts": parts})
    for parts in ([], [files], [run, install], [run, run], [install, install], [{"id": "install-1"}]):
        assert not validator.is_valid({"parts": parts})


def test_install_messages_and_proposals_match_thread_responses(openapi_spec):
    from app.routes import _format_v1_message

    spec, _ = openapi_spec
    operation = spec["paths"]["/v1/threads/{thread_id}/messages"]["post"]
    schema = operation["responses"]["201"]["content"]["application/json"]["schema"]
    validator = Draft202012Validator({**schema, "components": spec["components"]})
    for result in (
        {"status": "installed", "tools": [{"id": "demo", "name": "Demo"}]},
        {"status": "failed", "error": "Repository unavailable"},
    ):
        stored = {"role": "system", "install_part": {"id": "install-1", **result}}
        message = _format_v1_message("thread-1", stored, 0)
        validator.validate(message)
        assert message["parts"] == [{"type": "install", "id": "install-1", **result}]

    data = {"owner": "example", "name": "demo_tool", "description": "Demo tool", "tool_ids": ["demo"]}
    stored = {"role": "assistant", "proposals": [{"kind": "galaxy-install", "data": data}]}
    message = _format_v1_message("thread-1", stored, 1)
    validator.validate(message)
    assert message["parts"][-1]["title"] == "Install example/demo_tool"
    for name in ("ProposalPart", "LegacyProposalItem"):
        fields = spec["components"]["schemas"][name]["properties"]
        assert "galaxy-install" in fields["kind"]["description"]


def test_socketio_documented_in_openapi(openapi_spec):
    spec, _ = openapi_spec
    assert "/socket.io/" in spec["info"]["description"]
    socketio_ext = spec["x-socketio"]
    assert socketio_ext["path"] == "/socket.io/"
    assert set(socketio_ext["client_events"].keys()) == {
        "connect",
        "disconnect",
        "join_room",
        "question",
    }
    assert set(socketio_ext["server_events"].keys()) == {"response", "update", "error"}


def test_socket_question_and_response_envelopes(openapi_spec):
    spec, _ = openapi_spec
    events = spec["x-socketio"]
    question = events["client_events"]["question"]["payload"]
    request = Draft202012Validator({**question, "components": spec["components"]})
    request.validate({"question": "Hello", "thread_id": "thread-1"})
    for invalid in ({"question": "Hello"}, {"question": "Hello", "thread_id": ""}, {"thread_id": "thread-1"}):
        assert not request.is_valid(invalid)

    response = events["server_events"]["response"]["payload"]
    reply = Draft202012Validator({**response, "components": spec["components"]})
    reply.validate({"message": "Connected successfully"})
    reply.validate({"response": "user sam joined room"})
    reply.validate({"status": "completed", "response": {"text": "Answer"}})
    busy = {"text": "Still working", "json_format": None, "status": "busy"}
    reply.validate({"status": "completed", "response": busy})
    assert not reply.is_valid({"status": "busy", "response": busy})


def test_exported_openapi_files_match_app(openapi_spec):
    spec, _ = openapi_spec
    json_path = REPO_ROOT / "docs" / "openapi.json"
    yaml_path = REPO_ROOT / "docs" / "openapi.yaml"

    assert json_path.exists(), "docs/openapi.json missing — run scripts/export_openapi.py"
    assert yaml_path.exists(), "docs/openapi.yaml missing — run scripts/export_openapi.py"

    assert json.loads(json_path.read_text(encoding="utf-8")) == spec
    assert yaml.safe_load(yaml_path.read_text(encoding="utf-8")) == spec
