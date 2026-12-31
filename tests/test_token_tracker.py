"""Tests for per-request token tracking, daily MongoDB persistence, quota checks, and /v1/usage."""

import asyncio
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def token_env():
    """Load target modules cleanly without triggering heavy app/__init__.py imports."""
    saved_modules = {
        k: v for k, v in sys.modules.items()
        if k == "app" or k.startswith("app.")
        or k in {"sentence_transformers", "langchain_google_genai"}
    }
    for k in list(saved_modules):
        sys.modules.pop(k, None)

    pkg = types.ModuleType("app")
    pkg.__path__ = [str(REPO_ROOT / "app")]
    sys.modules["app"] = pkg
    sys.modules["sentence_transformers"] = MagicMock()
    sys.modules["langchain_google_genai"] = MagicMock()

    try:
        with patch("pymongo.MongoClient"), patch("redis.from_url"):
            import app.lib.auth as auth_mod
            import app.lib.token_tracker as tracker_mod
            import app.llm_handle.llm_models as llm_mod
            import app.rag.utils.content_analyzer as analyzer_mod
            import app.routes as routes_mod
            import app.socket_manager as socket_mod
            import app.storage.mongo_storage as mongo_mod
            import app.storage.redis as redis_mod

            yield {
                "auth": auth_mod,
                "tracker": tracker_mod,
                "llm": llm_mod,
                "analyzer": analyzer_mod,
                "routes": routes_mod,
                "socket": socket_mod,
                "mongo": mongo_mod,
                "redis": redis_mod,
            }
    finally:
        for k in [
            name for name in sys.modules
            if name == "app" or name.startswith("app.")
            or name in {"sentence_transformers", "langchain_google_genai"}
        ]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_modules)


def test_accumulator_and_threadpool_propagation(token_env):
    tracker = token_env["tracker"]

    # Outside any tracked context, recording is a safe no-op.
    tracker.record_llm_usage("openai", "gpt-4o", 100, 50, 150)
    assert tracker.get_current_tracker() is None

    def worker_calls():
        tracker.record_llm_usage("openai", "gpt-3.5-turbo", 10, 5)
        tracker.record_llm_usage("gemini", "gemini-2.5-flash", 20, 10, 30)

    async def run_both():
        with tracker.track_tokens() as acc:
            await run_in_threadpool(worker_calls)
            return acc.snapshot()

    snap = asyncio.run(run_both())
    assert snap["input_tokens"] == 30
    assert snap["output_tokens"] == 15
    assert snap["total_tokens"] == 45
    assert snap["llm_calls"] == 2
    assert "openai:gpt-3_5-turbo" in snap["by_model"]
    assert "gemini:gemini-2_5-flash" in snap["by_model"]


def test_concurrent_contexts_do_not_leak(token_env):
    tracker = token_env["tracker"]

    async def user_task(user_label: str, tokens: int):
        with tracker.track_tokens() as acc:
            await asyncio.sleep(0.01)
            tracker.record_llm_usage("openai", user_label, tokens, 1, tokens + 1)
            await asyncio.sleep(0.01)
            return acc.snapshot()

    async def run_parallel():
        return await asyncio.gather(user_task("u1", 100), user_task("u2", 250))

    s1, s2 = asyncio.run(run_parallel())
    assert s1["total_tokens"] == 101 and list(s1["by_model"]) == ["openai:u1"]
    assert s2["total_tokens"] == 251 and list(s2["by_model"]) == ["openai:u2"]


def test_llm_providers_and_content_analyzer_record_usage(token_env):
    tracker = token_env["tracker"]
    llm_mod = token_env["llm"]
    analyzer_mod = token_env["analyzer"]

    openai_resp = MagicMock()
    openai_resp.choices = [MagicMock(message=MagicMock(content="hello", tool_calls=[]))]
    openai_resp.usage = MagicMock(prompt_tokens=12, completion_tokens=8, total_tokens=20)

    gemini_msg = MagicMock(content="hi", tool_calls=[])
    gemini_msg.usage_metadata = {"input_tokens": 30, "output_tokens": 10, "total_tokens": 40}

    raw_gemini_resp = MagicMock(text="summary text")
    raw_gemini_resp.usage_metadata = MagicMock(
        spec=["prompt_token_count", "candidates_token_count", "total_token_count"],
        prompt_token_count=50,
        candidates_token_count=15,
        total_token_count=65,
    )

    with patch.object(llm_mod.openai.chat.completions, "create", return_value=openai_resp):
        oai = llm_mod.OpenAIModel(api_key="k", model_provider="openai", model_name="gpt-4o")
        gem = llm_mod.GeminiModel(api_key="k", model_provider="gemini", model_name="gemini-2.5-flash")
        gem.model = MagicMock()
        gem.model.invoke.return_value = gemini_msg
        gem.model.bind_tools.return_value.invoke.return_value = gemini_msg

        raw_gem_llm = MagicMock(model_provider="gemini", model_name="gemini-2.5-flash")
        raw_gem_llm.model = MagicMock()
        raw_gem_llm.model.generate_content.return_value = raw_gemini_resp
        analyzer = analyzer_mod.ContentAnalyzer(raw_gem_llm)

        with tracker.track_tokens() as acc:
            oai.generate("q1")
            oai.generate_with_tools([{"role": "user", "content": "q2"}], [])
            gem.generate("q3")
            gem.generate_with_tools([{"role": "user", "content": "q4"}], [])
            assert analyzer._generate_text("q5") == "summary text"

    snap = acc.snapshot()
    assert snap["llm_calls"] == 5
    assert snap["input_tokens"] == 12 + 12 + 30 + 30 + 50
    assert snap["output_tokens"] == 8 + 8 + 10 + 10 + 15
    assert snap["total_tokens"] == 20 + 20 + 40 + 40 + 65


def test_mongo_manager_daily_usage_and_history(token_env):
    mongo_mod = token_env["mongo"]

    with patch.object(mongo_mod, "MongoClient"):
        mgr = mongo_mod.MongoManager()

    coll = MagicMock()
    mgr.token_usage_collection = coll

    ok = mgr.increment_token_usage(
        user_id="user-1",
        input_tokens=100,
        output_tokens=25,
        total_tokens=125,
        llm_calls=3,
        by_model={"openai:gpt-4o": {"input_tokens": 100, "output_tokens": 25, "total_tokens": 125, "llm_calls": 3}},
        date_str="2026-12-01",
    )
    assert ok is True
    filter_arg, update_arg = coll.update_one.call_args[0]
    assert filter_arg == {"user_id": "user-1", "date": "2026-12-01"}
    assert update_arg["$inc"]["total_tokens"] == 125
    assert update_arg["$inc"]["request_count"] == 1
    assert update_arg["$inc"]["by_model.openai:gpt-4o.llm_calls"] == 3
    assert coll.update_one.call_args[1]["upsert"] is True

    coll.find_one.return_value = None
    empty_day = mgr.get_daily_token_usage("user-1", "2026-12-01")
    assert empty_day["total_tokens"] == 0 and empty_day["date"] == "2026-12-01"

    coll.find_one.return_value = {
        "user_id": "user-1",
        "date": "2026-12-01",
        "input_tokens": 100,
        "output_tokens": 25,
        "total_tokens": 125,
        "request_count": 1,
        "llm_calls": 3,
        "by_model": {},
        "updated_at": datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc),
    }
    day = mgr.get_daily_token_usage("user-1", "2026-12-01")
    assert day["total_tokens"] == 125
    assert day["updated_at"] == "2026-12-01T12:00:00Z"


def test_quota_check_and_persist_behavior(token_env, monkeypatch):
    tracker = token_env["tracker"]
    mongo_mod = token_env["mongo"]
    redis_mod = token_env["redis"]

    # Disabled quota (default 0) skips store calls completely.
    monkeypatch.setenv("DAILY_USER_TOKEN_LIMIT", "0")
    assert tracker.check_daily_token_quota("u1") == (True, 0, 0)

    # Enabled quota uses Redis fast path when warm, falls back to MongoDB when cold.
    monkeypatch.setenv("DAILY_USER_TOKEN_LIMIT", "1000")
    fake_redis = MagicMock()
    fake_redis.get.return_value = "400"
    with patch.object(redis_mod.redis_manager, "_redis_client", fake_redis):
        assert tracker.check_daily_token_quota("u1", "2026-12-01") == (True, 400, 1000)

        fake_redis.get.return_value = None
        with patch.object(
            mongo_mod.mongo_db_manager,
            "get_daily_token_usage",
            return_value={"total_tokens": 1000},
        ):
            assert tracker.check_daily_token_quota("u1", "2026-12-01") == (False, 1000, 1000)
            fake_redis.set.assert_called_once()

        # Persisting skips empty usage, writes MongoDB + updates warm Redis cache otherwise.
        empty = tracker.TokenUsageAccumulator()
        with patch.object(mongo_mod.mongo_db_manager, "increment_token_usage") as inc_mock:
            tracker.persist_token_usage("u1", empty, "2026-12-01")
            inc_mock.assert_not_called()

        acc = tracker.TokenUsageAccumulator()
        acc.add("openai", "gpt-4o", 50, 25, 75)
        with patch.object(mongo_mod.mongo_db_manager, "increment_token_usage") as inc_mock:
            tracker.persist_token_usage("u1", acc, "2026-12-01")
            inc_mock.assert_called_once()
            fake_redis.eval.assert_called_once()


def _build_test_client(token_env, fake_agent):
    auth_mod = token_env["auth"]
    routes_mod = token_env["routes"]

    app = FastAPI()
    app.include_router(routes_mod.main_router)
    app.dependency_overrides[auth_mod.token_required] = lambda: auth_mod.AuthContext(
        user_id="user-1", token="tok"
    )
    assistant = MagicMock()
    assistant.agent = fake_agent
    assistant._record_thread_turn = MagicMock()
    assistant.basic_llm = MagicMock()
    assistant.advanced_llm = MagicMock()
    app.state.ai_assistant = assistant
    return TestClient(app), assistant


def test_http_routes_track_usage_enforce_quota_and_serve_v1_usage(token_env, monkeypatch):
    tracker = token_env["tracker"]
    routes_mod = token_env["routes"]
    mongo_mod = token_env["mongo"]
    redis_mod = token_env["redis"]

    def fake_agent(*args, **kwargs):
        tracker.record_llm_usage("gemini", "gemini-2.5-flash", 60, 40, 100)
        return {"text": "Answer", "json_format": None, "agents_completed": []}

    client, _ = _build_test_client(token_env, fake_agent)
    tid = "11111111-1111-4111-8111-111111111111"

    monkeypatch.setenv("DAILY_USER_TOKEN_LIMIT", "0")
    with (
        patch.object(mongo_mod.mongo_db_manager, "thread_owner_conflict", return_value=False),
        patch.object(mongo_mod.mongo_db_manager, "get_thread_summary", return_value={"id": tid}),
        patch.object(mongo_mod.mongo_db_manager, "find_message_by_client_id", return_value=None),
        patch.object(
            mongo_mod.mongo_db_manager,
            "get_thread",
            return_value={"messages": [{"seq": 0, "role": "assistant", "text": "Answer"}]},
        ),
        patch.object(mongo_mod.mongo_db_manager, "increment_token_usage") as inc_mock,
        patch.object(redis_mod.redis_manager, "acquire_thread_lock", return_value=True),
        patch.object(redis_mod.redis_manager, "release_thread_lock"),
    ):
        resp = client.post(
            "/v1/query",
            json={"thread_id": tid, "parts": [{"type": "text", "text": "hello"}]},
        )
        assert resp.status_code == 201
        inc_mock.assert_called_once()
        assert inc_mock.call_args.kwargs["total_tokens"] == 100

    # When quota is exceeded, /v1/query and /query reject with 429 before invoking agent.
    monkeypatch.setenv("DAILY_USER_TOKEN_LIMIT", "500")
    fake_redis = MagicMock()
    fake_redis.get.return_value = "500"
    with (
        patch.object(redis_mod.redis_manager, "_redis_client", fake_redis),
        patch.object(mongo_mod.mongo_db_manager, "thread_owner_conflict", return_value=False),
        patch.object(mongo_mod.mongo_db_manager, "get_thread_summary", return_value={"id": tid}),
        patch.object(mongo_mod.mongo_db_manager, "find_message_by_client_id", return_value=None),
    ):
        r_v1 = client.post(
            "/v1/query",
            json={"thread_id": tid, "parts": [{"type": "text", "text": "blocked"}]},
        )
        assert r_v1.status_code == 429
        assert "Daily token limit exceeded" in r_v1.json()["text"]

        r_legacy = client.post("/query", data={"question": "blocked", "thread_id": tid})
        assert r_legacy.status_code == 429
        assert "Daily token limit exceeded" in r_legacy.json()["error"]

    # GET /v1/usage returns today, history, daily_limit, and remaining_tokens.
    with (
        patch.object(
            mongo_mod.mongo_db_manager,
            "get_daily_token_usage",
            return_value={"date": "2026-12-01", "total_tokens": 350, "input_tokens": 200, "output_tokens": 150, "request_count": 2, "llm_calls": 4, "by_model": {}, "updated_at": None},
        ),
        patch.object(mongo_mod.mongo_db_manager, "get_user_token_usage_history", return_value=[]),
    ):
        usage_resp = client.get("/v1/usage?days=7")
        assert usage_resp.status_code == 200
        body = usage_resp.json()
        assert body["user_id"] == "user-1"
        assert body["daily_limit"] == 500
        assert body["remaining_tokens"] == 150
        assert body["today"]["total_tokens"] == 350


def test_socket_question_enforces_quota_and_persists_tokens(token_env, monkeypatch):
    tracker = token_env["tracker"]
    socket_mod = token_env["socket"]
    redis_mod = token_env["redis"]
    mongo_mod = token_env["mongo"]

    class FakeSio:
        def __init__(self):
            self.handlers = {}
            self.sessions = {"sid1": {"user_id": "user-1", "token": "tok"}}
            self.emitted = []

        def event(self, fn):
            self.handlers[fn.__name__] = fn
            return fn

        async def get_session(self, sid):
            return self.sessions[sid]

        async def enter_room(self, sid, room):
            pass

        async def emit(self, event, data, room=None, **kwargs):
            self.emitted.append((event, data, room))

    sio = FakeSio()
    fastapi_app = MagicMock()
    fastapi_app.state.ai_assistant = MagicMock()
    fastapi_app.state.ai_assistant.assistant = None  # force agent() path

    def fake_agent(*args, **kwargs):
        tracker.record_llm_usage("openai", "gpt-4o", 40, 20, 60)
        return {"text": "Socket reply", "json_format": None}

    fastapi_app.state.ai_assistant.agent = fake_agent
    socket_mod.register_socket_events(sio, fastapi_app)

    # 1. Quota exceeded -> emits error without invoking agent
    monkeypatch.setenv("DAILY_USER_TOKEN_LIMIT", "100")
    fake_redis = MagicMock()
    fake_redis.get.return_value = "120"
    with patch.object(redis_mod.redis_manager, "_redis_client", fake_redis):
        asyncio.run(sio.handlers["question"]("sid1", {"question": "hi", "thread_id": "t1"}))
    assert sio.emitted[-1][0] == "error"
    assert "Daily token limit exceeded" in sio.emitted[-1][1]["error"]

    # 2. Within quota -> emits completed response and persists tokens in background
    sio.emitted.clear()
    fake_redis.get.return_value = "10"

    async def run_allowed():
        with (
            patch.object(redis_mod.redis_manager, "_redis_client", fake_redis),
            patch.object(redis_mod.redis_manager, "acquire_thread_lock", return_value=True),
            patch.object(redis_mod.redis_manager, "release_thread_lock"),
            patch.object(mongo_mod.mongo_db_manager, "increment_token_usage") as inc_mock,
        ):
            await sio.handlers["question"]("sid1", {"question": "hi", "thread_id": "t1"})
            if socket_mod._background_tasks:
                await asyncio.gather(*list(socket_mod._background_tasks))
            return inc_mock

    inc_mock = asyncio.run(run_allowed())
    assert sio.emitted[-1][0] == "response"
    assert sio.emitted[-1][1]["status"] == "completed"
    inc_mock.assert_called_once()
    assert inc_mock.call_args.kwargs["total_tokens"] == 60