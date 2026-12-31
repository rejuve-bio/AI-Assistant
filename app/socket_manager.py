import asyncio
import inspect
import logging
import os

import socketio
from dotenv import load_dotenv
from starlette.concurrency import run_in_threadpool

from app.lib.auth import decode_socket_token
from app.lib.token_tracker import (
    check_daily_token_quota,
    persist_token_usage,
    start_token_tracking,
    stop_token_tracking,
)
from app.storage.redis import redis_manager

logger = logging.getLogger(__name__)

load_dotenv()

# Keep strong references to background token-persistence tasks until completion.
_background_tasks: set[asyncio.Task] = set()

# Module-level handles so emit_to_user (called from deep inside synchronous
# business logic all over the codebase) can reach the running server.
sio = None
_main_loop = None


def set_event_loop(loop):
    """Called once from the FastAPI lifespan startup so emit_to_user can
    schedule emits onto the loop Socket.IO is actually running on, safely,
    from worker threads that don't have a loop of their own."""
    global _main_loop
    _main_loop = loop


def create_socket_app(fastapi_app):
    """Builds the Socket.IO AsyncServer and wraps fastapi_app in its ASGI app.

    Returns the combined ASGI app that Uvicorn should actually serve --
    requests under /socket.io/ go to Socket.IO, everything else falls
    through to fastapi_app.
    """
    global sio

    client_manager = None
    try:
        if redis_manager.is_available:
            redis_url = redis_manager.get_socketio_redis_url()
            client_manager = socketio.AsyncRedisManager(redis_url)
            logger.info(f"Socket.IO using Redis message queue at {redis_url}")
        else:
            logger.info("Socket.IO initialized without Redis message queue")
    except Exception as e:
        logger.error(f"Error setting up Socket.IO Redis message queue, falling back: {e}")
        client_manager = None

    sio = socketio.AsyncServer(async_mode="asgi", cors_allowed_origins="*", client_manager=client_manager)
    register_socket_events(sio, fastapi_app)

    return socketio.ASGIApp(sio, other_asgi_app=fastapi_app)


def register_socket_events(sio_instance, fastapi_app):
    """Register event handlers for socket connections."""

    @sio_instance.event
    async def connect(sid, environ, auth=None):
        try:
            auth_header = environ.get("HTTP_AUTHORIZATION")
            auth_context = decode_socket_token(auth_header)
        except Exception as e:
            logger.warning(f"Socket auth rejected for sid={sid}: {e}")
            return False  # rejects the connection

        user_id = auth_context.user_id
        await sio_instance.save_session(sid, {"user_id": user_id, "token": auth_context.token})

        # Auto-join the user's personal room so emits targeting user_id
        # reach this socket immediately, without requiring a separate
        # join_room round-trip from the client.
        await sio_instance.enter_room(sid, user_id)
        logger.info(f"Client connected: sid={sid}, user={user_id}")
        await sio_instance.emit("response", {"message": "Connected successfully"}, room=sid)

    @sio_instance.event
    async def disconnect(sid):
        session = await sio_instance.get_session(sid)
        user_id = session.get("user_id") if session else None
        if user_id:
            await sio_instance.leave_room(sid, user_id)
        logger.info(f"Client disconnected: sid={sid}, user={user_id}")

    @sio_instance.event
    async def join_room(sid, data):
        session = await sio_instance.get_session(sid)
        user_id = session.get("user_id")
        if not user_id:
            return
        thread_id = (data or {}).get("thread_id")
        room = _room_for(user_id, thread_id)
        await sio_instance.enter_room(sid, room)
        logger.info(f"User {user_id} joined room {room}")
        await sio_instance.emit("response", {"response": f"user {user_id} joined room"}, room=room)

    @sio_instance.event
    async def question(sid, data):
        """Handle incoming questions from clients."""
        session = await sio_instance.get_session(sid)
        user_id = session.get("user_id")
        token = session.get("token")
        query = data.get("question")
        thread_id = data.get("thread_id")

        if not (user_id and query):
            logger.error("Invalid question data received")
            await sio_instance.emit("error", {"error": "Invalid question data"}, room=sid)
            return

        room = _room_for(user_id, thread_id)
        await sio_instance.enter_room(sid, room)

        logger.info(f"Received question from {user_id} (thread={thread_id}): {query}")

        allowed, used, limit = await run_in_threadpool(check_daily_token_quota, user_id)
        if not allowed:
            await sio_instance.emit(
                "error",
                {"error": f"Daily token limit exceeded ({used}/{limit} tokens used today)."},
                room=room,
            )
            return

        lock_key = thread_id or user_id
        if not redis_manager.acquire_thread_lock(lock_key):
            logger.info(f"Thread {lock_key} is already processing a request — ignoring the concurrent one")
            await sio_instance.emit(
                "response",
                {
                    "status": "completed",
                    "response": {
                        "text": "I'm still working on your previous message in this conversation — "
                                "please wait for it to finish before sending another.",
                        "json_format": None,
                        "status": "busy",
                    },
                },
                room=room,
            )
            return

        usage, ctx_token = start_token_tracking()
        try:
            ai_assistant = fastapi_app.state.ai_assistant

            if inspect.iscoroutinefunction(getattr(ai_assistant, "assistant", None)):
                responses = await ai_assistant.assistant(query=query, user_id=user_id, token=token)
            else:
                responses = await run_in_threadpool(ai_assistant.agent, query, user_id, token, thread_id=thread_id)

            logger.info(f"Responses generated for user {user_id}")

            # Emit the final structured response back to the client.
            # The agent() path already fires intermediate "update" events
            # via emit_to_user(); this final emit carries the complete answer
            # and signals the client that processing is done.
            await sio_instance.emit(
                "response",
                {"status": "completed", "response": responses},
                room=room,
            )
        except Exception as e:
            logger.error(f"Error processing question: {e}", exc_info=True)
            await sio_instance.emit("error", {"error": str(e)}, room=room)
        finally:
            stop_token_tracking(ctx_token)
            redis_manager.release_thread_lock(lock_key)
            if usage.llm_calls > 0 or usage.total_tokens > 0:
                task = asyncio.create_task(run_in_threadpool(persist_token_usage, user_id, usage))
                _background_tasks.add(task)
                task.add_done_callback(_background_tasks.discard)


def _room_for(user, thread_id=None):
    return f"{user}:{thread_id}" if thread_id else user


def emit_to_user(user, message, status="update", thread_id=None):
    """Helper method to emit updates to a user, safe to call from any thread.

    Called synchronously from deep inside business logic (main.py,
    hypothesis.py, annotated_graph.py) that isn't running on the event
    loop, so this schedules the emit onto the loop instead of awaiting it
    directly -- fire-and-forget, matching the previous behavior.
    """
    try:
        if sio is None or _main_loop is None:
            logger.warning("Socket.IO not ready yet, dropping emit")
            return
        asyncio.run_coroutine_threadsafe(
            sio.emit("update", {"status": status, "response": message}, room=_room_for(user, thread_id)),
            _main_loop,
        )
    except Exception as e:
        logger.error(f"Error emitting: {e}")
