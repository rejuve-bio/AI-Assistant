from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, RootModel

from app.schemas.legacy import LegacyBusyResponse, LegacyQueryResponse


class SocketJoinRoomPayload(BaseModel):
    """Client -> Server `join_room` event payload."""

    thread_id: Optional[str] = Field(
        None,
        description="Optional thread ID. Joins room '{user_id}:{thread_id}' if set, else '{user_id}'.",
    )


class SocketQuestionPayload(BaseModel):
    """Client -> Server `question` event payload."""

    question: str = Field(min_length=1, description="User question text.")
    thread_id: str = Field(min_length=1, description="Conversation ID required by the assistant agent.")


class SocketUpdateEvent(BaseModel):
    """Server -> Client `update` event emitted during intermediate processing stages."""

    status: str = Field(..., description="Status tag (e.g. 'update', 'completed', 'error').")
    response: Any = Field(..., description="Progress message string or structured response payload.")


class SocketConnected(BaseModel):
    message: Literal["Connected successfully"]


class SocketRoomJoined(BaseModel):
    response: str = Field(description="Room join confirmation.")


class SocketQuestionResult(BaseModel):
    status: Literal["completed"]
    response: LegacyBusyResponse | LegacyQueryResponse = Field(
        description="The answer or a busy notice with nested response.status set to 'busy'."
    )


class SocketResponseEvent(RootModel[SocketConnected | SocketRoomJoined | SocketQuestionResult]):
    """Server response to connect, join_room, or question, including busy threads."""


class SocketErrorEvent(BaseModel):
    """Server -> Client `error` event emitted when validation or processing fails."""

    error: str = Field(..., description="Error description.")

