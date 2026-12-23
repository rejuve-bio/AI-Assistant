
import logging
from typing import Any, Dict

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agents.state import AgentState, UNRESOLVED_MARKER
from app.socket_manager import emit_to_user

logger = logging.getLogger(__name__)


class AggregationMixin:
    @staticmethod
    def _text_for_new_proposal(state: AgentState, messages: list):
        before = state.get("proposals_before_round")
        proposals = state.get("proposals") or []
        if before is None or len(proposals) <= before:
            return None
        newest = proposals[-1]
        tool_name, tool_args = newest.get("tool"), newest.get("arguments")
        if not tool_name:
            return None
        for m in reversed(messages):
            if not isinstance(m, AIMessage) or not m.tool_calls:
                continue
            for tc in m.tool_calls:
                if tc["name"] != tool_name or tc["args"] != tool_args:
                    continue
                for later in messages:
                    if isinstance(later, ToolMessage) and later.tool_call_id == tc["id"]:
                        content = later.content
                        if isinstance(content, str) and not content.startswith(UNRESOLVED_MARKER):
                            return content
                return None
        return None

    def _finalize_response(self, state: AgentState) -> Dict[str, Any]:
        user_id = state.get("user_id")
        messages = state.get("messages", [])
        last = messages[-1] if messages else None

        if isinstance(last, AIMessage) and (last.content or "").strip():
            text = last.content
        else:
            text = self._text_for_new_proposal(state, messages)
            if text is None:
                text = "I don't have a response for that."
                for m in reversed(messages):
                    if isinstance(m, HumanMessage):
                        break
                    if isinstance(m, ToolMessage):
                        content = m.content if isinstance(m.content, str) else str(m.content)
                        if content.startswith(UNRESOLVED_MARKER):
                            continue
                        text = content
                        break

        response = {"text": text, "json_format": None}
        baseline = state.get("proposals_baseline") or 0
        response["proposals"] = (state.get("proposals") or [])[baseline:]

        annotation_resp = state.get("annotation_response")
        if annotation_resp and annotation_resp.get("json_format"):
            response["json_format"] = annotation_resp["json_format"]
            response["organism"] = annotation_resp.get("organism")

        hypothesis_resp = state.get("hypothesis_response") or {}
        if hypothesis_resp.get("json_format") and not response["json_format"]:
            response["json_format"] = hypothesis_resp["json_format"]
        if isinstance(hypothesis_resp.get("resource"), dict):
            response["resource"] = hypothesis_resp["resource"]
        elif state.get("resource"):
            response["resource"] = state.get("resource")

        if state.get("consensus_result"):
            response["consensus_result"] = state["consensus_result"]

        if state.get("error"):
            response.setdefault("status", "error")

        logger.info(
            f"[STEP] turn finished for thread {state.get('thread_id')}: "
            f"{len(response.get('proposals') or [])} new proposal(s), "
            f"text preview: {response.get('text', '')[:150]!r}"
        )
        logger.info(f"Finalizing response for user: {user_id}")
        emit_to_user(user=user_id, message=response, status="completed", thread_id=state.get("thread_id"))
        return {"response": response}
