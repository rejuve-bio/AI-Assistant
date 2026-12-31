import json
import logging
import re
import uuid
from typing import Any, Dict

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.types import Send, Command

from app.agents.state import AgentState, UNRESOLVED_MARKER, RESET
from app.agents.tools import TOOL_RUNNERS, grounding_violation, openai_tool_defs
from app.agents.proposal_requirements import FILE_FORMAT_REQUIREMENTS
from app.prompts.orchestrator_prompts import (
    ONE_ROUND_CHECK_PROMPT,
    BLOCKING_QUESTION_CHECK_PROMPT,
    ORCHESTRATOR_SYSTEM_PROMPT,
)
from app.rag.utils.galaxy_content import clean_galaxy_text, summarize_chunk

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 10
URL_IN_TEXT_RE = re.compile(r"https?://\S+")



class WorkflowMixin:
    def _create_workflow(self) -> StateGraph:
        logger.info("Creating LangGraph workflow: dynamic tool-calling orchestrator")

        workflow = StateGraph(AgentState)
        workflow.add_node("seed", self._seed)
        workflow.add_node("orchestrator", self._orchestrator)
        workflow.add_node("run_tool", self._run_tool)
        workflow.add_node("finalizer", self._finalize_response)

        workflow.set_entry_point("seed")
        workflow.add_edge("seed", "orchestrator")

        workflow.add_conditional_edges(
            "orchestrator", self._route_from_orchestrator,
            {"finalizer": "finalizer", "run_tool": "run_tool"},
        )
        # run_tool routes itself via Command(goto=...) in _run_tool/_next_node_after_tool,
        # since a shared-state conditional edge can't give parallel tool calls their own routing.
        workflow.add_edge("finalizer", END)
        return workflow

    def _galaxy_output_preview(self, raw: str, char_budget: int = 3000) -> str:
        text = raw
        tag_density = (raw.count("<") + raw.count(">")) / max(len(raw), 1)
        if tag_density > 0.02:
            try:
                from bs4 import BeautifulSoup
                text = BeautifulSoup(raw, "html.parser").get_text(separator="\n", strip=True)
            except Exception as e:
                logger.warning(f"Couldn't strip markup from Galaxy output, falling back to raw: {e}")

        text = clean_galaxy_text(text) or text
        if len(text) <= char_budget:
            return text
        max_chunks = 5
        chunks = self.rag.content_processor.chunk_text_recursive(text)[:max_chunks]
        previous_summary = None
        for chunk in chunks:
            previous_summary = summarize_chunk(self.rag.llm, chunk, previous_summary)
        return previous_summary or text[:char_budget]

    def _thread_resource_summaries(self, resources: list, token, user_id, thread_id) -> list:
        lines = []
        for r in resources:
            kind, rid = r.get("kind"), r.get("id")
            if not kind or not rid:
                continue

            if kind == "file":
                run_id = r.get("run")
                if run_id:
                    name = r.get("name") or rid
                    run_note = f", output of run {run_id}"
                    full_text = r.get("preview")
                    if full_text is None:
                        raw = self.galaxy_runs_api.download_dataset_content(token, rid)
                        full_text = self._galaxy_output_preview(raw) if raw else ""
                        self.store.set_resource_preview(thread_id, user_id, rid, full_text)
                    if full_text:
                        lines.append(f"- file {rid} ({name}{run_note}), content:\n{full_text}")
                    else:
                        lines.append(
                            f"- file {rid} ({name}{run_note}): not a readable text format here, "
                            "name only"
                        )
                    continue
                looks_like_file_service = (
                    "summary" in r or r.get("content_type") is not None
                    or r.get("size") is not None
                )
                if looks_like_file_service:
                    summary = r.get("summary") or self.file_service.get_summary(token, rid)
                    name = r.get("name") or (summary or {}).get("name") or rid
                    content_type = r.get("content_type") or (summary or {}).get("content_type") or ""
                    size = r.get("size") if r.get("size") is not None else (summary or {}).get("size")
                    genome_build = r.get("genome_build")
                    build_note = (
                        f", genome build: {genome_build} (from {r.get('build_source') or 'file metadata'}, "
                        "authoritative -- don't infer/guess a different build from columns or coordinates)"
                        if genome_build else ""
                    )
                    if summary and summary.get("first_lines"):
                        cols = ", ".join(summary.get("columns") or []) or "none detected"
                        preview_lines = summary["first_lines"]
                        line_estimate = summary.get("line_estimate")
                        variant_count = summary.get("variant_count")
                        count_exact = summary.get("count_exact")
                        size = r.get("size")
                        incomplete = isinstance(line_estimate, int) and line_estimate > len(preview_lines)
                        full_text = None
                        if incomplete and isinstance(size, (int, float)) and size <= 60000:
                            full_text = self.file_service.get_content(token, rid)
                        count_note = (
                            f", {variant_count} variants ({'exact' if count_exact else 'estimate'})"
                            if variant_count is not None else ""
                        )
                        if full_text:
                            lines.append(
                                f"- file {rid} ({name}){build_note}, columns: {cols}, "
                                f"{line_estimate} lines{count_note}, full content:\n{full_text}"
                            )
                        else:
                            trunc = (
                                f" -- PREVIEW ONLY, showing {len(preview_lines)} of "
                                f"{line_estimate} lines, don't treat an aggregate/extreme "
                                "value computed from this as complete or accurate"
                                if incomplete else ""
                            )
                            preview_text = "\n".join(preview_lines)
                            lines.append(
                                f"- file {rid} ({name}){build_note}, columns: {cols}, "
                                f"~{line_estimate} lines{count_note}{trunc}, content:\n{preview_text}"
                            )
                    else:
                        is_textlike = content_type.startswith("text/") or content_type in (
                            "application/json", "application/xml",
                        )
                        full_text = (
                            self.file_service.get_content(token, rid)
                            if is_textlike and isinstance(size, (int, float)) and size <= 60000
                            else None
                        )
                        if full_text:
                            lines.append(f"- file {rid} ({name}), content:\n{full_text}")
                        else:
                            size_str = f"{size / 1024:.1f} KB" if isinstance(size, (int, float)) else "unknown size"
                            lines.append(
                                f"- file {rid} ({name}, {content_type or 'unknown type'}, "
                                f"{size_str}): not a readable text format here, name/size only"
                            )
                    continue
                try:
                    preview = self.rag.read_raw_file_preview(rid, user_id)
                except Exception as e:
                    logger.warning(f"Couldn't read thread resource file:{rid}: {e}")
                    continue
                if not preview:
                    continue
                if preview.get("text"):
                    suffix = " (truncated)" if preview.get("truncated") else ""
                    lines.append(
                        f"- file {rid} ({preview['name']}){suffix}, content:\n"
                        + preview["text"].strip()
                    )
                else:
                    size = preview.get("size_bytes")
                    size_str = f"{size / 1024:.1f} KB" if size else "unknown size"
                    lines.append(
                        f"- file {rid} ({preview['name']}, {size_str}): "
                        "not a readable text format here, name/size only"
                    )
                continue

            try:
                if kind == "hypothesis":
                    result = self.hypothesis_generation.get_by_hypothesis_id(token, rid, user_id, thread_id=thread_id)
                elif kind == "annotation":
                    result = self.graph_summarizer.summary(graph_id=rid, token=token)
                else:
                    continue
            except Exception as e:
                logger.warning(f"Couldn't summarize thread resource {kind}:{rid}: {e}")
                continue

            text = result.get("text", "") if isinstance(result, dict) else str(result or "")
            if not text and isinstance(result, dict):
                summary = result.get("summary")
                if isinstance(summary, dict):
                    parts = []
                    if summary.get("summary"):
                        parts.append(summary["summary"])
                    node_labels = summary.get("node_count_by_label") or []
                    edge_labels = summary.get("edge_count_by_label") or []
                    if summary.get("node_count") is not None:
                        by_label = ", ".join(f"{n.get('count')} {n.get('label')}" for n in node_labels) if node_labels else None
                        parts.append(f"{summary['node_count']} nodes" + (f" ({by_label})" if by_label else ""))
                    if summary.get("edge_count") is not None:
                        by_label = ", ".join(f"{e.get('count')} {e.get('label')}" for e in edge_labels) if edge_labels else None
                        parts.append(f"{summary['edge_count']} edges" + (f" ({by_label})" if by_label else ""))
                    text = ", ".join(parts)
                elif isinstance(summary, str):
                    text = summary
            if not text or text == "NO summaries provided":
                continue
            short = text.strip().splitlines()[0][:200]
            lines.append(f"- {kind} {rid}: {short}")
        return lines

    def _seed(self, state: AgentState) -> Dict[str, Any]:

        query = state["user_query"]
        logger.info(f"[STEP] turn started for thread {state.get('thread_id')}: {query!r}")
        try:
            verdict = self.basic_llm.generate(ONE_ROUND_CHECK_PROMPT.format(query=query)).strip().upper()
        except Exception as e:
            logger.warning(f"One-round check failed, using the full loop: {e}")
            verdict = "MULTI_ROUND"

        notes = []
        if state.get("content_ids") or state.get("graph_id") or state.get("urls"):
            notes.append(
                "(Note: content is attached to this conversation -- an uploaded "
                "file, URL, or graph. If the question relates to it, call "
                "retrieve_content rather than asking the user to restate it.)"
            )

        summary_lines = []
        if state.get("thread_id") and state.get("user_id"):
            try:
                summary_lines = self.store.get_proposal_summary(state["thread_id"], state["user_id"])
            except Exception as e:
                logger.warning(f"Could not load proposal summary for thread {state.get('thread_id')}: {e}")
        if summary_lines:
            notes.append(
                "(Note: earlier proposals made in this conversation, for reference if this "
                "question refers back to one of them -- these are summaries only, not live "
                "data, so don't restate them as if freshly generated:\n"
                + "\n".join(summary_lines) + ")"
            )

        running_summary = ""
        if state.get("thread_id") and state.get("user_id"):
            try:
                running_summary = (self.store.get_thread(state["thread_id"], state["user_id"]) or {}).get("running_summary") or ""
            except Exception as e:
                logger.warning(f"Could not load running summary for thread {state.get('thread_id')}: {e}")
        if running_summary:
            notes.append(
                "(Note: summary of this conversation's earlier turns, for background only -- "
                "any real ids it mentions (graph/resource/proposal/dataset ids) are accurate "
                "and safe to reuse, but treat everything else here as background, not live "
                "data:\n" + running_summary + ")"
            )

        thread_resources = state.get("thread_resources") or []
        if thread_resources:
            resource_lines = self._thread_resource_summaries(
                thread_resources, state.get("token"), state.get("user_id"), state.get("thread_id")
            )
            if resource_lines:
                notes.append(
                    "(Note: resources chosen for this thread's context -- short summaries "
                    "only, call the matching tool for the full result if a question needs "
                    "more detail. A 'file' entry's content (when shown) is already complete "
                    "for what's readable here -- don't call retrieve_content for it, that "
                    "tool only searches embedded/searchable documents and will find nothing "
                    "for a raw file like this:\n" + "\n".join(resource_lines) + ")"
                )

        attached_files = state.get("attached_files") or []

        if attached_files:
            names = ", ".join(f.get("name") or f.get("id", "") for f in attached_files)
            notes.append(
                f"(Note: file(s) attached in this message: {names} -- see the thread's "
                "resources note above for their actual content/summary.)"
            )

            hyp_formats = FILE_FORMAT_REQUIREMENTS.get("hypothesis", {})
            accepted = hyp_formats.get("accepted_extensions")
            if accepted and re.search(r"\bgwas\b|\bhypothesis\b|\bcredible set\b|\brs\d+\b", query, re.IGNORECASE):
                mismatched = [
                    f.get("name", "") for f in attached_files
                    if f.get("name") and not any(f["name"].lower().endswith(ext) for ext in accepted)
                ]
                formats_str = ", ".join(accepted)
                if mismatched:
                    notes.append(
                        f"(Note: this looks like a GWAS/hypothesis-related request, but the "
                        f"attached file(s) {', '.join(mismatched)} don't match the formats the "
                        f"real hypothesis service accepts for a GWAS file ({formats_str}). Tell "
                        "the user this plainly rather than assuming the file will work.)"
                    )
                else:
                    notes.append(
                        f"(Note: this looks like a GWAS/hypothesis-related request. The real "
                        f"hypothesis service accepts {formats_str} for a GWAS file -- the "
                        "attached file's extension matches. Call generate_hypothesis with the "
                        "file's id if the user wants a hypothesis from it -- it can create a new "
                        "hypothesis project from an attached file that isn't one of the existing "
                        "ones.)"
                    )

        attached_urls = set(state.get("urls") or [])
        unattached_urls = set(URL_IN_TEXT_RE.findall(query)) - attached_urls
        if unattached_urls:
            notes.append(
                "(Note: the message contains a URL "
                f"({', '.join(sorted(unattached_urls))}) that was not "
                "attached through the file/URL upload mechanism, so you "
                "cannot read or fetch it. Say plainly that you can't access "
                "a URL pasted directly in the message and ask the user to "
                "attach it instead -- never guess at its content or silently "
                "ignore it.)"
            )

        seed_content = query if not notes else f"{query}\n\n" + "\n".join(notes)

        return {
            "messages": [HumanMessage(content=seed_content)],
            "loop_iterations": 0,
            "one_round_only": "ONE_ROUND" in verdict,
            "proposals_baseline": len(state.get("proposals") or []),
            "annotation_response": RESET,
            "hypothesis_response": RESET,
            "galaxy_response": RESET,
            "rag_response": RESET,
            "content_retrieval_response": RESET,
            "biogpt_response": RESET,
            "pubmed_response": RESET,
            "clinical_trials_response": RESET,
        }

    def _is_blocking_question(self, content: str) -> bool:
        try:
            verdict = self.basic_llm.generate(
                BLOCKING_QUESTION_CHECK_PROMPT.format(content=content)
            ).strip().upper()
        except Exception as e:
            logger.warning(f"Blocking-question check failed, assuming blocking (safer to ask than silently skip): {e}")
            return True
        return "BLOCKING" in verdict

    _RECENT_TURNS = 6

    @classmethod
    def _recent_messages(cls, messages: list) -> list:
        human_idxs = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
        if len(human_idxs) <= cls._RECENT_TURNS:
            return messages
        start = human_idxs[-cls._RECENT_TURNS]
        return messages[start:]

    _MAX_OLD_TOOL_CONTENT_CHARS = 4000
    _NOTES_SPLIT = "\n\n(Note:"

    def _as_chat_messages(self, messages) -> list:
        converted = [{"role": "system", "content": ORCHESTRATOR_SYSTEM_PROMPT}]
        last_tool_idx = max(
            (i for i, m in enumerate(messages) if isinstance(m, ToolMessage)), default=-1
        )
        last_human_idx = max(
            (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1
        )
        for i, m in enumerate(messages):
            if isinstance(m, HumanMessage):
                content = m.content
                if i != last_human_idx and self._NOTES_SPLIT in content:
                    content = content.split(self._NOTES_SPLIT, 1)[0]
                converted.append({"role": "user", "content": content})
            elif isinstance(m, ToolMessage):
                content = str(m.content)
                if i != last_tool_idx and len(content) > self._MAX_OLD_TOOL_CONTENT_CHARS:
                    omitted = len(content) - self._MAX_OLD_TOOL_CONTENT_CHARS
                    content = (
                        content[:self._MAX_OLD_TOOL_CONTENT_CHARS]
                        + f"...[truncated, {omitted} more chars omitted -- call the tool "
                        "again if the full result is still needed]"
                    )
                converted.append({
                    "role": "tool", "tool_call_id": m.tool_call_id, "content": content,
                })
            elif isinstance(m, AIMessage):
                entry = {"role": "assistant", "content": m.content or ""}
                if m.tool_calls:
                    entry["tool_calls"] = [
                        {"id": tc["id"], "type": "function",
                         "function": {"name": tc["name"], "arguments": json.dumps(tc["args"])}}
                        for tc in m.tool_calls
                    ]
                converted.append(entry)
        return converted

    def _orchestrator(self, state: AgentState) -> Dict[str, Any]:
        iterations = state.get("loop_iterations", 0) + 1
        if iterations > MAX_TOOL_ROUNDS:
            logger.warning("Orchestrator hit the iteration cap — forcing a final answer")
            return {
                "loop_iterations": iterations,
                "messages": [AIMessage(
                    content="I wasn't able to fully resolve this after several steps. "
                            "Here's what I found so far."
                )],
            }

        logger.info(f"[STEP] orchestrator round {iterations}: asking the LLM for the next step")
        chat_messages = self._as_chat_messages(self._recent_messages(state["messages"]))
        result = self.advanced_llm.generate_with_tools(chat_messages, openai_tool_defs())

        content = result.get("content") or ""
        tool_calls = [
            {"name": tc["name"], "args": tc["arguments"], "id": tc["id"]}
            for tc in result.get("tool_calls", [])
        ]

        if not tool_calls and not state.get("one_round_only") and iterations == 1:
            logger.info(
                "[STEP] multi-round request answered with no tool call on the first "
                "round -- forcing a real attempt instead of accepting prose"
            )
            nudge = {"role": "user", "content": (
                "That answer didn't call any tool, but this request needs real tool "
                "results before it can be answered -- call the appropriate tool now "
                "instead of describing what you would do."
            )}
            result = self.advanced_llm.generate_with_tools(chat_messages + [nudge], openai_tool_defs())
            content = result.get("content") or ""
            tool_calls = [
                {"name": tc["name"], "args": tc["arguments"], "id": tc["id"]}
                for tc in result.get("tool_calls", [])
            ]

        if tool_calls:
            logger.info(f"[STEP] orchestrator round {iterations} decided to call: " +
                        ", ".join(f"{tc['name']}({tc['args']})" for tc in tool_calls))
        else:
            logger.info(f"[STEP] orchestrator round {iterations} decided to answer directly (no tool call)")

        if not tool_calls and content.strip().endswith("?"):
            if self._is_blocking_question(content):
                logger.info("Final answer is a blocking question with no tool_calls — treating as an implicit ask_human")
                content_is_blocking = True
            else:
                logger.info("Final answer ends in '?' but is an optional closing offer — finalizing normally")
                content_is_blocking = False
        else:
            content_is_blocking = False

        if content_is_blocking:
            tool_calls = [{
                "name": "ask_human", "args": {"question": content},
                "id": f"implicit-{uuid.uuid4().hex[:8]}",
            }]

        ai_message = AIMessage(content=content, tool_calls=tool_calls)
        return {
            "messages": [ai_message], "loop_iterations": iterations,
            "proposals_before_round": len(state.get("proposals") or []),
        }

    def _route_from_orchestrator(self, state: AgentState):
        last = state["messages"][-1]
        tool_calls = getattr(last, "tool_calls", None) or []
        if not tool_calls:
            return "finalizer"
        return [Send("run_tool", {**state, "current_tool_call": tc}) for tc in tool_calls]

    _NEVER_CACHE = {
        "propose_galaxy_run", "galaxy_thread_files",
        "galaxy_search", "galaxy_toolshed_search",
        "galaxy_install_tool", "galaxy_install_status",
    }

    def _run_tool(self, state: AgentState) -> Command:
        tc = state["current_tool_call"]
        name, arguments, call_id = tc["name"], tc["args"], tc["id"]
        logger.info(f"[STEP] running tool: {name}({arguments})")

        if name not in TOOL_RUNNERS:
            content = f"{UNRESOLVED_MARKER}'{name}' is not a real tool. Available tools: {', '.join(TOOL_RUNNERS)}."
            update = {"messages": [ToolMessage(tool_call_id=call_id, name=name, content=content)]}
            return Command(update=update, goto=self._next_node_after_tool(name, content, update, state))

        violation = grounding_violation(name, arguments, state)
        if violation:
            logger.warning(f"Rejected ungrounded tool call {name}({arguments}): {violation}")
            content = f"{UNRESOLVED_MARKER}{violation}"
            update = {"messages": [ToolMessage(tool_call_id=call_id, name=name, content=content)]}
            return Command(update=update, goto=self._next_node_after_tool(name, content, update, state))

        prior_result = None if name in self._NEVER_CACHE else self._find_prior_tool_result(
            self._recent_messages(state.get("messages") or []), name, arguments
        )
        if prior_result is not None:
            logger.info(f"[STEP] tool {name} reused a prior result instead of re-running it")
            update = {"error": "", "messages": [ToolMessage(tool_call_id=call_id, name=name, content=prior_result)]}
            prior_proposal = self._find_prior_proposal(state, name, arguments)
            if prior_proposal is not None:
                update["proposals"] = [prior_proposal]
            return Command(update=update, goto=self._next_node_after_tool(name, prior_result, update, state))

        runner = getattr(self, TOOL_RUNNERS[name])
        result = runner(arguments, state)

        preview = (result.get("content") or "")[:200].replace("\n", " ")
        if result.get("error"):
            logger.info(f"[STEP] tool {name} finished with an error: {result['error']}")
        else:
            logger.info(f"[STEP] tool {name} finished: {preview!r}")

        content = result.get("content", "")
        update = dict(result.get("state_update") or {})
        update["messages"] = [ToolMessage(tool_call_id=call_id, name=name, content=content)]
        if result.get("agent_name"):
            update["agents_completed"] = [result["agent_name"]]
        update["error"] = result.get("error") or ""
        return Command(update=update, goto=self._next_node_after_tool(name, content, update, state))

    @staticmethod
    def _find_prior_tool_result(messages: list, name: str, arguments: dict):
        for i, m in enumerate(messages):
            if not isinstance(m, AIMessage) or not m.tool_calls:
                continue
            for tc in m.tool_calls:
                if tc["name"] != name or tc["args"] != arguments:
                    continue
                for later in messages[i + 1:]:
                    if isinstance(later, ToolMessage) and later.tool_call_id == tc["id"]:
                        content = later.content
                        if isinstance(content, str) and content.startswith(UNRESOLVED_MARKER):
                            break
                        return content
        return None

    @staticmethod
    def _find_prior_proposal(state: AgentState, name: str, arguments: dict):
        for entry in reversed(state.get("proposals") or []):
            if entry.get("tool") == name and entry.get("arguments") == arguments:
                return {"kind": entry["kind"], "data": entry["data"]}
        return None

    _NEEDS_SYNTHESIS = {"galaxy_search", "search_literature", "search_file_content"}

    def _next_node_after_tool(self, name: str, content: Any, update: Dict[str, Any], state: AgentState) -> str:
        just_rejected = isinstance(content, str) and content.startswith(UNRESOLVED_MARKER)
        if just_rejected:
            logger.info("[STEP] a tool call was rejected/errored -- routing back to the orchestrator instead of finalizing")
            return "orchestrator"
        if state.get("one_round_only") and state.get("loop_iterations", 0) <= 1:
            if name not in self._NEEDS_SYNTHESIS:
                return "finalizer"
            logger.info(f"[STEP] {name} alone isn't a final answer -- continuing past the one-round cutoff")
        if update.get("proposals"):
            logger.info("[STEP] a new proposal just came back -- finalizing instead of looping")
            return "finalizer"
        return "orchestrator"
