
import logging
import re
from typing import Any, Dict, Optional

from langgraph.errors import GraphBubbleUp
from langgraph.types import interrupt

from app.agents.state import AgentState, ANALYZING_MSG, KNOWLEDGE_BASE, UNRESOLVED_MARKER
from app.agents.subgraphs.annotation import ABANDONED, build_annotation_subgraph
from app.agents.subgraphs.biogpt import build_biogpt_subgraph
from app.agents.subgraphs.content_retrieval import build_content_retrieval_subgraph
from app.agents.subgraphs.galaxy import build_galaxy_subgraph
from app.agents.subgraphs.hypothesis import (
    ABANDONED as HYPOTHESIS_ABANDONED,
    UNAVAILABLE_TEXT,
    build_hypothesis_subgraph,
)
from app.agents.subgraphs.literature import RAG, build_literature_subgraph
from app.Galaxy_integration.galaxy_proposal import propose_galaxy_run
from app.prompts.rag_prompts import SEARCH_TERM_EXTRACTION_PROMPT
from app.rag.literature_consensus import LiteratureConsensusAnalyzer, format_consensus_narrative
from app.socket_manager import emit_to_user

logger = logging.getLogger(__name__)


TOOL_SPECS = [
    {
        "name": "annotate_gene",
        "description": (
            "Build a structured annotation graph for a specific gene or other "
            "biological entity already named in the conversation -- either by "
            "the user directly, or turned up by a prior tool's result. Only "
            "call this once you have a real entity name; never guess or use a "
            "placeholder. The query string must carry the FULL scope of what "
            "the user asked for as ONE connected graph, whatever entity types "
            "that involves -- always driven by the actual question, never a "
            "fixed list. This covers both: (a) the user naming specific related "
            "items (its transcripts, variants, proteins -- e.g. 'annotate FTO "
            "with its transcripts X, Y, Z'), and (b) open-ended relationships "
            "the query should discover (e.g. 'map apolpp, then which group it "
            "belongs to and what human diseases it models' -> one query string "
            "mentioning apolpp, its gene group, AND the diseases it models -- "
            "not just 'apolpp' alone). Splitting a connected request into "
            "narrower calls, or dropping part of it, produces a disconnected "
            "or incomplete graph instead of the one graph the user asked for. "
            "Only use separate calls for entities the user asked about as "
            "genuinely independent (no stated relationship between them)."
        ),
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "the FULL request to annotate as one connected graph, in the user's own terms -- e.g. 'BRCA1', 'FTO with its transcripts ENST00000538872, ENST00000546113', or 'apolpp, the gene group it belongs to, and the human diseases it models'. Carry over every entity/relationship the question asked about, not just the first noun. Name only, no organism/schema wording here."},
            "organism": {
                "type": "string", "enum": ["human", "fly"],
                "description": (
                    "Only set this if the user explicitly names an organism or schema "
                    "(e.g. 'fly schema', 'drosophila', 'human'). Omit entirely otherwise -- "
                    "it will be auto-detected from the gene name."
                ),
            },
        }, "required": ["query"]},
        "requires_grounded_query": True,
    },
    {
        "name": "search_literature",
        "description": "Search the knowledge base, PubMed, and ClinicalTrials.gov for papers and trials matching a topic. Can also analyze scientific consensus and contradictions across whatever it retrieves, when evaluate_consensus is set.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "the search topic or scientific claim to evaluate"},
            "evaluate_consensus": {
                "type": "boolean",
                "description": (
                    "true ONLY when the user is asking whether something is true, "
                    "supported, or contested -- e.g. 'does X cause Y', 'is X linked to "
                    "Y', 'what's the evidence for X'. false for a general background/"
                    "explanatory question (e.g. 'what does gene X do', 'explain "
                    "mechanism Y') -- running consensus analysis there would force "
                    "unrelated background papers into a meaningless support/oppose "
                    "judgment. Omit or set false when unsure."
                ),
            },
        }, "required": ["query"]},
    },
    {
        "name": "rejuvebio_info",
        "description": (
            "Answer a question about Rejuve.Bio itself -- the company/platform "
            "(what it is, its mission, team, products, history, partnerships), "
            "NOT a biomedical research topic. Uses the platform's own knowledge "
            "base, scraped from the real rejuve.bio website. Call this for "
            "ANY question about what Rejuve.Bio/this platform is or does (e.g. "
            "'what is rejuve.bio', 'who founded this company', 'what does this "
            "platform do'), even if the wording sounds biology-related just "
            "because of the name. NEVER answer such a question directly from "
            "your own general knowledge -- always call this first, and never "
            "use search_literature for this (it searches PubMed/ClinicalTrials/"
            "general biomedical knowledge, not this platform's own "
            "information, and will return irrelevant results)."
        ),
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "the question about Rejuve.Bio, in the user's own words"},
        }, "required": ["query"]},
    },
    {
        "name": "generate_hypothesis",
        "description": (
            "Check the assistant's own existing GWAS analysis projects (by "
            "phenotype), and match a named lead variant/locus against the "
            "matched project's credible sets, to PROPOSE the parameters for "
            "a hypothesis -- project, credible set, tissue -- never "
            "generates or runs anything itself. Call this for ANY request "
            "to build/generate a hypothesis for a phenotype, even when NO "
            "variant is named yet (e.g. 'generate a hypothesis about "
            "obesity') -- there is always at least a sample GWAS project to "
            "check against, so the right response is grounded in what that "
            "check actually finds (which project matched, its tissue), "
            "with the tool's own text asking for the missing variant -- "
            "NEVER answer directly from a guess about whether a project "
            "might exist without calling this tool first. Also use this "
            "whenever the question is phrased as working from a GWAS locus "
            "toward a causal gene using the assistant's own sample data, "
            "e.g. 'rs123 is the lead variant in an X locus -- which gene is "
            "it acting through?', 'do the same for rsXXX in <phenotype>'. "
            "This is NOT a literature lookup or a known-biology question "
            "(that's search_literature/annotate_gene) -- it's specifically "
            "about whether the assistant's own stored GWAS projects contain "
            "a matching locus. When this phrasing pattern applies, call "
            "ONLY this tool -- don't also search literature or annotate a "
            "graph for the same request."
        ),
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "the full hypothesis request, in the user's own words, for context"},
            "phenotype": {"type": "string", "description": "the phenotype/condition this is about. If the CURRENT message names one (even if it's the same word used before, e.g. 'arthritis' again), ALWAYS use that exact word -- never substitute a different phenotype/file name recorded in an earlier turn's proposal-summary note just because it's sitting in context. Only carry one forward from an earlier turn when the current message itself doesn't name one at all (e.g. 'same phenotype', 'try again'). Omit entirely when the message names no phenotype at all -- e.g. it just attaches/confirms a file ('use this one', 'use sample_gwas.tsv') -- the tool matches on the attached file in that case. NEVER fill this with a placeholder like 'unknown' just to have a value."},
            "variant": {"type": "string", "description": "the lead variant (rsID) named, if any. Omit entirely if none was named -- never invent one."},
            "tissue": {"type": "string", "description": "ONLY set this if the user explicitly asked for a specific tissue instead of letting the strongest one be auto-picked (e.g. 'use adipose tissue instead', 'in CD8 T cells'). Omit entirely otherwise -- the tool auto-selects the project's strongest tissue by default. If the named tissue wasn't actually analyzed for the matched project, the tool falls back to the strongest one and says so."},
        }, "required": ["query"]},
    },
    {
        "name": "list_lead_variants",
        "description": (
            "Get a GWAS project's REAL, analyzed credible-set lead variants "
            "-- the only ones that will actually match when generating a "
            "hypothesis from that project. Call this whenever the user asks "
            "for an example/candidate/real lead variant for a project "
            "already matched earlier in this thread (e.g. 'give me an "
            "example lead variant I can use', 'what variants are available "
            "for this project'). NEVER use search_literature to guess a "
            "variant for an existing project -- a variant from general "
            "biomedical knowledge is very unlikely to be one of this "
            "specific project's own analyzed credible sets, so it would "
            "fail to match anyway. Only reach for search_literature "
            "afterward, to describe one of THESE real variants in more "
            "depth once the user has picked one."
        ),
        "parameters": {"type": "object", "properties": {
            "project_id": {"type": "string", "description": "ONLY the project's real database id (e.g. a long hex/ObjectId string like '6a2ec66760333bb84216b4f6'), never a phenotype or project display name like 'obesity' -- that is NOT an id and will fail to look up. If you don't have that exact real id string memorized from an earlier tool result, OMIT this argument entirely; it then auto-resolves to whichever GWAS project was already matched earlier in this thread."},
        }, "required": []},
    },
    {
        "name": "run_galaxy",
        "description": "Look up or run a Galaxy platform bioinformatics tool.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "what Galaxy tool/info is needed"},
        }, "required": ["query"]},
    },
    {
        "name": "galaxy_search",
        "description": (
            "Search Galaxy's installed, runnable tools and workflows by "
            "keyword. Call this ONLY when the user wants to run something "
            "in Galaxy but hasn't named an exact tool or workflow (e.g. "
            "'trim my reads', 'what can align sequencing reads for me'). "
            "Returns real candidate targets (id, version, name) to use "
            "with galaxy_describe next. Do NOT call this once a specific "
            "tool or workflow is already named or known -- call "
            "galaxy_describe directly instead. This never reads a target's "
            "inputs, checks files, or validates anything. If this finds "
            "NOTHING installed for what the user wants, call "
            "galaxy_toolshed_search next before telling the user it's "
            "unavailable -- it may just not be installed yet."
        ),
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "the keyword or topic to search for, in the user's own words (e.g. 'trim reads', 'variant calling')"},
            "kind": {"type": "string", "enum": ["tool", "workflow"], "description": "ONLY set this if the user explicitly said which kind they want. Omit entirely otherwise -- search both."},
        }, "required": ["query"]},
    },
    {
        "name": "galaxy_toolshed_search",
        "description": (
            "Search the Galaxy ToolShed for a tool that may not be "
            "installed on this server yet. Call this ONLY after "
            "galaxy_search found nothing installed matching the user's "
            "request -- never before it, and never when the user hasn't "
            "asked to run/use something Galaxy-related. Returns matching "
            "ToolShed tools (owner, name, newest version, tool ids, and "
            "whether an older version is already installed) and, for any "
            "not yet installed, an install-confirm card the user can act "
            "on. Tell the user plainly that installing a new tool can take "
            "a few minutes before they confirm -- never start describing "
            "or proposing a run for a tool that isn't installed yet. If the "
            "user then confirms in plain words (e.g. 'yes install it'), "
            "call galaxy_install_tool next with that exact owner/name -- "
            "do NOT just say you will and stop there."
        ),
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "the tool name or keyword to search the ToolShed for -- normally the same query just given to galaxy_search"},
        }, "required": ["query"]},
    },
    {
        "name": "galaxy_install_tool",
        "description": (
            "Start installing a ToolShed tool found by galaxy_toolshed_search. "
            "Call this ONLY after the user has explicitly confirmed they want "
            "THIS exact tool installed (e.g. 'yes install it', 'go ahead') -- "
            "never call it right after just finding it in the ToolShed, and "
            "never for a tool galaxy_search already found installed. Starts "
            "the install and returns right away with an install id -- most "
            "installs finish in under a minute but some take longer, so tell "
            "the user it's in progress rather than assuming it's done, and "
            "call galaxy_install_status later (e.g. when they ask if it's "
            "ready) to check."
        ),
        "parameters": {"type": "object", "properties": {
            "owner": {"type": "string", "description": "the tool's ToolShed owner, exactly as galaxy_toolshed_search returned it"},
            "name": {"type": "string", "description": "the tool's ToolShed name, exactly as galaxy_toolshed_search returned it"},
            "changeset_revision": {"type": "string", "description": "a specific version's changeset revision, only if the user asked for one other than the newest. Omit to install the newest version."},
        }, "required": ["owner", "name"]},
    },
    {
        "name": "galaxy_install_status",
        "description": (
            "Check progress on a tool install already started with "
            "galaxy_install_tool. Call this when the user asks whether it's "
            "done, or to check back on one that was still installing. Once "
            "installed, use the real tool id this returns with galaxy_describe "
            "next -- never guess a tool id from the earlier ToolShed listing, "
            "the real installed id can differ."
        ),
        "parameters": {"type": "object", "properties": {
            "install_id": {"type": "string", "description": "the install id returned by galaxy_install_tool"},
        }, "required": ["install_id"]},
    },
    {
        "name": "galaxy_describe",
        "description": (
            "Get a Galaxy tool or workflow's REAL input requirements -- "
            "which inputs are required, their types, any conditional "
            "branches (e.g. choosing single-end vs. paired-end changes "
            "what else is asked), accepted file formats, and which of the "
            "thread's already-uploaded files already match a given input. "
            "Call this as soon as a specific target is known -- named "
            "directly by the user, or chosen from galaxy_search's results "
            "-- and BEFORE asking the user anything about what it needs. "
            "Guessing a tool's parameters instead of reading them here is "
            "never acceptable. Do NOT call this to find a tool by keyword "
            "(that's galaxy_search) or to check whether assembled inputs "
            "are acceptable (that's galaxy_validate)."
        ),
        "parameters": {"type": "object", "properties": {
            "target_type": {"type": "string", "enum": ["tool", "workflow"], "description": "whether this target is a tool or a workflow"},
            "target_id": {"type": "string", "description": "the target's real id -- a tool's full ToolShed id, or a workflow's id -- exactly as named by the user or returned by galaxy_search. Never invent one."},
            "target_version": {"type": "string", "description": "the target's version, if known (from galaxy_search or named by the user). Omit if not known."},
        }, "required": ["target_type", "target_id"]},
    },
    {
        "name": "galaxy_thread_files",
        "description": (
            "List every file already uploaded into THIS thread's Galaxy "
            "history (dataset ids, names, formats, and each one's "
            "genome_build when Galaxy has set one) -- Galaxy's own ground "
            "truth of what's available to use as an input. Call this "
            "before asking the user to specify a file for a Galaxy input, "
            "so an already-uploaded file can be matched automatically "
            "instead of asking for one that's already there. Also call this "
            "before proposing a tool whose options depend on an earlier "
            "step's output genome (e.g. a gene-counting tool whose built-in "
            "annotations only cover specific genomes) -- check the aligned "
            "file's real genome_build here against that tool's listed valid "
            "values from galaxy_describe, rather than assuming a built-in "
            "option will match. If genome_build matches none of them and the "
            "thread has no GTF file to use instead, say plainly that this "
            "organism/genome isn't supported for this step yet -- never pick "
            "an unrelated built-in option just to have an answer. Takes no "
            "arguments -- the thread is already known from context."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "galaxy_validate",
        "description": (
            "Check with Galaxy itself whether a tentative set of inputs "
            "for a target tool/workflow would actually be accepted, BEFORE "
            "presenting it as a ready proposal. Call this once inputs have "
            "been assembled from the user's words, galaxy_thread_files' "
            "file matches, and galaxy_describe's defaults. If Galaxy "
            "rejects something, use ITS real error message to ask the "
            "user again -- never invent a reason of your own. Do NOT call "
            "this to discover what inputs exist in the first place (that's "
            "galaxy_describe)."
        ),
        "parameters": {"type": "object", "properties": {
            "target_type": {"type": "string", "enum": ["tool", "workflow"]},
            "target_id": {"type": "string", "description": "the target's real id, exactly as used with galaxy_describe"},
            "target_version": {"type": "string", "description": "the target's version, if known"},
            "inputs": {
                "type": "object",
                "description": (
                    "The tentative inputs to validate, keyed exactly as galaxy_describe named "
                    "them (a tool's keys are '|'-joined paths like 'single_paired|in1'; a "
                    "workflow's are its input labels). A file value is "
                    "{\"src\": \"hda\" or \"hdca\", \"id\": \"<dataset id from galaxy_thread_files>\"}; "
                    "any other value is used as-is."
                ),
            },
            "parameters": {"type": "object", "description": "a workflow's runtime settings by step, keyed as galaxy_describe named them. Omit for a tool."},
        }, "required": ["target_type", "target_id", "inputs"]},
    },
    {
        "name": "propose_galaxy_run",
        "description": (
            "Build the actual Galaxy proposal card for a specific tool/"
            "workflow -- a real, structured card (target, inputs, a plain-"
            "words summary, and anything still unresolved) the user can "
            "review and run, not just a text description. Call "
            "galaxy_describe on this exact target FIRST if its real input "
            "paths aren't already known from this conversation -- "
            "requested_values must be keyed by those exact real \"path\" "
            "strings from galaxy_describe's listing (e.g. "
            "'filter_options|length_required'), NEVER by an input's label "
            "or type -- Galaxy rejects an unknown key outright, and the "
            "card will look stuck re-asking the same thing forever. For a "
            "plain setting, only include a value the user explicitly "
            "named; leave the rest out so Galaxy's own default applies "
            "silently. For a setting that CONTROLS A BRANCH (galaxy_describe "
            "shows other inputs as \"only applies when <this path>=<value>\"), "
            "you must decide and include a real value yourself even when "
            "the user never mentioned it -- an unset branch-controlling "
            "setting can't be left to Galaxy's default, since nothing else "
            "can be resolved until it's picked. Use galaxy_describe's own "
            "default for it UNLESS that default's branch needs a data "
            "input this thread has no matching/attached file for -- in "
            "that case pick one of its other listed \"valid values\" whose "
            "branch's data needs this thread can actually satisfy, and say "
            "which one you picked and why. Only ask the user when none of "
            "the listed values work with what's available. This applies no "
            "matter how deeply nested the setting's path is -- a setting "
            "several levels into a conditional (e.g. "
            "'refGenomeSource|GTFconditional|GTFselect') is just as much a "
            "branch-controlling setting as a top-level one; resolve every "
            "one of them, never leave one listed as still needed. Before "
            "asking the user whether a particular file is available (e.g. "
            "a GTF/annotation file, an adapter list), call "
            "galaxy_thread_files first and check its real contents -- "
            "never ask a question the thread's own Galaxy history can "
            "already answer. For a branch-controlling setting that selects "
            "a reference genome/index: default to a human build unless the "
            "user has explicitly said to use mouse somewhere in this "
            "conversation, in which case use a mouse build instead; if "
            "neither a human nor a mouse value actually fits what's needed "
            "(check the matched file's real genome_build from "
            "galaxy_thread_files against galaxy_describe's listed values), "
            "say plainly that only human and mouse data are supported for "
            "this step -- never fall back to some other organism's "
            "built-in option just to have an answer. "
            "NEVER put a file/data input (an attached or ticked file) in "
            "requested_values yourself, and never invent a path name like "
            "'data' for one -- this already delivers an attached/ticked "
            "file to Galaxy and fills the matching data input on its own, "
            "by file format. Just call this with the other settings; "
            "leave file inputs out entirely. When the user explicitly asks "
            "to run WITHOUT a specific optional data input (e.g. 'without "
            "the limits file', 'skip the adapter list'), put its exact "
            "real path in excluded_paths -- it will be left unset rather "
            "than auto-filled with whatever file happens to be attached. "
            "Call this once per turn, after enough is known to build a "
            "useful card -- it already calls describe and validate "
            "itself, so don't call those separately just to build this "
            "same card."
        ),
        "parameters": {"type": "object", "properties": {
            "target_type": {"type": "string", "enum": ["tool", "workflow"]},
            "target_id": {"type": "string", "description": "the target's real id, exactly as returned by galaxy_search or galaxy_describe"},
            "target_version": {"type": "string", "description": "the target's version, if known"},
            "requested_values": {
                "type": "object",
                "description": "keyed by each input's exact real \"path\" string from galaxy_describe (e.g. {\"filter_options|length_required\": 30}) -- NEVER by its label or type. Include a plain setting only when the user explicitly named it. Include a branch-controlling setting always (Galaxy's own default, or an alternative value whose branch this thread can actually satisfy -- see this tool's own description).",
            },
            "excluded_paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": "real data-input paths the user explicitly said to run WITHOUT (e.g. an optional limits/adapter/contaminant file) -- left unset instead of auto-filled. Omit entirely when nothing was explicitly excluded.",
            },
        }, "required": ["target_type", "target_id"]},
    },
    {
        "name": "retrieve_content",
        "description": (
            "Retrieve content already attached to this conversation -- an existing "
            "annotation/hypothesis graph, embedded/searchable uploaded documents (PDFs "
            "processed for retrieval), or URLs. Do NOT call this for a plain attached or "
            "ticked file whose content already appears directly in a context note (e.g. "
            "a CSV/TXT/JSON file) -- answer from that note instead, this tool finds "
            "nothing for those and will just waste a round. If the note's preview doesn't "
            "actually contain what's being asked about (e.g. a specific row/value in a "
            "large file), use search_file_content instead, not this tool."
        ),
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "what's being asked about the attached content"},
        }, "required": ["query"]},
    },
    {
        "name": "search_file_content",
        "description": (
            "Search a specific attached file's REAL content for an exact value or term, "
            "when a question needs something from that file that isn't already visible "
            "in its context-note preview -- e.g. the exact value in the row for a "
            "specific rsID/gene/position that wasn't among the first lines shown there. "
            "Works for both shapes of file: for a tabular file (CSV/TSV/GWAS sumstats), "
            "pass `column` for an exact match on a named column (e.g. column='SNP', "
            "search_value='rs10401969'); for a plain-text file, omit `column` for a "
            "substring search instead. Returns the real matching row/line(s), or says "
            "plainly that nothing matched within what could be searched -- NEVER "
            "substitute outside/general knowledge for a value this tool couldn't find; "
            "tell the user it wasn't found in the file instead. Do NOT call this for "
            "anything already visible in the file's context-note preview -- answer from "
            "that directly, this would just waste a round. When MULTIPLE files are "
            "attached, use the context note's visible columns/format to pick the one(s) "
            "that plausibly hold what's being asked (e.g. only one has the right column "
            "name) and call this once per plausible candidate -- never guess a single "
            "file arbitrarily when more than one could contain the answer."
        ),
        "parameters": {"type": "object", "properties": {
            "file_id": {"type": "string", "description": "the real file id, exactly as shown in the thread's context note (e.g. 'f_...')."},
            "search_value": {"type": "string", "description": "the exact value/ID/term to find (e.g. an rsID, a gene symbol, a position)."},
            "column": {"type": "string", "description": "for a tabular file, the exact column name (as listed in the context note) to match search_value against. Omit for a plain substring search."},
        }, "required": ["file_id", "search_value"]},
    },
    {
        "name": "explain_resource",
        "description": (
            "Get a real, grounded answer about an EXISTING annotation or hypothesis "
            "already chosen for this thread (listed in a 'resources chosen for this "
            "thread's context' note) -- e.g. 'explain this graph', 'what does the "
            "selected annotation say', 'summarize the hypothesis I picked'. Never "
            "call annotate_gene or generate_hypothesis for this -- those build a NEW "
            "proposal, and the resource already exists."
        ),
        "parameters": {"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["annotation", "hypothesis"]},
            "id": {"type": "string", "description": "the resource's real id, exactly as given in the thread's resources context note"},
            "question": {"type": "string", "description": "what the user actually asked about it"},
        }, "required": ["kind", "id", "question"]},
    },
    {
        "name": "kg_overview",
        "description": (
            "Get overall statistics for the WHOLE knowledge graph database -- total "
            "node/edge counts, node and edge types, and similar. This is a RARE, "
            "last-resort tool -- almost every question that mentions 'the graph' is "
            "actually about a specific annotation/hypothesis graph already attached "
            "to this conversation, and that case MUST use retrieve_content instead, "
            "never this tool. Only call kg_overview when the question is unmistakably "
            "about the database as a whole, with nothing specific attached -- e.g. "
            "literally 'how many nodes are in the knowledge base', asked with no "
            "annotation/hypothesis graph anywhere in this conversation's context. "
            "If in doubt, prefer retrieve_content."
        ),
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "the question about the overall knowledge graph"},
        }, "required": ["query"]},
    },
    {
        "name": "ask_human",
        "description": (
            "Ask the user a clarifying question. Use this whenever several "
            "options are equally plausible and nothing so far clearly picks "
            "one -- never guess in that situation, and never ask a question "
            "as your own plain-text answer; always call this tool instead."
        ),
        "parameters": {"type": "object", "properties": {
            "question": {"type": "string"},
        }, "required": ["question"]},
    },
]

TOOL_RUNNERS = {
    "annotate_gene": "run_annotate_gene",
    "search_literature": "run_search_literature",
    "rejuvebio_info": "run_rejuvebio_info",
    "generate_hypothesis": "run_generate_hypothesis",
    "list_lead_variants": "run_list_lead_variants",
    "run_galaxy": "run_galaxy_tool",
    "galaxy_search": "run_galaxy_search",
    "galaxy_toolshed_search": "run_galaxy_toolshed_search",
    "galaxy_install_tool": "run_galaxy_install_tool",
    "galaxy_install_status": "run_galaxy_install_status",
    "galaxy_describe": "run_galaxy_describe",
    "galaxy_thread_files": "run_galaxy_thread_files",
    "galaxy_validate": "run_galaxy_validate",
    "propose_galaxy_run": "run_propose_galaxy",
    "retrieve_content": "run_retrieve_content",
    "search_file_content": "run_search_file_content",
    "kg_overview": "run_kg_overview",
    "explain_resource": "run_explain_resource",
    "ask_human": "run_ask_human",
}

_SPEC_BY_NAME = {spec["name"]: spec for spec in TOOL_SPECS}


def openai_tool_defs() -> list:
    return [
        {"type": "function", "function": {
            "name": spec["name"], "description": spec["description"],
            "parameters": spec["parameters"],
        }}
        for spec in TOOL_SPECS
    ]


_PLACEHOLDER_WORDS = {"tbd", "placeholder", "unknown", "n/a", "none", "xxx", "todo"}
_TEMPLATE_TOKEN = re.compile(r"^[A-Z][A-Z_]{2,}$")


def _looks_like_placeholder(value: str) -> bool:
    v = value.strip()
    if not v:
        return True
    if v.lower() in _PLACEHOLDER_WORDS:
        return True
    return bool(_TEMPLATE_TOKEN.match(v) and "_" in v)


_GROUNDING_STOPWORDS = {
    "the", "a", "an", "and", "or", "its", "it", "to", "of", "with", "in",
    "on", "for", "is", "are", "that", "which", "what", "this", "then",
    "gene", "genes", "protein", "proteins", "group", "groups", "belongs",
    "belong", "model", "models", "modeled", "disease", "diseases", "human",
    "humans", "association", "associated", "associations", "late",
    "onset", "related", "relationship", "relationships", "involved",
    "role", "roles", "map", "mapping", "annotate", "annotation",
}
_ENTITY_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*")


def _entity_tokens(query: str) -> list:
    return [
        w for w in _ENTITY_TOKEN_RE.findall(query)
        if len(w) >= 3 and w.lower() not in _GROUNDING_STOPWORDS
    ]


def grounding_violation(tool_name: str, arguments: Dict[str, Any], state: AgentState) -> Optional[str]:
    """None if the call is fine; otherwise a human-readable reason it was
    rejected, to hand back to the orchestrator as a corrective ToolMessage."""
    spec = _SPEC_BY_NAME.get(tool_name)
    query = arguments.get("query")
    if not spec or not spec.get("requires_grounded_query") or not isinstance(query, str):
        return None

    if _looks_like_placeholder(query):
        return (
            f"'{query}' looks like a placeholder, not a real value. "
            f"{tool_name} needs an actual, already-established entity name -- "
            "call whatever tool would discover it first, then use its real result."
        )

    haystack = (state.get("user_query") or "") + "\n" + "\n".join(
        (m.content if isinstance(getattr(m, "content", None), str) else str(getattr(m, "content", "")))
        for m in state.get("messages", [])
    )
    haystack_lower = haystack.lower()
    tokens = _entity_tokens(query)
    if tokens:
        ungrounded = [t for t in tokens if t.lower() not in haystack_lower]
        if ungrounded:
            return (
                f"{', '.join(repr(t) for t in ungrounded)} hasn't actually been "
                f"established anywhere in this conversation yet -- {tool_name} "
                "needs a value that's either named by the user or came back "
                "from a prior tool's real result."
            )
    elif query.lower() not in haystack_lower:
        return (
            f"'{query}' hasn't actually been established anywhere in this "
            f"conversation yet -- {tool_name} needs a value that's either "
            "named by the user or came back from a prior tool's real result."
        )
    return None


def _describe_galaxy_run(run: Dict[str, Any]) -> str:
    status = run.get("status", "unknown")
    target = run.get("target") or {}
    name = target.get("name") or target.get("id") or "the run"
    lines = [f"{name}: status={status}"]
    if run.get("galaxy_state"):
        lines.append(f"Galaxy's own state: {run['galaxy_state']}")
    error = run.get("error")
    if isinstance(error, dict) and error.get("message"):
        step = f" (step: {error['step']})" if error.get("step") else ""
        lines.append(f"Error{step}: {error['message']}")
    outputs = run.get("outputs") or []
    if outputs:
        lines.append(
            "Outputs: " + ", ".join(o.get("name", o.get("id", "?")) for o in outputs)
        )
    return "\n".join(lines)


class ToolsMixin:
    def _append_proposal_summary(self, state: AgentState, line: str) -> None:
        """One short, deterministic line (real ids/title/kind, never
        LLM-paraphrased) recording a proposal just made, so a much later
        turn can be told "a hypothesis/annotation like this existed" without
        the orchestrator needing the full, potentially-stale proposal object
        -- see mongo_storage.py's append_proposal_summary."""
        if not line or not state.get("thread_id") or not state.get("user_id"):
            return
        try:
            self.store.append_proposal_summary(state["thread_id"], state["user_id"], line)
        except Exception as e:
            logger.warning(f"Could not append proposal summary: {e}")

    def run_annotate_gene(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        if getattr(self, "_annotation_subgraph", None) is None:
            self._annotation_subgraph = build_annotation_subgraph(self.annotation_graph)

        effective_query = arguments.get("query") or state["user_query"]
        organism_override = arguments.get("organism")
        logger.info(f"annotate_gene: {effective_query} (organism_override={organism_override})")
        emit_to_user(user=state["user_id"], message="Processing your biological query...", thread_id=state.get("thread_id"))

        try:
            result = self._annotation_subgraph.invoke({
                "user_query": f"annotate the gene {effective_query}" if effective_query else state["user_query"],
                "user_id": state["user_id"],
                "query_type": "annotation_biological",
                "organism_override": organism_override,
                "organism_hint_text": state["user_query"],
                "thread_id": state.get("thread_id"),
                "propose_only": state.get("propose_only", False),
                "thread_species": state.get("thread_species"),
                "thread_sources": state.get("thread_sources"),
                "attached_files": state.get("attached_files"),
            })
        except GraphBubbleUp:
            raise
        except Exception as e:
            logger.error("Unexpected error in annotate_gene", exc_info=True)
            return {"content": f"annotate_gene failed: {e}", "error": str(e)}

        if result.get("outcome") == ABANDONED:
            logger.info("Annotation confirmation abandoned — the user said something else")
            new_text = result.get("handoff_query") or "(no reply captured)"
            return {"content": f"{UNRESOLVED_MARKER}The pending confirmation wasn't answered — the user said instead: {new_text!r}"}

        response = result.get("annotation_response") or {}
        state_update = {"annotation_response": response}
        if response.get("json_format"):
            proposals = [{
                "kind": "annotation", "data": response["json_format"],
                "tool": "annotate_gene", "arguments": arguments,
            }]
            for extra in (response.get("additional_branches") or []):
                if extra.get("json_format"):
                    proposals.append({
                        "kind": "annotation", "data": extra["json_format"],
                        "tool": "annotate_gene", "arguments": arguments,
                    })
            state_update["proposals"] = proposals
            data = response["json_format"]
            self._append_proposal_summary(
                state,
                f'[annotation] query="{effective_query}" organism={response.get("organism", "human")} '
                f'nodes={len(data.get("nodes") or [])}'
                + (f" (+{len(proposals) - 1} more structure(s))" if len(proposals) > 1 else "")
            )
        return {
            "content": response.get("text", "") or "Annotation completed.",
            "state_update": state_update,
            "agent_name": "annotation_agent",
        }

    def run_search_literature(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        if getattr(self, "_literature_graph", None) is None:
            self._literature_graph = build_literature_subgraph(self.rag, self._extract_search_term)

        query = arguments.get("query") or state["user_query"]
        context = (state.get("hypothesis_response") or {}).get("text", "")
        min_year = self._extract_min_year(state["user_query"])
        result = self._literature_graph.invoke({
            "user_query": query,
            "user_id": state["user_id"],
            "thread_id": state.get("thread_id"),
            "content_ids": state.get("content_ids"),
            "sources": [RAG],
            "search_context": context,
            "min_year": min_year,
            "attached_files": state.get("attached_files"),
        })

        state_update, parts = {}, []
        literature_text_parts = []
        for key in ("rag_response", "pubmed_response", "clinical_trials_response"):
            if result.get(key):
                state_update[key] = result[key]
                text = result[key].get("text", "")
                if text:
                    if key == "rag_response":
                        parts.append(text)
                    else:
                        literature_text_parts.append(text)

        pubmed_papers = (result.get("pubmed_response") or {}).get("items") or []
        clinical_trials = (result.get("clinical_trials_response") or {}).get("items") or []
        consensus_analyzer = getattr(self, "consensus_analyzer", None)
        evaluate_consensus = bool(arguments.get("evaluate_consensus"))
        narrative = ""
        if evaluate_consensus and (pubmed_papers or clinical_trials) and consensus_analyzer:
            claim = ""
            hypothesis = state.get("hypothesis_response") or {}
            annotation = state.get("annotation_response") or {}
            if hypothesis.get("text"):
                claim = hypothesis["text"]
            elif annotation:
                claim = LiteratureConsensusAnalyzer.extract_claim_from_annotation(annotation) or ""
            if not claim:
                claim = query

            try:
                emit_to_user(user=state["user_id"], message="Analyzing literature consensus...", thread_id=state.get("thread_id"))
                consensus_result = consensus_analyzer.analyze_consensus(claim, papers=pubmed_papers, trials=clinical_trials)
                logger.info(
                    "Consensus analysis: %s (support=%d, oppose=%d, inconclusive=%d)",
                    consensus_result.get("consensus_label"),
                    consensus_result.get("support_count", 0),
                    consensus_result.get("oppose_count", 0),
                    consensus_result.get("inconclusive_count", 0),
                )
                state_update["consensus_result"] = consensus_result
                narrative = format_consensus_narrative(consensus_result, pubmed_papers, clinical_trials)
            except Exception as ce:
                logger.error("Consensus analysis failed (non-fatal): %s", ce, exc_info=True)

        if narrative:
            parts.append(narrative)
        else:
            parts.extend(literature_text_parts)

        return {
            "content": "\n\n".join(parts) if parts else "No relevant literature found.",
            "state_update": state_update,
            "agent_name": "literature",
        }

    def run_rejuvebio_info(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        user_id = state["user_id"]
        query = arguments.get("query") or state["user_query"]
        emit_to_user(user=user_id, message="Checking Rejuve.Bio's knowledge base...", thread_id=state.get("thread_id"))
        try:
            result = self.rag.get_result_from_rag(query, user_id)
            text = result["text"] if isinstance(result, dict) and result.get("text") else ""
        except Exception as e:
            logger.error("Error in rejuvebio_info", exc_info=True)
            text = ""

        return {
            "content": text or "I couldn't find anything relevant about Rejuve.Bio for that question.",
            "state_update": {"rag_response": {"text": text, "json_format": None, "source": KNOWLEDGE_BASE}} if text else {},
            "agent_name": "rejuvebio_info",
        }

    def run_generate_hypothesis(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        if getattr(self, "_hypothesis_subgraph", None) is None:
            self._hypothesis_subgraph = build_hypothesis_subgraph(self.hypothesis_generation)

        query = arguments.get("query") or state["user_query"]
        emit_to_user(user=state["user_id"], message="Generating hypothesis...", thread_id=state.get("thread_id"))

        try:
            result = self._hypothesis_subgraph.invoke({
                "user_query": query, "user_id": state["user_id"], "token": state.get("token"),
                "thread_id": state.get("thread_id"),
                "propose_only": state.get("propose_only", False),
                "requested_tissue": arguments.get("tissue"),
                "requested_phenotype": arguments.get("phenotype"),
                "requested_variant": arguments.get("variant"),
                "attached_files": state.get("attached_files"),
                "thread_resources": state.get("thread_resources"),
            })
        except GraphBubbleUp:
            raise
        except Exception as e:
            logger.error("Unexpected error in generate_hypothesis", exc_info=True)
            return {"content": UNAVAILABLE_TEXT, "error": str(e)}

        if result.get("outcome") == HYPOTHESIS_ABANDONED:
            new_text = result.get("handoff_query") or "(no reply captured)"
            return {"content": f"{UNRESOLVED_MARKER}The pending GO-term confirmation wasn't answered — the user said instead: {new_text!r}"}

        response = result.get("hypothesis_response") or {}
        if result.get("failed"):
            return {
                "content": f"{UNRESOLVED_MARKER}{response.get('text', UNAVAILABLE_TEXT)}",
                "error": result.get("error"),
                "state_update": {"hypothesis_response": response},
            }

        state_update = {"hypothesis_response": response}
        if response.get("json_format"):
            kind = response.get("kind", "hypothesis")
            state_update["proposals"] = [{
                "kind": kind, "data": response["json_format"],
                "tool": "generate_hypothesis", "arguments": arguments,
            }]
            data = response["json_format"]
            if kind == "hypothesis-project":
                rf = response.get("recommended_file") or {}
                self._append_proposal_summary(
                    state,
                    f'[hypothesis-project] recommended file_id={data.get("file_id") or data.get("gwas_file")} '
                    f'project_name="{data.get("project_name")}" source={rf.get("source", "?")} '
                    f'sex={rf.get("sex", "?")} genome_build={rf.get("genome_build", "?")} '
                    f'(catalog file\'s own condition label, NOT a phenotype the user searched for: {data.get("phenotype")})'
                )
            else:
                self._append_proposal_summary(
                    state,
                    f'[hypothesis] project="{data.get("project_name")}" (project_id={data.get("project_id")}) '
                    f'phenotype={data.get("phenotype")} credible_set={data.get("credible_set_id") or "none"} '
                    f'variant={data.get("variant") or "none"} tissue={data.get("tissue") or "none"}'
                )
        return {
            "content": response.get("text", ""),
            "state_update": state_update,
            "agent_name": "hypothesis_agent",
        }

    def run_list_lead_variants(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        auto_project_id = None
        for entry in reversed(state.get("proposals") or []):
            data = entry.get("data") or {}
            if entry.get("kind") == "hypothesis" and data.get("project_id"):
                auto_project_id = data["project_id"]
                break

        project_id = arguments.get("project_id") or auto_project_id
        if not project_id:
            return {"content": f"{UNRESOLVED_MARKER}No GWAS project has been matched in this thread yet -- call generate_hypothesis with a phenotype first."}

        emit_to_user(user=state["user_id"], message="Reading the project's real credible sets...", thread_id=state.get("thread_id"))
        result = self.hypothesis_generation.list_credible_set_variants(state.get("token"), project_id)
        if result.get("error") and auto_project_id and auto_project_id != project_id:
            result = self.hypothesis_generation.list_credible_set_variants(state.get("token"), auto_project_id)
            project_id = auto_project_id
        if result.get("error"):
            return {"content": result["error"]}

        variants = result.get("variants") or []
        if not variants:
            return {"content": f"Project {project_id} doesn't have a lead variant recorded on any of its credible sets yet."}

        total = len(variants)
        top = variants[:10]
        lines = "\n".join(
            f"- {v['variant']} (credible_set_id={v['credible_set_id']}, "
            f"-log10(p)={v['log_pvalue']:.1f})" if v.get("log_pvalue") is not None
            else f"- {v['variant']} (credible_set_id={v['credible_set_id']})"
            for v in top
        )
        more_note = f" (showing the {len(top)} most significant of {total} total)" if total > len(top) else ""
        return {
            "content": (
                f"Project {project_id}'s own analyzed credible sets have these real lead "
                f"variants, most significant first{more_note} -- these are the only ones "
                f"that will actually match when generating a hypothesis from this "
                f"project:\n{lines}"
            ),
        }

    def run_galaxy_tool(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        return self.run_galaxy_search(arguments, state)

    @staticmethod
    def _galaxy_api_error(response: Dict[str, Any]) -> Optional[str]:
        error = response.get("error") if isinstance(response, dict) else None
        return error if isinstance(error, str) else None

    def run_galaxy_search(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        query = arguments.get("query") or state["user_query"]
        kind = arguments.get("kind")
        emit_to_user(user=state["user_id"], message="Searching Galaxy's installed tools...", thread_id=state.get("thread_id"))

        response = self.galaxy_runs_api.search(state.get("token"), query, kind)
        error = self._galaxy_api_error(response)
        if error:
            return {"content": f"Couldn't search Galaxy's tools: {error}"}

        items = response.get("items") if isinstance(response, dict) else response
        items = items or []
        if not items:
            return {
                "content": (
                    f"{UNRESOLVED_MARKER}No installed Galaxy tool or workflow matched '{query}'. "
                    "Check the ToolShed with galaxy_toolshed_search before telling the "
                    "user it's unavailable -- it may just not be installed yet."
                )
            }
        lines = [
            f"- {item.get('name', item.get('id', '?'))} ({item.get('type', 'tool')}, id={item.get('id')}, version={item.get('version', '?')})"
            for item in items
        ]
        return {
            "content": (
                f"{UNRESOLVED_MARKER}Matching Galaxy tools/workflows:\n" + "\n".join(lines) + "\n\n"
                "Confirming it exists is NOT enough to answer the user -- call "
                "galaxy_describe on the real target next (and galaxy_thread_files "
                "if a data input might already be satisfied), then build the "
                "actual proposal with propose_galaxy_run in this same turn. Do "
                "NOT stop here to ask the user a generic 'would you like to "
                "proceed' question -- only ask_human for something genuinely "
                "ambiguous that galaxy_describe/galaxy_thread_files couldn't "
                "resolve."
            )
        }

    def run_galaxy_toolshed_search(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        query = arguments.get("query") or state["user_query"]
        emit_to_user(user=state["user_id"], message="Searching the Galaxy ToolShed...", thread_id=state.get("thread_id"))

        response = self.galaxy_runs_api.toolshed_search(state.get("token"), query)
        error = self._galaxy_api_error(response)
        if error:
            return {"content": f"Couldn't search the Galaxy ToolShed: {error}"}

        items = response.get("items") if isinstance(response, dict) else response
        items = items or []
        if not items:
            return {"content": f"No ToolShed tool matched '{query}' either -- nothing installable for this."}

        lines = []
        proposals = []
        for item in items:
            owner = item.get("owner")
            name = item.get("name")
            version = item.get("changeset_revision")
            installed = item.get("installed")
            installed_revision = item.get("installed_revision")
            status_note = (
                f" -- an older version is already installed ({installed_revision})"
                if installed_revision else (" -- already installed" if installed else "")
            )
            lines.append(
                f"- {owner}/{name} (newest version={version}, tool ids={item.get('tool_ids')}){status_note}"
            )
            if not installed:
                proposals.append({
                    "kind": "galaxy-install",
                    "data": {
                        "owner": owner,
                        "name": name,
                        "description": item.get("description"),
                        "tool_ids": item.get("tool_ids"),
                    },
                    "tool": "galaxy_toolshed_search",
                    "arguments": {"query": query},
                })

        return {
            "content": (
                "Found in the ToolShed -- installing a tool here takes a few minutes "
                "the first time it's run:\n" + "\n".join(lines)
            ),
            "state_update": {"proposals": proposals} if proposals else {},
        }

    def run_galaxy_install_tool(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        owner, name = arguments.get("owner"), arguments.get("name")
        emit_to_user(user=state["user_id"], message=f"Installing {owner}/{name}...", thread_id=state.get("thread_id"))

        response = self.galaxy_runs_api.install_tool(
            state.get("token"), owner, name, arguments.get("changeset_revision")
        )
        error = self._galaxy_api_error(response)
        if error:
            return {"content": f"Couldn't start installing {owner}/{name}: {error}"}

        install_id = response.get("id") or response.get("install_id")
        status = response.get("status", "installing")
        return {
            "content": (
                f"Started installing {owner}/{name} (install id={install_id}, status={status}). "
                "This can take a few minutes -- call galaxy_install_status with this id when "
                "the user asks if it's ready."
            )
        }

    def run_galaxy_install_status(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        install_id = arguments.get("install_id")
        emit_to_user(user=state["user_id"], message="Checking the install's progress...", thread_id=state.get("thread_id"))

        response = self.galaxy_runs_api.get_install(state.get("token"), install_id)
        error = self._galaxy_api_error(response)
        if error:
            return {"content": f"Couldn't check install {install_id}: {error}"}

        status = response.get("status")
        if status == "installed":
            tools = response.get("tools") or []
            lines = [f"- {t.get('name', t.get('id', '?'))} (id={t.get('id')})" for t in tools]
            return {
                "content": (
                    f"Install {install_id} finished -- ready to use:\n" + "\n".join(lines)
                    if lines else f"Install {install_id} finished."
                )
            }
        if status == "failed":
            return {"content": f"Install {install_id} failed: {response.get('error', 'unknown error')}"}
        return {"content": f"Install {install_id} is still {status or 'in progress'} -- check back shortly."}

    def run_galaxy_describe(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        target = {"type": arguments.get("target_type"), "id": arguments.get("target_id")}
        if arguments.get("target_version"):
            target["version"] = arguments["target_version"]
        emit_to_user(user=state["user_id"], message="Reading the Galaxy tool's requirements...", thread_id=state.get("thread_id"))

        response = self.galaxy_runs_api.describe(state.get("token"), state.get("thread_id"), target)
        error = self._galaxy_api_error(response)
        if error:
            return {"content": f"Couldn't read {target.get('id')}'s requirements: {error}"}

        inputs = response.get("inputs") or []
        if not inputs:
            return {"content": f"{response.get('target', {}).get('name', target.get('id'))} has no inputs to report (or all are at Galaxy defaults)."}
        lines = []
        for inp in inputs:
            path = inp.get("path")
            when = inp.get("when") or {}
            branch_note = (
                f" -- only applies when {', '.join(f'{k}={v!r}' for k, v in when.items())}"
                if when else " (required unless its branch doesn't apply)"
            )
            default_note = f", default={inp['default']!r}" if "default" in inp else ""
            options = inp.get("options") or []
            options_note = f", valid values: {', '.join(repr(o) for o in options)}" if options else ""
            formats = inp.get("formats") or []
            formats_note = f", accepted formats: {', '.join(formats)}" if formats else ""
            match_note = ""
            matches = inp.get("matches") or []
            if matches:
                match_note = " -- already matched in this thread: " + ", ".join(m.get("name", m.get("id", "?")) for m in matches)
            lines.append(
                f"- path=\"{path}\" -- {inp.get('label', path)} [{inp.get('type')}]"
                f"{default_note}{options_note}{formats_note}{branch_note}{match_note}"
            )
        return {
            "content": (
                f"{target.get('id')}'s real inputs (use the exact \"path\" string as the key in "
                "requested_values/inputs -- never the label or type):\n" + "\n".join(lines)
            )
        }

    def run_galaxy_thread_files(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        emit_to_user(user=state["user_id"], message="Checking this thread's Galaxy files...", thread_id=state.get("thread_id"))

        response = self.galaxy_runs_api.thread_files(state.get("token"), state.get("thread_id"))
        error = self._galaxy_api_error(response)
        if error:
            return {"content": f"Couldn't read this thread's Galaxy files: {error}"}

        items = response.get("items") if isinstance(response, dict) else response
        items = items or []
        if not items:
            return {"content": "No files have been uploaded into this thread's Galaxy history yet."}
        lines = []
        for f in items:
            genome_build = f" genome_build={f['genome_build']!r}" if f.get("genome_build") else ""
            state_note = f" state={f['state']!r}" if f.get("state") else ""
            lines.append(
                f"- {f.get('name', f.get('id', '?'))} ({f.get('format', '?')}, id={f.get('id')}"
                f"{genome_build}{state_note})"
            )
        return {
            "content": (
                "Files already in this thread's Galaxy history (use genome_build to match "
                "a tool's genome-specific options, e.g. featureCounts' built-in annotations, "
                "to what an earlier step's OUTPUT actually ended up labeled as):\n"
                + "\n".join(lines)
            )
        }

    def run_galaxy_validate(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        target = {"type": arguments.get("target_type"), "id": arguments.get("target_id")}
        if arguments.get("target_version"):
            target["version"] = arguments["target_version"]
        emit_to_user(user=state["user_id"], message="Checking these inputs with Galaxy...", thread_id=state.get("thread_id"))

        response = self.galaxy_runs_api.validate(
            state.get("token"), state.get("thread_id"), target,
            arguments.get("inputs") or {}, arguments.get("parameters"),
        )
        error = self._galaxy_api_error(response)
        if error:
            return {"content": f"Couldn't validate these inputs: {error}"}

        if response.get("valid"):
            return {"content": "Galaxy accepts these inputs -- ready to propose."}
        errors = response.get("errors") or {}
        lines = [f"- {path}: {msg}" for path, msg in errors.items()] if isinstance(errors, dict) else [str(errors)]
        return {"content": "Galaxy rejected these inputs:\n" + "\n".join(lines)}

    def run_propose_galaxy(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        emit_to_user(user=state["user_id"], message="Building the Galaxy proposal...", thread_id=state.get("thread_id"))

        attached = state.get("attached_files") or []
        candidates = list(attached)
        seen_ids = {f.get("id") for f in candidates}
        for r in (state.get("thread_resources") or []):
            name = r.get("name") or (r.get("summary") or {}).get("name")
            if r.get("kind") == "file" and name and r.get("id") not in seen_ids:
                candidates.append({"id": r["id"], "name": name})
                seen_ids.add(r.get("id"))

        response = propose_galaxy_run(
            self.galaxy_runs_api, state.get("token"), state.get("thread_id"),
            arguments.get("target_type"), arguments.get("target_id"),
            arguments.get("target_version"), arguments.get("requested_values") or {},
            file_service=self.file_service, uploaded_candidates=candidates,
            excluded_paths=arguments.get("excluded_paths") or [],
        )

        tool_args = {
            "target_type": arguments.get("target_type"),
            "target_id": arguments.get("target_id"),
            "target_version": arguments.get("target_version"),
            "requested_values": arguments.get("requested_values") or {},
            "excluded_paths": arguments.get("excluded_paths") or [],
        }
        state_update = {}
        if response.get("proposals"):
            state_update["proposals"] = [
                {"kind": "galaxy", "data": data, "tool": "propose_galaxy_run", "arguments": tool_args}
                for data in response["proposals"]
            ]
        elif response.get("json_format"):
            state_update["proposals"] = [{
                "kind": "galaxy", "data": response["json_format"],
                "tool": "propose_galaxy_run", "arguments": tool_args,
            }]
        return {"content": response.get("text", ""), "state_update": state_update}

    def run_biogpt_tool(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        if getattr(self, "_biogpt_subgraph", None) is None:
            self._biogpt_subgraph = build_biogpt_subgraph(self.biogpt)

        emit_to_user(user=state["user_id"], message="Analyzing biomedical information...", thread_id=state.get("thread_id"))
        query = arguments.get("query") or state["user_query"]
        result = self._biogpt_subgraph.invoke({"user_query": query, "attached_files": state.get("attached_files")})
        response = result.get("biogpt_response") or {}
        return {
            "content": response.get("text", ""),
            "state_update": {"biogpt_response": response},
            "agent_name": "biogpt_agent",
        }

    def run_retrieve_content(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        if getattr(self, "_content_graph", None) is None:
            self._content_graph = build_content_retrieval_subgraph(
                self.rag, self.answer_from_graph_summaries, self.store
            )

        user_id = state["user_id"]
        emit_to_user(user=user_id, message="Retrieving relevant content...", thread_id=state.get("thread_id"))
        try:
            result = self._content_graph.invoke({
                "user_query": arguments.get("query") or state.get("user_query"),
                "user_id": user_id,
                "token": state.get("token"),
                "graph_id": state.get("graph_id"),
                "urls": state.get("urls"),
                "content_ids": state.get("content_ids"),
                "resource": state.get("resource"),
                "thread_id": state.get("thread_id"),
                "attached_files": state.get("attached_files"),
            })
        except GraphBubbleUp:
            raise
        except Exception as e:
            logger.error(f"Error in retrieve_content: {e}", exc_info=True)
            return {"content": "Content retrieval failed.", "error": str(e)}

        if result.get("stop_response"):
            stop = result["stop_response"]
            return {
                "content": stop.get("text", ""),
                "state_update": {"content_retrieval_response": stop},
                "agent_name": "content_retrieval_agent",
            }

        parts = result.get("content_parts", [])
        response = {"text": parts, "json_format": None, "sources": result.get("sources", [])}
        combined_text = "\n\n".join(
            p.get("content", "") for p in parts if isinstance(p, dict) and p.get("content")
        )
        if result.get("graph_covers_query"):
            combined_text = f"(this existing graph already answers the question)\n{combined_text}"

        return {
            "content": combined_text or "No relevant content found.",
            "state_update": {"content_retrieval_response": response},
            "agent_name": "content_retrieval_agent",
        }

    _SEARCH_FILE_CONTENT_MAX_BYTES = 20_000_000

    def run_search_file_content(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        file_id = arguments.get("file_id")
        search_value = arguments.get("search_value")
        column = arguments.get("column")
        if not file_id or not search_value:
            return {"content": "search_file_content needs both a file_id and a search_value."}

        user_id = state["user_id"]
        token = state.get("token")
        emit_to_user(
            user=user_id, message="Searching the file's real content...",
            thread_id=state.get("thread_id"),
        )

        # Files uploaded through this backend's own simple attach path (no
        # external file service involved) are stored on local disk -- try that
        # first, since it's cheaper and doesn't depend on another service.
        local = self.rag.search_raw_file_content(file_id, user_id, search_value, column=column)
        if local is not None:
            if not local.get("readable"):
                return {"content": f"Couldn't read file {file_id}'s content to search it."}
            if local.get("bad_column"):
                cols = local.get("columns") or []
                return {
                    "content": (
                        f"'{column}' isn't one of this file's real columns "
                        f"({', '.join(cols)}) -- pick one of those, or omit "
                        "column for a plain substring search instead."
                    )
                }
            return self._format_file_search_result(
                file_id, search_value, local.get("matches") or [], local.get("truncated", False)
            )

        summary = self.file_service.get_summary(token, file_id)
        columns = (summary or {}).get("columns") or []
        max_bytes = self._SEARCH_FILE_CONTENT_MAX_BYTES
        content = self.file_service.get_content(token, file_id, max_bytes=max_bytes)
        if not content:
            return {"content": f"Couldn't read file {file_id}'s content to search it."}

        lines = content.splitlines()
        truncated = len(content.encode("utf-8", errors="ignore")) >= max_bytes - 1

        delimiter = None
        col_index = None
        if columns and lines:
            header = lines[0]
            for cand in ("\t", ","):
                if len(header.split(cand)) == len(columns):
                    delimiter = cand
                    break
            if delimiter and column:
                try:
                    col_index = columns.index(column)
                except ValueError:
                    return {
                        "content": (
                            f"'{column}' isn't one of this file's real columns "
                            f"({', '.join(columns)}) -- pick one of those, or omit "
                            "column for a plain substring search instead."
                        )
                    }

        needle = search_value.strip().lower()
        matches = []
        if delimiter and col_index is not None:
            for line in lines[1:]:
                parts = line.split(delimiter)
                if len(parts) > col_index and parts[col_index].strip().lower() == needle:
                    matches.append(dict(zip(columns, parts)))
                    if len(matches) >= 5:
                        break
        else:
            for line in lines:
                if needle in line.lower():
                    matches.append(line)
                    if len(matches) >= 5:
                        break

        return self._format_file_search_result(file_id, search_value, matches, truncated)

    @staticmethod
    def _format_file_search_result(file_id: str, search_value: str, matches: list, truncated: bool) -> Dict[str, Any]:
        if matches:
            formatted_rows = []
            for m in matches:
                if isinstance(m, dict):
                    formatted_rows.append(", ".join(f"{k}={v}" for k, v in m.items()))
                else:
                    formatted_rows.append(str(m))
            formatted = "\n".join(formatted_rows)
            return {
                "content": (
                    f"Found {len(matches)} real matching row(s)/line(s) in file {file_id} "
                    f"for '{search_value}':\n{formatted}\n\n"
                    "Answer the user's question in a plain sentence using these real "
                    "values -- do not just repeat this raw listing verbatim."
                )
            }

        if truncated:
            note = (
                " -- this only searched part of the file (it's larger than what could be "
                "scanned in one call), so this does NOT prove the value doesn't exist "
                "anywhere in the file"
            )
        else:
            note = " -- this searched the file's full content"
        return {
            "content": (
                f"No row/line matching '{search_value}' was found in file {file_id}{note}. "
                "Do not substitute an outside/general-knowledge value for this -- tell the "
                "user plainly that it wasn't found."
            )
        }

    def run_ask_human(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        question = arguments.get("question") or "Could you clarify what you'd like me to do?"
        answer = interrupt({"confirmation_text": question, "options": [], "allow_free_text": True})
        return {"content": str(answer)}


    @staticmethod
    def _extract_min_year(user_query: str) -> Optional[int]:
        q = user_query.lower()

        m = re.search(r"\b(?:since|from|after)\s+(\d{4})\b", q)
        if m:
            return int(m.group(1))

        m = re.search(r"\b(?:last|past|previous)\s+(\d{1,2})\s+years?\b", q)
        if m:
            from datetime import datetime
            return datetime.now().year - int(m.group(1)) + 1

        return None

    def _extract_search_term(self, user_query: str, context: str = "") -> Optional[str]:
        context_line = f"\nAdditional context: {context[:500]}" if context else ""
        prompt = SEARCH_TERM_EXTRACTION_PROMPT.format(user_query=user_query, context_line=context_line)
        try:
            term = self.basic_llm.generate(prompt).strip().strip('"').strip("'")
            logger.info(f"Extracted search term: '{term}'")
            if not term or term.strip().upper() == "NONE":
                return None
            return term
        except Exception:
            return user_query

    def answer_from_graph_summaries(self, query, user_id, resource, token, graph_id, thread_id=None):
        logger.info(
            f"Answer from graph summaries called with query: {query}, user_id: {user_id}, "
            f"resource: {resource}, graph_id: {graph_id}"
        )
        try:
            entity_found = None
            if resource == "annotation":
                summary_result = self.graph_summarizer.summary(
                    token=token, graph_id=graph_id, user_query=query
                )
                summary_text = summary_result.get('text', '') if isinstance(summary_result, dict) else summary_result
                if isinstance(summary_result, dict):
                    entity_found = summary_result.get('entity_found')
                emit_to_user(user=user_id, message=ANALYZING_MSG, thread_id=thread_id)

            elif resource == "hypothesis":
                summary_result = self.hypothesis_generation.get_by_hypothesis_id(
                    token, graph_id, user_id, query, thread_id=thread_id
                )
                summary_text = summary_result.get('text', '') if isinstance(summary_result, dict) else summary_result
                emit_to_user(user=user_id, message=ANALYZING_MSG, thread_id=thread_id)
            elif resource == "galaxy":
                run = self.galaxy_runs_api.get_run(token, graph_id)
                error = self._galaxy_api_error(run)
                if error:
                    summary_text = f"Couldn't read that Galaxy run: {error}"
                else:
                    summary_text = _describe_galaxy_run(run)
                emit_to_user(user=user_id, message=ANALYZING_MSG, thread_id=thread_id)
            else:
                return "Invalid resource type specified."

            return {"text": summary_text, "json_format": None, "entity_found": entity_found}

        except Exception as e:
            logger.error("Error in answer_from_graph_summaries", exc_info=True)
            return {"text": f"Error processing query: {str(e)}", "json_format": None}

    def run_explain_resource(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        kind = arguments.get("kind")
        rid = arguments.get("id")
        question = arguments.get("question") or state["user_query"]
        token = state.get("token")
        user_id = state["user_id"]
        thread_id = state.get("thread_id")
        if not kind or not rid:
            return {"content": "I don't have a real id for that resource -- name it or pick it from the thread's context panel."}

        known_resources = state.get("thread_resources") or []
        if not any(r.get("kind") == kind and r.get("id") == rid for r in known_resources):
            return {
                "content": (
                    f"I don't see a real {kind} graph in this thread matching that -- "
                    "it may only be a proposed, not-yet-run card with no real graph behind "
                    "it yet. Want me to run it for real first, or pick a real one from the "
                    "context panel?"
                )
            }

        emit_to_user(user=user_id, message="Looking up the selected resource...", thread_id=thread_id)

        if kind == "hypothesis":
            result = self.hypothesis_generation.get_by_hypothesis_id(token, rid, user_id, question, thread_id=thread_id)
            text = result.get("text") if isinstance(result, dict) else str(result or "")
        elif kind == "annotation":
            result = self.graph_summarizer.summary(graph_id=rid, token=token, user_query=question)
            text = result.get("text") if isinstance(result, dict) else str(result or "")
            if not text and isinstance(result, dict):
                summary = result.get("summary")
                text = summary.get("summary") if isinstance(summary, dict) else summary
        else:
            return {"content": f"'{kind}' isn't a resource type I can explain -- only annotation or hypothesis."}

        return {"content": text or f"Couldn't find anything for {kind} {rid}."}

    def run_kg_overview(self, arguments: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        query = arguments.get("query") or state["user_query"]
        logger.info(f"kg_overview: {query}")
        emit_to_user(user=state["user_id"], message="Looking up the knowledge graph's overall statistics...", thread_id=state.get("thread_id"))

        result = self.graph_summarizer.get_graph_overview(token=state.get("token"), query=query)
        text = result.get("text", "") if isinstance(result, dict) else str(result)
        return {"content": text or "I couldn't retrieve the knowledge graph's statistics."}
