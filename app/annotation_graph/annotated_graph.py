import copy
import difflib
import json
import logging
import os
import requests
import yaml
from dotenv import load_dotenv
from app.annotation_graph.neo4j_handler import Neo4jConnection, SimilarityLookupError
from app.annotation_graph.schema_handler import SchemaHandler
from app.llm_handle.llm_models import LLMInterface
from app.prompts.annotation_prompts import (
    EXTRACT_RELEVANT_INFORMATION_PROMPT,
    JSON_CONVERSION_PROMPT,
    ORGANISM_DETECTION_PROMPT,
    SELECT_PROPERTY_VALUE_PROMPT,
    SELECT_PROPERTY_VALUES_BATCH_PROMPT,
    CONFIRMATION_CLASSIFICATION_PROMPT,
    DESCRIBE_ANNOTATION_PROMPT,
)
from app.socket_manager import emit_to_user


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

load_dotenv()


class Graph:
    def __init__(self, llm: LLMInterface, schema_handler: SchemaHandler, fly_schema_handler: SchemaHandler = None) -> None:
        self.llm = llm
        self.schema_handler = schema_handler
        self.enhanced_schema = schema_handler.enhanced_schema
        self.neo4j = Neo4jConnection(
            uri=os.getenv("NEO4J_URI"),
            username=os.getenv("NEO4J_USERNAME"),
            password=os.getenv("NEO4J_PASSWORD"),
        )

        # Fly organism resources (schema + separate Neo4j connection)
        self.fly_schema_handler = fly_schema_handler
        self.fly_enhanced_schema = fly_schema_handler.enhanced_schema if fly_schema_handler else None
        self.fly_neo4j = Neo4jConnection(
            uri=os.getenv("FLY_NEO4J_URI"),
            username=os.getenv("FLY_NEO4J_USERNAME"),
            password=os.getenv("FLY_NEO4J_PASSWORD"),
        ) if os.getenv("FLY_NEO4J_URI") else None

        self._node_id_property = {
            "gene": "gene_name",
            "transcript": "transcript_id",
            "exon": "exon_id",
            "protein": "protein_name",
            "pathway": "pathway_name",
            "enhancer": "enhancer_id",
        }

    def query_knowledge_graph(self, json_query, token):

        if isinstance(json_query, str):
            logger.info("passed json is a string changing it to a dicitionary")
            json_query = json.loads(json_query)

        logger.info("Starting knowledge graph query...")
        source = "ai-assistant"
        limit = 100

        params = {"source": source, "limit": limit, "properties": True}
        payload = {"requests": json_query}

        try:
            logger.debug(
                f"Sending request to {self.kg_service_url} with payload: {payload}"
            )
            response = requests.post(
                self.kg_service_url + "/query",
                json=payload,
                params=params,
                headers={"Authorization": f"Bearer {token}"},
            )
            response.raise_for_status()
            json_response = response.json()
            return response.json()
        except requests.RequestException as e:
            logger.error(f"Error querying knowledge graph: {e}")
            if e.response is not None:
                logger.error(f"Response content: {e.response.text}")
            return {"error": f"Failed to query knowledge graph: {str(e)}"}

    def validated_json(self, query, user_id):
        logger.info(f"Starting annotation query processing for question: '{query}'")

        # Extract relevant information
        relevant_information = self._extract_relevant_information(query)

        # Convert to initial JSON
        emit_to_user(user=user_id, message=f"Validating Constructed Json Format...")
        initial_json = self._convert_to_annotation_json(relevant_information, query)

        # Validate and update
        validation = self._validate_and_update(initial_json)

        # If validation failed, return the intermediate steps
        if validation["validation_report"]["validation_status"] == "failed":
            logger.error("Validation is failing *****sending the intial json format")
            return {
                "text": None,
                "json_format": initial_json,
                "organism": "human",
                "resource": {"id": None, "type": "annotation"},
            }

        validated_json = validation["updated_json"]
        """
            TODO
            add query along with job id to specifiy to what query is the json requested is related to.
            """
        return {
            "text": None,
            "json_format": validated_json,
            "organism": "human",
            "resource": {"id": None, "type": "annotation"},
        }

    def generate_graph(self, query, validated_json, token):
        try:
            graph = self.query_knowledge_graph(validated_json, token)


            response = {
                "text": graph["answer"],
                "resource": {"id": graph["annotation_id"], "type": "annotation"},
            }
            logger.info("Completed query processing.")
            return response

        except Exception as e:
            logger.error(f"An error occurred during graph generation: {e}")
            return {
                "text": f"I apologize, but I wasn't able to generate the graph you requested. Could you please rephrase your question or provide additional details so I can better understand what you're looking for?"
            }

    def _detect_organism(self, query) -> str:
        q_lower = query.lower()
        fly_keywords = [
            "drosophila", "melanogaster", "dmel", "fruit fly", "fly schema",
            "fbgn", "fbal", "fbtr", "fbbt", "fbdv", "fbrf",
            " wg ", " hh ", " dpp ", " arm ", " ci ", " nkd ", " ptc ", " smo ",
            " bsk ", " hep ", " yki ", " sd ", " eve ", " ftz ", " vg ",
            " en ", " sev ", " boss ", " cos2 ", " puc ", " lats ", " wts ",
            "wing disc", "eye disc", "leg disc", "imaginal disc",
            "fat body", "hemocyte", "plasmatocyte", "crystal cell",
            "oenocyte", "malpighian", "salivary gland polytene",
            "dorsal vessel", "ring gland", "follicle cell", "nurse cell",
            "s2 cell",
        ]
        if any(kw in q_lower for kw in fly_keywords):
            return "fly"
        try:
            prompt = ORGANISM_DETECTION_PROMPT.format(query=query)
            result = self.llm.generate(prompt)
            organism = str(result).strip().lower()
            if "fly" in organism:
                return "fly"
            return "human"
        except Exception as e:
            logger.warning(f"Organism detection failed, defaulting to human: {e}")
            return "human"

    def _extract_relevant_information(self, query, enhanced_schema=None):
        try:
            logger.info("Extracting relevant information from the query.")
            schema = enhanced_schema if enhanced_schema is not None else self.enhanced_schema
            prompt = EXTRACT_RELEVANT_INFORMATION_PROMPT.format(
                schema=schema, query=query
            )
            extracted_info = self.llm.generate(prompt)
            logger.info(f"Extracted data: \n{extracted_info}")
            return extracted_info
        except Exception as e:
            logger.error(f"Failed to extract relevant information: {e}")
            raise

    def _convert_to_annotation_json(self, relevant_information, query, enhanced_schema=None):
        try:
            logger.info("Converting relevant information to annotation JSON format.")
            schema = enhanced_schema if enhanced_schema is not None else self.enhanced_schema
            prompt = JSON_CONVERSION_PROMPT.format(
                query=query,
                extracted_information=relevant_information,
                schema=schema,
            )
            json_data = self.llm.generate(prompt)
            logger.info(f"Converted JSON:\n{json.dumps(json_data, indent=2)}")
            if not isinstance(json_data, dict):
                raise ValueError(f"Expected a JSON object from the LLM, got {type(json_data).__name__}: {json_data!r}")
            return json_data
        except Exception as e:
            logger.error(f"Failed to convert information to annotation JSON: {e}")
            raise

    def _resolve_unambiguous_ids(self, initial_json, neo4j):

        lookup_needed = {}
        for node in initial_json.get("nodes", []):
            if node.get("id"):
                continue
            node_type = node.get("type")
            id_prop = self._node_id_property.get((node_type or "").lower())
            if not id_prop:
                continue
            value = (node.get("properties") or {}).get(id_prop)
            if not isinstance(value, str) or not value.strip():
                continue
            lookup_needed.setdefault((node_type, id_prop), set()).add(value)

        for (node_type, id_prop), values in lookup_needed.items():
            resolved = neo4j.get_ids_for_property_values_batch(node_type, id_prop, list(values))
            for node in initial_json.get("nodes", []):
                if node.get("id") or node.get("type") != node_type:
                    continue
                value = (node.get("properties") or {}).get(id_prop)
                match = resolved.get(value)
                if match and match["candidate_count"] == 1 and match["id"]:
                    node["id"] = match["id"]

        return initial_json

    def _validate_and_update(self, initial_json, neo4j=None, schema_handler=None, allowed_predicates=None):
        try:
            logger.info("Validating and updating the JSON structure.")
            _neo4j = neo4j if neo4j is not None else self.neo4j
            _schema_handler = schema_handler if schema_handler is not None else self.schema_handler
            node_types = {}
            validation_report = {
                "property_changes": [],
                "direction_changes": [],
                "removed_properties": [],
                "failed_nodes": [],
                "validation_status": "success",
            }

            updated_json = copy.deepcopy(initial_json)

            if "nodes" not in updated_json:
                raise ValueError("The input JSON must contain a 'nodes' key.")

            lookup_needed = {} 
            for node in updated_json.get("nodes"):
                node_type = node.get("type")
                properties = node.get("properties", {})

                node_db_id = node.get("id", "")
                if node_db_id:
                    lookup_needed.setdefault((node_type, "id"), set()).add(node_db_id)
                    id_prop = self._node_id_property.get(node_type.lower())
                    if id_prop:
                        lookup_needed.setdefault((node_type, id_prop), set()).add(node_db_id)

                for property_key, property_value in properties.items():
                    if not property_value and property_value != 0:
                        continue
                    if node.get("is_list") and isinstance(property_value, (str, list)):
                        items = (
                            [i.strip() for i in property_value.split(",") if i.strip()]
                            if isinstance(property_value, str)
                            else property_value
                        )
                        lookup_needed.setdefault((node_type, property_key), set()).update(items)
                    elif isinstance(property_value, str):
                        lookup_needed.setdefault((node_type, property_key), set()).add(property_value)

            similarity_cache = {}  # (node_type, property_key, value) -> [(similar_value, score), ...]
            for (node_type, property_key), values in lookup_needed.items():
                batch = _neo4j.get_similar_property_values_batch(node_type, property_key, list(values))
                for value, matches in batch.items():
                    similarity_cache[(node_type, property_key, value)] = matches

            batch_for_llm = {}  # item -> [(candidate, score), ...]
            for node in updated_json.get("nodes"):
                node_type = node.get("type")
                properties = node.get("properties", {})
                node_db_id = node.get("id", "")
                if node_db_id:
                    direct = similarity_cache.get((node_type, "id", node_db_id), [])
                    if direct and direct[0][0].lower() == node_db_id.lower():
                        pass  # already the real database id — nothing to disambiguate
                    else:
                        id_prop = self._node_id_property.get(node_type.lower())
                        if id_prop:
                            similar = similarity_cache.get((node_type, id_prop, node_db_id), [])
                            if similar:
                                if similar[0][0].lower() != node_db_id.lower():
                                    batch_for_llm[node_db_id] = similar
                            else:
                                # No Neo4j candidates at all — still needs confirmation with empty list
                                batch_for_llm[node_db_id] = []
                        elif direct:
                            batch_for_llm[node_db_id] = direct
                        else:
                            batch_for_llm[node_db_id] = []

                for property_key, property_value in properties.items():
                    if not property_value and property_value != 0:
                        continue
                    if node.get("is_list") and isinstance(property_value, (str, list)):
                        items = (
                            [i.strip() for i in property_value.split(",") if i.strip()]
                            if isinstance(property_value, str) else property_value
                        )
                        for item in items:
                            similar = similarity_cache.get((node_type, property_key, item), [])
                            if similar:
                                if similar[0][0].lower() != item.lower():
                                    batch_for_llm[item] = similar
                            else:
                                batch_for_llm[item] = []
                    elif isinstance(property_value, str):
                        similar = similarity_cache.get((node_type, property_key, property_value), [])
                        if similar:
                            if similar[0][0].lower() != property_value.lower():
                                batch_for_llm[property_value] = similar
                        else:
                            batch_for_llm[property_value] = []

            llm_picks = self._select_best_matching_values_batch(batch_for_llm)

            for node in updated_json.get("nodes"):
                node_type = node.get("type")
                properties = node.get("properties", {})
                node_id = node.get("node_id")
                node_types[node_id] = node_type
                if not node.get("is_list"):
                    node["status"] = True

                node_db_id = node.get("id", "")
                if node_db_id:
                    id_prop = self._node_id_property.get(node_type.lower())
                    direct_values = similarity_cache.get((node_type, "id", node_db_id), [])

                    if direct_values and direct_values[0][0].lower() == node_db_id.lower():
                        # Input is already the real database id — normalize casing and move on
                        node["id"] = direct_values[0][0]
                    else:
                        similar_values = similarity_cache.get((node_type, id_prop, node_db_id), []) if id_prop else []
                        if similar_values and similar_values[0][0].lower() == node_db_id.lower():
                            # Exact match against the display property — resolve to the real id below
                            node["id"] = similar_values[0][0]
                            node["_id_needs_resolution"] = True
                        else:
                            pick = llm_picks.get(node_db_id)
                            candidates = similar_values or direct_values
                            top = self._closest_candidate(node_db_id, candidates)
                            suggestion = pick["value"] if pick else top
                            if pick and pick.get("auto_accept"):
                                # Trivial difference — silently fix the id
                                node["id"] = pick["value"]
                                if id_prop and similar_values:
                                    node["_id_needs_resolution"] = True
                            elif suggestion:
                                # Genuinely different, with a real candidate — ask user
                                node["status"] = False
                                node["needs_confirmation"] = True
                                node["pending_substitutions"] = {node_db_id: suggestion}
                                validation_report["failed_nodes"].append(
                                    {"node_id": node_id, "reason": f"'{node_db_id}' not found in database"}
                                )
                            else:
                                node["status"] = False
                                node["needs_confirmation"] = True
                                node["pending_substitutions"] = {node_db_id: None}
                                node["validation_error"] = f"'{node_db_id}' not found in the database, and no similar value exists."
                                validation_report["failed_nodes"].append(
                                    {"node_id": node_id, "reason": node["validation_error"]}
                                )

                for property_key in list(properties.keys()):
                    property_value = properties[property_key]

                    if not property_value and property_value != 0:
                        del properties[property_key]
                        validation_report["removed_properties"].append(
                            {
                                "node_type": node_type,
                                "node_id": node_id,
                                "property": property_key,
                                "original_value": property_value,
                            }
                        )
                    elif node.get("is_list") and isinstance(property_value, (str, list)):
                        items = (
                            [i.strip() for i in property_value.split(",") if i.strip()]
                            if isinstance(property_value, str)
                            else property_value
                        )
                        validated_items = []
                        failed_items = []
                        item_suggestions = {}
                        for item in items:
                            similar_values = similarity_cache.get((node_type, property_key, item), [])
                            if similar_values:
                                top = similar_values[0][0]
                                if top.lower() == item.lower():
                                    # Exact case match — auto-accept
                                    validated_items.append(top)
                                else:
                                    pick = llm_picks.get(item)
                                    if pick is None:
                                        # LLM says no clear match — still ask with the closest Neo4j result
                                        failed_items.append(item)
                                        if similar_values:
                                            item_suggestions[item] = self._closest_candidate(item, similar_values)
                                    elif pick.get("auto_accept"):
                                        # Trivial typo/case/punctuation — silently fix
                                        validated_items.append(pick["value"])
                                    else:
                                        # Genuinely different entity — ask user
                                        failed_items.append(item)
                                        item_suggestions[item] = pick["value"]
                            else:
                                failed_items.append(item)

                        confirmable = {
                            item: item_suggestions[item]
                            for item in failed_items if item in item_suggestions
                        }
                        truly_missing = [item for item in failed_items if item not in item_suggestions]

                        properties[property_key] = ", ".join(validated_items + truly_missing)
                        if failed_items:
                            node["status"] = False
                            if confirmable:
                                node["needs_confirmation"] = True
                                node["pending_substitutions"] = confirmable
                                node["all_list_values"] = list(items)
                            if truly_missing:
                                node["not_validated"] = truly_missing
                            validation_report["failed_nodes"].append(
                                {"node_id": node_id, "reason": f"Could not find in database: {failed_items}"}
                            )
                        else:
                            node["status"] = True

                    elif isinstance(property_value, str):
                        similar_values = similarity_cache.get((node_type, property_key, property_value), [])
                        if similar_values:
                            top = similar_values[0][0]
                            if top.lower() == property_value.lower():
                                # Exact case match — auto-accept
                                properties[property_key] = top
                            else:
                                pick = llm_picks.get(property_value)
                                if pick is None:
                                    # LLM unsure — still ask with the closest Neo4j result
                                    best = self._closest_candidate(property_value, similar_values)
                                    node["status"] = False
                                    node["needs_confirmation"] = True
                                    node["pending_substitutions"] = {property_value: best}
                                    validation_report["failed_nodes"].append(
                                        {"node_id": node_id, "reason": f"'{property_value}' not found; nearest is '{best}'"}
                                    )
                                elif pick.get("auto_accept"):
                                    # Trivial difference — silently fix
                                    properties[property_key] = pick["value"]
                                else:
                                    # Genuinely different — ask user
                                    node["status"] = False
                                    node["needs_confirmation"] = True
                                    node["pending_substitutions"] = {property_value: pick["value"]}
                                    validation_report["failed_nodes"].append(
                                        {
                                            "node_id": node_id,
                                            "reason": f"'{property_value}' not found; nearest match is '{pick['value']}'",
                                        }
                                    )
                        else:
                            node["status"] = False
                            node["validation_error"] = f"'{property_value}' not found in the database."
                            validation_report["failed_nodes"].append(
                                {"node_id": node_id, "reason": node["validation_error"]}
                            )

            # Validate edge direction — remove edges that don't exist in the
            # schema. When allowed_predicates is given (thread_sources was
            # set), that's the real, narrower truth -- a relationship the
            # full default schema supports but these specific sources don't
            # must still be dropped, so it takes over entirely rather than
            # falling back to the full schema.
            _valid_schema = allowed_predicates if allowed_predicates is not None else _schema_handler.processed_schema
            valid_predicates = []
            for edge in updated_json.get("predicates", []):
                s = node_types.get(edge["source"])
                t = node_types.get(edge["target"])
                rel = edge["type"]
                conn = f"{s}-{rel}-{t}"

                if conn in _valid_schema:
                    valid_predicates.append(edge)
                else:
                    rev = f"{t}-{rel}-{s}"
                    if rev in _valid_schema:
                        # Swap direction and keep
                        validation_report["direction_changes"].append(
                            {"relation_type": rel, "original": f"{s} → {t}", "corrected": f"{t} → {s}"}
                        )
                        edge["source"], edge["target"] = edge["target"], edge["source"]
                        valid_predicates.append(edge)
                    else:
                        # Not in schema at all — drop it silently
                        logger.warning(f"Dropping invalid predicate: {conn}")
                        validation_report.setdefault("removed_predicates", []).append(
                            {"type": rel, "source": s, "target": t}
                        )
            updated_json["predicates"] = valid_predicates

            # is_list stays on the node so the Cypher builder can match each value separately.

            # Remove duplicate nodes (same type + properties) the LLM may have hallucinated
            updated_json["nodes"] = self._deduplicate_nodes(
                updated_json.get("nodes", []), updated_json.get("predicates", [])
            )

            kept_nodes, dropped_nodes = self._drop_disconnected_nodes(
                updated_json.get("nodes", []), updated_json.get("predicates", [])
            )
            if dropped_nodes:
                kept_ids = {n["node_id"] for n in kept_nodes}
                updated_json["nodes"] = kept_nodes
                updated_json["predicates"] = [
                    p for p in updated_json.get("predicates", [])
                    if p.get("source") in kept_ids and p.get("target") in kept_ids
                ]
                validation_report["disconnected_nodes"] = [
                    {"node_id": n["node_id"], "type": n.get("type"),
                     "properties": n.get("properties", {})}
                    for n in dropped_nodes
                ]
                logger.warning(
                    f"Dropped {len(dropped_nodes)} disconnected node(s) not "
                    f"linked to the rest of the query: {[n['node_id'] for n in dropped_nodes]}"
                )

            logger.info(
                f"Validated and updated JSON: \n{json.dumps(updated_json, indent=2)}"
            )

            return {
                "updated_json": updated_json,
                "validation_report": validation_report,
                "candidates": batch_for_llm,  # {item: [(candidate, score), ...]}
            }

        except SimilarityLookupError:
            raise

        except Exception as e:
            logger.error(f"Validation and update of JSON failed: {e}")
            validation_report["validation_status"] = "failed"
            validation_report["error_message"] = str(e)
            return {
                "updated_json": initial_json,
                "validation_report": validation_report,
                "candidates": {},
            }

    _LOOKALIKE_CHARS = str.maketrans({"0": "O", "1": "I", "5": "S"})

    def _closest_candidate(self, target: str, candidates: list):
        if not candidates:
            return None
        norm_target = target.upper().translate(self._LOOKALIKE_CHARS)
        return max(
            candidates,
            key=lambda c: difflib.SequenceMatcher(
                None, norm_target, c[0].upper().translate(self._LOOKALIKE_CHARS)
            ).ratio(),
        )[0]

    def _select_best_matching_property_value(self, user_input_value, possible_values):
        try:
            prompt = SELECT_PROPERTY_VALUE_PROMPT.format(
                search_query=user_input_value, possible_values=possible_values
            )
            selected_value = self.llm.generate(prompt)
            logger.info(f"Selected value: {selected_value}")
            return selected_value
        except Exception as e:
            logger.error(f"Failed to select property value: {e}")
            raise

    def _select_best_matching_values_batch(self, items_with_candidates: dict) -> dict:
        if not items_with_candidates:
            return {}
        items_repr = {
            item: [{"value": v, "similarity": round(s, 2)} for v, s in candidates[:5]]
            for item, candidates in items_with_candidates.items()
        }
        prompt = SELECT_PROPERTY_VALUES_BATCH_PROMPT.format(
            items_json=json.dumps(items_repr, indent=2)
        )
        result = self.llm.generate(prompt)
        logger.info(f"Batch LLM picks: {result}")
        if isinstance(result, dict):
            out = {}
            for k, v in result.items():
                if self._is_no_match(v):
                    out[k] = None
                elif isinstance(v, dict) and "value" in v and not self._is_no_match(v["value"]):
                    out[k] = {"value": v["value"], "auto_accept": bool(v.get("auto_accept", False))}
                else:
                    out[k] = None
            return out
        return {item: None for item in items_with_candidates}

    @staticmethod
    def _is_no_match(value) -> bool:
        if value is None:
            return True
        if isinstance(value, str):
            return value.strip().lower() in ("", "none", "null", "n/a", "na")
        return False

    def _build_alternatives_text(self, pending: dict) -> str:
        candidates = pending.get("candidates", {})
        unconfirmed = pending.get("unconfirmed", [])
        lines = []
        for u in unconfirmed:
            original = u["original"]
            all_cands = candidates.get(original, [])
            # Skip the already-suggested top hit; show the rest
            suggestion = u["suggestion"]
            others = [(v, s) for v, s in all_cands if v != suggestion]
            if others:
                others_str = ", ".join(f"**{v}** ({round(s*100)}% similar)" for v, s in others[:4])
                lines.append(
                    f"Other candidates for **'{original}'** in the database: {others_str}.\n"
                    f"The closest remains **'{suggestion}'**. "
                    f"Reply with the name you'd like to use, or say **yes** to use '{suggestion}', "
                    f"or **no** to build without it."
                )
            else:
                lines.append(
                    f"There are no other similar entries for **'{original}'** in the database. "
                    f"The only close match is **'{suggestion}'**. "
                    f"Say **yes** to use it or **no** to build without it."
                )
        return "\n\n".join(lines)

    def _alternative_candidate_values(self, pending: dict) -> list:
        candidates = pending.get("candidates", {})
        unconfirmed = pending.get("unconfirmed", [])
        seen = []
        for u in unconfirmed:
            all_cands = candidates.get(u["original"], [])
            for value, _score in all_cands[:4]:
                if value not in seen:
                    seen.append(value)
        return seen

    def _classify_confirmation(self, message: str) -> str:
        prompt = CONFIRMATION_CLASSIFICATION_PROMPT.format(message=message)
        try:
            result = self.llm.generate(prompt)
            verdict = result.strip().lower().split()[0] if result else "new_query"
            return verdict if verdict in ("confirm", "reject", "show_alternatives", "new_query") else "new_query"
        except Exception:
            return "new_query"

    def _apply_pending_substitutions(self, pending_json: dict, apply: bool = True, override_value: str = None) -> dict:
        result = copy.deepcopy(pending_json)
        for node in result.get("nodes", []):
            if not (node.get("needs_confirmation") and node.get("pending_substitutions")):
                continue
            if apply:
                subs = node["pending_substitutions"]
                if override_value:
                    subs = {orig: override_value for orig in subs}

                # Handle id-field substitution: move result to the correct property
                node_id_val = node.get("id", "")
                if node_id_val and node_id_val in subs:
                    suggested = subs[node_id_val]
                    if suggested is None:
                        apply = False
                    else:
                        id_prop = self._node_id_property.get(node.get("type", "").lower())
                        if id_prop:
                            node.setdefault("properties", {})[id_prop] = suggested
                        node["id"] = ""

                # Handle property-value substitutions
                for prop_key, prop_val in node.get("properties", {}).items():
                    if not isinstance(prop_val, str):
                        continue
                    parts = [p.strip() for p in prop_val.split(",") if p.strip()]
                    replaced = set()
                    new_parts = []
                    for part in parts:
                        replacement = next(
                            (sugg for orig, sugg in subs.items() if part.lower() == orig.lower()),
                            None,
                        )
                        if replacement:
                            new_parts.append(replacement)
                            replaced.add(part.lower())
                        else:
                            new_parts.append(part)
                    existing_lower = {p.lower() for p in new_parts}
                    for orig, sugg in subs.items():
                        if orig.lower() not in replaced and sugg.lower() not in existing_lower:
                            new_parts.append(sugg)
                            existing_lower.add(sugg.lower())
                    node["properties"][prop_key] = ", ".join(new_parts)

            if apply:
                node["status"] = True
                for key in ("needs_confirmation", "pending_substitutions", "all_list_values",
                            "not_validated", "validation_error"):
                    node.pop(key, None)
            else:
                originals = ", ".join(f"'{o}'" for o in (node.get("pending_substitutions") or {}))
                node["status"] = False
                node["validation_error"] = (
                    f"{originals} not found in the database; the suggested match was declined."
                    if originals else "Not found in the database; the suggested match was declined."
                )
                for key in ("needs_confirmation", "pending_substitutions", "all_list_values"):
                    node.pop(key, None)

        result["nodes"] = self._deduplicate_nodes(result.get("nodes", []), result.get("predicates", []))
        return result

    def finalize_annotation_json(self, validated_json: dict):
        if not isinstance(validated_json, dict):
            return validated_json, []

        cleaned = copy.deepcopy(validated_json)
        nodes = cleaned.get("nodes", []) or []

        unresolved_ids = {n.get("node_id") for n in nodes if n.get("status") is False}
        unresolved = [
            {
                "node_id": n.get("node_id"),
                "type": n.get("type"),
                "value": (n.get("properties") or {}).get(
                    self._node_id_property.get((n.get("type") or "").lower(), ""), ""
                ) or n.get("id") or next(iter((n.get("properties") or {}).values()), ""),
                "reason": n.get("validation_error") or "Not found in the database.",
            }
            for n in nodes if n.get("status") is False
        ]

        if unresolved_ids:
            cleaned["predicates"] = [
                p for p in (cleaned.get("predicates", []) or [])
                if p.get("source") not in unresolved_ids and p.get("target") not in unresolved_ids
            ]

        return cleaned, unresolved

    def _drop_disconnected_nodes(self, nodes: list, predicates: list) -> tuple:
        if len(nodes) <= 1:
            return nodes, []

        parent = {n["node_id"]: n["node_id"] for n in nodes}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for pred in predicates:
            s, t = pred.get("source"), pred.get("target")
            if s in parent and t in parent:
                union(s, t)

        components = {}
        for n in nodes:
            components.setdefault(find(n["node_id"]), []).append(n)

        if len(components) <= 1:
            return nodes, []

        largest = max(components.values(), key=len)
        kept_ids = {n["node_id"] for n in largest}
        dropped = [n for n in nodes if n["node_id"] not in kept_ids]
        return largest, dropped

    def _deduplicate_nodes(self, nodes: list, predicates: list) -> list:
        seen = {}       
        removed = {}    
        kept = []
        for node in nodes:
            key = (node.get("type", ""), node.get("id", ""), frozenset(
                (k, v) for k, v in node.get("properties", {}).items()
            ))
            if key in seen:
                removed[node["node_id"]] = seen[key]
            else:
                seen[key] = node["node_id"]
                kept.append(node)

        # Remap predicates
        if removed:
            for pred in predicates:
                if pred.get("source") in removed:
                    pred["source"] = removed[pred["source"]]
                if pred.get("target") in removed:
                    pred["target"] = removed[pred["target"]]

        return kept

    def _describe_annotation_result(self, query: str, validated_json: dict, organism: str = "human", thread_sources: list = None, unverified: bool = False, disconnected_nodes: list = None) -> str:

        try:
            nodes = validated_json.get("nodes", [])
            predicates = validated_json.get("predicates", [])

            node_id_to_label = {}
            node_lines = []
            failed_nodes = []
            has_suggestion = False
            for n in nodes:
                nid  = n.get("node_id", "")
                ntype = n.get("type", "unknown")
                props = n.get("properties", {})
                prop_str = ", ".join(f"{k}: {v}" for k, v in props.items()) if props else "(no properties)"
                if n.get("status") is False:
                    suggestion_pair = next(
                        ((orig, sug) for orig, sug in (n.get("pending_substitutions") or {}).items() if sug),
                        None,
                    )
                    if suggestion_pair:
                        orig, sug = suggestion_pair
                        reason = f"'{orig}' not found, but the closest match is '{sug}' — needs your confirmation to use it"
                        has_suggestion = True
                    else:
                        reason = n.get("validation_error") or (
                            f"could not be matched in the database: {n.get('not_validated')}"
                            if n.get("not_validated") else "not found in the database"
                        )
                    failed_nodes.append(f"- {ntype} [{nid}]: {prop_str} — NOT FOUND: {reason}")
                else:
                    node_lines.append(f"- {ntype} [{nid}]: {prop_str}")
                node_id_to_label[nid] = f"{ntype}({prop_str})"

            pred_lines = []
            for p in predicates:
                src = node_id_to_label.get(p.get("source", ""), p.get("source", ""))
                tgt = node_id_to_label.get(p.get("target", ""), p.get("target", ""))
                pred_lines.append(f"- {src} --[{p.get('type', '')}]--> {tgt}")

            structure_summary = "Nodes found in the database:\n" + ("\n".join(node_lines) or "- (none)")
            if failed_nodes:
                structure_summary += "\n\nEntities NOT found in the database:\n" + "\n".join(failed_nodes)
            if pred_lines:
                structure_summary += "\n\nRelationships:\n" + "\n".join(pred_lines)
            if disconnected_nodes:
                dropped_lines = [
                    f"- {n.get('type', 'unknown')}: "
                    + (", ".join(f"{k}: {v}" for k, v in (n.get('properties') or {}).items()) or "(no properties)")
                    for n in disconnected_nodes
                ]
                structure_summary += "\n\nLeft out, not connected to the rest of the query:\n" + "\n".join(dropped_lines)

            failure_instruction = (
                " IMPORTANT: some requested entities were NOT found in the database (listed above). "
                "Say so plainly and name them — do NOT describe this as successful or complete, and do "
                "not imply those entities exist or were annotated."
                if failed_nodes else ""
            )
            disconnected_instruction = (
                " IMPORTANT: some requested entities (listed above as 'left out') had no relationship "
                "connecting them to the rest of the query, so they were dropped -- a query can't run as "
                "more than one disconnected piece. Say so plainly and name them, and ask the user how "
                "they should relate to the rest if they still want them included."
                if disconnected_nodes else ""
            )
            suggestion_instruction = (
                " For any entity above whose reason names a closest match (phrased as 'not found, "
                "but the closest match is ... needs your confirmation to use it'), actually offer that "
                "substitution and ask the user to confirm it (e.g. \"I couldn't find 'X' -- did you mean "
                "'Y'? Want me to use that instead?\") -- do not just report it as missing/not found with "
                "nothing further, and do not silently assume the substitution without asking."
                if has_suggestion else ""
            )
            scope_instruction = (
                f" IMPORTANT: this structure was built using only these source(s): {', '.join(thread_sources)}. "
                "Compare the user's question to the structure above -- if they asked about something that "
                "isn't represented in it (a different entity or relationship type), say so plainly and name "
                "what's missing. Do NOT assert a specific reason for why it's missing (e.g. 'the selected "
                "source(s) don't cover it') unless a '(Dropped relationship(s)...)' note elsewhere in this "
                "result actually says so -- a relationship can be absent from this structure because a "
                "different available source would need to be added, because no available source models it "
                "at all, or simply because the query-building step didn't attempt it; these are different "
                "and you don't actually know which one it is here. If unsure, just say it isn't represented "
                "in this structure, without claiming to know why. Do not silently describe only the part "
                "that was included as if that were the whole request."
                if thread_sources else ""
            )
            unverified_instruction = (
                " IMPORTANT: this draft could NOT be checked against the database -- it's unreachable "
                "right now. Say so plainly: these ids and values are UNCONFIRMED, not validated, and "
                "the structure may be wrong or incomplete. Do not describe this as a successful or "
                "complete annotation; present it only as an unverified draft to try again later."
                if unverified else ""
            )
            prompt = DESCRIBE_ANNOTATION_PROMPT.format(
                query=query,
                structure_summary=structure_summary,
                failure_instruction=(
                    failure_instruction + disconnected_instruction + scope_instruction
                    + unverified_instruction + suggestion_instruction
                ),
                organism=organism,
            )
            result = self.llm.generate(prompt)
            if result and result.strip():
                return result.strip()
            return self._fallback_annotation_text(failed_nodes)
        except Exception as e:
            logger.warning(f"Failed to generate annotation description: {e}")
            return self._fallback_annotation_text(locals().get("failed_nodes") or [])

    @staticmethod
    def _fallback_annotation_text(failed_nodes: list) -> str:
        if failed_nodes:
            return (
                "Some of the entities you asked about could not be found in the database, "
                "so the annotation structure is incomplete."
            )
        return "The annotation structure was built successfully."

    @staticmethod
    def _split_converging_structure(validated_json: dict) -> list:
        nodes = validated_json.get("nodes") or []
        predicates = validated_json.get("predicates") or []
        node_by_id = {n.get("node_id"): n for n in nodes}

        incoming = {}
        for p in predicates:
            incoming.setdefault(p.get("target"), []).append(p)
        convergent = {nid: preds for nid, preds in incoming.items() if len(preds) > 1}
        if len(convergent) != 1:
            return [validated_json]

        conv_node_id, conv_preds = next(iter(convergent.items()))

        def closure(seed_ids: set, seed_preds: list, forward: bool) -> tuple:
            node_ids = set(seed_ids)
            preds = list(seed_preds)
            changed = True
            while changed:
                changed = False
                for p in predicates:
                    near, far = (
                        (p.get("source"), p.get("target")) if forward
                        else (p.get("target"), p.get("source"))
                    )
                    if near in node_ids and p not in preds:
                        preds.append(p)
                        if far not in node_ids:
                            node_ids.add(far)
                            changed = True
            return node_ids, preds

        downstream_ids, downstream_preds = closure({conv_node_id}, [], forward=True)

        branches = []
        for conv_pred in conv_preds:
            upstream_ids, upstream_preds = closure(
                {conv_pred.get("source")}, [conv_pred], forward=False
            )
            branch_ids = upstream_ids | downstream_ids
            branch_preds = upstream_preds + [p for p in downstream_preds if p not in upstream_preds]
            branches.append({
                "nodes": [node_by_id[nid] for nid in branch_ids if nid in node_by_id],
                "predicates": branch_preds,
            })
        return branches

    def _build_confirmation_text(self, unconfirmed_nodes: list, sources: list = None) -> str:
        on_sources = ""

        if len(unconfirmed_nodes) == 1:
            u = unconfirmed_nodes[0]
            all_vals = u.get("all_list_values") or []
            known_vals = [v for v in all_vals if v != u["original"]]

            if u.get("suggestion") is None:
                base = f"I couldn't find **'{u['original']}'**{on_sources}, and nothing similar exists either."
                if known_vals:
                    base += f" Would you like me to build the annotation without it, using only {known_vals}? Or would you like to provide a different identifier?"
                else:
                    base += " Would you like to provide a different identifier, or skip it?"
                return base

            base = (
                f"I couldn't find **'{u['original']}'**{on_sources}. "
                f"The closest match I found is **'{u['suggestion']}'**.\n\n"
                f"Should I go ahead and use **'{u['suggestion']}'** in place of **'{u['original']}'**?"
            )
            if known_vals:
                base += f" Or would you like me to build the annotation without it, using only {known_vals}?"
            else:
                base += " Or would you like to cancel and try a different identifier?"
            return base

        lines = [f"I couldn't find some of the nodes you mentioned{on_sources}:"]
        for u in unconfirmed_nodes:
            suggestion_text = f"closest match is **'{u['suggestion']}'**" if u.get("suggestion") is not None else "nothing similar exists"
            lines.append(
                f"  - **'{u['original']}'** — {suggestion_text}"
            )
        lines.append(
            "\nShould I go ahead with these substitutions? "
            "Or would you prefer I build the annotation skipping the unrecognised nodes?"
        )
        return "\n".join(lines)


    def process_annotation_query(
        self, query, user_id, query_type="annotation_biological",
        organism_override=None, organism_hint_text=None, thread_id=None, propose_only=False,
        thread_species=None, thread_sources=None,
    ):
        # orchestrate the entire annotation pipeline from user query to final response
        try:
            logger.info(
                f"Starting annotation pipeline for query: '{query}', type: {query_type}, "
                f"organism_override: {organism_override}, propose_only: {propose_only}, "
                f"thread_species: {thread_species}, thread_sources: {thread_sources}"
            )

            return self._handle_biological_query(
                query, user_id, organism_override=organism_override, organism_hint_text=organism_hint_text,
                thread_id=thread_id, propose_only=propose_only, thread_species=thread_species,
                thread_sources=thread_sources,
            )

        except Exception as e:
            error_msg = f"Unexpected error in annotation pipeline: {str(e)}"
            logger.error(error_msg)
            return {
                "success": False,
                "error": error_msg,
                "pipeline_status": {
                    "json_extraction": "unknown",
                    "cypher_conversion": "unknown",
                    "database_execution": "unknown",
                    "summarization": "unknown",
                },
            }

    _SOURCE_SCHEMA_DIRS = {
        "human": "app/annotation_graph/schema/human/data_source_schemas",
        "fly": "app/annotation_graph/schema/fly/data_source_schemas",
    }

    def _sources_covering_predicate(self, organism: str, source: str, rel_type: str, target: str) -> list:
        directory = self._SOURCE_SCHEMA_DIRS.get(organism)
        if not directory or not os.path.isdir(directory):
            return []
        matches = []
        for fname in sorted(os.listdir(directory)):
            if not fname.endswith(".yaml"):
                continue
            try:
                with open(os.path.join(directory, fname)) as f:
                    data = yaml.safe_load(f) or {}
            except Exception:
                continue
            for rel_def in (data.get("relationships") or {}).values():
                rel_def = rel_def or {}
                src = (rel_def.get("source") or "").replace(" ", "_")
                tgt = (rel_def.get("target") or "").replace(" ", "_")
                label = rel_def.get("output_label") or rel_def.get("input_label") or ""
                if src == source and tgt == target and label == rel_type:
                    matches.append(fname[:-5])
                    break
        return matches

    def _build_schema_from_sources(self, organism: str, sources: list):
        if not sources:
            return None, None
        directory = self._SOURCE_SCHEMA_DIRS.get(organism)
        if not directory:
            return None, None

        node_props = {}
        rel_lines = []
        allowed_predicates = set()
        for source_name in sources:
            path = os.path.join(directory, f"{source_name}.yaml")
            if not os.path.exists(path):
                continue
            try:
                with open(path) as f:
                    data = yaml.safe_load(f) or {}
            except Exception as e:
                logger.warning(f"Could not load source schema {path}: {e}")
                continue

            for node_type, node_def in (data.get("nodes") or {}).items():
                node_key = node_type.replace(" ", "_")
                props = (node_def or {}).get("properties") or {}
                node_props.setdefault(node_key, {}).update(props)

            for rel_name, rel_def in (data.get("relationships") or {}).items():
                rel_def = rel_def or {}
                src = (rel_def.get("source") or "").replace(" ", "_")
                tgt = (rel_def.get("target") or "").replace(" ", "_")
                label = rel_def.get("output_label") or rel_def.get("input_label") or rel_name.replace(" ", "_")
                if src and tgt:
                    rel_lines.append(f"(:{src})-[:{label}]->(:{tgt})")
                    allowed_predicates.add(f"{src}-{label}-{tgt}")

        if not node_props and not rel_lines:
            logger.warning(f"No schema content found for sources={sources} (organism={organism})")

        lines = ["### Schema:\n", "#### Node Properties:"]
        for node_type, props in node_props.items():
            lines.append(f"- **{node_type}**")
            for prop_name, prop_type in props.items():
                lines.append(f"  - `{prop_name}`: {prop_type}")
            lines.append("")
        lines.append("#### Relationships:")
        lines.extend(sorted(set(rel_lines)))

        full_schema = self.enhanced_schema if organism == "human" else (self.fly_enhanced_schema or "")
        rules_marker = "#### Important Rules:"
        if rules_marker in full_schema:
            lines.append("\n" + full_schema[full_schema.index(rules_marker):])

        return "\n".join(lines), allowed_predicates

    def _organism_context(self, query, organism_override=None, organism_hint_text=None, thread_species=None, thread_sources=None):
        organism, schema, schema_handler, neo4j = self._resolve_organism(
            query, organism_override, organism_hint_text, thread_species
        )
        restricted, allowed_predicates = self._build_schema_from_sources(organism, thread_sources)
        if restricted is not None:
            logger.info(f"Restricting schema to sources={thread_sources} for organism={organism}")
            schema = restricted
        return organism, schema, schema_handler, neo4j, allowed_predicates

    def _resolve_organism(self, query, organism_override=None, organism_hint_text=None, thread_species=None):
        for source, value in (("explicitly requested", organism_override), ("thread context", thread_species)):
            if not value:
                continue
            normalized = value if value in ("human", "fly") else self._detect_organism(value)
            if normalized == "fly" and self.fly_schema_handler:
                logger.info(f"Organism {source} ('{value}' -> fly) — using fly schema and Neo4j")
                return ("fly", self.fly_enhanced_schema, self.fly_schema_handler,
                        self.fly_neo4j or self.neo4j)
            if normalized == "human":
                logger.info(f"Organism {source} ('{value}' -> human) — using human schema and Neo4j")
                return "human", self.enhanced_schema, self.schema_handler, self.neo4j

        if self._detect_organism(organism_hint_text or query) == "fly" and self.fly_schema_handler:
            logger.info("Organism detected: fly — using fly schema and Neo4j")
            return ("fly", self.fly_enhanced_schema, self.fly_schema_handler,
                    self.fly_neo4j or self.neo4j)
        logger.info("Organism detected: human — using human schema and Neo4j")
        return "human", self.enhanced_schema, self.schema_handler, self.neo4j

    @staticmethod
    def _collect_unconfirmed_nodes(updated_json):
        """Nodes whose values were guessed and need the user to confirm them."""
        unconfirmed = []
        for node in updated_json.get("nodes", []):
            if not (node.get("needs_confirmation") and node.get("pending_substitutions")):
                continue
            for original, suggestion in node["pending_substitutions"].items():
                unconfirmed.append({
                    "node_id": node.get("node_id"),
                    "node_type": node.get("type"),
                    "original": original,
                    "suggestion": suggestion,
                    "all_list_values": node.get("all_list_values", []),
                })
        return unconfirmed

    def _confirmation_needed(self, validation, unconfirmed, organism, sources=None):
        logger.info(f"Returning needs_confirmation for {len(unconfirmed)} node(s)")
        return {
            "success": True,
            "needs_confirmation": True,
            "confirmation_text": self._build_confirmation_text(unconfirmed, sources=sources),
            "pending": {
                "json": validation["updated_json"],
                "candidates": validation.get("candidates", {}),
                "unconfirmed": unconfirmed,
                "organism": organism,
            },
            "summary": None,
            "json_format": None,
            "validation_report": validation["validation_report"],
            "resource": {"id": None, "type": "annotation"},
        }

    def _annotation_result(self, query, validation, organism, thread_sources=None):
        """A fully validated annotation, described for the user."""
        result = {
            "success": True,
            "summary": self._describe_annotation_result(query, validation["updated_json"], organism=organism, thread_sources=thread_sources, disconnected_nodes=validation["validation_report"].get("disconnected_nodes")),
            "json_format": validation["updated_json"],
            "organism": organism,
            "validation_report": validation["validation_report"],
            "resource": {"id": None, "type": "annotation"},
        }
        logger.info("JSON query extraction successful")
        logger.info(f"JSON query structure: {json.dumps(result, indent=2)}")
        return result

    def _handle_biological_query(self, query, user_id, organism_override=None, organism_hint_text=None, thread_id=None, propose_only=False, thread_species=None, thread_sources=None):

        initial_json = None
        try:
            organism, schema, schema_handler, neo4j, allowed_predicates = self._organism_context(
                query, organism_override, organism_hint_text, thread_species=thread_species, thread_sources=thread_sources
            )

            emit_to_user(user=user_id,
                         message="Extracting relevant information from your query...", thread_id=thread_id)
            try:
                relevant_information = self._extract_relevant_information(
                    query, enhanced_schema=schema
                )
                logger.info("Relevant information extraction successful")

                emit_to_user(user=user_id, message="Building query draft..." if propose_only else "Validating Constructed Json Format...", thread_id=thread_id)
                initial_json = self._convert_to_annotation_json(
                    relevant_information, query, enhanced_schema=schema
                )
                logger.info("Initial JSON conversion successful")

                if propose_only:
                    unverified = False
                    try:
                        initial_json = self._resolve_unambiguous_ids(initial_json, neo4j)
                    except SimilarityLookupError as e:
                        logger.warning(f"Cheap id resolution unavailable, returning the draft marked unverified: {e}")
                        unverified = True

                    validation = self._validate_and_update(
                        initial_json, neo4j=neo4j, schema_handler=schema_handler,
                        allowed_predicates=allowed_predicates,
                    )
                    if validation["validation_report"].get("validation_status") != "failed":
                        initial_json = validation["updated_json"]
                    dropped = validation["validation_report"].get("removed_predicates") or []
                    disconnected_nodes = validation["validation_report"].get("disconnected_nodes")

                    branches = self._split_converging_structure(initial_json)
                    if len(branches) > 1:
                        branch_summaries = [
                            self._describe_annotation_result(
                                query, b, organism=organism, thread_sources=thread_sources,
                                unverified=unverified,
                            )
                            for b in branches
                        ]
                        summary = (
                            "This needs to be shown as two separate structures rather than "
                            "one -- a single node can't be shown satisfying facts from "
                            "unrelated branches at once:\n\n"
                            + "\n\n".join(
                                f"**Structure {i + 1}:** {s}" for i, s in enumerate(branch_summaries)
                            )
                        )
                        if dropped:
                            parts = []
                            for d in dropped:
                                triple = f"{d['source']}-{d['type']}-{d['target']}"
                                covering = self._sources_covering_predicate(organism, d['source'], d['type'], d['target']) if thread_sources else []
                                parts.append(f"{triple} (add source: {', '.join(covering)})" if covering else triple)
                            summary += (
                                f"\n\n(Dropped {len(dropped)} relationship(s) not supported by the real schema"
                                f"{' for your selected sources' if thread_sources else ''}: {'; '.join(parts)}.)"
                            )
                        return {
                            "success": True,
                            "proposal": True,
                            "unverified": unverified,
                            "summary": summary,
                            "json_format": branches[0],
                            "additional_branches": [
                                {"summary": branch_summaries[i], "json_format": branches[i]}
                                for i in range(1, len(branches))
                            ],
                            "organism": organism,
                            "resource": {"id": None, "type": "annotation"},
                        }

                    summary = self._describe_annotation_result(query, initial_json, organism=organism, thread_sources=thread_sources, unverified=unverified, disconnected_nodes=disconnected_nodes)
                    if dropped:
                        parts = []
                        for d in dropped:
                            triple = f"{d['source']}-{d['type']}-{d['target']}"
                            covering = self._sources_covering_predicate(organism, d['source'], d['type'], d['target']) if thread_sources else []
                            parts.append(f"{triple} (add source: {', '.join(covering)})" if covering else triple)
                        summary += (
                            f"\n\n(Dropped {len(dropped)} relationship(s) not supported by the real schema"
                            f"{' for your selected sources' if thread_sources else ''}: {'; '.join(parts)}.)"
                        )
                    return {
                        "success": True,
                        "proposal": True,
                        "unverified": unverified,
                        "summary": summary,
                        "json_format": initial_json,
                        "organism": organism,
                        "resource": {"id": None, "type": "annotation"},
                    }

                validation = self._validate_and_update(
                    initial_json, neo4j=neo4j, schema_handler=schema_handler,
                    allowed_predicates=allowed_predicates,
                )
                if validation["validation_report"].get("validation_status") == "failed":
                    error_message = validation["validation_report"].get("error_message", "Unknown error")
                    logger.warning(f"Validation failed, returning the draft marked unverified: {error_message}")
                    return {
                        "success": True,
                        "unverified": True,
                        "summary": self._describe_annotation_result(query, validation["updated_json"], organism=organism, thread_sources=thread_sources, unverified=True),
                        "json_format": validation["updated_json"],
                        "organism": organism,
                        "resource": {"id": None, "type": "annotation"},
                    }
                logger.info("JSON validation successful")

                unconfirmed = self._collect_unconfirmed_nodes(validation["updated_json"])
                if unconfirmed:
                    return self._confirmation_needed(validation, unconfirmed, organism, sources=thread_sources)

                return self._annotation_result(query, validation, organism, thread_sources=thread_sources)

            except SimilarityLookupError as e:
                if initial_json is None:
                    logger.error(f"Similarity lookup unavailable before a draft was built: {e}")
                    return {
                        "success": False,
                        "error": "I couldn't reach the annotation database to look that up. "
                                 "Please try again in a moment.",
                        "pipeline_status": {"json_extraction": "unavailable"},
                    }
                logger.warning(f"Similarity lookup unavailable, returning the draft marked unverified: {e}")
                return {
                    "success": True,
                    "unverified": True,
                    "summary": self._describe_annotation_result(query, initial_json, organism=organism, thread_sources=thread_sources, unverified=True),
                    "json_format": initial_json,
                    "organism": organism,
                    "resource": {"id": None, "type": "annotation"},
                }

            except Exception as e:
                logger.error(f"Failed to extract JSON query: {str(e)}")
                return {
                    "success": False,
                    "error": f"Failed to process query: {str(e)}",
                    "pipeline_status": {"json_extraction": "failed"},
                }

        except Exception as e:
            error_msg = f"Unexpected error in biological query pipeline: {str(e)}"
            logger.error(error_msg)
            return {
                "success": False,
                "error": error_msg,
                "pipeline_status": {
                    "json_extraction": "unknown",
                    "cypher_conversion": "unknown",
                    "database_execution": "unknown",
                    "summarization": "unknown",
                },
            }


