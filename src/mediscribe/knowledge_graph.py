"""GraphRAG: a medical knowledge graph in Neo4j, built by an LLM from the guideline documents.

Pipeline
1. Extract: the LLM reads each guideline file and returns entities (conditions, drugs, drug
   classes, symptoms, tests) and typed relations between them (structured output). Results are
   cached in knowledge/graph/extracted/*.json so the graph can be rebuilt without API calls.
2. Canonicalise: names are normalised ("NSAIDs" -> "nsaid", "Bactrim" -> "sulfamethoxazole and
   trimethoprim") so facts from different documents meet in the same nodes.
3. Load: nodes and relationships are MERGEd into Neo4j, each relationship keeping its source
   file. A small curated drug->class table and combination-drug ingredients are added, so a
   specific drug (lisinopril) connects to class-level guideline facts (ACE inhibitors ...).
4. Query: multi-hop Cypher finds facts no single document states, e.g.
   Bactrim -CONTAINS-> trimethoprim -INTERACTS_WITH- ace inhibitor <-BELONGS_TO- lisinopril.

Facts extracted by an LLM can be wrong, so graph findings only ever raise a CAUTION for the
physician, with the source and path; they never block a prescription on their own.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from mediscribe.config import ROOT_DIR, settings
from mediscribe.knowledge import GUIDELINE_DIR
from mediscribe.tools.drugs import ALLERGY_ALIASES, ALLERGY_CLASSES, BRAND_TO_GENERIC, CLASS_TERMS, components

EXTRACT_DIR = ROOT_DIR / "knowledge" / "graph" / "extracted"

EntityKind = Literal["Condition", "Drug", "DrugClass", "Symptom", "Test"]
RelationKind = Literal["FIRST_LINE_FOR", "ALTERNATIVE_FOR", "CONTRAINDICATED_IN", "USE_CAUTION_IN",
                       "INTERACTS_WITH", "BELONGS_TO", "HAS_SYMPTOM", "RED_FLAG_FOR", "DIAGNOSED_BY",
                       "MONITORED_BY"]
STRUCTURAL = ("CONTAINS", "BELONGS_TO")  # edges walked to get from a drug to its classes/ingredients


# ---------------------------------------------------------------- LLM extraction (structured)

class Entity(BaseModel):
    name: str = Field(description="Canonical lowercase singular name, generic drug names, e.g. 'nsaid', 'heart failure'")
    kind: EntityKind


class Relation(BaseModel):
    source: str = Field(description="Entity name, exactly as in entities")
    relation: RelationKind
    target: str = Field(description="Entity name, exactly as in entities")
    detail: str = Field(default="", description="Short qualifier: dose, effect or condition, e.g. 'hyperkalemia'")


class ExtractedGraph(BaseModel):
    entities: list[Entity]
    relations: list[Relation]


EXTRACT_PROMPT = """You build a medical knowledge graph from a clinical guideline summary.
Extract only facts stated in the text. Use these relation meanings:
- FIRST_LINE_FOR / ALTERNATIVE_FOR: Drug or DrugClass -> Condition it treats (detail: dose/duration)
- CONTRAINDICATED_IN: Drug or DrugClass -> Condition (or patient state) where it must not be used
- USE_CAUTION_IN: Drug or DrugClass -> Condition where it needs caution, monitoring or dose change
- INTERACTS_WITH: Drug or DrugClass -> Drug or DrugClass (detail: the effect, e.g. 'hyperkalemia')
- BELONGS_TO: Drug -> DrugClass
- HAS_SYMPTOM: Condition -> Symptom;  RED_FLAG_FOR: Symptom -> Condition it signals
- DIAGNOSED_BY: Condition -> Test;  MONITORED_BY: Drug or DrugClass -> Test
Naming: lowercase, singular. Prefer these class names: nsaid, ace inhibitor, arb, beta-blocker,
loop diuretic, thiazide diuretic, potassium-sparing diuretic, ssri, sulfonamide, penicillin,
cephalosporin, fluoroquinolone, opioid, doac, sglt2 inhibitor, glp-1 receptor agonist,
sulfonylurea, proton pump inhibitor, inhaled corticosteroid. Use generic drug names.
Every relation's source and target must appear in entities."""

CLASS_SYNONYMS = {
    "nonsteroidal anti-inflammatory drug": "nsaid", "non-steroidal anti-inflammatory drug": "nsaid",
    "angiotensin converting enzyme inhibitor": "ace inhibitor", "angiotensin-converting enzyme inhibitor": "ace inhibitor",
    "acei": "ace inhibitor", "angiotensin receptor blocker": "arb", "angiotensin ii receptor blocker": "arb",
    "selective serotonin reuptake inhibitor": "ssri", "sulfonamide antibiotic": "sulfonamide", "sulfa": "sulfonamide",
    "direct oral anticoagulant": "doac", "ppi": "proton pump inhibitor", "beta blocker": "beta-blocker",
    "ics": "inhaled corticosteroid",
}
# Entity resolution for conditions: different documents (and patient records) name the same
# condition differently. Mapping to one node lets facts meet. Some specificity is lost
# (HFrEF -> heart failure); acceptable because graph findings are cautions, not blocks.
CONDITION_SYNONYMS = {
    "heart failure with reduced ejection fraction": "heart failure", "hfref": "heart failure",
    "congestive heart failure": "heart failure", "chf": "heart failure",
    "type 2 diabetes mellitus": "type 2 diabetes", "diabetes mellitus type 2": "type 2 diabetes",
    "ckd": "chronic kidney disease", "copd": "chronic obstructive pulmonary disease",
    "high blood pressure": "hypertension", "essential hypertension": "hypertension",
    "uti": "urinary tract infection",
}
DRUG_SYNONYMS = {
    "tmp-smx": "sulfamethoxazole and trimethoprim", "tmp/smx": "sulfamethoxazole and trimethoprim",
    "smx-tmp": "sulfamethoxazole and trimethoprim", "co-trimoxazole": "sulfamethoxazole and trimethoprim",
    "cotrimoxazole": "sulfamethoxazole and trimethoprim", "asa": "aspirin",
}


def extract_guideline(path: Path, refresh: bool = False) -> ExtractedGraph:
    """LLM extraction for one guideline file, cached as JSON next to the graph."""
    from mediscribe.llm import generate_structured

    cache = EXTRACT_DIR / f"{path.stem}.json"
    if cache.exists() and not refresh:
        return ExtractedGraph.model_validate_json(cache.read_text(encoding="utf-8"))
    graph = generate_structured(path.read_text(encoding="utf-8"), ExtractedGraph, system=EXTRACT_PROMPT)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(graph.model_dump_json(indent=2), encoding="utf-8")
    return graph


# ---------------------------------------------------------------- canonical names

def canonical(name: str, kind: str = "") -> str:
    text = re.sub(r"\(.*?\)", "", name.lower()).strip(" .")
    text = re.sub(r"\s+", " ", text)
    if text in DRUG_SYNONYMS:
        return DRUG_SYNONYMS[text]
    if kind == "Drug" or text in BRAND_TO_GENERIC:
        parts = components(text)  # brand -> generic, combination parts
        return " and ".join(sorted(parts)) if parts else text
    if kind == "DrugClass":
        text = re.sub(r"s$", "", text) if not text.endswith(("ss", "us")) else text
        return CLASS_SYNONYMS.get(text, text)
    if kind == "Condition" or text in CONDITION_SYNONYMS:
        return CONDITION_SYNONYMS.get(text, text)
    return text


def curated_edges() -> list[tuple[str, str, str, str, str, str]]:
    """(source, source_kind, relation, target, target_kind, provenance) from the drug tables
    already used by the safety tools: drug classes and combination ingredients."""
    edges = []
    for cls, drugs in ALLERGY_CLASSES.items():
        for d in drugs:
            edges.append((canonical(d, "Drug"), "Drug", "BELONGS_TO", cls, "DrugClass", "drug class table"))
    for drug, terms in CLASS_TERMS.items():
        cls = canonical(terms[0], "DrugClass")
        edges.append((drug, "Drug", "BELONGS_TO", cls, "DrugClass", "drug class table"))
    for brand in BRAND_TO_GENERIC:
        combo = canonical(brand, "Drug")
        for part in combo.split(" and "):
            if " and " in combo:
                edges.append((combo, "Drug", "CONTAINS", part, "Drug", "drug class table"))
    edges.append(("sulfamethoxazole", "Drug", "BELONGS_TO", "sulfonamide", "DrugClass", "drug class table"))
    return edges


# ---------------------------------------------------------------- Neo4j

_driver = None
_lock = threading.Lock()


def driver():
    global _driver
    with _lock:
        if _driver is None:
            from neo4j import GraphDatabase

            # notifications off: Neo4j warns when a query names a relationship type that no data
            # uses yet (e.g. USE_CAUTION_IN before the graph is built), which is expected here
            # short timeouts: if Neo4j is down or restarting, fail in seconds instead of
            # waiting the driver's default 60 s+ for a connection (which looked like a hang)
            _driver = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password),
                                           notifications_min_severity="OFF", connection_timeout=5,
                                           connection_acquisition_timeout=10, max_transaction_retry_time=5)
        return _driver


def run(query: str, **params) -> list[dict]:
    with driver().session() as session:
        return [r.data() for r in session.run(query, **params)]


def _merge_edge(source: str, s_kind: str, relation: str, target: str, t_kind: str, provenance: str, detail: str = ""):
    # Labels and relationship types cannot be query parameters in Cypher; they come from the
    # whitelisted Literal types above, never from free text, so formatting them in is safe.
    run(f"MERGE (a:Entity {{name:$s}}) SET a:{s_kind}, a.kind=$sk "
        f"MERGE (b:Entity {{name:$t}}) SET b:{t_kind}, b.kind=$tk "
        f"MERGE (a)-[r:{relation} {{source:$p}}]->(b) SET r.detail=$d",
        s=source, sk=s_kind, t=target, tk=t_kind, p=provenance, d=detail)


def load_graph(extracted: dict[str, ExtractedGraph], reset: bool = True) -> dict:
    if reset:
        run("MATCH (n:Entity) DETACH DELETE n")
    run("CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (n:Entity) REQUIRE n.name IS UNIQUE")
    count = 0
    for stem, graph in extracted.items():
        kinds = {e.name: e.kind for e in graph.entities}
        for rel in graph.relations:
            s_kind, t_kind = kinds.get(rel.source), kinds.get(rel.target)
            if not s_kind or not t_kind:  # relation to an undeclared entity: skip, don't guess
                continue
            _merge_edge(canonical(rel.source, s_kind), s_kind, rel.relation,
                        canonical(rel.target, t_kind), t_kind, f"{stem}.md", rel.detail)
            count += 1
    for edge in curated_edges():
        _merge_edge(*edge)
        count += 1
    stats = run("MATCH (n:Entity) WITH count(n) AS nodes MATCH ()-[r]->() RETURN nodes, count(r) AS relationships")
    return {"loaded_relations": count, **(stats[0] if stats else {})}


def load_patient(patient: dict) -> None:
    """Put one patient into the graph (for exploring in the Neo4j browser)."""
    pid = str(patient["id"])
    run("MERGE (p:Patient {id:$id}) SET p.name=$name", id=pid, name=patient.get("name", ""))
    for cond in patient.get("conditions", []):
        run("MATCH (p:Patient {id:$id}) MERGE (c:Entity {name:$c}) ON CREATE SET c:Condition, c.kind='Condition' "
            "MERGE (p)-[:HAS_CONDITION]->(c)", id=pid, c=canonical(cond))
    for med in patient.get("medications", []):
        run("MATCH (p:Patient {id:$id}) MERGE (d:Entity {name:$d}) ON CREATE SET d:Drug, d.kind='Drug' "
            "MERGE (p)-[:TAKES]->(d)", id=pid, d=canonical(med, "Drug"))
    for allergy in patient.get("allergies", []):
        for word, cls in ALLERGY_ALIASES.items():
            if word in allergy.lower():
                run("MATCH (p:Patient {id:$id}) MERGE (c:Entity {name:$c}) ON CREATE SET c:DrugClass, c.kind='DrugClass' "
                    "MERGE (p)-[:ALLERGIC_TO]->(c)", id=pid, c=cls)
                break


# ---------------------------------------------------------------- GraphRAG queries

_STOP = {"of", "the", "and", "with", "in", "a", "an", "to", "acute", "chronic", "severe"}


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP}


def condition_matches(graph_condition: str, patient_condition: str) -> bool:
    """'heart failure' matches 'congestive heart failure'; all graph tokens must be present
    (after both names are resolved through CONDITION_SYNONYMS)."""
    g = _tokens(canonical(graph_condition, "Condition"))
    p = _tokens(patient_condition) | _tokens(canonical(patient_condition, "Condition"))
    return bool(g) and g <= p


def _path_text(names: list[str]) -> str:
    return " -> ".join(names)


def drug_safety(drug: str, conditions: list[str], medications: list[str]) -> dict:
    """Multi-hop checks of a drug against the patient's conditions and current medications."""
    name = canonical(drug, "Drug")
    if not run("MATCH (d:Entity {name:$n}) RETURN d.name AS n", n=name):
        return {"drug": name, "in_graph": False, "findings": []}
    hops = "|".join(STRUCTURAL)
    findings = []

    # p = only the walk from the drug to its ingredient/class; the contraindication hop is matched
    # separately, so the path text does not repeat nodes
    rows = run(f"MATCH p=(d:Entity {{name:$n}})-[:{hops}*0..2]->(x) MATCH (x)-[r:CONTRAINDICATED_IN|USE_CAUTION_IN]->(c:Entity) "
               "RETURN [n IN nodes(p) | n.name] AS path, type(r) AS rel, r.detail AS detail, r.source AS source, c.name AS condition",
               n=name)
    for row in rows:
        hit = next((pc for pc in conditions if condition_matches(row["condition"], pc)), None)
        if hit:
            findings.append({"kind": row["rel"].lower(), "patient_fact": f"has {hit}",
                             "path": _path_text(row["path"]) + f" -{row['rel']}-> {row['condition']}",
                             "detail": row["detail"] or "", "source": row["source"]})

    meds = [canonical(m, "Drug") for m in medications]
    rows = run(f"MATCH p1=(d:Entity {{name:$n}})-[:{hops}*0..2]->(x) MATCH (x)-[r:INTERACTS_WITH]-(y) "
               f"MATCH p2=(m:Entity)-[:{hops}*0..2]->(y) WHERE m.name IN $meds "
               "RETURN [n IN nodes(p1) | n.name] AS a, r.detail AS detail, r.source AS source, "
               "[n IN reverse(nodes(p2)) | n.name] AS b, m.name AS med", n=name, meds=meds)
    seen = set()
    for row in rows:
        key = (row["med"], row["detail"])
        if key in seen:
            continue
        seen.add(key)
        findings.append({"kind": "interaction", "patient_fact": f"takes {row['med']}",
                         "path": f"{_path_text(row['a'])} -INTERACTS_WITH- {_path_text(row['b'])}",
                         "detail": row["detail"] or "", "source": row["source"]})
    return {"drug": name, "in_graph": True, "findings": findings}


def condition_overview(condition: str) -> dict:
    """Neighbourhood of a condition: treatments, red flags, tests, with sources."""
    rows = run("MATCH (c:Entity) WHERE c.name CONTAINS $c "
               "OPTIONAL MATCH (c)<-[r1:FIRST_LINE_FOR|ALTERNATIVE_FOR]-(t) "
               "OPTIONAL MATCH (c)<-[:RED_FLAG_FOR]-(f) "
               "OPTIONAL MATCH (c)-[:DIAGNOSED_BY]->(x) "
               "RETURN c.name AS condition, collect(DISTINCT {drug:t.name, line:type(r1), detail:r1.detail, source:r1.source}) AS treatments, "
               "collect(DISTINCT f.name) AS red_flags, collect(DISTINCT x.name) AS tests",
               c=canonical(condition))
    for row in rows:
        row["treatments"] = [t for t in row["treatments"] if t["drug"]]
    return {"query": condition, "matches": rows}


def facts_about(names: list[str], limit: int = 40) -> list[dict]:
    """All relations touching the named entities (for graph-grounded Q&A)."""
    return run("MATCH (a:Entity)-[r]-(b:Entity) WHERE a.name IN $names AND type(r) <> 'CONTAINS' "
               "RETURN DISTINCT a.name AS a, type(r) AS rel, b.name AS b, r.detail AS detail, r.source AS source, "
               "startNode(r) = a AS outgoing LIMIT $limit", names=names, limit=limit)


def expand_structural(names: list[str]) -> list[str]:
    """Add each entity's ingredients and classes (one CONTAINS/BELONGS_TO hop), so questions about
    a specific drug also reach facts stated about its class (lisinopril -> ace inhibitor)."""
    rows = run("MATCH (a:Entity)-[:CONTAINS|BELONGS_TO]->(b:Entity) WHERE a.name IN $names RETURN DISTINCT b.name AS n",
               names=names)
    return sorted(set(names) | {r["n"] for r in rows})


def entity_names() -> list[str]:
    return [r["n"] for r in run("MATCH (e:Entity) RETURN e.name AS n")]


def guideline_files() -> list[Path]:
    return sorted(GUIDELINE_DIR.glob("*.md"))


def save_extraction_summary(extracted: dict[str, ExtractedGraph]) -> Path:
    out = EXTRACT_DIR.parent / "summary.json"
    out.write_text(json.dumps({k: {"entities": len(v.entities), "relations": len(v.relations)}
                               for k, v in extracted.items()}, indent=2), encoding="utf-8")
    return out
