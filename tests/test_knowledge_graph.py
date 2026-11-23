"""Knowledge graph: name canonicalisation (pure Python) and multi-hop queries (real Neo4j,
skipped when Neo4j is not running; touches only test nodes named 'zz...')."""

import pytest

from mediscribe import knowledge_graph as kg
from mediscribe.knowledge_graph import ExtractedGraph


@pytest.mark.parametrize("name,kind,expected", [
    ("Bactrim", "Drug", "sulfamethoxazole and trimethoprim"),
    ("trimethoprim-sulfamethoxazole", "Drug", "sulfamethoxazole and trimethoprim"),
    ("TMP-SMX", "Drug", "sulfamethoxazole and trimethoprim"),
    ("lisinopril 10 mg oral once daily", "Drug", "lisinopril"),
    ("NSAIDs", "DrugClass", "nsaid"),
    ("Angiotensin converting enzyme inhibitors", "DrugClass", "ace inhibitor"),
    ("SSRIs", "DrugClass", "ssri"),
    ("Angiotensin receptor blockers (ARBs)", "DrugClass", "arb"),
])
def test_canonical_names_merge_synonyms(name, kind, expected):
    assert kg.canonical(name, kind) == expected


def test_condition_matching_is_token_subset():
    assert kg.condition_matches("heart failure", "congestive heart failure")
    # entity resolution: the guideline's specific name still reaches the patient's record
    assert kg.condition_matches("heart failure with reduced ejection fraction", "congestive heart failure")
    assert kg.canonical("Heart Failure with Reduced Ejection Fraction", "Condition") == "heart failure"
    assert not kg.condition_matches("chronic kidney disease", "kidney transplant")


def test_curated_edges_link_specific_drugs_to_classes():
    edges = {(s, rel, t) for s, _, rel, t, _, _ in kg.curated_edges()}
    assert ("lisinopril", "BELONGS_TO", "ace inhibitor") in edges
    assert ("ibuprofen", "BELONGS_TO", "nsaid") in edges
    assert ("sulfamethoxazole and trimethoprim", "CONTAINS", "trimethoprim") in edges


def test_extraction_schema_is_accepted_by_gemini():
    assert "additionalProperties" not in str(ExtractedGraph.model_json_schema())


@pytest.fixture
def neo4j():
    try:
        kg.driver().verify_connectivity()
    except Exception:  # noqa: BLE001
        pytest.skip("Neo4j not running")
    kg.run("MATCH (n:Entity) WHERE n.name STARTS WITH 'zz' DETACH DELETE n")
    yield
    kg.run("MATCH (n:Entity) WHERE n.name STARTS WITH 'zz' DETACH DELETE n")


def test_multi_hop_interaction_and_contraindication(neo4j):
    # zzcombo contains zzpart; zzpart interacts with the class of zzmed; zzpart is contraindicated in zzcondition
    kg._merge_edge("zzcombo", "Drug", "CONTAINS", "zzpart", "Drug", "test")
    kg._merge_edge("zzpart", "Drug", "INTERACTS_WITH", "zzclass", "DrugClass", "test.md", "zzeffect")
    kg._merge_edge("zzmed", "Drug", "BELONGS_TO", "zzclass", "DrugClass", "test")
    kg._merge_edge("zzpart", "Drug", "CONTRAINDICATED_IN", "zzcondition", "Condition", "test.md", "avoid")

    result = kg.drug_safety("zzcombo", conditions=["severe zzcondition"], medications=["zzmed 10 mg daily"])
    kinds = {f["kind"] for f in result["findings"]}
    assert kinds == {"interaction", "contraindicated_in"}
    interaction = next(f for f in result["findings"] if f["kind"] == "interaction")
    assert interaction["path"] == "zzcombo -> zzpart -INTERACTS_WITH- zzclass -> zzmed"
    assert interaction["detail"] == "zzeffect"
    contraindication = next(f for f in result["findings"] if f["kind"] == "contraindicated_in")
    assert contraindication["path"] == "zzcombo -> zzpart -CONTRAINDICATED_IN-> zzcondition"
