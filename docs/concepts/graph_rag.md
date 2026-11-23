# GraphRAG: a medical knowledge graph in Neo4j

Vector RAG finds passages that *look like* the question. It struggles when the answer needs facts
from different documents joined together. A **knowledge graph** stores facts as
`(entity) -[RELATION]-> (entity)` and can follow chains of them (multi-hop reasoning).

## Example the graph can answer and vector search cannot

Martha takes **lisinopril** and the doctor prescribes **Bactrim**.

```
sulfamethoxazole and trimethoprim -CONTAINS-> trimethoprim -INTERACTS_WITH (hyperkalemia)- ace inhibitor <-BELONGS_TO- lisinopril
          (drug class table)                         (hypertension.md guideline)                 (drug class table)
```

No document mentions "lisinopril" and "Bactrim" together; the graph connects them through ingredient and
class nodes. Likewise `ibuprofen -BELONGS_TO-> nsaid -CONTRAINDICATED_IN-> heart failure` matches
Martha's "congestive heart failure", a patient-specific warning an FDA label search would not produce.

## How the graph is built (`src/mediscribe/knowledge_graph.py`)

1. **LLM extraction (structured output).** Each guideline file is sent to the LLM with a fixed schema:
   entity kinds `Condition, Drug, DrugClass, Symptom, Test` and relation types `FIRST_LINE_FOR,
   ALTERNATIVE_FOR, CONTRAINDICATED_IN, USE_CAUTION_IN, INTERACTS_WITH, BELONGS_TO, HAS_SYMPTOM,
   RED_FLAG_FOR, DIAGNOSED_BY, MONITORED_BY`. Results are cached in `knowledge/graph/extracted/` (committed),
   so the graph can be rebuilt without API calls.
2. **Canonicalisation.** "NSAIDs", "nonsteroidal anti-inflammatory drugs" → `nsaid`; "Bactrim",
   "TMP-SMX", "trimethoprim-sulfamethoxazole" → `sulfamethoxazole and trimethoprim`. Without this, facts from
   different documents would land on different nodes and never connect.
3. **Curated edges.** The drug-class table already used by the allergy checker adds `lisinopril BELONGS_TO ace
   inhibitor`, `ibuprofen BELONGS_TO nsaid`, and combination ingredients (`CONTAINS`). This bridges specific
   drugs to the class-level statements guidelines make.
4. **Provenance.** Every relationship stores its source file, so every finding can be traced and cited.
5. **Patient overlay.** `load_patient` adds `(:Patient)-[:TAKES|HAS_CONDITION|ALLERGIC_TO]->` for exploration
   in the Neo4j browser.

## How it is used

| Where | Query |
|---|---|
| Pharmacist node (`graph_drug_safety` MCP tool) | drug → `CONTAINS/BELONGS_TO*0..2` → `CONTRAINDICATED_IN/USE_CAUTION_IN` → patient's conditions; and drug → ... `INTERACTS_WITH` ... ← patient's medications |
| `scripts/ask_graph.py` | entities in the question (+ patient's) → all facts touching them → LLM answers citing fact numbers |
| `graph_condition_overview` MCP tool | treatments, red flags and tests linked to a condition |

## Safety rule: extracted knowledge warns, it does not block

LLM-extracted facts can be wrong or over-general. Graph findings therefore only raise a **CAUTION** with the
full path and source; the physician judges. Hard blocks come only from the deterministic allergy table.

## Results and lessons from the first build

14 guidelines → 192 nodes, 231 relationships (Gemini extraction, cached). Safety checks against Martha
Collins (heart failure, hypertension, depression; lisinopril, furosemide, sertraline):

| Drug | Graph findings | Path |
|---|---|---|
| Bactrim | interaction: raises potassium | `sulfamethoxazole and trimethoprim -> trimethoprim -INTERACTS_WITH- ace inhibitor -> lisinopril` |
| Ibuprofen | contraindicated / caution in heart failure; interaction with ACE inhibitor (kidney, BP); bleeding risk with SSRI | `ibuprofen -> nsaid -CONTRAINDICATED_IN-> heart failure`, `... -INTERACTS_WITH- ssri -> sertraline` |
| Nitrofurantoin | none | (the suggested alternative is clean) |

**Entity resolution.** The heart failure guideline was extracted as "heart failure with reduced ejection
fraction", so its "avoid NSAIDs" fact did not match the patient's "congestive heart failure"; the finding
came from other guidelines instead. `CONDITION_SYNONYMS` now resolves both to `heart failure`.

**Extraction errors observed** (why graph findings never block):
- `loop diuretic FIRST_LINE_FOR heart failure`: wrong; the guideline says loop diuretics relieve congestion
  but do not improve survival.
- `nitrofurantoin USE_CAUTION_IN acute uncomplicated cystitis`: muddled; the caution is about renal impairment.

**Multi-hop Q&A.** Facts about classes (`nsaid INTERACTS_WITH ace inhibitor`) were missed when only facts
directly attached to the named drugs were retrieved. `expand_structural` now adds one `CONTAINS/BELONGS_TO`
hop before collecting facts.

## Vector RAG vs GraphRAG

| | Vector RAG (ChromaDB) | GraphRAG (Neo4j) |
|---|---|---|
| Unit of knowledge | text passage | typed fact (triple) |
| Good at | "what does the guideline say about X" | "how is X connected to Y", multi-hop |
| Weakness | cannot join facts across documents | extraction errors, needs canonical names |
| In MediScribe | diagnosis citations, alternatives | patient-specific contraindications and interactions |

## Commands

```
python scripts/build_knowledge_graph.py                    # extract (cached), load, demo queries
python scripts/ask_graph.py "Is ibuprofen safe for this patient?" --encounter D2N001
```
