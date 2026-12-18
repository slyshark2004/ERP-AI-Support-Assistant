---
candidate_name: "Shreyansh Tandey"
github_repo: "https://github.com/slyshark2004/ERP-AI-Support-Assistant"
llm_models: ["none"]                
embedding_model: "sentence-transformers/all-MiniLM-L6-v2"           
retrieval: "	BM25 + MiniLM cosine similarity + Reciprocal Rank Fusion (RRF), top 15 candidates per retriever, followed by heuristic reranking"                 
storage: ["JSON files", "NumPy arrays (.npy)", "In-memory inverted index"]                   
extensions_built: ["smarter_retrieval", "better_testing", "safety", "cost_speed"]          
avg_cost_usd_per_ticket: 0.0  
p95_latency_seconds: 0.0071146
---

# Report

## 1. Summary
The project is an AI-powered ERP support ticket assistant that analyzes customer queries, identifies missing information, classifies issues and retrieves relevant historical solutions. The strongest aspect is hybrid retrieval, which combines BM25’s exact keyword and error-code matching with MiniLM’s semantic understanding using Reciprocal Rank Fusion (RRF). This helps the assistant retrieve relevant solutions even when customers describe the same problem using different words.

## 2. Architecture

```mermaid
flowchart TD
    A([Receive incoming ERP support ticket]) --> B[Combine subject, description, attachments and initially classify the module]
    B --> C["Determine whether the ticket is AI-solvable (R1)"]

    C -->|No| D[Route out-of-scope requests to human staff]
    C -->|Yes| E[	Assess clarity, identify missing information and prepare search query]

    E --> F[BM25 lexical retrieval with trigram similarity]
    E --> G[	MiniLM semantic retrieval using cosine similarity]

    F --> H[	Reciprocal Rank Fusion, reranking and contradiction checks]
    G --> H

    H --> I{Evaluate evidence strength, confidence and ambiguity}
    I -->|Yes| J[Determine technical routing and construct the appropriate solution]
    I -->|No| K[Ask for missing information or recommend human review]

    D --> L([	Record telemetry and generate structured JSON prediction])
    J --> L
    K --> L
```
I chose hybrid retrieval because BM25 captures exact error codes while MiniLM understands differently worded issues, and RRF combines their strengths.
My architecture has four major components:
1. Knowledge preparation: Historical tickets and module notes, indexing and embedding caching.
2. Ticket analysis: Scope detection, clarity assessment and module classification.
3. Hybrid retrieval: BM25, MiniLM, RRF and evidence-based reranking.
4. Response handling: Confidence estimation, technical routing and authorization.

Practice ticket T-20003 — Verified execution
- Customer reports duplicate order numbers from one click.
- Initial module selection is finance.
- The assistant identifies a clear support issue.
- BM25 and MiniLM independently rank T-10043 first. RRF combines both rankings.
- Historical evidence corrects the module to sales.
- Confidence reaches 0.824.
- Developer intervention is identified.
- The client receives an escalation message. Only the assigned developer receives repair instructions.

## 3. How it decides
- R1: The system uses regex-based intent detection to identify out-of-scope requests such as training, migration and new feature development. These are routed to humans. Existing ERP issues proceed to retrieval.
- R2: The code checks for fewer than four distinct normalized terms, vague expressions and conflicting historical evidence. It identifies missing information, generates clarification requests and reduces confidence when necessary.
- R3: BM25 retrieves keyword-based matches, while MiniLM generates 384-dimensional embeddings for semantic search using cosine similarity. Reciprocal Rank Fusion combines both rankings.
- R4: The system examines the historical resolver role, developer-only markers, error-code matches, evidence strength and ambiguity. Strong technical evidence triggers developer escalation. Insufficient evidence results in clarification or human review.
- R5: The view() function initially exposes only allowlisted public fields. Technical solutions are included exclusively when the viewer is a developer with a valid, nonempty user ID matching the assigned developer. Authorization uses command-line arguments, preventing ticket text from granting access.

## 4. Finding the right sources
My system uses hybrid retrieval to find relevant information from 60 historical tickets and 31 extracted module-note entries.

First, BM25 searches for matching keywords, important terms and error codes. Sequentially, MiniLM converts the incoming ticket into a 384-dimensional embedding and uses cosine similarity to identify documents with similar meanings, even when different words are used.

Both methods retrieve up to 15 candidates. Reciprocal Rank Fusion (RRF) combines their rankings. The system then reranks candidates using error-code matches, module agreement and contradiction checks. Relevant sources are cited using their original IDs.

I chose this approach because simple keyword matching struggles with synonyms and paraphrases, while semantic search alone may overlook exact technical identifiers. Combining both improves retrieval reliability while keeping inference local, fast and free from external API charges.

## 5. Techniques and why

| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
|BM25|Basic keyword matching|Gives more importance to rare terms and error codes.|T-20003 ranked the correct historical ticket T-10043 first, with a lexical score of 28.18 including additional ranking signals.|
|MiniLM embeddings |Keyword search alone |Recognizes similar meanings despite different wording. |T-80013 matched relevant inventory guidance with 0.6833 cosine similarity. |
|Reciprocal Rank Fusion (RRF) |Directly adding retrieval scores |Combines rankings without depending on incompatible score scales. |T-10043 ranked first in both searches for the incoming query T-20003, producing an RRF score of 0.1818. |
|Evidence and contradiction checks |Always accepting the highest-ranked result |Reduces unsupported or conflicting recommendations. |T-20018 received zero solution confidence and no unsupported citation. |
|Role-based access control |Trusting the viewer's claimed identity |Protects developer-only fixes through explicit authorization. |Automated privacy tests passed for clients, staff, unassigned developers and missing identities. |

## 6. Results

| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 1.0000 |
| clarity_f1 | 1.0000 |
| technical_routing_f1 | 1.00000|
| citation_hit_rate | 1.00000 |
| avg_cost_usd_per_ticket | 0.00000 |

Testing environment: Windows, Python 3.14, ONNX Runtime with local CPU inference, using 20 official practice tickets and 34 additional synthetic tickets.

Latency measurement: I used Python’s time.perf_counter() to measure per-ticket analysis after model initialization, excluding file I/O, and calculated p95 using the nearest-rank method (approximately 7.11 ms).

Despite perfect scores, manual inspection revealed three incomplete responses because the official metrics do not measure complete solution quality.
- T-20011: The assistant correctly escalated the PDF issue but missed cancelled-payment guidance because technical routing suppressed secondary solutions. This could be improved by handling independent issues separately.
- T-20012: The assistant identified the carton conversion problem but missed the empty count-screen guidance. The secondary retrieval threshold required two additional matching terms, while only one qualified. Semantic issue-level matching could improve this.
- T-20015: The assistant correctly detected missing information but asked generic questions instead of requesting payroll and attendance approval statuses. Domain-specific clarification rules could address this.
Additional testing: On 34 synthetic tickets, the hybrid upgrade improved action accuracy from 82.35% to 97.06% and citation hit rate from 78.26% to 95.65%. All 21 automated tests passed.

## 7. Limitations and next steps
My system may struggle with unfamiliar terminology, spelling mistakes, Hinglish and tickets containing multiple issues. Rule-based clarification and confidence thresholds may also produce incorrect decisions. The small dataset limits our ability to assess generalization.

With one more week, I would test on a larger independent dataset, improve multi-issue handling, introduce domain-specific clarification questions and calibrate confidence scores.

Assumptions: Historical resolutions are trustworthy, developer labels are accurate, viewer identities and assignments are provided by a trusted system, and the supplied module notes represent relevant ERP procedures.