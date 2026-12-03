# Relevance annotation guide

Do not use synthetic sample documents as evidence for research claims.

## Preferred annotation unit
For chunking comparisons, annotate source pages using keys of the form:
`filename.pdf::page:12`

For the final retrieval evaluation, annotate passage/chunk IDs exported by:
`python -m app.cli export-chunks`

## Grading
- 0: not relevant
- 1: tangentially relevant
- 2: relevant
- 3: highly relevant

## Protocol
1. Write queries before examining system rankings where possible.
2. Have two annotators independently judge a subset.
3. Resolve disagreements and record the adjudication rule.
4. Include queries covering semantic paraphrases, exact identifiers, acronyms, equations/numbers, and OCR-derived content.
5. Keep a held-out test query set; do not tune system parameters on the test set.
6. Store corpus version, file hashes, model revision, chunk strategy, dimensions and runtime hardware.
7. Report macro-averaged Recall@10, Precision@10, MRR and nDCG@10 with query-level confidence intervals.
8. Do not interpret unlabeled latency benchmarks as retrieval-quality evidence.
