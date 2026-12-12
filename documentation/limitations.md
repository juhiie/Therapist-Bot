# Repository audit and future work

## Observed limitations
- Historical notebooks contain machine-specific paths.
- Preprocessing paths and archived directory names need reconciliation.
- CountVectorizer uses an older feature-name API.
- utils_test.py contains syntax errors and incomplete test code; passing unit tests cannot be claimed.
- No verified dependency lockfile or fresh execution results.
- Ontology and archived report contents have not been fully inspected.
- Dataset permissions and potential personal information require review.

## Proposed improvements
For a future general-purpose information retrieval portfolio, use a licensed non-sensitive corpus, relative paths, pinned dependencies, clean test fixtures, automated tests and reproducible evaluation. Keep clinical use outside scope.

Original artifacts are preserved. Documentation describes the historical code, not a new implementation.
