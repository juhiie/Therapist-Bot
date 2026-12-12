# Data and NLP workflow

| Component | Evidence |
| --- | --- |
| Data ingestion | data_process.py reads a CSV and serializes processed data |
| Normalization | data_clean.py lowercases text, removes nonalphabetic characters, tokenizes, tags parts of speech and lemmatizes |
| Vectorization | bow.py fits CountVectorizer on lemmatized context |
| Query representation | bow.py removes stop words and transforms normalized queries with the shared vocabulary |
| Similarity | cosine_similarity.py computes one minus cosine distance |
| Interface | TherapistBot.ipynb contains Tkinter interface code |

The lexical retrieval pipeline and classification experiments are separate. The corpus provenance, licensing and privacy status have not been established; no raw examples are reproduced here. This is a technical archive, not an operational health assistant.
