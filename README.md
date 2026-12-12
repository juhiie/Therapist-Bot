# Therapist-Bot | NLP and Information Retrieval Research

Academic prototype — University of Ottawa

## Overview
This repository explores natural language processing for retrieving relevant text and comparing text classification approaches. It contains two distinct experimental workflows: lexical retrieval and answer-upvote prediction. It is not a clinical service, medical advice tool or validated mental-health intervention.

## Research problem
Unstructured text is difficult to search consistently. The project investigates how text normalization, vector representations and similarity scoring can support information retrieval, and how alternative text features affect classification performance.

## Architecture
```mermaid
flowchart TD
 A[Archived text corpus] --> B[Text normalization]
 B --> C[Bag of words]
 D[Query text] --> E[Query normalization]
 E --> F[Shared vocabulary]
 C --> G[Cosine similarity]
 F --> G
 G --> H[Retrieval prototype]
 A --> I[Separate classification experiment]
 I --> J[TF-IDF features]
 I --> K[DistilBERT features]
 J --> L[Linear SVM]
 K --> L
 L --> M[Precision recall F1 comparison]
```

The classification experiment is separate from the retrieval interface; the diagram does not imply an integrated BERT-powered chatbot.

## Technical stack
Python, pandas, NumPy, NLTK, scikit-learn, PyTorch, Hugging Face Transformers, Jupyter and Tkinter.

## Documentation
- [Research objectives](documentation/research-objectives.md)
- [Data and NLP workflow](documentation/nlp-workflow.md)
- [Model evaluation](documentation/model-evaluation.md)
- [Repository audit and future work](documentation/limitations.md)

## Original artifacts
The TherapistBot directory contains the historical notebooks and Python modules. The literature review and report directory contains academic research artifacts, including an OWL ontology and competency-question document. Their full contents have not been independently reviewed for this documentation.

## Status
Historical academic work; not a production application. No notebooks were rerun for this documentation. No verified performance scores or clinical effectiveness claims are made. Do not use the prototype for personal health decisions. Review dataset permissions, privacy and provenance before reuse.
