# Model evaluation

The Therapist Model notebook contains three classification configurations for answer-upvote prediction:

| Configuration | Features | Classifier |
| --- | --- | --- |
| Baseline | TF-IDF word n-grams | Balanced LinearSVC |
| Transformer | Pretrained DistilBERT embeddings | Balanced LinearSVC |
| Combined | DistilBERT and TF-IDF feature union | LinearSVC |

The notebook includes training and validation prediction calls and comparison plots for precision, recall and F-score. These are classification metrics, not retrieval accuracy or clinical quality metrics. No numerical results are asserted because the experiments have not been independently rerun.

## Proposed future evaluation
Use a licensed, non-sensitive benchmark corpus and held-out relevance labels to evaluate retrieval precision at k, recall at k and ranking quality. Compare lexical and semantic approaches under the same split. Document data provenance and reproducibility.
