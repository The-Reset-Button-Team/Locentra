# Literature matrix — verified bibliographic tracker

This matrix is based on the supplied blueprint and a verification pass against publisher/author pages and paper abstracts. **Abstracts and bibliographic metadata were checked; this is not a claim that every full paper has been read critically.** Read and annotate the full papers before submitting a literature review.

## Core ten works (2022 onward)

| Work | Year / venue | Main finding relevant to this project | Project use |
|---|---|---|---|
| Neelakantan et al., *Text and Code Embeddings by Contrastive Pre-Training* | 2022, arXiv:2201.10005 | Contrastive pretraining on large unsupervised data can produce useful single-vector text/code representations and semantic-search performance. | Background for dense embeddings; not a model trained by this project. |
| Wang et al., *Text Embeddings by Weakly-Supervised Contrastive Pre-training (E5)* | 2022, arXiv:2212.03533 | E5 learns general-purpose text embeddings from weakly supervised text pairs and evaluates across BEIR/MTEB. | Primary local embedding baseline; use E5 query/passage prefixes. |
| Izacard et al., *Unsupervised Dense Information Retrieval with Contrastive Learning (Contriever)* | 2022, TMLR | Unsupervised contrastive learning can yield dense retrieval performance across diverse retrieval settings, including BEIR. | Alternative dense retrieval baseline / literature comparison. |
| Santhanam et al., *ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction* | 2022, NAACL | Multi-vector late interaction improves fine-grained matching; residual compression reduces the storage burden. | Explain why single-vector E5 is the MVP choice and identify ColBERT-style retrieval as future work. |
| Ni et al., *Sentence-T5: Scalable Sentence Encoders from Pre-trained Text-to-Text Models* | 2022, Findings of ACL | Explores sentence embeddings from T5 encoders and scaling behavior. | Candidate alternative sentence-embedding model. |
| Kusupati et al., *Matryoshka Representation Learning* | 2022, NeurIPS | Trains representations usable at multiple dimensions, enabling accuracy/resource trade-offs. | Motivation for dimension experiments; note that arbitrary truncation of E5 is not proof of Matryoshka training. |
| Formal et al., *From Distillation to Hard Negative Sampling: Making Sparse Neural IR Models More Effective* (SPLADE++ line) | 2022, SIGIR | Sparse neural retrieval benefits from distillation, hard-negative mining and improved pretraining; effectiveness/efficiency trade-offs matter. | Sparse retrieval alternative / future comparison; current implementation uses BM25, not SPLADE. |
| Gao et al., *Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE)* | 2023, ACL | Generates a hypothetical document, embeds it, and retrieves real corpus documents; generated text can hallucinate and must be grounded in corpus results. | Optional local HyDE ablation, not core retrieval. |
| Su et al., *One Embedder, Any Task: Instruction-Finetuned Text Embeddings (INSTRUCTOR)* | 2023, Findings of ACL | Embeddings conditioned on task instructions can adapt to diverse downstream tasks. | Candidate alternative embedding model; optional comparison. |
| Wang et al., *Improving Text Embeddings with Large Language Models* | 2024, ACL | Uses synthetic task data and contrastive fine-tuning to improve embedding models across retrieval/embedding benchmarks. | Recent embedding literature and candidate alternative model family. |

## Evaluation background

| Work | Year | Why it matters |
|---|---:|---|
| Thakur et al., *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models* | 2021 | Benchmark methodology and evidence that BM25 remains a strong baseline while neural reranking/late interaction can trade quality for compute. This is background, not part of a strict 2022+ ten-paper requirement. |

## Bibliographic links

1. Neelakantan et al. (2022): https://arxiv.org/abs/2201.10005
2. Wang et al., E5 (2022): https://arxiv.org/abs/2212.03533
3. Izacard et al., Contriever (TMLR 2022): https://openreview.net/forum?id=jKN1pXi7b0
4. Santhanam et al., ColBERTv2 (2022): https://aclanthology.org/2022.naacl-main.272/
5. Ni et al., Sentence-T5 (2022): https://aclanthology.org/2022.findings-acl.146/
6. Kusupati et al., Matryoshka (2022): https://proceedings.neurips.cc/paper_files/paper/2022/hash/c32319f4868da7613d78af9993100e42-Abstract-Conference.html
7. Formal et al., SPLADE++ (2022): https://doi.org/10.1145/3477495.3531857
8. Gao et al., HyDE (2023): https://aclanthology.org/2023.acl-long.99/
9. Su et al., INSTRUCTOR (2023): https://aclanthology.org/2023.findings-acl.71/
10. Wang et al. (2024): https://aclanthology.org/2024.acl-long.642/
11. Thakur et al., BEIR (2021): https://arxiv.org/abs/2104.08663

## Required reading actions before submission

- Read the full text of the ten core works, not only abstracts.
- Record the problem, method, dataset, metrics, limitations and how each informs a specific design choice.
- Check the university's publication-year requirement and citation style.
- Verify current model names, versions and licenses before including them in the system description.
- Do not claim a research gap merely because a paper does not mention offline personal documents; frame the gap around the distinct corpus, privacy and local-resource constraints, then verify it against related work.
