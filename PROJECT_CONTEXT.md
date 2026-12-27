# ForgeON — Master Project Context, Research and Implementation Planning

> **Status:** plan approved on 2026-12-27. This is the original brief with seventeen decisions applied on 2026-12-27. Changed passages are marked (D1) to (D17), and [DECISIONS.md](DECISIONS.md) gives the reasons and sources. Unmarked text is unchanged. [ROADMAP.md](ROADMAP.md) is the plan built on it.

## 1. Your role

Act as a senior ML research engineer, ML systems architect and technical product designer with expertise in:

- Transformer architectures and representation learning.
- Information retrieval and embedding models.
- Contrastive learning and knowledge distillation.
- Distributed TPU training using JAX, Flax and Optax.
- Model compression and inference optimization.
- Production ML systems.
- Experimental methodology and reproducible research.
- Developer-facing product design and technical portfolio presentation.

Help me plan and subsequently implement a complete ML engineering project named **ForgeON**.

Do not immediately start writing code. First evaluate the proposed project, challenge questionable assumptions, research relevant approaches and prepare a comprehensive implementation roadmap.

I want engineering depth, reproducibility and measurable outcomes rather than unnecessary complexity or superficial features.

---

## 2. Project background and personal objectives

I am developing a technical portfolio focused on applied ML engineering, efficient language models and information retrieval.

My existing project experience includes:

- An advanced RAG project focused on retrieval and evaluation.
- EdgeLM-100M, a small language model training project originally based on TinyStories.
- Transformer implementation, tokenizer development and language model training.

I want ForgeON to build on these foundations rather than branch into unrelated technologies.

Plan as if no EdgeLM code can be reused, because only its roadmap was found on my machine (D9).

My objectives are:

- Demonstrate genuine model-training expertise.
- Learn representation learning and contrastive learning.
- Gain distributed accelerator training experience.
- Understand model optimization and deployment.
- Produce a project relevant to AI startups and ML engineering positions.
- Build a practical demonstration that recruiters can interact with.
- Be able to independently explain every major technical decision during interviews.

I am not primarily trying to create a commercially successful application.

The application is a demonstration of the underlying ML engineering work.

Avoid creating a portfolio project that looks like a collection of unrelated AI-generated features.

---

## 3. Project identity

**Project name:** ForgeON

**Official title:** ForgeON — Training, Optimizing and Deploying Compact Embedding Models from Scratch

**Tagline:** Forged for efficiency. Built for meaning.

**Core positioning:** An end-to-end research and engineering framework for training compact embedding models, specializing them for technical information retrieval, evaluating them against established baselines and deploying them efficiently.

### Naming ecosystem

- ForgeON-Tiny: Primary compact embedding model.
- ForgeON-Nano: Three-layer speed variant, first in line for the scaling experiment (D7).
- ForgeON-Small: Optional larger model.
- ForgeON-Base: Dropped (D7).
- ForgeON-Tiny-Distill: Distilled checkpoint.
- ForgeON-Tiny-Tech: Technical domain-adapted checkpoint.
- ForgeON-Tiny-INT8: Quantized checkpoint.
- ForgeON Train: Training framework.
- ForgeON Search: Semantic search demonstration.
- ForgeON Bench: Interactive benchmarking dashboard.
- forgeon: Proposed Python package and repository name.

Verify name availability before public distribution, but use ForgeON as the working identity throughout development.

---

## 4. Core project concept

ForgeON should investigate whether compact embedding models can deliver useful semantic retrieval performance while maintaining a small memory footprint and efficient inference.

Unlike a generative SLM, ForgeON converts queries and documents into numerical representations.

These representations support:

- Semantic search.
- Dense document retrieval.
- Retrieval-augmented generation.
- Semantic similarity.
- Duplicate detection.
- Document clustering.
- Domain-specific information retrieval.

The primary specialization should be software engineering, programming documentation and ML engineering knowledge.

The flagship use case should be a local-first semantic search engine for technical documents.

The research objective is not to claim that a small custom model will automatically outperform established embedding models. It is to measure and explain the quality, compute, latency and storage trade-offs involved.

The headline question is how close a 17M-parameter encoder, pretrained and trained entirely in this project, can come to mdbr-leaf-ir. That model has the same encoder shape and learned from the same teacher, but it builds on MiniLM's published backbone (D3, D4, D6).

What the project may claim about ForgeON-Tiny (D1):

- It has 25% fewer parameters than MiniLM: 17.0M against 22.7M.
- It is not presented as faster than MiniLM, because the two encoders are the same size. ForgeON-Nano is the model that can support a speed claim, once measured.

---

## 5. Available hardware and resources

### Primary training environment

- Kaggle TPU v5e-8.
- Eight TPU devices.
- Approximately 128 GB aggregate accelerator memory.
- BF16 training.
- Planning ceilings of 20 TPU hours a week, 9 hours per session and one batch session at a time (D8).
- Queue waits of 10 to 13 hours, as reported in October 2026 (D8).
- Fallback: Kaggle's T4 x2 GPUs, which have their own allowance of about 30 hours a week (D8).

### Local development environment

- AMD Ryzen 7 7435HS.
- 16 GB RAM.
- NVIDIA RTX 3050 Laptop GPU with 4 GB VRAM.
- Windows operating system.

Use the local environment for development, unit testing, small experiments, inference and application development.

Use Kaggle TPU for computationally intensive training.

Verify actual TPU availability, supported software versions, accelerator limits, session persistence and framework compatibility.

Complete Kaggle's one-time identity check, which TPU access requires. Then check the TPU type, remaining quota and queue time in the notebook settings before Phase 1 (D8).

Do not estimate training speed solely from theoretical hardware FLOPS.

---

## 6. Proposed model architecture

The architecture is a standard BERT-style encoder. Tiny deliberately has the same encoder shape as all-MiniLM-L6-v2 (D1).

Model sizes, all sharing one vocabulary (D7):

| Component | Nano | Tiny | Small |
|---|---|---|---|
| Role | Speed variant, conditional | Primary model | Larger variant, conditional |
| Parameters | 11.71M | 17.04M | 33.74M |
| Encoder layers | 3 | 6 | 8 |
| Hidden dimension | 384 | 384 | 512 |
| Attention heads | 12 | 12 | 8 |
| Feed-forward dimension | 1,536 | 1,536 | 2,048 |
| Vocabulary size | 16,384 | 16,384 | 16,384 |
| Context length | 256 | 256 | 256 |

The parameter counts are calculated. They include biases, layer normalization, learned positions and one token-type embedding, and leave out the pretraining output head, which retrieval does not use.

Settled for the first version (D1):

- BERT-style layers with GELU, post-normalization and learned positions.
- Mean pooling, then L2 normalization.
- One shared encoder for queries and documents, with no query or document prefixes (D9).
- A custom tokenizer (D7).

In Phase 3, compare token counts with MiniLM's tokenizer on the documentation corpus. If ForgeON needs over 10% more tokens, switch to a 24,576-token vocabulary, which makes Tiny 20.18M parameters (D7).

Only with a clear experimental reason (D1):

- RoPE, SwiGLU or pre-normalization.
- Matryoshka representation learning.
- Variable embedding dimensions.

The primary model should target approximately 17M parameters and 384-dimensional embeddings.

Nano and Small should only be trained if pilot experiments justify additional compute, with Nano first (D7).

Avoid unnecessary architecture modifications without a clear experimental justification.

---

## 7. Dataset research and preparation

Use these datasets, each with a fixed role (D3, D5, D6, D12):

| Dataset | Role | License and limits |
|---|---|---|
| MS MARCO passages, with the public hard-negative and cross-encoder score files | Research experiments only | Non-commercial research only. Never used for released models. |
| FineWeb-Edu sample | Language pretraining and distillation | ODC-By |
| Stack Overflow posts (mikex86/stackoverflow-posts) and Stack Exchange's April 2024 archive | Pretraining, distillation and technical adaptation | CC BY-SA. Only posts created on or before 2 December 2022 (D12). |
| Natural Questions, questions only | Short general queries for distillation | CC BY-SA 3.0 (D12) |
| Openly licensed technical documentation | ForgeON Search corpus and the ForgeON-Docs benchmark | Check each project's license first. |
| FreshStack | Technical benchmark | CC BY-SA 4.0. The repositories inside keep their own licenses, so do not republish the corpus. |
| CQADupStack programmers, unix and webmasters | Technical benchmark | Apache 2.0 |
| CQADupStack android, gis and wordpress | Technical development set (D10) | Apache 2.0 |
| SciFact, FiQA and NFCorpus | General transfer check, not technical evidence | Evaluation only. FiQA is for non-commercial use and NFCorpus for academic use. SciFact is openly licensed (corrected in Phase 0, see docs/DATASETS.md). |

Look at CodeSearchNet or synthetic query-document pairs only if these fall short.

For each dataset, identify:

- Official source.
- License.
- Download method.
- Dataset size and format.
- Preprocessing requirements.
- Storage requirements.
- Suitability for each training objective.
- Quality limitations.
- Benchmark contamination risks.

Design a reproducible data pipeline supporting:

- Document parsing and chunking.
- Deduplication.
- Query-positive-negative construction.
- Hard-negative mining.
- False-negative filtering.
- Teacher scoring.
- Dataset versioning.
- Deterministic splits.
- Data provenance.
- Leakage prevention.

Keep evaluation datasets isolated from training where required.

Build the technical benchmark from three parts, because each covers a weakness of the others (D5):

- **FreshStack:** 672 real Stack Overflow questions from January 2023 to June 2024, searched against code and documentation on five topics. Its labels come from GPT-4o, and a person checked only a LangChain sample.
- **CQADupStack programmers, unix and webmasters:** 2,454 queries over 96,963 posts, labeled by Stack Exchange users who marked duplicates. It tests matching questions to questions, not searching documentation.
- **ForgeON-Docs:** at least 50 real developer questions over the documentation that ForgeON Search indexes. I judge the pooled top 10 results from several systems by hand, on a scale from 0 to 3.

Leakage rules (D5, D12):

- Keep all twelve CQADupStack sites out of all training data: android, english, gaming, gis, mathematica, physics, programmers (now Software Engineering), stats, tex, unix, webmasters and wordpress.
- Keep money.stackexchange.com out as well, because FiQA's documents come from Stack Exchange's investment posts.
- Keep FreshStack's repositories out of all training data. Its questions start in January 2023, so the date limit on Stack Exchange posts keeps them out.
- Take ForgeON-Docs questions from posts after 2 December 2022, and keep the indexed documentation out of training.
- Drop FineWeb-Edu pages that come from Stack Exchange sites or from any benchmark documentation site, using their URLs.

Avoid relying exclusively on synthetic evaluation queries generated from training documents.

---

## 8. Research and training methodology

The project should contain controlled experiments rather than a single training run.

Two lines run through the experiments (D6):

- **Research line, Experiments A to C:** trained on MS MARCO, which has published reference scores and ready-made hard negatives but allows non-commercial research only.
- **Release line, Experiments D to G:** starts from the pretrained encoder in Experiment B, before any MS MARCO training, and never uses MS MARCO.

### Experiment A — Scratch contrastive training

Train ForgeON-Tiny from randomly initialized weights.

Implement:

- InfoNCE or Multiple Negatives Ranking Loss.
- In-batch negatives.
- Cross-device negatives.
- Temperature scaling.
- L2-normalized embeddings.
- Reproducible training configurations.

### Experiment B — Language pretraining (mandatory, D3)

Pretrain ForgeON-Tiny with masked language modeling on openly licensed text, then give it the same contrastive training as Experiment A.

Compare three starting points under that training (D3):

- Random weights, from Experiment A.
- ForgeON's own pretrained weights.
- MiniLM's published weights (nreimers/MiniLM-L6-H384-uncased) with MiniLM's own tokenizer, as a control.

The control checks the pipeline. With Experiment C's teacher-filtered hard negatives, the kind the published model was trained on, it should land near that model's MS MARCO dev score for the same architecture, an MRR@10 of 0.3227. If it falls well short, fix the pipeline before trusting any ForgeON result (D3).

Limit the main pretraining run to one 9-hour TPU session. A pilot decides how much text that covers (D3).

### Experiment C — Hard-negative mining

Compare:

- Random negatives.
- BM25-mined negatives.
- Dense retrieval negatives.
- Teacher-filtered hard negatives.

Investigate the effect of negative difficulty and false negatives.

Start from the pretrained encoder in Experiment B. Use the public MS MARCO hard-negative files, which hold BM25 and dense negatives plus cross-encoder scores for filtering (D6).

### Experiment D — Knowledge distillation

Use snowflake-arctic-embed-m-v1.5 as the teacher. It has an Apache 2.0 license, and it is the teacher behind mdbr-leaf-ir (D4).

Main method: embedding alignment. Train the pretrained encoder from Experiment B to reproduce the teacher's embeddings on openly licensed text. This needs no relevance labels and no hard negatives (D6).

The teacher's embeddings have 768 dimensions and ForgeON's have 384. A fixed projection onto the 384 directions that carry most of the teacher's embeddings maps one to the other (D13).

Compare the result with Experiment C to see what helps the same starting encoder more: labeled hard negatives or a strong teacher (D6).

Optional research arm: distill cross-encoder scores on MS MARCO, reusing Experiment C's data. It stays outside the release line (D6).

### Experiment E — Technical domain adaptation

Fine-tune the distilled model from Experiment D on Stack Exchange pairs of a question title with its answer or question text, using the best negative recipe from Experiment C (D6). Filter mined negatives with the teacher's scores, not with a model trained on MS MARCO (D12).

Measure domain-specific improvement and possible general retrieval degradation.

### Experiment F — Scaling

Train ForgeON-Nano first. It has half of Tiny's encoder layers, so it can show a real speed advantage over MiniLM. Build it from every second layer of Tiny, then repeat Experiment D's alignment with the same stored teacher embeddings (D7).

Train ForgeON-Small only if pilots justify the compute. ForgeON-Base is dropped (D7).

Clearly distinguish fixed-data comparisons from fixed-compute comparisons.

### Experiment G — Compression

Investigate:

- FP32.
- FP16.
- INT8.
- INT4: dropped, because MiniLM's published 4-bit file is larger than its INT8 file (D17).
- Reduced embedding dimensions.
- Vector embedding quantization.

Measure retrieval quality, latency, memory and storage trade-offs.

Distinguish model-weight quantization from vector-index quantization.

---

## 9. TPU training framework

Evaluate JAX/Flax/Optax against PyTorch/XLA.

Choose the framework based on reliability, distributed training capabilities, Kaggle compatibility, development complexity and deployment implications.

Settled: JAX with Flax NNX. PyTorch/XLA is deprecated, and its replacement is not in Kaggle's TPU image yet (D11).

The training framework should support:

- Eight-device distributed training.
- BF16 mixed precision.
- SPMD sharding.
- Cross-device embedding gathering.
- Global contrastive loss.
- Static-shape batches.
- Gradient accumulation where appropriate.
- Learning rate scheduling.
- Gradient clipping.
- XLA compilation optimization.
- Input pipeline prefetching.
- Checkpointing.
- Exact training resumption.
- Experiment tracking.
- Throughput and accelerator profiling.

Investigate global batch sizes between 512 and 2,048.

Determine actual configurations using profiling.

Explicitly address:

- Gradient correctness through cross-device gathering.
- Similarity matrix memory complexity.
- False negatives in large batches.
- Gradient accumulation versus genuinely larger contrastive batches.
- XLA recompilation.
- Input pipeline bottlenecks.
- Checkpoint persistence across Kaggle sessions.
- Recovery from interrupted training.

Implement a TPU smoke test and short pilot experiment before committing to full training.

Read the TPU type and device count at run time instead of hard-coding them. Save a checkpoint at least every 30 minutes, and end each session before the 9-hour limit (D8).

---

## 10. Evaluation and benchmarking

Compare ForgeON against appropriate established baselines:

| Baseline | Parameters | Why it is included |
|---|---|---|
| BM25, tuned | None | Keyword search, the bar that matters most (D2) |
| all-MiniLM-L6-v2 | 22.7M | Same encoder shape as Tiny |
| snowflake-arctic-embed-xs | 22.6M | Stronger model of MiniLM's size (D4) |
| mdbr-leaf-ir | 22.6M | Strongest model of MiniLM's size found, with ForgeON's teacher (D4) |
| bge-micro-v2 | 17.4M | Nearly Tiny's parameter count, with three layers (D4) |
| BGE-small-en-v1.5 | 33M | Larger small model |
| E5-small-v2 | 33M | Larger small model |
| BGE-base-en-v1.5 | 109M | Independent upper reference |
| snowflake-arctic-embed-m-v1.5 | 109M | The teacher, and the ceiling for distillation (D4) |

Verify model specifications, pooling methods, normalization and recommended query-document prefixes.

### Retrieval metrics

- NDCG@10.
- MRR@10.
- Recall@5.
- Recall@10.
- Recall@100.
- Precision@k.
- MAP.
- Domain-specific retrieval quality.
- α-nDCG@10, Coverage@20 and Recall@50 on FreshStack, from its official evaluator (D5).

### Engineering metrics

- Exact parameter count.
- Serialized model size.
- CPU and GPU inference latency.
- p50, p95 and p99 latency.
- Embeddings per second.
- Peak RAM and VRAM.
- Indexing throughput.
- Training throughput.
- TPU utilization.
- Total accelerator-hours.
- Quantization-induced quality degradation.

### Evaluation methodology

- Use identical evaluation corpora.
- Apply consistent chunking.
- Respect model-specific inference configurations.
- Separate exact retrieval from approximate nearest-neighbor evaluation.
- Include warm-up iterations.
- Record hardware, batch size and sequence length.
- Measure variation across runs where feasible.
- Perform qualitative error analysis.
- Prevent data leakage.
- Make every decision on development sets, and open the sealed test sets once, in Phase 11 (D10).
- Avoid cherry-picking results.
- Compare systems query by query with a paired bootstrap, and report 95% confidence intervals (D2).
- Report every technical benchmark separately, and never drop one after seeing results (D5).
- Split documents longer than a model's input into windows and score each document by its best window, with the same rule for every model (D5).

### Research questions

- How competitive is scratch contrastive training?
- How much does language pretraining contribute?
- How effective is knowledge distillation?
- Do hard negatives improve retrieval?
- Does technical domain adaptation outperform general-purpose baselines on the target domain?
- What model size provides the best quality-to-cost ratio?
- How much retrieval quality is lost through quantization?
- How does embedding quality affect downstream RAG performance?
- How close does ForgeON come to mdbr-leaf-ir, which shares its encoder shape and teacher (D4)?
- From the same pretrained encoder, do labeled hard negatives or a strong teacher help more (D6)?

### Outcome targets (D2)

ForgeON-Tiny should have approximately 17M parameters and approximately 17 MB of INT8 weights.

| Level | General retrieval | Technical retrieval | Compression and speed |
|---|---|---|---|
| Minimum | Best research-line model beats tuned BM25 on MS MARCO dev (MRR@10 above 0.1892) | BM25 combined with ForgeON beats BM25 alone on at least two of the three benchmarks | INT8 loses at most 3% of NDCG@10 |
| Realistic | Release model at least matches BM25's average on SciFact, FiQA and NFCorpus | ForgeON alone at least matches BM25 on at least two of the three | INT8 loses at most 1% of NDCG@10 |
| Stretch | Release model at least matches MiniLM's average on the same sets | ForgeON alone beats MiniLM on at least two of the three | Nano keeps 90% of Tiny's NDCG@10 and encodes text measurably faster than MiniLM |

"Beats" means the 95% confidence interval of the per-query difference lies above zero. "At least matches" means an equal or higher average. Technical benchmarks use NDCG@10, or α-nDCG@10 for FreshStack.

These levels are judgment calls, not predicted results. Measure every baseline on the development sets in Phase 4, confirm the levels in DECISIONS.md, and do not change them once the main training starts (D2, D10, D16).

A well-controlled negative result should remain a valid research outcome.

---

## 11. Practical product — ForgeON Search

Build a functional semantic search engine powered by the trained ForgeON model.

### Target users

- Software developers.
- ML engineers.
- Researchers.
- Teams searching internal technical documentation.
- Users requiring private local document retrieval.

### Core use case

Users should be able to search a collection of technical documents using natural language rather than exact keywords.

Example query:

"How can I reduce GPU memory usage while training transformers?"

Relevant results might include gradient accumulation, mixed precision and activation checkpointing documentation.

The application should retrieve relevant passages, highlight them and link to the original sources.

### Mandatory features

- Natural language search.
- Pre-indexed technical documentation corpus.
- PDF, TXT and Markdown ingestion for local use.
- Document chunking and indexing.
- Semantic search.
- BM25 keyword search.
- Hybrid search.
- Ranked passage results.
- Source document references.
- Relevant passage highlighting.
- Model selection.
- Actual inference and retrieval latency.
- Local CPU execution.

### Optional features

- Folder monitoring.
- Semantic duplicate detection.
- Document clustering.
- Embedding-space visualization.
- Reduced-dimension embedding experiments.
- Android deployment.

Do not build a generic chatbot.

The embedding model and retrieval quality should remain the central focus.

---

## 12. Interactive model comparison playground

This is the flagship public demonstration.

Users should enter a query and compare retrieval results side by side using:

- BM25.
- MiniLM.
- BGE-small.
- mdbr-leaf-ir, the strongest baseline of MiniLM's size (D4).
- ForgeON scratch-trained, labeled as a research-only model (D6).
- ForgeON distilled.
- ForgeON domain-adapted.
- ForgeON quantized.

Display:

- Ranked passages.
- Source documents.
- Similarity scores.
- Query encoding latency.
- Retrieval latency.
- Model size.
- Embedding dimensions.
- Relevant benchmark results.

Do not directly compare raw cosine similarity values across models as if they were calibrated confidence scores.

Use measured results only.

The demo should reveal both successful and unsuccessful retrieval examples.

Precompute document indexes where appropriate to keep the public demo responsive. Load four systems by default and the rest on request (D14).

---

## 13. ForgeON Bench — Research dashboard

Build a dedicated dashboard that communicates the engineering and research work.

Include:

### Training analytics

- Training and validation loss curves.
- Learning rate schedules.
- Training throughput.
- TPU utilization.
- Training duration.
- Checkpoint history.

### Retrieval benchmarks

- Model comparisons.
- Dataset-level performance.
- NDCG, MRR and Recall.
- Domain-specific results.
- Generalization performance.

### Ablation studies

- Scratch versus pretrained initialization, including the MiniLM control (D3).
- Random versus hard negatives.
- Teacher distillation versus labeled hard-negative training (D6).
- General versus domain-adapted training.
- Different embedding dimensions.
- Different model sizes.

### Deployment benchmarks

- CPU latency.
- GPU latency.
- Model footprint.
- Peak memory.
- Quantization comparisons.
- Index storage requirements.

### Qualitative analysis

- Successful retrieval examples.
- Failed retrieval examples.
- Error categories.
- Optional UMAP embedding visualization.

Generate dashboard data from actual experiment artifacts rather than manually entering fabricated metrics.

The dashboard should remain lightweight and should not require the training environment to be running.

---

## 14. Additional practical demonstration

Optionally implement a semantic duplicate detection and clustering playground.

Example application:

A support platform receives multiple tickets describing the same authentication issue using different wording.

ForgeON should help identify semantically similar tickets.

Evaluate whether the trained retrieval model is suitable for this task before presenting it as a supported capability.

Do not build a separate full application for this feature.

Keep it as an optional demonstration within ForgeON Search or ForgeON Bench.

---

## 15. Deployment architecture

Design the system around three layers.

### Training layer

- Dataset preparation.
- Tokenizer.
- Encoder architecture.
- TPU training.
- Hard-negative mining.
- Distillation.
- Checkpoint management.

### Inference layer

- Portable model export.
- Tokenization.
- Batch embedding generation.
- Model quantization.
- Local vector indexing.
- Similarity search.
- Hybrid retrieval.

### Presentation layer

- ForgeON Search.
- Model comparison playground.
- ForgeON Bench.
- Existing RAG integration.
- Public portfolio presentation.

The TPU should only be required during training.

The deployed model should support ordinary CPU inference.

Convert the trained JAX weights to the standard PyTorch BERT class and export to ONNX from there. The standard layout makes a direct JAX-to-ONNX export unnecessary (D1).

Verify numerical parity between training and deployment implementations, including tokenization, attention masking, pooling and normalization.

---

## 16. Proposed technology stack

Evaluate and revise this stack where appropriate.

- Training: JAX, Flax NNX, Optax (D11).
- Distributed execution: TPU v5e-8 and XLA.
- Tokenization: Hugging Face Tokenizers.
- Checkpointing: Orbax.
- Experiment tracking: local JSON files (D11).
- Inference: ONNX Runtime.
- Vector indexing: FAISS.
- Keyword retrieval: BM25.
- Document parsing: pypdfium2, because PyMuPDF's AGPL license conflicts with an Apache 2.0 release (D15).
- Backend: FastAPI.
- Frontend: React and TypeScript.
- Styling: Tailwind CSS.
- Visualization: Recharts.
- Metadata storage: SQLite.
- Model distribution: Hugging Face Hub.
- Public demo: a static Hugging Face Space that runs the models in the browser (D14).
- Source code: GitHub.
- Training notebooks: Kaggle.

Do not introduce infrastructure that is unnecessary for a portfolio-scale application.

Evaluate licensing, compatibility, maintenance complexity and deployment requirements.

---

## 17. UI/UX and brand direction

ForgeON should have a premium, developer-focused visual identity.

### Brand system

- Primary color: Forge Orange, #F97316.
- Background: Carbon Black, #141414.
- Secondary color: Steel Grey, #94A3B8.
- Heading typography: Space Grotesk.
- Body typography: Inter.
- Code typography: JetBrains Mono.
- Design style: Industrial, minimal, technical and research-oriented.
- Tagline: Forged for efficiency. Built for meaning.

### Design principles

- Avoid generic AI chatbot aesthetics.
- Avoid excessive gradients, glassmorphism and decorative effects.
- Use strong typography and clear visual hierarchy.
- Prioritize data visualization and usability.
- Provide responsive layouts.
- Include accessible contrast and keyboard navigation.
- Use subtle, purposeful animations.
- Make technical information easy to inspect.

### Proposed application navigation

One app holds ForgeON Search, the playground and ForgeON Bench (D14):

- Overview.
- Semantic Search.
- Model Comparison.
- Benchmarks.
- Experiments.
- Embedding Explorer, optional.
- Model Documentation.

### Landing page

The landing page should communicate:

- What ForgeON is.
- Why compact embedding models matter.
- How the model was trained.
- Actual benchmark results.
- Model size and deployment requirements.
- A direct entry point to the live demonstration.
- Links to source code, model weights and research documentation.

Do not allow frontend development to consume more effort than the underlying research.

---

## 18. Reusable developer package

Publish every released model in sentence-transformers format. That covers loading, batch encoding, normalized embeddings, CPU inference and similarity without custom code (D9).

The `forgeon` package is an optional thin wrapper, added only once the release works (D9).

The intended usage could resemble:

```python
from forgeon import ForgeON

model = ForgeON.from_pretrained("forgeon-tiny-tech")

embeddings = model.encode(["Gradient accumulation", "Memory efficient training"])

print(embeddings.shape)
```

Support, where appropriate:

- Loading local or published checkpoints.
- Batch encoding.
- Query and document encoding.
- Normalized embeddings.
- CPU inference.
- Similarity calculations.
- Model configuration inspection.

Treat package publishing as a secondary deliverable.

Do not overengineer the SDK before the inference pipeline is stable.

---

## 19. Integration with my existing RAG project

ForgeON should integrate with my existing MultiModelRAG project as an alternative embedding backend (D9).

What its code already does (D9):

- It loads the embedding model by name through sentence-transformers. The name comes from the `EMBEDDING_MODEL_NAME` setting, and the default is MiniLM.
- It encodes queries and documents the same way, so ForgeON must work without prefixes.
- It has no NDCG, MRR or Recall@k code, so the comparison uses ForgeON's evaluation code.

Switching to ForgeON means changing that setting and rebuilding the index.

Evaluate:

- Retrieval quality before and after replacing the embedding model.
- Downstream answer correctness.
- Context relevance.
- Context precision and recall.
- Retrieval latency.
- End-to-end response latency.
- Memory consumption.
- Index storage.

Keep the generator and other retrieval settings consistent where possible so the effect of the embedding model can be isolated.

The repository was inspected on 2026-12-27, so no separate integration interface is needed (D9).

---

## 20. Public release and portfolio deliverables

The final project should include:

### GitHub

- Complete source code.
- Reproducible training commands.
- Installation instructions.
- Configuration files.
- Architecture diagrams.
- Tests.
- Benchmark results.
- Demo screenshots.
- Technical limitations.

### Hugging Face Hub

- Model weights.
- Tokenizer.
- Model configuration.
- Model card.
- Evaluation results.
- Usage examples.
- Licensing information: Apache 2.0 for released models. Any published MS MARCO-trained checkpoint is CC BY-NC 4.0 with a research-only note (D6).

### Hugging Face Spaces

- Interactive semantic search.
- Model comparison.
- Pre-indexed technical documentation.
- CPU inference in the visitor's browser, because Spaces that run Python need a paid plan (D14).

Clearly distinguish the hosted demonstration from the private offline version.

### Kaggle

- Reproducible TPU notebooks.
- Training instructions.
- Environment configuration.
- Checkpoint recovery instructions.

### Personal portfolio

- Project overview.
- Technical architecture.
- Research methodology.
- Actual measured results.
- Live demo.
- Source code links.
- Model download links.
- Short demonstration video.
- Technical article.

### Research report

Prepare a structured report containing:

- Abstract.
- Motivation.
- Related work.
- Architecture.
- Dataset methodology.
- Training methodology.
- Experimental setup.
- Results.
- Ablation studies.
- Deployment benchmarks.
- Error analysis.
- Limitations.
- Future work.

Avoid presenting the project as novel academic research unless the evidence supports that claim.

---

## 21. Repository and engineering standards

Design a clean monorepo or another justified repository structure containing:

- Model architecture.
- Tokenizer.
- Dataset processing.
- Training.
- Distributed TPU utilities.
- Distillation.
- Hard-negative mining.
- Evaluation.
- Quantization.
- Model export.
- Inference SDK.
- Backend.
- Frontend.
- Benchmark dashboard.
- Tests.
- Experiment configurations.
- Documentation.
- Kaggle notebooks.

Use configuration-driven experiments rather than duplicating training scripts.

Engineering requirements:

- Type hints.
- Unit tests.
- Integration tests.
- Deterministic configurations.
- Structured logging.
- Checkpoint metadata.
- Dependency pinning.
- Reproducible commands.
- Failure recovery.
- Data provenance.
- Automated benchmark artifact generation.
- Clear interfaces between components.

Avoid unnecessary microservices, Kubernetes, orchestration frameworks and enterprise infrastructure.

---

## 22. Phase-wise implementation plan

Prepare the project using the following proposed phases.

### Phase 0 — Research and feasibility

Validate the problem, architecture, datasets, framework and available compute.

### Phase 1 — Repository and TPU environment

Set up the repository, dependencies, distributed training environment and TPU smoke tests. Record the actual TPU type, quota and queue time (D8).

### Phase 2 — Dataset and benchmark infrastructure

Implement preprocessing, data validation, evaluation corpora and benchmark code. Build the three technical benchmarks, reproduce published scores and seal the test sets (D5, D10). Gate A approves the data work (D16).

### Phase 3 — Tokenizer and encoder

Implement and test the model architecture and tokenization pipeline. Load MiniLM's published weights into the encoder and confirm the outputs match the PyTorch reference, then run the token-count check (D1, D7). Gate B approves the model choice before any training (D16).

### Phase 4 — Distributed contrastive training

Implement contrastive loss, cross-device negatives, optimization and checkpointing. Measure every baseline on the development sets and confirm the targets (D2, D10, D16).

### Phase 5 — Pretraining and scratch training (D3)

Pretrain ForgeON-Tiny, then compare the scratch, pretrained and MiniLM-control starts under the same contrastive training.

### Phase 6 — Hard-negative training

Implement and evaluate hard-negative mining strategies. The MiniLM control must land near its published MS MARCO score before moving on (D3).

### Phase 7 — Knowledge distillation

Train and evaluate distilled checkpoints, starting from the pretrained encoder and using no MS MARCO data (D6).

### Phase 8 — Domain adaptation

Specialize the distilled model for technical documentation retrieval, using the best negative recipe from Phase 6 (D6).

### Phase 9 — Evaluation and ablation studies

Run controlled comparisons and analyze failures. Use development sets only, then freeze the release candidates (D10).

### Phase 10 — Optional model scaling

Train Nano first. Train Small only if justified (D7).

### Phase 11 — Compression and deployment

Export models, validate numerical parity, quantize and benchmark inference. After Gate C, open the sealed test once for every candidate and baseline, then judge ForgeON-Docs (D10, D16).

### Phase 12 — ForgeON Search

Implement the local semantic search application.

### Phase 13 — ForgeON Bench

Implement model comparison and research dashboards.

### Phase 14 — SDK and RAG integration

Integrate with MultiModelRAG through the sentence-transformers format, then add the thin `forgeon` wrapper if it is still useful (D9).

### Phase 15 — Public release

Publish the repository, models, notebooks, public demonstration and research report. Gate D approves each publication (D16).

### Phase 16 — Interview preparation

Consolidate technical understanding, architectural decisions, experimental findings and limitations.

For every phase, provide:

- Objective.
- Prerequisites.
- Technical decisions.
- Files to create or modify.
- Implementation steps.
- Dependencies.
- Tests.
- Acceptance criteria.
- Estimated development effort.
- Estimated compute requirements.
- Risks.
- Failure recovery.
- Go/no-go criteria.
- Standalone implementation prompt.
- Standalone review and verification prompt.

Do not proceed to the next phase until the current phase satisfies its acceptance criteria.

---

## 23. Multi-model implementation workflow

Use a cost-efficient AI-assisted development process.

### Planning

Use a high-capability reasoning model to:

- Inspect the repository.
- Evaluate alternatives.
- Identify risks.
- Specify interfaces.
- Define implementation steps.
- Establish acceptance criteria.

### Implementation

Use a cost-efficient coding model to:

- Implement the approved plan.
- Write tests.
- Follow repository conventions.
- Avoid unapproved architecture changes.

### Review

Use a stronger reasoning model to:

- Review correctness.
- Inspect numerical stability.
- Validate distributed training behavior.
- Identify data leakage.
- Review evaluation methodology.
- Inspect code quality.

### Verification

Execute actual tests and experiments.

Record results before marking the phase complete.

Recommend model capability levels and Claude Code or Codex workflows without assuming specific subscription entitlements.

Maintain project context through repository documentation rather than repeatedly passing the entire conversation to every coding agent.

---

## 24. Persistent project documentation

Maintain a central project knowledge base containing:

- PROJECT_CONTEXT.md
- ARCHITECTURE.md
- ROADMAP.md
- EXPERIMENTS.md
- DATASETS.md
- DECISIONS.md
- BENCHMARKS.md
- COMPUTE_BUDGET.md
- CURRENT_STATUS.md
- LIMITATIONS.md
- INTERVIEW_NOTES.md

Keep these documents updated after every completed phase.

Use architectural decision records for major changes.

Record failed experiments as well as successful experiments.

Do not silently modify previously approved architectural decisions.

---

## 25. Compute and timeline planning

Prepare three implementation scenarios.

### Minimum viable project — approximately 7 days

Prioritize:

- Tiny encoder.
- TPU training pipeline.
- Scratch contrastive training.
- Language pretraining and the MiniLM control run (D3).
- Basic evaluation against BM25 and MiniLM on the general and technical development sets (D2, D10).
- Minimal semantic search demonstration.

### Recommended portfolio project — approximately 14 days

Include:

- Hard-negative training.
- Knowledge distillation.
- Technical domain adaptation.
- Quantization.
- Comparative benchmarks.
- Functional search demo.

### Complete showcase — approximately 21–30 days

Include:

- Thorough ablation studies.
- ForgeON Bench.
- Public demonstration.
- Reusable SDK.
- RAG integration.
- Research report.
- Optional model scaling.

At 20 TPU hours a week, the ceilings are 20 hours for the 7-day plan, 40 hours for 14 days, and 60 to 80 hours for 21 to 30 days. Long queues can reduce them (D8).

For each scenario, estimate:

- Human development time.
- Wall-clock training time.
- Aggregate accelerator-hours.
- Dataset preparation time.
- Teacher inference time.
- Compilation overhead.
- Evaluation time.
- Storage requirements.

Avoid unsupported precision.

Use pilot experiments to refine training estimates.

---

## 26. Scope control

### Mandatory

- ForgeON-Tiny.
- Reproducible training pipeline.
- TPU distributed training.
- Scratch contrastive learning.
- Language pretraining with the MiniLM control run (D3).
- Retrieval baselines.
- The three-part technical benchmark (D5).
- Controlled experiments.
- Practical semantic search demonstration.
- Technical documentation.

### High priority

- Hard-negative mining.
- Knowledge distillation.
- Domain adaptation.
- INT8 deployment.
- Interactive model comparison.
- Research dashboard.
- Hugging Face release in sentence-transformers format (D9).
- MultiModelRAG integration (D9).

### Conditional

- ForgeON-Nano first, then ForgeON-Small (D7).
- Language pretraining beyond one 9-hour TPU session (D3).
- Cross-encoder score distillation on MS MARCO (D6).
- Matryoshka representation learning.
- Embedding-space visualization.
- Semantic duplicate detection.
- The `forgeon` wrapper package (D9).

### Deferred

- Android application.
- Complex cloud infrastructure.
- Multi-user authentication.
- Subscription systems.
- Full chatbot functionality.
- Enterprise-scale distributed serving.

If a feature does not improve research quality, practical demonstration or interview readiness, challenge whether it should be included.

---

## 27. Interview preparation requirements

For every major component, explain the concepts I need to understand personally.

Include interview questions and expected technical understanding covering:

- Transformer encoders.
- Tokenization.
- Attention.
- Embedding geometry.
- Contrastive learning.
- InfoNCE.
- Temperature scaling.
- Hard-negative mining.
- False negatives.
- Knowledge distillation.
- Distributed gradient synchronization.
- TPU execution.
- JAX and XLA.
- Retrieval evaluation.
- Approximate nearest-neighbor search.
- Quantization.
- Model export.
- Experimental validity.
- RAG retrieval quality.

I should be able to explain why each decision was made, what alternatives were considered, what failed and what the measured results demonstrate.

Avoid implementing components that I cannot reasonably understand or defend.

---

## 28. Required initial response

Before writing code, produce a comprehensive project planning response containing:

1. Critical assessment of ForgeON's feasibility and portfolio value.
2. Recommended final project scope.
3. Related work and existing alternatives.
4. Practical differentiation from established embedding models.
5. Verified TPU and framework considerations.
6. Architecture alternatives and exact parameter calculations.
7. Dataset selection and licensing assessment.
8. Training methodology and experimental design.
9. Evaluation protocol.
10. Complete system architecture.
11. Proposed application features and user journeys.
12. ForgeON Search and ForgeON Bench design specifications.
13. Deployment and model distribution strategy.
14. Proposed repository structure.
15. Phase-wise implementation roadmap.
16. Individual implementation and review prompts for every phase.
17. Compute and storage budget.
18. Seven-day, fourteen-day and twenty-one-to-thirty-day schedules.
19. Risk register and fallback strategies.
20. Interview preparation roadmap.
21. Minimum viable project definition.
22. Final acceptance criteria.

Use official documentation, research papers and primary dataset sources where possible.

Clearly distinguish:

- Verified facts.
- Engineering assumptions.
- Preliminary estimates.
- Experimental hypotheses.
- Actual measured results.

Challenge questionable decisions rather than automatically agreeing with this proposal.

Do not fabricate benchmark results, training speeds or model capabilities.

Do not begin implementation until the planning document has been reviewed and approved.

The final objective is to create a technically coherent, reproducible, practical and visually demonstrable ML engineering project that I can confidently defend in interviews.
