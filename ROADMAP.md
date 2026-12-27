# ForgeON roadmap

> **Status:** approved on 2026-12-27. [docs/CURRENT_STATUS.md](docs/CURRENT_STATUS.md) shows the current phase.
>
> [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) is the brief. [DECISIONS.md](DECISIONS.md) explains every change to it, D1 to D17. [PHASE_PROMPTS.md](PHASE_PROMPTS.md) holds the prompts for each phase. Sections 1 to 22 follow the order in Section 28 of the brief.

## Start here

ForgeON trains a 17M-parameter text-embedding model from scratch on a free Kaggle TPU, compares it with keyword search and published models, and puts it in a search app that runs on an ordinary CPU. An embedding model turns a text into a list of numbers, so that texts with similar meanings end up close together.

**Recommendation:** build the 14-day version, then decide whether to add the extras from the 21-to-30-day version. The 14-day version contains every experiment that makes the project worth discussing in an interview.

**What to expect:** ForgeON will probably not beat the best published model of similar size. Its value is in showing what each training step adds and how large the remaining gap is, backed by a control run and confidence intervals.

### What only you can do

| What | Why it needs you | When |
|---|---|---|
| Approve this plan, with decisions D1 to D17 | I made these decisions on your behalf, and several change your brief | Now |
| Verify your identity with Kaggle | Kaggle [requires it](https://www.kaggle.com/discussions/product-announcements/670573) for TPU access, through an outside service called Persona. Without it, the plan falls back to Kaggle's GPUs | Phase 0 |
| Allow or refuse a name check | Checking whether "forgeon" is free sends the name to PyPI, Hugging Face and GitHub | Phase 0 |
| Approve four gates, A to D | Your ML pipeline plugin blocks training until you approve the data work and the model choice | Phases 2, 3, 11 and 15 |
| Choose at least 50 test questions, then judge about 1,250 search results | The hand-judged benchmark needs one consistent human judge. Judging takes roughly 8 to 11 hours, including a repeat of 10% [Estimate] | Phases 2 and 11 |
| Approve each public release | Models, code and the demo go out under your accounts | Phase 15 |

### What the final checks changed

- **My stretch target was wrong.** It was easier to reach than the realistic one. The stretch level is now MiniLM's published average of 0.443, above BM25's 0.420 (D2).
- **The Stack Exchange dataset I had chosen has no titles**, and titles are the closest thing to real search queries. Two sources with titles replace it (D12).
- **My leakage rules missed a site.** FiQA's documents come from Stack Exchange's investment posts, so that site stays out of training too (D12).
- **Free Hugging Face Spaces no longer run Python apps.** The public demo becomes a static page that runs the models in the visitor's browser (D14).
- **PyMuPDF's AGPL license** conflicts with an Apache 2.0 release, so pypdfium2 replaces it (D15).
- **PyTorch/XLA is deprecated**, which settles the framework as JAX (D11).
- **Kaggle's own documentation now confirms** the limits of 20 TPU hours a week and 9 hours per session (D8).

### How numbers are labeled

- No label: a fact with its source linked nearby, or exact arithmetic.
- **[Assumption]**: an engineering choice or belief the plan relies on.
- **[Estimate]**: a rough figure with a stated basis.
- **[Hypothesis]**: something an experiment will test.
- **[Measured]**: measured in this project. So far that covers only facts about your laptop.
- **[To measure]**: a blank that a phase must fill.

Thresholds in acceptance criteria are judgment calls unless a source is linked.

### Terms

| Term | Meaning |
|---|---|
| BM25 | The standard keyword-search method, and the main bar ForgeON has to clear |
| NDCG@10 | A score from 0 to 1 for the top 10 results that gives more credit to relevant results near the top |
| MRR@10 | One divided by the rank of the first relevant result, averaged over queries. A query with nothing relevant in the top 10 counts as 0 |
| Negative | A passage that is wrong for a query. A hard negative is wrong but looks right |
| In-batch negatives | The passages that belong to the other queries in the same training batch |
| Alignment | Training ForgeON to reproduce the embeddings of a larger model, the teacher. It needs no relevance labels |
| Research line, release line | Research models train on MS MARCO, which allows non-commercial research only. Released models never use it (D6) |
| Dev set, sealed test | Dev sets guide decisions. Sealed test sets are opened once, at the end (D10) |
| Control run | MiniLM's published weights trained with ForgeON's code. If it scores badly, the code is at fault |
| TPU hour | One hour of a Kaggle TPU session, which uses all eight chips |

---

## 1. Critical assessment

**Verdict:** feasible, and worth building for the experiments more than for the model itself.

### Feasibility

| Question | Answer | Basis |
|---|---|---|
| Does the model fit the hardware? | Easily. Tiny's weights take 68 MB in FP32 and a full training checkpoint about 204 MB. The query-passage score matrix for a batch of 2,048 takes 16 MiB. Each TPU chip has 16 GB. | Arithmetic |
| Is there enough compute? | Probably. The longest job fits its time cap if the chips reach about 5% of their peak speed (Section 17). Pilots replace this check with measured speed. | [Estimate] |
| Is there enough open data? | Yes. The two main text sources hold 9.7 million web pages and 58 million Stack Overflow posts (Section 7). | Verified |
| Can it beat keyword search? | Uncertain. On 14 BEIR datasets, MiniLM scores 42.3 and BM25 scores 42.5 in the [LEAF paper](https://arxiv.org/html/2509.12539v1). | [Hypothesis] |
| Can it beat mdbr-leaf-ir, the best model of this size? | Unlikely. That model learned from the same teacher but starts from MiniLM's published backbone. | [Hypothesis] |
| What sets the pace? | TPU quota and queues first, then your time for reviewing, studying and judging. Writing the code is the small part (Section 17). | [Estimate] |

### Portfolio value

The project covers a whole chain that few portfolios show: tokenizer, encoder, eight-device training, evaluation with intervals, compression and a working product. A skeptical interviewer will still push on three points, and you should have honest answers ready.

| Likely challenge | Honest answer |
|---|---|
| "Why not just use mdbr-leaf-ir?" | For a product, you should. ForgeON shows how such a model is built and measured, and how much each step contributes. |
| "Didn't an AI write the code?" | Agents wrote much of it. You approved the design, wrote four core functions yourself (Section 20), and can explain every result. |
| "Isn't your own benchmark tiny?" | Yes. The hand-judged set can only separate systems that differ a lot. The other two benchmarks have 672 and 2,454 queries, and every comparison comes with an interval. |

### Where I would still push back

- **Seventeen phases are a lot for one person.** If time runs short, drop Phases 10 and 14 first, then the public demo in Phase 13.
- **Search, Bench and the playground should be one app**, not three (D14).
- **The playground should load four systems by default.** Eight would mean downloading several models before a visitor sees anything.
- **INT4 is not worth testing (D17).** MiniLM's published 4-bit file is [54.6 MB, against 23.0 MB for INT8](https://huggingface.co/Xenova/all-MiniLM-L6-v2/tree/main/onnx). The likely reason is that its large embedding table stays uncompressed, and ForgeON would have the same problem.

---

## 2. Recommended final scope

| Deliverable | 7 days | 14 days (recommended) | 21 to 30 days |
|---|---|---|---|
| Tokenizer, encoder, TPU training code | Yes | Yes | Yes |
| Language pretraining | Up to 6 TPU hours | Up to 9 | Up to 9 |
| Three starting points compared | One run each | One run each | Three seeds each |
| Hard negatives | Filtered kind only, plus the control | All four kinds | All four kinds |
| Teacher alignment | No | Yes | Yes |
| Technical adaptation | No | Yes | Yes |
| INT8 and ONNX | No | Yes | Yes, plus compressed indexes |
| Evaluation | Dev sets only | Dev sets, then the sealed test | Same, with training variation |
| Search app | Minimal local page | Full local app | Full local app |
| Bench and public demo | No | Results tables in the README | Full, in the browser |
| MultiModelRAG integration | No | No | Yes |
| Nano, then Small | No | No | Fourth week only |
| Public release | No | Models and code | Plus report, demo and video |

Cut from every version: Base, INT4, ranking distillation, an outside experiment-tracking service, and everything the brief lists as deferred.

---

## 3. Related work and existing alternatives

| Work | What it is | Why it matters here |
|---|---|---|
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 22.7M parameters, trained on a TPU v3-8 for 100,000 steps at batch 1,024 | The best-known small model, with Tiny's encoder shape. Shows that this kind of training runs on an eight-device TPU |
| [snowflake-arctic-embed-xs](https://huggingface.co/Snowflake/snowflake-arctic-embed-xs) | 22.6M parameters, same shape | Stronger than MiniLM on the 14 BEIR datasets |
| [mdbr-leaf-ir](https://huggingface.co/MongoDB/mdbr-leaf-ir) and the [LEAF paper](https://arxiv.org/html/2509.12539v1) | 22.6M parameters, aligned to snowflake-arctic-embed-m-v1.5 | The strongest model of this size found, and the source of ForgeON's alignment method |
| [bge-micro-v2](https://huggingface.co/TaylorAI/bge-micro-v2) | 17.4M parameters, three layers | Closest single-vector model by parameter count |
| [mxbai-edge-colbert-v0-17m](https://huggingface.co/mixedbread-ai/mxbai-edge-colbert-v0-17m) | 16.8M parameters, stores one vector per token | Already shows a strong 17M retriever. Its index is much larger, so it is a different trade-off |
| [Ettin-17M](https://huggingface.co/jhu-clsp/ettin-encoder-17m) | 17M-parameter encoder pretrained on 2 trillion tokens | Hundreds of times ForgeON's pretraining budget |
| [potion-retrieval-32M](https://huggingface.co/minishlab/potion-retrieval-32M) | Looks up word vectors without running a transformer | Shows the limit of the cheapest approach: 35.06 on its own retrieval table, against 42.92 for MiniLM |
| [BEIR study](https://arxiv.org/html/2104.08663v4) | Retrieval tests across many fields | Two larger dense models trained on MS MARCO averaged 2.8% and 7.4% below BM25 |

Published NDCG@10 scores, from the [MTEB results repository](https://github.com/embeddings-benchmark/results) and, for bge-micro-v2, its model card. "General" averages SciFact, NFCorpus and FiQA. "Dev forums" averages CQADupStack's android, gis and wordpress, and "test forums" its programmers, unix and webmasters.

| System | Parameters | General | Dev forums | Test forums |
|---|---|---|---|---|
| BM25 | None | 0.420 | 0.328 | 0.301 |
| bge-micro-v2 | 17.4M | 0.412 | 0.355 | 0.348 |
| all-MiniLM-L6-v2 | 22.7M | 0.443 | 0.428 | 0.402 |
| snowflake-arctic-embed-xs | 22.6M | 0.433 | 0.411 | 0.405 |
| mdbr-leaf-ir | 22.6M | 0.488 | Not published | Not published |
| e5-small-v2 | 33M | 0.462 | 0.370 | 0.374 |
| bge-small-en-v1.5 | 33M | 0.486 | 0.389 | 0.382 |
| bge-base-en-v1.5 | 109M | 0.508 | 0.425 | 0.417 |
| snowflake-arctic-embed-m-v1.5 (teacher) | 109M | 0.502 | 0.454 | 0.454 |

Two things stand out. The model closest to Tiny's size, bge-micro-v2, scores below BM25 on the general sets. The forum scores of some models are probably inflated, because they trained on Stack Exchange text (Section 9).

---

## 4. Practical differentiation

ForgeON should claim only what its evidence supports.

| Claim | Allowed? | Condition |
|---|---|---|
| 25% fewer parameters than MiniLM | Yes | Arithmetic: 17.04M against 22.71M |
| Faster than MiniLM | Not for Tiny | Both encoders are the same size. Nano may claim it once measured |
| The first or smallest 17M retriever | No | bge-micro-v2 and mxbai-edge-colbert-v0-17m already exist |
| Trained from scratch | Yes, with a note | The tokenizer, encoder and all training runs are ForgeON's own, but the released model learns from a teacher's embeddings |
| Released models use only openly licensed text | Yes, once Phase 7's manifest proves it | mdbr-leaf-ir's [training mix](https://arxiv.org/html/2509.12539v1) includes MS MARCO queries |
| Good for technical documentation | Only after the sealed test | Section 9 |

What sets the project apart is that every step can be checked. Three starting points, four kinds of negatives and one label-free method all use the same encoder and the same evaluation code, and failed runs are published along with good ones.

---

## 5. Verified TPU and framework considerations

### What Kaggle provides

| Fact | Source and confidence |
|---|---|
| Up to 20 TPU hours a week and 9 hours per session | [Kaggle's TPU documentation](https://www.kaggle.com/docs/tpu), read on 2026-12-27 |
| TPU access needs one-time identity verification | [Kaggle staff post](https://www.kaggle.com/discussions/product-announcements/670573) |
| 20 GB of saved output, and interactive sessions stop after 20 idle minutes | [Kaggle's notebook documentation](https://www.kaggle.com/docs/notebooks) |
| The hardware is a TPU v5e-8 with eight chips | [A current guide](https://fastero.com/blog/kaggle-notebooks). Kaggle's documentation still describes the older v3-8, so the code reads the type at run time |
| Each v5e chip has 16 GB of memory and a peak of 197 TFLOPS in BF16 | [Google Cloud documentation](https://docs.cloud.google.com/tpu/docs/v5e) |
| Python 3.12, JAX 0.7.2 and Flax 0.12, with Optax and Grain | [Kaggle's public TPU image](https://github.com/Kaggle/docker-python/tree/main/tpu). Record the real versions in Phase 1 |
| Queue waits of 10 to 13 hours | [One user's report](https://github.com/TranBaDat2607/claude-code-kaggle-grandmaster/issues/18) from October 2026 |
| Host memory and CPU count | [To measure] in Phase 1 |

[Kaggle's terms](https://www.kaggle.com/terms) limit its services to "internal, personal, non-commercial use". A personal portfolio project fits those words, and the terms say nothing about licensing models trained there. Training for a company or client would not fit. This is a reading of the terms, not legal advice.

### Framework choice: JAX with Flax NNX (D11)

| Option | Assessment |
|---|---|
| **JAX with Flax NNX** | Chosen. It is in Kaggle's image. Code is [written as if for one machine](https://github.com/jax-ml/jax/blob/main/docs/parallel.ipynb), and the compiler adds the communication between chips. [Flax's documentation](https://github.com/google/flax/blob/main/docs_nnx/index.rst) points new users to NNX. |
| PyTorch/XLA | Rejected. Its [README](https://github.com/pytorch/xla) says the project is deprecated and replaced by TorchTPU. |
| [TorchTPU](https://pytorch.org/blog/introducing-torchtpu/) | Rejected for now. It was open-sourced in October 2026, and Kaggle's image did not include it when checked. |

Hugging Face Transformers [removed its JAX models in version 5](https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md), so ForgeON needs its own encoder in any case.

### How training handles the difficult parts

| Concern | Plan | Proof |
|---|---|---|
| Correct gradients across chips | The loss covers the whole global batch as one sharded array, so gradients reach every chip without a hand-written gather step | P4-AC1 |
| Memory for the score matrix | 16 MiB at batch 2,048, 32 MiB with one hard negative per query, 80 MiB with four | Arithmetic |
| False negatives in large batches | Hide any passage in the batch that is labeled relevant to the query. Unlabeled ones remain, and Experiment C measures the effect of filtering them | Phase 6 |
| Gradient accumulation or larger batches | Accumulation does not add negatives, because each small batch only sees itself. Memory allows real batches of 2,048, so accumulation is not used | Pilot |
| Repeated compilation | Only fixed input shapes. The test counts compilations | P4-AC4 |
| Slow input | Text is tokenized in advance into fixed-size arrays, and a background thread loads them | P4-AC6 |
| Checkpoints across sessions | Save at least every 30 minutes, and upload to a private Hugging Face repository | P4-AC5 |
| Interrupted runs | A checkpoint holds weights, optimizer state, step, random state and the data position, which is two integers | P4-AC2 |

---

## 6. Architecture and parameter calculations

For width *d* and four-times-wider feed-forward layers, each encoder layer has:

- attention: 4*d*² + 4*d*
- feed-forward: 8*d*² + 5*d*
- two layer normalizations: 4*d*
- total: **12*d*² + 13*d***

| Component | Nano | Tiny | Small |
|---|---|---|---|
| Token embeddings (16,384 × *d*) | 6,291,456 | 6,291,456 | 8,388,608 |
| Position embeddings (256 × *d*) | 98,304 | 98,304 | 131,072 |
| Token-type embedding and its normalization (3*d*) | 1,152 | 1,152 | 1,536 |
| Encoder layers | 3 × 1,774,464 | 6 × 1,774,464 | 8 × 3,152,384 |
| **Total** | **11,714,304** | **17,037,696** | **33,740,288** |
| Weights in FP32 / FP16 / INT8 | 46.9 / 23.4 / 11.7 MB | 68.2 / 34.1 / 17.0 MB | 135.0 / 67.5 / 33.7 MB |

The INT8 row counts one byte per parameter. MiniLM's published INT8 file supports that: 23.0 MB for 22.7M parameters. Pretraining adds a masked-word head of 164,992 parameters, which is discarded afterwards.

MiniLM has 22,713,216 parameters, or 22,565,376 without a final layer that its embeddings do not use. Tiny is 25.0% smaller by the first count and 24.5% by the second. Almost all of the saving is vocabulary, because both encoders have 10.65M parameters.

| Alternative | Gain | Why not now |
|---|---|---|
| Rotary positions, SwiGLU, pre-normalization | Possibly better training | Breaks compatibility with MiniLM's weights, and with them the control run (D1) |
| 24,576-token vocabulary | Fewer tokens per text | Tiny grows to 20.18M. This is the fallback if the Phase 3 check fails (D7) |
| Factorized embeddings | About 4M fewer parameters | No longer loads into the standard BERT class |
| 512-token context | Longer inputs | More compute per text. MiniLM also [stops at 256](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) by default, and long documents are split into windows |
| One vector per token | Higher quality | A far larger index, and more complex search |
| Word-vector lookup without a transformer | Extremely fast | Weaker retrieval, and no encoder training to learn from |

---

## 7. Datasets and licensing

| Dataset | Role | Size | License |
|---|---|---|---|
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), 10-billion-token sample | Pretraining, and passages for alignment | 9.67M pages, 28.5 GB | ODC-By |
| [Stack Overflow posts](https://huggingface.co/datasets/mikex86/stackoverflow-posts) | Alignment and adaptation | 58.3M posts with titles, tags and dates, 34 GB | CC BY-SA, recorded for each post |
| [Stack Exchange archive](https://archive.org/details/stackexchange), April 2024 | The same, from 21 technical and 18 general sites | 7.4 GB compressed | CC BY-SA 4.0 |
| [Natural Questions](https://huggingface.co/datasets/google-research-datasets/nq_open), questions only | Short general queries for alignment | 87,925 questions | CC BY-SA 3.0 |
| MS MARCO passages, with public hard negatives and scores | Research line only | 8.84M passages, 1.7 GB, plus 11.6 GB | [Non-commercial research](https://microsoft.github.io/msmarco/Notice.html) |
| Documentation of transformers, PyTorch tutorials, JAX, scikit-learn, FastAPI and Kubernetes | Search corpus and ForgeON-Docs | 3,431 files, 35 MB of text, about 44,000 passages [Estimate] | Apache 2.0, BSD, MIT, and CC BY 4.0 for Kubernetes |
| FreshStack, CQADupStack, SciFact, FiQA, NFCorpus | Evaluation only | See Section 9 | Listed in the brief, Section 7 |

**How licensing affects the release**

- Stack Exchange text requires credit and share-alike wherever the text itself is shown or passed on. Whether trained weights inherit a text license is legally unsettled. This plan follows common practice: all-MiniLM-L6-v2 trained on Stack Exchange data and is released under Apache 2.0.
- Two ready-made sets of [title and answer pairs](https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_title_best_voted_answer_jsonl) carry a non-commercial license, so ForgeON builds its own pairs from the sources above.
- The teacher has an Apache 2.0 license. The [paper on its first version](https://arxiv.org/html/2405.05374v1) names HotpotQA, Natural Questions, FEVER and Stack Exchange as public fine-tuning data, and does not name MS MARCO. I found no such list for version 1.5, the one used here.

**Leakage rules (D5, D12)**

| Benchmark | What stays out of training |
|---|---|
| CQADupStack | All twelve of its Stack Exchange sites, so the whole benchmark stays usable: android, english, gaming, gis, mathematica, physics, softwareengineering (the old programmers), stats, tex, unix, webmasters and wordpress |
| FiQA | money.stackexchange.com, because FiQA's documents were [crawled from Stack Exchange's investment posts](https://arxiv.org/html/2104.08663v4) |
| FreshStack | Its repositories, their projects' websites (listed in [docs/DATASETS.md](docs/DATASETS.md)), and every post created after 2 December 2022. Its questions start in January 2023 |
| ForgeON-Docs | The six documentation sets, and every post created after 2 December 2022 |
| All | FineWeb-Edu pages from Stack Exchange sites, the six documentation sites or FreshStack's project sites, found by URL. Then any exact or near match with a benchmark query or document |

**Order of work:** inspect a sample, clean, exclude, remove duplicates, check overlap with the benchmarks, freeze with a manifest and checksums, then tokenize. Negatives and teacher embeddings come later and refer back to the frozen files.

**Planned mixes [Assumption]:**

- **Pretraining:** 80% FineWeb-Edu and 20% Stack Exchange text, about 5 billion tokens.
- **Alignment:** about 6 million texts. Of these, 2 million are question titles and Natural Questions, 2.5 million are FineWeb-Edu passages and 1.5 million are Stack Exchange questions and answers. LEAF found training on queries more important than training on documents, and both necessary.
- **Adaptation:** 1 to 2 million pairs of a title with an accepted or well-scored answer.

---

## 8. Training methodology and experimental design

| Experiment | Question | What varies | What stays fixed | Decision rule |
|---|---|---|---|---|
| A and B | How much does pretraining add? | Starting weights: random, ForgeON's pretrained, or MiniLM's (the control, with its own tokenizer) | MS MARCO queries, in-batch negatives, batch and steps | Pretraining helps if the interval of B minus A lies above zero |
| C | Which negatives help most? | Random, BM25, dense, or filtered | Pretrained start, one added negative per query, steps | The best recipe moves to E. The control must reach 0.310 MRR@10 with filtered negatives |
| D | Does a teacher help more than labels? | Alignment instead of MS MARCO labels | Pretrained start | Compare after equal training hours and again at the end. The release line continues from D either way |
| E | Does technical adaptation help? | Added negatives, and whether part of the alignment loss is kept | Aligned start | Keep E if technical dev scores rise and the general dev average falls by at most 0.01 |
| F | Which size gives the best value? | Nano, then Small | The stored teacher targets | Section 15, Phase 10 |
| G | What survives compression? | FP16, INT8, 256 and 128 dimensions, and INT8 or binary indexes | The model | Release INT8 if it loses at most 3% |

**Hypotheses.** Each one can fail, and a failure gets reported:

1. Random starting weights end up well below pretrained ones [Hypothesis].
2. Filtered hard negatives beat the other three kinds [Hypothesis].
3. Alignment beats labeled negatives outside MS MARCO's own domain [Hypothesis].
4. Technical adaptation costs some general quality [Hypothesis].
5. INT8 loses at most 1% of NDCG@10 [Hypothesis].

**The contrastive loss (InfoNCE).** For each query, the model scores every passage in the global batch and must pick the right one. The score is the cosine similarity divided by a temperature. The starting temperature of 0.05 equals the [default scale of 20](https://www.sbert.net/docs/package_reference/sentence_transformer/losses.html) in sentence-transformers.

**The alignment target (D13).** The teacher's embeddings have 768 numbers and ForgeON's have 384. LEAF closes that gap with an extra trained layer and outputs 768 numbers. ForgeON keeps 384:

1. Embed about a million training texts with the teacher, half queries and half passages.
2. Find the 384 directions that carry most of those embeddings. This is a singular value decomposition without centering.
3. Project every teacher embedding onto those directions and normalize it. ForgeON learns to match the result by squared error.

No linear map through 384 numbers can reproduce that sample more closely in squared error. The projected teacher can also be scored on the dev sets before any training, which shows the best ForgeON could hope for. The directions are ordered by importance, so cutting an embedding to its first 256 or 128 numbers is a natural way to shrink the index [Hypothesis].

The teacher expects a prompt in front of queries, and ForgeON uses none (D9). Query-like texts therefore get the teacher's query embedding, and passages get its passage embedding. If the teacher loses almost nothing on dev sets without its prompt, the prompt is dropped everywhere.

**Starting settings [Assumption], tuned on dev sets in pilots**

| Setting | Pretraining | Contrastive (A to C) | Alignment (D) | Adaptation (E) |
|---|---|---|---|---|
| Input length in tokens | 256, packed | Query 32, passage 128 | 32, 128 or 256 | Query 64, passage 256 |
| Global batch | 2,048 | 1,024 | 512 to 2,048 | 1,024 |
| Amount | About 5B tokens, 9,500 steps | 10 passes over 502,939 queries, 4,910 steps | Up to 30 passes over 6M texts | 1 to 3 passes |
| Learning rates to try | 3e-4, 6e-4, 1e-3 | 2e-5, 5e-5, 1e-4 for pretrained weights; 1e-4, 3e-4, 1e-3 for random ones | 1e-4, 3e-4, 1e-3 | 1e-5, 2e-5, 5e-5 |
| Shared | AdamW, warm-up, linear decay, gradient clipping at 1.0, weights in FP32 and computation in BF16 | | | |

**Rules for fair comparisons**

- Change one thing at a time, and give every arm the same number of learning-rate trials.
- D trains much longer than C and on different data. Compare them once after equal training hours, with the teacher's embedding time listed separately, and once at the end. Say that this is a fixed-compute comparison, not a fixed-data one.
- Report TPU hours beside every score.
- In the 21-day plan, run the headline comparison of A, B and the control with three seeds. The bootstrap only covers the choice of queries, not the luck of a training run.

---

## 9. Evaluation protocol

### Which data guides decisions (D10)

| Purpose | Research line | Technical | General |
|---|---|---|---|
| **Dev:** use freely | 2,000 held-out MS MARCO training queries over a reduced corpus | CQADupStack android, gis and wordpress (2,125 queries) | SciFact training queries, NFCorpus dev, FiQA dev |
| **Report once per experiment** | MS MARCO dev (6,980 queries) over all 8.84M passages | None | None |
| **Sealed:** open once, in Phase 11 | None | FreshStack (672), CQADupStack programmers, unix and webmasters (2,454), ForgeON-Docs (50 or more) | SciFact, FiQA and NFCorpus test queries |

There is one exception. BM25 runs on FreshStack in Phase 2, because comparing with its published BM25 scores is the only way to check the evaluation code for that format. No trained model is involved.

### Targets (D2, corrected)

| Level | General retrieval | Technical retrieval | Compression and speed |
|---|---|---|---|
| Minimum | Best research model beats tuned BM25 on MS MARCO dev, 0.1892 MRR@10 | BM25 combined with ForgeON beats BM25 alone on at least two of three benchmarks | INT8 loses at most 3% of NDCG@10 |
| Realistic | Release model at least matches BM25's average on SciFact, FiQA and NFCorpus (0.420 published) | ForgeON alone at least matches BM25 on at least two of three | INT8 loses at most 1% |
| Stretch | Release model at least matches MiniLM's average on the same sets (0.443 published) | ForgeON alone beats MiniLM on at least two of three | Nano keeps 90% of Tiny's NDCG@10 and encodes measurably faster than MiniLM |

Always report the gap to mdbr-leaf-ir (0.488 published) as well. The levels are confirmed on dev sets in Phase 4, before the main training, and then stay fixed. Missing a level is a result, not a project failure.

### How results are compared

- **Same rules for every system:** the same documents, the same chunks, and each model's own recommended pooling and prompts.
- **Long documents:** split them into windows that fit the model and score each document by its best window.
- **Exact search:** benchmarks never use an approximate index.
- **Hybrid search:** merge the BM25 and ForgeON rankings by reciprocal rank fusion with a constant of 60. Nothing is tuned.
- **Intervals:** paired bootstrap over queries, 10,000 resamples, 95%.

How small a difference can each benchmark detect? If per-query differences have a standard deviation of 0.30 [Assumption], the 95% interval extends this far either side:

| Benchmark | Queries | Half-width in NDCG@10 |
|---|---|---|
| CQADupStack test forums | 2,454 | 0.012 |
| FreshStack | 672 | 0.023 |
| ForgeON-Docs | 100 | 0.059 |
| ForgeON-Docs | 50 | 0.083 |

With 50 questions, ForgeON-Docs can only separate systems that differ a lot. In practice the "two of three" targets depend on FreshStack and CQADupStack. Aim for 100 questions if your time allows.

### Judging ForgeON-Docs

1. Collect the top 10 passages for each question from BM25, MiniLM, mdbr-leaf-ir, the two release models and the hybrid.
2. Merge and shuffle them, and hide which system found what.
3. You score each passage from 0 (irrelevant) to 3 (answers the question).
4. On a later day, score 10% again without seeing your first scores, and report how often you agree with yourself.
5. Score only the systems that contributed passages. Others would be penalized for passages nobody judged.

### Measuring speed and memory

- Use your laptop (Ryzen 7 7435HS), plugged in, on ONNX Runtime with a fixed version.
- Test texts of 16, 128 and 256 tokens, with one thread and with eight.
- Use batch 1 for latency and batch 32 for throughput.
- Make 50 warm-up calls and then 1,000 timed calls. Report p50, p95 and p99.
- Alternate between models so heat affects them equally, and repeat in three separate processes.
- Record peak memory, file size and index size. Never mix these numbers with the browser demo's.

### Baselines that may have seen the test sites

| System | Exposure | Effect |
|---|---|---|
| all-MiniLM-L6-v2 | [Trained on](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) Stack Exchange duplicate questions, titles and answers | CQADupStack scores probably inflated |
| snowflake-arctic models, including the teacher | The first version was [fine-tuned on](https://arxiv.org/html/2405.05374v1) Stack Exchange title and body pairs, among others | Possibly inflated |
| mdbr-leaf-ir | [Trained on](https://arxiv.org/html/2509.12539v1) queries from the LoTTE collection, some of which come [straight from Stack Exchange](https://github.com/stanford-futuredata/ColBERT/blob/main/LoTTE.md) | Possibly inflated |
| ForgeON | Never sees the excluded sites, but learns from the teacher | Some indirect exposure. Say so in the model card |

---

## 10. System architecture

```
open text --> clean, exclude, remove duplicates --> frozen data + manifests
                                                          |
                              tokenizer --> pretraining --> pretrained encoder
                                                          |
                         +--------------------------------+----------+
                         |                                           |
              research line (MS MARCO)                  release line (open text)
              A, B, C: labeled training                 D: teacher alignment
              for experiments only                      E: technical adaptation
                         |                                           |
                         +-----------> one evaluation tool <---------+
                                               |
                                    results/*.json  <-- the only source of numbers
                                               |
        export: JAX --> PyTorch --> ONNX --> INT8
                                               |
                 +-----------------------------+--------------+
                 |                                            |
      local app: FastAPI + React                  public demo: static page,
      your files, works offline                   models run in the browser
```

The TPU is needed only for training. Everything after export runs on an ordinary CPU.

| Artifact | Made by | Used by | Format |
|---|---|---|---|
| Frozen text and manifest | Data tools | Tokenizer, training, leak checks | Compressed text, plus JSON with source, license, counts and checksum |
| Tokenizer | Phase 3 | Everything | Hugging Face `tokenizer.json` |
| Checkpoint | Training | Resume, export | Orbax folder, uploaded to a private repository |
| Model folder | Export | Evaluation, Search, MultiModelRAG, the public release | sentence-transformers format |
| ONNX files | Export | Local app, browser | FP32 and INT8 |
| Search index | Indexer | Both apps | FAISS flat index locally, INT8 array in the browser |
| Result files | Evaluation and speed tests | Bench, README, model cards, report | JSON with config hash, code version and seed |

---

## 11. Application features and user journeys

| Feature | Local app | Public demo |
|---|---|---|
| Search in plain language | All six documentation sets, about 44,000 passages | The five Python and ML sets, about 23,000 passages [Estimate] |
| BM25, semantic and hybrid search | Yes | Yes |
| Your own PDF, TXT and Markdown files | Yes | No |
| Highlighted passages with source links | Yes | Yes |
| Choice of model | Every installed model | Four by default, others on request |
| Latency shown | Measured on your laptop | Measured on the visitor's device, and labeled that way |

**A developer who doesn't know the right keyword (local app).** They type "How can I reduce GPU memory usage while training transformers?" and see passages on gradient accumulation, mixed precision and activation checkpointing, each with a highlighted sentence and a link. Switching to BM25 shows what keyword search would have missed.

**A recruiter with two minutes (public demo).** The page opens on finished comparisons, so results appear before any model downloads. One example shows ForgeON winning, one shows it failing, and each has a sentence explaining why. A button loads the model and lets them try their own query.

**An ML engineer who doubts the numbers.** From any chart they reach the result file, the config, the seed and the code version behind it. The dev and sealed results are clearly separated, and failed runs are listed.

**A developer who wants the model.** They copy three lines from the model page, load it with sentence-transformers, and find the license, limits and speed on the same page.

---

## 12. ForgeON Search and ForgeON Bench design

One React app holds both (D14). A small search interface hides whether results come from the local server or from the browser.

| Page | Contents | Data |
|---|---|---|
| Overview | What ForgeON is, one headline chart, model size, links | Result files |
| Search | Query box, method switch, ranked passages, highlights, encoding and search time | Search interface |
| Compare | One query, several systems side by side, rank changes marked | Search interface, plus saved examples |
| Benchmarks | Dev and sealed results with intervals, by dataset | Result files |
| Experiments | Learning curves, ablations, cost in TPU hours, failed runs | Run logs and result files |
| Model documentation | Architecture, training data, license, limits, usage | Model card |

**Search behavior**

- Split documents at headings first, then into passages of up to 256 tokens with 32 tokens of overlap [Assumption].
- Highlight the best-matching sentence in each passage, and underline exact keyword matches.
- On the Compare page, show ranks first and scores second, with a note that scores from different models cannot be compared.
- Give every page an empty, loading and error state. For example, "No passages match. Try fewer words or switch to semantic search."

**Local API:** search, add a document, list documents, delete a document, list models, and a health check. It listens only on your own machine.

**Visual system**

| Use | Color | Contrast on Carbon Black (#141414) |
|---|---|---|
| Main text | White | 18.4 to 1 |
| Secondary text | Steel Grey (#94A3B8) | 7.2 to 1 |
| Links, active items, ForgeON in charts | Forge Orange (#F97316) | 6.6 to 1 |

Normal text needs at least 4.5 to 1 under the WCAG AA standard, so all three pass. Buttons use black text on orange, because white on orange reaches only 2.8 to 1. In charts, ForgeON is orange and everything else is grey, with labels on the lines so that color is never the only signal.

**Limits for the public demo:** the first view stays under 2 MB, and models download only after a click that shows their size. ForgeON needs about 26 MB, 17 MB for the model and 9 MB for its index [Estimate], plus the browser runtime and the passage text [To measure].

---

## 13. Deployment and model distribution

**Export path:** JAX weights go into the standard PyTorch BERT class, are saved in sentence-transformers format, exported to ONNX, then reduced to INT8. Each step is compared with the one before it on 1,000 texts, including token IDs, masking, pooling and normalization.

**INT8:** use the AVX2 setting of sentence-transformers' [dynamic quantization](https://github.com/huggingface/sentence-transformers/blob/main/docs/sentence_transformer/usage/efficiency.rst), because your CPU supports AVX2 but not AVX-512 [Measured]. The browser version uses the file name [Transformers.js expects](https://github.com/huggingface/transformers.js/blob/main/packages/transformers/src/utils/dtypes.js), `model_quantized.onnx`.

**Public demo (D14):** Hugging Face now [requires a paid plan](https://huggingface.co/docs/hub/spaces-overview) for Spaces that run Python, but static pages stay free. [Transformers.js](https://github.com/huggingface/transformers.js) runs quantized BERT models in the browser with mean pooling and normalization. MiniLM, BGE-small and mdbr-leaf-ir already publish compatible INT8 files of 23 to 34 MB. If the Space gives trouble, GitHub Pages can host the same files.

| Artifact | Where | License | When |
|---|---|---|---|
| Source code | GitHub, private until release | Apache 2.0 | Phase 1, public in Phase 15 |
| ForgeON-Tiny-Distill, ForgeON-Tiny-Tech and INT8 files | Hugging Face Hub | Apache 2.0 | Phase 15 |
| Pretrained encoder | Hugging Face Hub | Apache 2.0 | Phase 15 |
| Scratch model trained on MS MARCO | Hugging Face Hub, marked research only | CC BY-NC 4.0 | Phase 15, needed for the playground |
| Checkpoints | Private Hugging Face repository | Private | During training |
| Kaggle notebooks | Kaggle | Apache 2.0 | Phase 15 |
| Public demo | Static Hugging Face Space | Apache 2.0 for code. The documentation keeps its own licenses | Phase 15 |

The names depend on the name check in Phase 0. Nothing becomes public without your yes.

---

## 14. Repository structure

```
ForgeON/
  PROJECT_CONTEXT.md  DECISIONS.md  ROADMAP.md  PHASE_PROMPTS.md
  README.md  LICENSE  pyproject.toml  uv.lock
  src/forgeon/
    config.py  runlog.py  devices.py  cli.py   settings, run records, device setup, commands
    data/        sources, cleaning, exclusions, duplicates, manifests
    tokenizer.py
    model/       encoder, pooling, weight conversion
    train/       loss, sharded step, optimizer, loader, checkpoints, objectives
    mining/      BM25 and dense negatives, filters
    distill/     teacher embeddings, projection
    evaluate/    metrics, benchmark loaders, search, bootstrap, sealed-test guard
    export/      PyTorch, ONNX, INT8, speed tests
    search/      chunking, ingestion, indexes, hybrid ranking, local API
  web/           React app for Search, Compare and Bench
  configs/       model, data, training and experiment settings
  notebooks/kaggle/   thin notebooks that call the package
  ml_pipeline/   approval record, analysis notebooks and figures required by your plugin
  results/       JSON result files, kept in Git
  data/          manifests only. Large files stay out of Git
  docs/          the other knowledge-base documents
  tests/
```

- **One package, no copies.** Notebooks and apps call the same functions as the tests.
- **Settings live in YAML files.** An unknown setting is an error, and every run records the hash of its settings.
- **Large files stay out of Git.** Data goes to private Kaggle datasets, weights to Hugging Face.
- **Local analysis uses marimo notebooks**, as your plugin requires. Kaggle needs regular Jupyter notebooks.
- **The folder path contains a space.** Python, Node and Git handle it, so quote the path in scripts. Move the project only if a tool breaks.

| Document | Created in | Holds |
|---|---|---|
| docs/DATASETS.md | Phase 0 | Source, version, license, role and limits of each dataset |
| docs/COMPUTE_BUDGET.md | Phase 0 | Planned caps and measured use |
| docs/CURRENT_STATUS.md | Phase 0 | Current phase, open problems, next step |
| docs/EXPERIMENTS.md | Phase 2 | Every run, including failed ones |
| docs/ARCHITECTURE.md | Phase 3 | Model, training and app design as built |
| docs/BENCHMARKS.md | Phase 4 | Tables generated from result files |
| docs/LIMITATIONS.md | Phase 5 | Known weaknesses and exposure caveats |
| docs/INTERVIEW_NOTES.md | Phase 1 | Your own explanations, topic by topic |

---

## 15. Phase-wise implementation roadmap

| Phase | What it delivers | Approval | TPU cap in hours (7 / 14 / 21 days) |
|---|---|---|---|
| 0. Research and feasibility | Approved plan, TPU access | This plan | 0 |
| 1. Repository and TPU environment | Installable project, one proven TPU session | | 1 / 1 / 1 |
| 2. Data and benchmarks | Clean text, trusted evaluation, sealed tests | Gate A | 0 |
| 3. Tokenizer and encoder | An encoder that matches BERT exactly | Gate B | 0 |
| 4. Distributed training | A correct, resumable training loop, plus baselines | | 2 / 3 / 3 |
| 5. Pretraining and scratch training | The value of pretraining, measured | | 9 / 12 / 18 |
| 6. Hard negatives | Best negative recipe, control passed | | 2 / 5 / 7 |
| 7. Distillation | First release candidate | | 0 / 10 / 12 |
| 8. Domain adaptation | Technical release candidate | | 0 / 3 / 4 |
| 9. Evaluation and ablations | Complete dev results, frozen candidates | | 0 / 1 / 3 |
| 10. Optional scaling | Nano, then Small | | Fourth week: 14 |
| 11. Compression and sealed test | INT8 models and final results | Gate C | 0 |
| 12. ForgeON Search | Local search app | | 0 |
| 13. ForgeON Bench | Dashboard and public demo | | 0 |
| 14. SDK and RAG | MultiModelRAG comparison | | 0 |
| 15. Public release | Published models, code and report | Gate D | 0 |
| 16. Interview preparation | You can defend every decision | | 0 |

**How to read a phase.** Effort has two parts. "Agent" is the writing time for the code, tests and notes if this assistant does the work, and test runs come on top. "You" is your own review and study time. Section 17 gives the basis for both. Each phase has an implementation prompt and a review prompt in [PHASE_PROMPTS.md](PHASE_PROMPTS.md).

**Rule for every phase:** the next phase starts only when all acceptance criteria hold and you can explain what was built. Record the evidence in docs/CURRENT_STATUS.md.

### Phase 0. Research and feasibility

**Objective.** Settle the questions only you can answer.

**Prerequisites.** None.

**Technical decisions.** Confirm D1 to D17, or change them now while changes are cheap.

**Files.** DECISIONS.md (approval line), docs/DATASETS.md, docs/COMPUTE_BUDGET.md, docs/CURRENT_STATUS.md. No code.

**Steps**

1. Read this plan and approve it or ask for changes. Record the approval and its date in DECISIONS.md.
2. Complete Kaggle's identity check. Confirm that TPU v5e-8 can be selected, and note the weekly quota shown.
3. Say whether the name check may run. If so, look up "forgeon" on PyPI, Hugging Face and GitHub.
4. Create access tokens for Hugging Face and GitHub yourself, and store them in Kaggle Secrets. Never paste one into a file or a chat.
5. Turn Section 7 into docs/DATASETS.md, with one entry per source.
6. Check once more for newer models of this size (D4).

**Dependencies.** Kaggle, Hugging Face and GitHub accounts.

**Tests.** Every dataset link opens, and every entry has a source, license, size and role.

**Acceptance criteria**

- P0-AC1: the plan is approved, with a date.
- P0-AC2: TPU v5e-8 can be selected in your account.
- P0-AC3: docs/DATASETS.md is complete.
- P0-AC4: the name result is recorded, or the check is marked as declined.

**Effort.** Agent: 1 to 2 minutes. You: 1 to 3 hours, mostly reading [Estimate].

**Compute.** None.

| Risk | Recovery |
|---|---|
| You prefer not to do the identity check, or it fails | Plan around Kaggle's T4 x2 GPUs, with about 30 hours a week. Keep the 14-day scope, and drop Nano, Small and repeated seeds |
| The name is taken | Keep ForgeON as the project title and publish under a longer package name |

**Go or no-go.** Go when P0-AC1 and P0-AC2 hold.

### Phase 1. Repository and TPU environment

**Objective.** A project that installs on Windows and Linux, and proof that a Kaggle TPU session works from start to saved file.

**Prerequisites.** Phase 0.

**Technical decisions.** Pin local versions to Kaggle's image, not to the newest releases: Python 3.12, JAX 0.7.2 and Flax 0.12, unless the smoke test finds others. Metrics go to local JSON files. The repository stays private until Phase 15.

**Files.** pyproject.toml, uv.lock, LICENSE, README.md, CI workflow, src/forgeon/ (config, runlog, devices, cli), configs/smoke.yaml, notebooks/kaggle/00_smoke.ipynb, tests/, docs/INTERVIEW_NOTES.md.

**Steps**

1. Create the repository and a Python 3.12 environment with uv. Your laptop has Python 3.10 and 3.13 [Measured], and uv can install 3.12.
2. Write the settings loader. Unknown settings are errors, and every config gets a hash.
3. Write the run record: settings, code version, package versions, hardware, data checksums, and metrics as JSON lines.
4. Write the device setup, which reads the hardware type and device count when it starts.
5. Test sharded code on [eight simulated CPU devices](https://github.com/jax-ml/jax/blob/main/docs/201/placement.md).
6. Write the smoke notebook. It records chip type, device count, memory, CPU count, disk space, versions and quota used, times a BF16 calculation across all chips, and saves a file to a private repository.
7. Run it twice, so the second session reads what the first one saved.

**Dependencies.** uv, JAX, Flax, Optax, Orbax, PyYAML, pytest, Ruff.

**Tests.** Unknown settings are rejected, equal settings give equal hashes, a sum over eight simulated devices matches one device, and a run record has every required field.

**Acceptance criteria**

- P1-AC1: a fresh copy installs and passes all tests on Windows and in Linux CI.
- P1-AC2: the notebook sees eight TPU devices, and the cross-device result is correct.
- P1-AC3: docs/COMPUTE_BUDGET.md holds the measured memory, CPU count, disk, versions, queue wait and quota used.
- P1-AC4: the second session reads the first one's file.

**Effort.** Agent: about 3 minutes. You: 1 to 2 hours [Estimate].

**Compute.** Up to 1 TPU hour.

| Risk | Recovery |
|---|---|
| No TPU session starts within 48 hours | Run the notebook on T4 x2 and leave a TPU job queued overnight |
| Kaggle's image has newer versions | Pin to what it has, then rerun the tests |
| A package fails on Windows | Run the tests in a Linux container. Docker is already installed |

**Go or no-go.** Go when all four criteria hold. If the TPU cannot be used at all, stop and agree on the GPU version with you.

### Phase 2. Dataset and benchmark infrastructure

**Objective.** Documented training text that does not overlap the benchmarks, and an evaluation tool that reproduces published scores.

**Prerequisites.** Phase 1.

**Technical decisions.** Dev and sealed sets are separate (D10). Sources and exclusions follow D12. The raw sources total about 83 GB and your laptop has 59 GB free [Measured], so large files are processed on Kaggle's CPU sessions. BM25 uses the bm25s package. For MS MARCO it uses [Anserini's published numbers](https://github.com/castorini/anserini/blob/master/docs/experiments-msmarco-passage.md).

**Files.** src/forgeon/data/, src/forgeon/evaluate/, ml_pipeline/ (PIPELINE.md, 01_eda.py, 02_prep.py), notebooks/kaggle/01_prepare_text.ipynb, data/manifests/, docs/EXPERIMENTS.md.

**Steps**

1. Load a 1% sample of each source without changing it. Build a table with one row per text: source, site, date, license, length, language and role. Profile it.
2. Draw the figures your plugin requires, and explain each in one or two sentences.
3. Write the problem contract: rank passages for a query, one query at a time, with the metrics and limits in Section 9. **Gate A: you approve it.**
4. Clean the text. Keep code blocks, drop very short and non-English texts, remove near-duplicates, and report counts before and after each rule.
5. Apply the leakage rules in Section 7.
6. Load every benchmark into one format. Write the metrics, the window rule and the paired bootstrap.
7. Check the evaluation tool against published BM25 and MiniLM scores on the three dev forums and SCIDOCS, and against published BM25 scores on FreshStack.
8. Seal the test sets: store checksums, refuse to load them before the final run, and log every access.
9. Freeze ForgeON-Docs: the six documentation sets at fixed versions, and the questions you choose.
10. Compare all training text with all benchmark queries and documents, and remove matches.

**Dependencies.** datasets, bm25s, sentence-transformers, freshstack (the official evaluator), marimo, matplotlib, and your plugin's guard library.

**Tests.** Metrics match hand-worked examples and a second library. The bootstrap gives the right interval on made-up data. Planted examples from excluded sites are removed. A sealed set refuses to load.

**Acceptance criteria**

- P2-AC1: BM25 and MiniLM land within 0.005 NDCG@10 of their published scores on all four sets, and BM25 lands within 0.02 α-nDCG@10 on each FreshStack topic.
- P2-AC2: no exact match remains between training and benchmark text, and the removed near matches are listed.
- P2-AC3: ordinary evaluation commands cannot open a sealed set.
- P2-AC4: every source has a manifest with link, version, license, counts and checksum.
- P2-AC5: at least 50 questions are frozen, each with a link and a date after 2 December 2022.
- P2-AC6: Gate A is approved in ml_pipeline/PIPELINE.md.

**Effort.** Agent: about 7 minutes. You: 4 to 6 hours, half of it choosing questions [Estimate].

**Compute.** No TPU. Kaggle CPU sessions for text, and about 3 GPU hours for the check [Estimate].

| Risk | Recovery |
|---|---|
| Published scores are not reproduced | Compare tokenization, cut-off length, prompts and pooling with the published settings. No other result counts until this is fixed |
| Cleaning the full text takes too long | Process only as much FineWeb-Edu as the Phase 5 pilot asks for |
| An excluded site slips through | Fix the filter, rebuild, and rerun the overlap check. Discard any model trained on the bad data |

**Go or no-go.** No-go while P2-AC1 or P2-AC2 fails.

### Phase 3. Tokenizer and encoder

**Objective.** A tokenizer and encoder that match BERT, so weights can move between JAX, PyTorch and ONNX.

**Prerequisites.** Phase 2 and Gate A.

**Technical decisions.** WordPiece with 16,384 lowercase tokens and BERT's special tokens, which load in standard BERT tools and in the browser. Lowercasing loses differences such as `List` and `list`. That is the price of a fair comparison with MiniLM. One encoder loads MiniLM, the teacher and ForgeON, because all three are BERT models with the same activation and normalization settings.

**Files.** src/forgeon/tokenizer.py, src/forgeon/model/, configs/model/, docs/ARCHITECTURE.md, tests/.

**Steps**

1. Train the tokenizer on 1 to 2 GB of cleaned training text, and nothing else.
2. Compare token counts with MiniLM's tokenizer on the documentation text. If ForgeON needs over 10% more, switch to 24,576 tokens (D7).
3. Build the encoder, mean pooling and normalization.
4. Write the converter for Hugging Face BERT files, in both directions.
5. Load MiniLM and the teacher, and compare every output with PyTorch.
6. Write the model rationale your plugin asks for. **Gate B: you approve it.**
7. Tokenize the training text into fixed-size files.

Two library defaults would break the match without any error. JAX's GELU is [approximate by default](https://github.com/jax-ml/jax/blob/main/jax/_src/nn/functions.py), while BERT uses the exact form. Flax's layer normalization [defaults to an epsilon of 1e-6](https://github.com/google/flax/blob/main/flax/nnx/nn/normalization.py), while BERT uses 1e-12.

**Dependencies.** tokenizers, safetensors, Flax, and PyTorch with transformers for comparison only.

**Tests.** Parameter counts, output comparison, the effect of padding, and tokenizer output on 10,000 texts.

**Acceptance criteria**

- P3-AC1: parameter counts are exactly 11,714,304, 17,037,696 and 33,740,288.
- P3-AC2: for MiniLM and the teacher, no output differs from PyTorch by more than 1e-4 in FP32 on a CPU.
- P3-AC3: adding padding changes an embedding by at most 1e-5.
- P3-AC4: the token-count comparison is recorded and the vocabulary size is final.
- P3-AC5: Gate B is approved in ml_pipeline/PIPELINE.md.

**Effort.** Agent: about 5 minutes. You: 3 to 4 hours, because the encoder is the part to know best [Estimate].

**Compute.** No TPU. Kaggle CPU sessions for tokenizing.

| Risk | Recovery |
|---|---|
| Outputs do not match | Compare layer by layer and fix the first difference |
| The vocabulary splits text too much | Use the 24,576-token fallback, which makes Tiny 20.18M |

**Go or no-go.** No training until P3-AC2 and P3-AC5 hold.

### Phase 4. Distributed contrastive training

**Objective.** A training loop that is proven correct on eight devices, can stop and resume, and has a measured speed.

**Prerequisites.** Phase 3 and Gate B.

**Technical decisions.** InfoNCE over the global batch, with scores in FP32. A small data loader of ForgeON's own, whose position is two integers. Orbax for checkpoints. The training command refuses to start unless Gate B is approved, because your plugin's automatic check does not recognize JAX training (D16).

**Files.** src/forgeon/train/, configs/train/, notebooks/kaggle/02_train.ipynb, docs/BENCHMARKS.md, tests/.

**Steps**

1. Write the loss and check it against an example worked by hand.
2. Write the sharded training step and compare it with a single device.
3. Add the data loader, optimizer, learning-rate schedule and gradient clipping.
4. Add checkpoints, uploads and resuming.
5. Add the masked-word objective that Phase 5 needs.
6. Overfit 256 pairs on your laptop.
7. Measure all nine baselines on the dev sets, on Kaggle's GPUs. Confirm the target levels in DECISIONS.md.
8. Run a TPU pilot at batch 512, 1,024 and 2,048. Record speed, memory, input wait, compile time and the share of peak speed reached.
9. Stop a run on purpose, then resume it in a new session.

**Dependencies.** Optax, Orbax, huggingface_hub.

**Tests.** Loss value, gradient agreement, resume agreement, masking of repeated passages, compile count, and refusal without Gate B.

**Acceptance criteria**

- P4-AC1: loss and gradients on eight simulated devices match one device within a relative 1e-5.
- P4-AC2: on a CPU, 100 steps, a restart and 100 more steps give the same result as 200 steps, within the same tolerance.
- P4-AC3: the model memorizes 256 pairs, with the right passage first for at least 99% of queries.
- P4-AC4: the number of compilations equals the number of input shapes.
- P4-AC5: on the TPU, a new session resumes at the right step and the loss continues without a jump.
- P4-AC6: waiting for input takes under 10% of step time.
- P4-AC7: dev results exist for all nine baselines, and the target levels are confirmed.

**Effort.** Agent: about 7 minutes. You: 3 to 5 hours [Estimate].

**Compute.** Up to 3 TPU hours (2 in the 7-day plan), and about 8 GPU hours for baselines [Estimate].

| Risk | Recovery |
|---|---|
| Gradients differ between eight devices and one | Shrink to two devices and four pairs. Check that every score uses the full batch and that no gradient is cut off |
| The TPU waits for data | Use larger files and more loading threads, or shorter inputs |
| Uploads fail | Keep local copies, retry, and stop the run early enough to upload before the session ends |

**Go or no-go.** P4-AC1, P4-AC2 and P4-AC5 are absolute.

### Phase 5. Pretraining and scratch training

**Objective.** Pretrain ForgeON-Tiny, then measure how much pretraining helps (Experiments A and B).

**Prerequisites.** Phase 4.

**Technical decisions.** Masked-word training on 15% of tokens in 256-token blocks. The pilot sets the amount of text so that the run fits its cap. The three starting points get the same data, steps and number of learning-rate trials.

**Files.** configs/experiments/ (a, b, control), docs/LIMITATIONS.md, results/.

**Steps**

1. Pilot for 30 to 45 minutes. Choose the learning rate, measure tokens per second, and set the amount of text.
2. Give the pilot weights and random weights a short contrastive run. If pretraining shows no gain, stop and rethink (D3).
3. Run the main pretraining in one session.
4. Train from random, pretrained and MiniLM weights. Follow progress on the reduced MS MARCO dev set.
5. Score each final model once on MS MARCO dev, and on the technical and general dev sets.
6. Record results, cost and a short conclusion in docs/EXPERIMENTS.md.

**Dependencies.** None new.

**Tests.** The masking rate and the kinds of replacement match the settings. The three configs differ only where they should.

**Acceptance criteria**

- P5-AC1: pretraining finishes within its cap, with its held-out loss recorded.
- P5-AC2: the three configs differ only in starting weights, tokenizer and chosen learning rate.
- P5-AC3: results for all three have 95% intervals on every dev set.
- P5-AC4: in the 21-day plan, each start has three seeds and the spread is reported.

**Effort.** Agent: about 4 minutes. You: 2 to 3 hours [Estimate].

**Compute.** 9, 12 or 18 TPU hours: 6 or 9 for pretraining, plus 3 per round of three starts.

| Risk | Recovery |
|---|---|
| Training becomes unstable | Go back to the last good checkpoint and halve the learning rate |
| The session ends early | Resume from the last upload |
| Pretraining shows no gain | Check the control. If MiniLM's weights do help, pretrain longer. If they don't either, look for a pipeline bug |

**Go or no-go.** Go if pretrained weights beat random ones with an interval above zero. Otherwise go on only when the control shows that the pipeline works.

### Phase 6. Hard-negative training

**Objective.** Find the best kind of negative, and prove the pipeline with the control (Experiment C).

**Prerequisites.** Phase 5.

**Technical decisions.** Each run adds one negative per query to the in-batch negatives. BM25 and dense negatives, and the scores for filtering, come from the public MS MARCO file. The filter drops a negative if its cross-encoder score is within 3 points of the labeled passage [Assumption].

**Files.** src/forgeon/mining/, configs/experiments/ (four negatives, control), results/.

**Steps**

1. Turn the 11.6 GB file into small arrays: up to eight candidates of each kind per query, with scores.
2. Write the sampler, and log how many candidates the filter removes.
3. Read 50 random hard negatives yourself and count how many are actually relevant.
4. Train the four versions from the pretrained weights with equal steps. The 7-day plan trains only the filtered one.
5. Train the control with filtered negatives and score it on MS MARCO dev.
6. Write down the recipe that Phase 8 will use.

**Dependencies.** None new.

**Tests.** No labeled passage appears as a negative. The filter behaves correctly on made-up scores. All four configs have equal steps and batch.

**Acceptance criteria**

- P6-AC1: the control reaches at least 0.310 MRR@10. [Published models of this kind](https://www.sbert.net/docs/pretrained-models/msmarco-v5.html) reach 0.3227.
- P6-AC2: every version trained has 95% intervals on every dev set.
- P6-AC3: the share of false negatives in the hand check is recorded.
- P6-AC4: the best research model is compared with BM25's 0.1892, the minimum target.

**Effort.** Agent: about 4 minutes. You: 2 to 3 hours [Estimate].

**Compute.** 2, 5 or 7 TPU hours.

| Risk | Recovery |
|---|---|
| The control stays below 0.310 | Stop everything else. Recheck the output match, masking, learning rate and negatives, then rerun |
| Hard negatives make results worse | Report it. Try mixing random and hard negatives once, then move on |

**Go or no-go.** No-go while P6-AC1 fails, because no ForgeON result can be trusted until it passes.

### Phase 7. Knowledge distillation

**Objective.** Align ForgeON with the teacher on open text, which gives the first release candidate (Experiment D).

**Prerequisites.** Phase 5's pretrained weights, and Phase 6 passed.

**Technical decisions.** Teacher embeddings are projected to 384 numbers (D13). Each text is cut to ForgeON's window before the teacher sees it, so ForgeON is never asked to match text it could not read. The teacher runs in ForgeON's own JAX encoder.

**Files.** src/forgeon/distill/, configs/experiments/ (alignment), data/manifests/ (alignment mix).

**Steps**

1. Before any training, score the teacher on the dev sets in four forms: full with its prompt, full without it, first 384 numbers, and projected to 384. Use the results to choose the target.
2. Build the mix of about 6 million texts, and prove that it holds no MS MARCO text and no excluded site.
3. Embed the texts on the TPU, project them, and store them (4.6 GB).
4. Pilot on 5% of the texts with three learning rates and two batch sizes.
5. Run the main alignment and keep the checkpoint with the best dev score.
6. Compare it with Phase 6's best model twice: at the checkpoint with equal training hours, and at the end.

**Dependencies.** None new.

**Tests.** The projection keeps the right directions on made-up data. Stored targets match freshly computed ones. The manifest check fails when an MS MARCO text is planted.

**Acceptance criteria**

- P7-AC1: teacher embeddings from JAX match PyTorch with a cosine of at least 0.9999 on 1,000 texts.
- P7-AC2: the four-form comparison is recorded before the main run.
- P7-AC3: the manifest shows no MS MARCO text and no excluded site.
- P7-AC4: dev results with intervals exist against BM25, MiniLM and Phase 6's best model.
- P7-AC5: the report states how close ForgeON comes to the projected teacher, as a percentage.

**Effort.** Agent: about 4 minutes. You: 2 to 4 hours [Estimate].

**Compute.** Up to 10 or 12 TPU hours: 3 for teacher embeddings, the rest for alignment.

| Risk | Recovery |
|---|---|
| Too few training steps. LEAF took about 6 million steps at batch 32. At batch 2,048, 30 passes give only about 88,000 | The pilot compares batch sizes at equal text. Use the smaller batch if it wins |
| The loss is still falling at the cap | Use the reserve for one more session |
| The projected teacher keeps under 95% of the full teacher's dev score | Ask you to approve LEAF's method instead: a trained layer of 295,680 parameters and 768-number embeddings |

**Go or no-go.** Go if ForgeON at least matches BM25's average on the general dev sets, or if the loss curve shows that a longer run would get there. If neither holds, the release model comes from labeled Stack Exchange pairs instead (Phase 8 from the pretrained weights).

### Phase 8. Domain adaptation

**Objective.** Improve technical retrieval without losing much general quality (Experiment E).

**Prerequisites.** Phases 6 and 7.

**Technical decisions.** Train on pairs of a title with an accepted or well-scored answer, and a title with its question text. Mine negatives with BM25 and the aligned model, and filter them with the teacher's scores. A cross-encoder trained on MS MARCO would bring that data into the release line. Keep part of the alignment loss so the model forgets less.

**Files.** src/forgeon/data/ (pairs), configs/experiments/ (adaptation), data/manifests/.

**Steps**

1. Build and check the pairs, favoring Python, ML and infrastructure tags.
2. Mine and filter negatives with Phase 6's recipe.
3. Train three versions: in-batch negatives only, with mined negatives, and with mined negatives plus part of the alignment loss.
4. Choose on the technical dev sets, within the limit on general loss.
5. Read 50 changed results and note what improved and what got worse.

**Dependencies.** None new.

**Tests.** All pairs date from 2 December 2022 or earlier, none come from an excluded site, and no answer appears as its own negative.

**Acceptance criteria**

- P8-AC1: the mean NDCG@10 on the three dev forums improves on Phase 7's model, with an interval above zero.
- P8-AC2: the general dev average falls by at most 0.01.
- P8-AC3: the pairs manifest and overlap report are clean.
- P8-AC4: the result is written up even if adaptation fails.

**Effort.** Agent: about 3 minutes. You: 1 to 2 hours [Estimate].

**Compute.** 3 or 4 TPU hours.

| Risk | Recovery |
|---|---|
| General quality drops too far | Fewer steps, a lower learning rate, or more of the alignment loss |
| No gain on the technical sets | One retry with different pairs, then stop |

**Go or no-go.** If P8-AC1 or P8-AC2 still fails after one retry, Phase 7's model becomes the final release, and the report says why.

### Phase 9. Evaluation and ablation studies

**Objective.** Complete the dev results, explain the failures, and freeze the release candidates.

**Prerequisites.** Phases 5 to 8.

**Technical decisions.** Dev sets only. The sealed test waits for Phase 11, so that compressed models are tested in the same run.

**Files.** ml_pipeline/03_model.py, ml_pipeline/04_eval.py, docs/EXPERIMENTS.md, docs/LIMITATIONS.md, results/.

**Steps**

1. Fill the gaps in the ablation tables: starting weights, negatives, teacher against labels, and general against adapted.
2. Measure embeddings cut to 256 and 128 numbers.
3. Test teacher-embedded documents with ForgeON-embedded queries, using the projected teacher. LEAF reports a small gain from this, and it needs no training.
4. Sort at least 100 failed queries into causes, such as wrong vocabulary, a long document, code, or a doubtful label.
5. Build the cost table: TPU hours against score for every model.
6. Freeze the release candidates with their checksums in DECISIONS.md.

**Dependencies.** None new.

**Tests.** Every table can be rebuilt from result files with one command.

**Acceptance criteria**

- P9-AC1: every ablation in the brief's Section 13 has a result or a stated reason for its absence.
- P9-AC2: every conclusion names the result file behind it.
- P9-AC3: at least 100 failures are sorted, with counts for each cause.
- P9-AC4: the release candidates are frozen.

**Effort.** Agent: about 4 minutes. You: 3 to 4 hours, mostly reading failures [Estimate].

**Compute.** 1 or 3 TPU hours for missing runs.

| Risk | Recovery |
|---|---|
| Results contradict each other between sets | Report each set separately and look for the cause in the failures |
| A bug turns up | Fix it, rerun everything it touched, and mark the old results as withdrawn |

**Go or no-go.** Go when the candidates are frozen. After this point, no training or tuning.

### Phase 10. Optional model scaling

**Objective.** Find out whether a smaller model is good enough, and only then whether a larger one is worth it (Experiment F).

**Prerequisites.** Phase 7, and a fourth week of TPU quota. This phase finishes before the sealed test in Phase 11.

**Technical decisions.** Nano starts from every second layer of Tiny and learns from the stored teacher targets. Small needs its own pretraining.

**Files.** configs/model/, configs/experiments/ (nano, small), results/.

**Steps**

1. Build Nano from Tiny's layers and align it, with a cap of 5 TPU hours.
2. Measure dev quality and CPU speed against Tiny and MiniLM.
3. Decide on Small with the rule below.
4. Report equal-data and equal-compute comparisons separately.

**Dependencies.** None new.

**Tests.** Nano's parameter count is exact, and its starting layers equal the chosen Tiny layers.

**Acceptance criteria**

- P10-AC1: Nano has dev results with intervals.
- P10-AC2: Nano's CPU speed is measured by Section 9's method, next to MiniLM's.
- P10-AC3: the decision about Small is recorded with its evidence.

**Effort.** Agent: about 2 minutes. You: 1 to 2 hours [Estimate].

**Compute.** Up to 5 TPU hours for Nano and 9 for Small.

| Risk | Recovery |
|---|---|
| Nano loses too much quality | Report the trade-off and don't release it |
| Small doesn't fit in the quota | Drop it. No other phase depends on it |

**Go or no-go.** Release Nano only if it keeps at least 90% of Tiny's dev score. Train Small only if Tiny's alignment loss has flattened while Tiny is still at least 10% below the projected teacher. That pattern suggests that size, not training, is the limit.

### Phase 11. Compression, deployment and the sealed test

**Objective.** Export and compress the frozen candidates, then run the final test once (Experiment G).

**Prerequisites.** Phase 9, and Phase 10 if it runs.

**Technical decisions.** Convert through the PyTorch BERT class (D1). INT8 uses the AVX2 setting. INT4 is dropped (D17). The sealed test covers all candidates and baselines in one run.

**Files.** src/forgeon/export/, ml_pipeline/04_eval.py, results/, docs/BENCHMARKS.md.

**Steps**

1. Export to PyTorch, sentence-transformers format and ONNX. Compare each step with the one before.
2. Make FP16 and INT8 versions. Measure quality on the dev sets.
3. Measure cut-down embeddings, and INT8 and binary indexes, on the dev sets.
4. Measure speed and memory by Section 9's method.
5. **Gate C: you approve the evaluation and the list of models to test.**
6. Finish the error analysis on dev sets.
7. Open the sealed test once and run every candidate and baseline.
8. Judge the ForgeON-Docs passages blind, and repeat 10% on a later day.
9. Generate docs/BENCHMARKS.md and fill in the target table.

**Dependencies.** sentence-transformers with its ONNX extra, and ONNX Runtime.

**Tests.** Output match at each export step, identical token IDs, a second sealed run is refused, and tables match the result files.

**Acceptance criteria**

- P11-AC1: every FP32 export step changes no output by more than 1e-4 on 1,000 texts. For FP16 and INT8, the average cosine to FP32 is recorded.
- P11-AC2: INT8 quality on dev sets is recorded. Release INT8 only if it loses at most 3%.
- P11-AC3: the speed table has p50, p95 and p99 from three separate processes.
- P11-AC4: the access log shows that the sealed test was opened once, for all systems together.
- P11-AC5: every pooled passage is judged, and your agreement with yourself is reported.
- P11-AC6: Gate C is approved before the sealed test.

**Effort.** Agent: about 4 minutes. You: 2 to 4 hours, plus 8 to 11 hours of judging [Estimate].

**Compute.** No TPU. About 10 GPU hours to run the baselines on the sealed sets [Estimate].

| Risk | Recovery |
|---|---|
| INT8 loses more than 3% | Try quantizing per channel, or leave the most sensitive layers in FP32. Otherwise release FP16 |
| The sealed run crashes partway | Fix the code, log the change, and run only the missing part. No model may change |
| Your two rounds of judging disagree a lot | Tighten the scoring guide with examples and judge that part again |

**Go or no-go.** After the sealed test, no model changes. A disappointing result goes into the report as it is.

### Phase 12. ForgeON Search

**Objective.** A local search app over the documentation and your own files.

**Prerequisites.** An exported model. Development can start with MiniLM as soon as Phase 2's corpus exists.

**Technical decisions.** One React app with a search interface (D14). Exact search, because a flat index is enough for 44,000 passages. pypdfium2 for PDFs (D15). SQLite for document records.

**Files.** src/forgeon/search/, web/, tests/.

**Steps**

1. Write chunking and the readers for PDF, TXT and Markdown.
2. Build the indexes and the document records.
3. Write the local API and the hybrid ranking.
4. Build the Search page with highlights, source links and timing.
5. Check keyboard use, contrast and offline operation.
6. Compare exact search with an approximate index (HNSW) once, for speed and lost results.

**Dependencies.** FastAPI, FAISS, bm25s, pypdfium2, ONNX Runtime, React, TypeScript, Vite, Tailwind CSS.

**Tests.** Readers on sample files, chunk limits, ranking equal to the benchmark tool's, deleted documents gone from results, and an end-to-end browser test.

**Acceptance criteria**

- P12-AC1: with the network off, you can add a PDF, a TXT and a Markdown file and find each by search.
- P12-AC2: every result shows its passage, source, location and rank.
- P12-AC3: over the documentation corpus, 95% of searches finish within 200 ms on your laptop, with encoding and search time shown separately.
- P12-AC4: every action works from the keyboard, and all text meets a contrast of 4.5 to 1.
- P12-AC5: for 50 queries, the app and the benchmark tool return the same top 10.

**Effort.** Agent: about 10 minutes. You: 2 to 3 hours [Estimate].

**Compute.** None.

| Risk | Recovery |
|---|---|
| PDF text comes out garbled | Show the extracted text before indexing, and keep Markdown as the reliable path |
| Interface work grows | Stop at the features in Section 11. Anything else goes on a later list |

**Go or no-go.** Go when P12-AC1, P12-AC2 and P12-AC5 hold.

### Phase 13. ForgeON Bench

**Objective.** Show the research clearly, and let anyone try the models in a browser.

**Prerequisites.** Phase 11 for final numbers, Phase 12 for the app.

**Technical decisions.** Pages read result files directly, and nobody types a number by hand. The public version is a static build (D14).

**Files.** web/, results/ (display schema), saved example queries.

**Steps**

1. Build the Benchmarks and Experiments pages from the result files.
2. Build the Compare page.
3. Write the browser search: Transformers.js for queries, an INT8 index for passages, and BM25 in TypeScript.
4. Choose about 20 saved examples, including at least five failures.
5. Make the static build and test it in a private Space.

**Dependencies.** Transformers.js, Recharts.

**Tests.** Displayed numbers equal the result files. Browser and local embeddings agree. The static build works without a server.

**Acceptance criteria**

- P13-AC1: every number on screen traces to a result file, checked automatically.
- P13-AC2: the static build works in Chrome, Edge and Firefox.
- P13-AC3: for 100 queries, browser embeddings match local INT8 embeddings with a cosine of at least 0.99.
- P13-AC4: the first view loads under 2 MB, and models download only after a click that shows their size.
- P13-AC5: at least five failures are shown and explained.

**Effort.** Agent: about 6 minutes. You: 2 to 3 hours [Estimate].

**Compute.** None.

| Risk | Recovery |
|---|---|
| Browser results differ from local ones | Compare token IDs first, then embeddings. If INT8 is the cause, ship FP16 to the browser |
| Loading is too slow | Offer fewer systems, or a smaller documentation set |

**Go or no-go.** If time is short, publish the static results pages without live search.

### Phase 14. SDK and RAG integration

**Objective.** Measure whether ForgeON helps a real RAG system.

**Prerequisites.** Phase 11's models and judged questions.

**Technical decisions.** MultiModelRAG switches models through its `EMBEDDING_MODEL_NAME` setting and a rebuilt index (D9). Use the ForgeON-Docs corpus and questions, because they already have judged passages. The generator and all other settings stay fixed.

**Files.** A branch in MultiModelRAG, results/, and src/forgeon/ for the wrapper if it proves useful.

**Steps**

1. Ask you before touching MultiModelRAG, then work on a branch.
2. Load the documentation corpus and build one index with MiniLM and one with ForgeON.
3. Compare retrieval, context precision and recall, latency, memory and index size.
4. Generate answers to the same questions with both. You judge correctness without knowing which is which.
5. Add the `forgeon` wrapper only if plain sentence-transformers proves awkward.

**Dependencies.** MultiModelRAG and its Gemini key. Generating about 100 answers uses your API quota, so ask first.

**Tests.** The two runs differ only in the embedding setting and the index.

**Acceptance criteria**

- P14-AC1: a settings comparison shows no other difference between the two runs.
- P14-AC2: retrieval and answer results have intervals.
- P14-AC3: MultiModelRAG's existing tests still pass, or it is noted that it has none.

**Effort.** Agent: 2 to 3 minutes. You: 2 to 3 hours [Estimate].

**Compute.** No TPU or GPU.

| Risk | Recovery |
|---|---|
| Better retrieval doesn't change the answers | Report it. With 50 questions, only large differences can show |
| MultiModelRAG breaks | The branch keeps the original untouched |

**Go or no-go.** Optional. Skip it if Phase 15 is at risk.

### Phase 15. Public release

**Objective.** Publish models, code, results and the report, so that anyone can check them.

**Prerequisites.** Phases 11 and 12, plus 13 and 14 if they are in the chosen plan.

**Technical decisions.** Released models use Apache 2.0, and the MS MARCO checkpoint uses CC BY-NC 4.0 (D6). README, model cards and report take their numbers from result files.

**Files.** README.md, model cards, the report, notebooks/kaggle/, ml_pipeline/PIPELINE.md (monitoring plan).

**Steps**

1. Generate the README and model cards from result files. Include limits and exposure caveats.
2. Scan the whole Git history for secrets and private paths.
3. Follow the instructions on a clean machine or container.
4. Write the report, with the structure in the brief's Section 20.
5. Write down what would trigger retraining, such as a much newer set of questions scoring clearly lower.
6. Record a short demo video.
7. **Gate D: you approve each publication**, then publish.

**Dependencies.** GitHub, Hugging Face and Kaggle accounts.

**Tests.** Links open, the model loads in a clean environment, and every number in the documents matches a result file.

**Acceptance criteria**

- P15-AC1: the final acceptance criteria in Section 22 hold.
- P15-AC2: a clean environment loads the published model and reproduces a published dev score within 0.002.
- P15-AC3: the secret scan is clean.
- P15-AC4: you approved every publication, with dates.

**Effort.** Agent: about 6 minutes. You: 4 to 6 hours [Estimate].

**Compute.** None.

| Risk | Recovery |
|---|---|
| A mistake appears after release | Publish a corrected version and a note. Never replace numbers silently |
| A license question comes up | Take the file down first, then resolve it |

**Go or no-go.** No publication without Gate D.

### Phase 16. Interview preparation

**Objective.** You can explain and defend every major decision without notes.

**Prerequisites.** It runs through the whole project and finishes after Phase 15.

**Technical decisions.** Learn each topic in the phase that uses it, not at the end.

**Files.** docs/INTERVIEW_NOTES.md.

**Steps**

1. After each phase, write its topics in your own words (Section 20).
2. Write four functions yourself, from memory: the InfoNCE loss, masked mean pooling, NDCG@10 and the paired bootstrap.
3. Prepare a two-minute and a ten-minute version of the project story, both including what failed.
4. Hold two mock interviews with an assistant that has read the results, and fix the weak answers.

**Dependencies.** None.

**Tests.** Your four functions pass the project's own tests.

**Acceptance criteria**

- P16-AC1: all 19 topics have notes in your own words.
- P16-AC2: you answer 20 random questions from Section 20 without notes.
- P16-AC3: your four functions pass.

**Effort.** Agent: 2 to 3 minutes. You: 6 to 10 hours [Estimate].

**Compute.** None.

| Risk | Recovery |
|---|---|
| You can't explain a component | Study it, simplify it, or remove it from the claims |

**Go or no-go.** Don't put a claim on your resume that you can't defend here.

---

## 16. Prompts and AI-assisted workflow

[PHASE_PROMPTS.md](PHASE_PROMPTS.md) has one implementation prompt and one review prompt for each phase. They are short because the project's documents hold the details, so any coding agent can start cold.

1. Open a new session in the project folder and paste the phase's implementation prompt.
2. The agent reads the documents and says what it will do. If that changes a decision, it stops and asks you.
3. It works on a branch, tests first.
4. Open another new session and paste the review prompt. The reviewer reports problems and does not edit.
5. Fix the findings, run every check, and record the evidence in docs/CURRENT_STATUS.md.
6. Explain the phase in your own words in docs/INTERVIEW_NOTES.md. Then move on.

This works the same way in Claude Code and Codex. "Standard" below means a fast, lower-cost coding model, and "strongest" means the best reasoning model you have.

| Phases | Implementation | Review | Why |
|---|---|---|---|
| 0, 1, 14, 15, 16 | Standard | Standard | Setup and writing, where mistakes are easy to see |
| 2 | Standard | Strongest | Leaks and metric errors give no error message |
| 3, 4, 7 | Strongest | Strongest | Small numerical mistakes don't crash. They quietly lower scores |
| 5, 6, 8, 10 | Standard | Strongest | Mostly settings on tested code, but the conclusions need care |
| 9, 11 | Strongest | Strongest | They decide what the project claims, and the sealed test cannot be repeated |
| 12, 13 | Standard | Standard | Bugs are visible on screen |

---

## 17. Compute and storage budget

### TPU hours

These are caps, not predictions. A job that reaches its cap stops and saves.

| Phase | 7 days | 14 days | 21 days | Fourth week |
|---|---|---|---|---|
| 1. Smoke test | 1 | 1 | 1 | |
| 4. Pilots | 2 | 3 | 3 | |
| 5. Pretraining | 6 | 9 | 9 | |
| 5. Three starting points | 3 | 3 | 9 | |
| 6. Hard negatives and control | 2 | 5 | 7 | |
| 7. Teacher embeddings and alignment | | 10 | 12 | |
| 8. Adaptation | | 3 | 4 | |
| 9. Missing ablations | | 1 | 3 | |
| 10. Nano, then Small | | | | 14 |
| Reserve | 6 | 5 | 12 | 6 |
| **Total** | **20** | **40** | **60** | **20** |

Unused hours don't carry over to the next week [Assumption], so weekly use matters as well as the total. The 14-day plan uses 16 hours in week one and 19 in week two. The 21-day plan uses 16 in each week.

### Does each job fit its cap?

This table does not estimate speed. It asks how slow the chips could run before a job missed its cap. The pilots in Phases 4 and 5 measure the real speed.

| Job | Time allowed | Share of peak speed needed |
|---|---|---|
| Pretraining on 5 billion tokens | 8.5 hours | 0.8% |
| One contrastive run with an added negative, 10 passes | 0.9 hours | 2.0% |
| Teacher embeddings for 6 million texts | 2.5 hours | 1.5% |
| Alignment, 10 passes over 6 million texts | 8.5 hours | 1.8% |
| Alignment, 30 passes over 6 million texts | 8.5 hours | 5.3% |
| Encoding all 8.84 million MS MARCO passages | 0.25 hours | 1.9% |

If a pilot falls short of the share needed, cut the amount of text. Alignment is the tightest. LEAF had 100 hours on one A100, which is about 20 hours on this TPU if both reach the same share of their peak speed [Estimate]. Expect fewer than 30 passes.

### Estimates for each plan

| | 7 days | 14 days | 21 days | 30 days |
|---|---|---|---|---|
| Your time [Estimate] | 17 to 28 h | 39 to 63 h | 48 to 76 h | 49 to 78 h |
| Agent writing time [Estimate] | About 35 min | About 60 min | About 70 min | About 75 min |
| Training on the TPU, cap | 11 h | 28 h | 41 h | 55 h |
| Teacher embeddings, cap | None | 3 h | 3 h | 3 h |
| Smoke test and pilots, cap | 3 h | 4 h | 4 h | 4 h |
| Reserve | 6 h | 5 h | 12 h | 18 h |
| All TPU hours (chip-hours) | 20 (160) | 40 (320) | 60 (480) | 80 (640) |
| Compiling | Inside the caps. Allow 10 minutes per session [Assumption] and measure in Phase 4 | Same | Same | Same |
| Preparing data on Kaggle CPUs [Estimate] | 1 to 2 sessions | 2 to 3 sessions | 2 to 3 sessions | 2 to 3 sessions |
| Evaluation on Kaggle GPUs [Estimate] | About 5 h | About 21 h | About 21 h | About 22 h |
| Online storage [Estimate] | About 20 GB | Under 40 GB | Under 40 GB | Under 45 GB |

**Basis for the time estimates**

- **Agent:** this assistant writes about 1,000 tokens in 7 seconds, and the whole project needs roughly 600,000 tokens of code, tests and notes. Test runs come on top.
- **You:** reading code at about 300 lines an hour, studying each phase's topics, and judging a passage in 20 to 30 seconds [Assumption].
- **Waiting:** a TPU session may queue for 10 to 13 hours, so plan one long session per day. This sets the calendar more than anything else.

### Storage

| Where | What | Size |
|---|---|---|
| Private Kaggle datasets | 5 billion tokens of pretraining text | 10 GB |
| | Tokenized MS MARCO passages | 2.3 GB |
| | Teacher targets for 6 million texts | 4.6 GB |
| Private Hugging Face repository, with [100 GB free](https://huggingface.co/docs/hub/storage-limits) | Checkpoints of 204 MB. Keep the last two of each run, then only the final weights | Under 20 GB [Estimate] |
| Your laptop, with 59 GB free [Measured] | Benchmarks, models, Python and Node packages, the app | Under 10 GB [Estimate] |

Check Kaggle's limit for private datasets in Phase 1 [To measure].

---

## 18. Schedules

TPU jobs run unattended, mostly overnight, while other work continues. Quotas reportedly reset on Saturday at 00:00 UTC (D8), so start on a Saturday if you can.

### Seven days: minimum viable project

| Day | Build | You | TPU job |
|---|---|---|---|
| 1 | Phases 0 and 1 | Approve the plan, verify your identity, add tokens | Smoke test, 1 h |
| 2 | Phase 2, without ForgeON-Docs | Gate A | |
| 3 | Phase 3 | Gate B, study the encoder | |
| 4 | Phase 4, with BM25 and MiniLM as the only baselines | Study the loss | Pilots, 2 h. Pretraining overnight, 6 h |
| 5 | Phase 5 | Read the results | Three starts, 3 h |
| 6 | Phase 6, filtered negatives and control only | Read 50 negatives | Two runs, 2 h |
| 7 | Simple local search page, README from result files | Review, write notes | Reserve, 6 h |

The sealed sets stay closed in this plan. It reports dev results and says so, which leaves a clean path to the 14-day plan.

### Fourteen days: recommended

| Day | Build | You | TPU job |
|---|---|---|---|
| 1 | Phases 0 and 1 | Approve the plan, verify your identity, add tokens | Smoke test, 1 h |
| 2 | Phase 2: inspection, figures, evaluation tool | Gate A | |
| 3 | Phase 2: cleaning, exclusions, sealed sets | Choose questions | |
| 4 | Phase 3 | Gate B, study the encoder | |
| 5 | Phase 4: loss, sharding, resuming | Study the loss | Pilots, 3 h |
| 6 | Phase 4: baselines. Phase 5: pilot | Confirm the targets | Pretraining overnight, 9 h |
| 7 | Phase 5: comparison | Read the results | Three starts, 3 h |
| 8 | Phase 6 | Read 50 negatives | Five runs, 5 h |
| 9 | Phase 7: teacher checks. Start Phase 12 | Write notes | Teacher embeddings, 3 h |
| 10 | Phase 12 | Try the app | Alignment overnight, 7 h |
| 11 | Phases 8 and 9 | Sort failures | Adaptation and gaps, 4 h |
| 12 | Phase 11 up to the sealed test | Gate C, start judging | |
| 13 | Finish Phase 12, results tables | Judge | |
| 14 | Phase 15: models and code only | Finish judging, Gate D | Reserve, 5 h across both weeks |

Week two has little slack. If every session waits 12 hours, compare two kinds of negatives instead of four.

### Twenty-one to thirty days: complete showcase

| Days | Build | You | TPU job |
|---|---|---|---|
| 1 to 7 | As in the 14-day plan | Same | 16 h |
| 8 to 9 | Phase 5: two more seeds for each start | Read the results | 6 h |
| 10 to 11 | Phase 6. Start Phase 12 | Read 50 negatives | 7 h |
| 12 to 14 | Phase 7: teacher checks. Finish Phase 12 | Try the app | Teacher embeddings, 3 h |
| 15 to 16 | Phase 7: alignment. Start Phase 13 | Study, write notes | 9 h |
| 17 to 18 | Phases 8 and 9 | Sort failures | 7 h |
| **Stop at 21:** 19 to 21 | Phase 11, then Phases 13 to 15 | Gate C, judging, Gate D | |
| **Go on to 30:** 19 to 23 | Phase 10 | Decide on Small | Up to 14 h |
| 24 to 27 | Phases 11, 13 and 14 | Gate C, judging | |
| 28 to 30 | Phases 15 and 16 | Gate D, mock interviews | |

The last three days of the 21-day version are crowded with judging, the report and the demo. If you want the RAG comparison and a careful report, plan for 30.

---

## 19. Risk register

Each phase lists its own risks. These are the ones that cut across phases.

| Risk | Chance | Impact | First sign | Response |
|---|---|---|---|---|
| No TPU access | Medium | High | Identity check declined, or TPU missing from the menu | Move to T4 x2 GPUs with the reduced scope in Phase 0 |
| Queues use up the calendar | High | Medium | A session waits over 12 hours | One long job each night. Move data and evaluation work to CPUs and GPUs. Cut Phase 6 to two kinds of negatives |
| A pipeline bug looks like a weak model | Medium | High | The control stays below 0.310 | Stop, then check output match, gradients and overfitting in that order |
| ForgeON loses to BM25 | Medium | Medium | Dev averages in Phase 7 | Report it, test the hybrid, and explain the failures. A well-controlled negative result still counts |
| Alignment works worse with a new tokenizer and short pretraining | Medium | High | The loss flattens far above the ceiling | Longer run, more query-like texts, smaller batches, then LEAF's trained layer |
| Training text overlaps a benchmark | Low | High | Overlap report | Remove it, retrain what it touched, and publish the incident |
| The sealed test is opened early | Low | High | Access log | Treat that set as a dev set and find a replacement |
| Interface work crowds out research | High | Medium | Phase 12 or 13 runs past its days | Freeze the feature list in Section 11 |
| You cannot explain a component | Medium | High | Your notes for the phase are thin | Pause and study, or simplify the component |
| One judge scores inconsistently | Medium | Medium | Low agreement on the repeated 10% | Tighten the guide, judge again, publish the agreement |
| Platforms change their rules | Medium | Medium | Kaggle or Hugging Face announcements | Versions are pinned, the demo can move to GitHub Pages, and training can move to GPUs |
| The laptop runs out of room | Medium | Low | Under 20 GB free | Keep raw data on Kaggle and delete old model files |

---

## 20. Interview preparation roadmap

Learn each topic in the phase that uses it. After each phase, write the explanation in your own words before moving on.

| Topic | Question to expect | What a good answer covers | Phase |
|---|---|---|---|
| Transformer encoders | "Walk me through one layer and count its parameters." | Attention mixes tokens, and the feed-forward part transforms each one. 12*d*² + 13*d* gives 1,774,464 per layer | 3 |
| Tokenization | "Why train your own 16,384-token vocabulary?" | It saves 5.4M parameters against MiniLM's 30,522 tokens, at the cost of more tokens per text. Quote the measured ratio | 3 |
| Attention | "What does the attention mask do?" | It hides padding, so an embedding doesn't depend on what else is in the batch. Attention cost grows with the square of the length | 3 |
| Embedding geometry | "Why normalize? Can you compare scores between models?" | At length 1, a dot product equals cosine similarity. Each model spreads its embeddings differently, so compare ranks, not scores | 4 |
| Contrastive learning | "What does the model learn from?" | It pulls a query toward its passage and away from the others. More and harder negatives carry more information, until some are false | 4 |
| InfoNCE | "Write the loss. Which negatives matter most?" | Cross-entropy over scores divided by the temperature. The gradient on each negative grows with its softmax probability, so near misses dominate | 4 |
| Temperature | "What happens at 0.01, and at 1?" | Low values focus on the hardest negatives and magnify false ones. High values treat all alike. Cosines only span -1 to 1, so scaling is what lets the model become confident | 4 |
| Distributed gradients | "How do you know they are right across eight chips?" | Every query is scored against passages on all chips, so gradients must cross chips. Eight devices match one device in a test | 4 |
| TPU execution | "What limited your speed?" | Fixed shapes, BF16 and a fast input pipeline. Quote the measured share of peak speed and its cause | 4 |
| JAX and XLA | "What triggers recompilation?" | A new input shape or type. JAX traces a function, compiles it, and reuses the result for the same shapes | 4 |
| Retrieval evaluation | "Why NDCG@10, and what does your interval mean?" | It rewards relevant results near the top. The bootstrap covers the choice of queries, and seeds cover training luck | 2 |
| Hard-negative mining | "Which negatives helped, and why?" | Random ones become too easy. Mined ones look right but are wrong. Use the results of Experiment C | 6 |
| False negatives | "How many of your negatives were relevant?" | MS MARCO labels few of the relevant passages. Quote the hand-checked share and the filter's effect | 6 |
| Knowledge distillation | "Why match embeddings instead of labels?" | It needs no labels and copies the teacher's space. The projection sets a ceiling that was measured first | 7 |
| Experimental validity | "What could make your conclusion wrong?" | Leaks, tuning on test data, unequal tuning, a single seed, and baselines that saw the test sites | 9 |
| Quantization | "What does INT8 change, and why not 4-bit?" | Weights become 8-bit integers with a scale. MiniLM's 4-bit file is larger than its INT8 file. Compressing the index is a separate step | 11 |
| Model export | "What can go wrong between JAX and ONNX?" | GELU form, normalization epsilon, masking and pooling. Each step was compared on 1,000 texts | 11 |
| Approximate search | "Why not HNSW?" | It skips most vectors and can miss results. At 44,000 passages exact search is fast enough. Quote both measurements | 12 |
| RAG retrieval quality | "Did better retrieval improve the answers?" | Retrieval and answers are measured separately with the same generator. Say how large a difference 50 questions can show | 14 |

**Write these yourself, without an agent:** the InfoNCE loss, masked mean pooling, NDCG@10 and the paired bootstrap. They are short, and they are what an interviewer is most likely to ask you to write.

---

## 21. Minimum viable project

The seven-day version is complete when:

1. The tokenizer and the 17.04M-parameter encoder exist, and the encoder matches BERT's outputs.
2. Training runs on eight TPU chips and resumes after a stop.
3. Random, pretrained and MiniLM starts are compared with 95% intervals.
4. The control reaches 0.310 MRR@10 on MS MARCO dev.
5. ForgeON, BM25 and MiniLM are compared on the technical and general dev sets.
6. A local page searches the documentation with all three.
7. The README takes its numbers from result files and says that they are dev results.

It leaves out alignment, adaptation, INT8, ForgeON-Docs and any public release.

**What you could then claim:** "I trained a 17M-parameter embedding model from scratch on a TPU, proved the pipeline with a control run, and measured how much pretraining contributes." That already makes a solid interview story. It is also the fallback if the later phases run into trouble.

---

## 22. Final acceptance criteria

The complete project is done when all of these hold. Missing a target in Section 9 does not fail the project. Hiding it would.

**Research**

- F-AC1: every run has a config, seed, result file and TPU hours, including failed runs.
- F-AC2: the control passed, or the report explains the shortfall before drawing any conclusion about ForgeON.
- F-AC3: the sealed test was opened once, and the log shows it.
- F-AC4: all three technical benchmarks are reported with intervals, including unfavorable ones.
- F-AC5: the target table is filled in with measured values, each marked met or missed.

**Engineering**

- F-AC6: a fresh copy installs and passes its tests on Windows and Linux.
- F-AC7: an interrupted TPU run resumed correctly.
- F-AC8: JAX, PyTorch and ONNX outputs agree within the limits in Phase 11.
- F-AC9: INT8 quality, size, speed and memory are measured.

**Product**

- F-AC10: local Search works offline on your own files.
- F-AC11: the public demo runs without a server and shows failures as well as successes.
- F-AC12: every published number matches a result file, checked automatically.

**Release**

- F-AC13: model cards state license, training data, limits and exposure caveats.
- F-AC14: no secrets or private data appear in any repository.
- F-AC15: you approved each publication.

**Understanding**

- F-AC16: you can explain every major decision, what was considered, what failed and what the results show, without notes.

For the 14-day plan, F-AC11 is not required, and the report is replaced by the README and docs/EXPERIMENTS.md.
