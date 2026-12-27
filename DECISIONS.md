# ForgeON decisions

These seventeen decisions changed the original brief on 2026-12-27, before any code existed. D1 to D9 came first. D10 to D17 came from writing [ROADMAP.md](ROADMAP.md). Once approved, each stays in force until a later entry replaces it. [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) marks where each one applies.

**Approval:** approved by the project owner on 2026-12-27, D1 to D17 as written. Their words: "yes approve the plan and start phase 0".

Facts from outside sources are linked. Parameter counts are calculated. Thresholds, such as "10% more tokens" or "at most 3% loss", are judgment calls that pilots may correct.

## D1. Tiny copies MiniLM's encoder shape and claims size, not speed

- **Was:** 6 attention heads, an open choice of modern layers (RoPE, SwiGLU, pre-normalization), and an implied efficiency advantage.
- **Now:** a standard BERT-style encoder with [MiniLM's shape](https://huggingface.co/nreimers/MiniLM-L6-H384-uncased): 6 layers, 384 wide, 12 heads. The claim is 25% fewer parameters (17.04M against 22.71M).
- **Why:** both encoders hold 10.65M parameters, so Tiny should not be expected to run faster. Nearly all of its saving is the smaller vocabulary. Matching MiniLM on purpose brings three benefits:
  - MiniLM's published weights can run through ForgeON's own training code as a control (D3).
  - Score differences come from training, not architecture.
  - The trained weights load into the standard PyTorch BERT class for export.
- **Cost:** no modern architecture features to show.
- **Revisit if:** a pilot shows a clear gain from one of those features at the same size.

## D2. Targets are set against BM25 and frozen before training

- **Was:** 90% of MiniLM's NDCG@10 as a stretch target.
- **Now:** minimum, realistic and stretch levels, with BM25 as the main bar.
- **Why:** on 14 BEIR datasets, the [LEAF paper](https://arxiv.org/html/2509.12539v1) reports 42.5 for BM25 and 42.3 for MiniLM. 90% of MiniLM would be 38.1, well below keyword search. Beating BM25 everywhere would be too strict as a minimum, though. In the [BEIR study](https://arxiv.org/html/2104.08663v4), two much larger dense models trained on MS MARCO (TAS-B and ANCE) averaged 2.8% and 7.4% below BM25. The minimum therefore uses MS MARCO itself, where tuned BM25 scores [0.1892 MRR@10](https://github.com/castorini/anserini/blob/master/docs/experiments-msmarco-passage.md).
- **Correction, same day:** the stretch level was first set at 90% of arctic-embed-xs. On SciFact, FiQA and NFCorpus, [published scores](https://github.com/embeddings-benchmark/results) put that at 0.390, below BM25's 0.420, so it was easier than the realistic level. The stretch level is now MiniLM's average, 0.443.
- **Cost:** a harder bar, with a real chance of missing the realistic level.
- **Revisit if:** the baselines measured on development sets in Phase 4 differ a lot from the published scores. Once the main training starts, the levels stay fixed.

## D3. Language pretraining is mandatory, with a MiniLM control run

- **Was:** extensive pretraining was conditional, and its feasibility was an open question.
- **Now:** one main pretraining run, capped at a 9-hour TPU session. The same contrastive training then starts from random weights, from ForgeON's pretrained weights, and from MiniLM's published weights.
- **Why:** one of the brief's own research questions is how much pretraining contributes. Contrastive training from random weights alone is also expected to be weak, which is a hypothesis this comparison tests. The control tells a pipeline bug apart from a weak model. With teacher-filtered hard negatives, it should land near the [published 0.3227 MRR@10](https://www.sbert.net/docs/pretrained-models/msmarco-v5.html) for this architecture, because that model was trained on [the same kind of negatives](https://www.sbert.net/docs/pretrained-models/msmarco-v3.html).
- **Cost:** up to one TPU session, plus one extra contrastive run.
- **Revisit if:** a short pilot shows no gain from pretraining.

## D4. Stronger same-size baselines, and a different teacher

- **Was:** MiniLM was the only baseline near Tiny's size. The suggested teachers were BGE-base and E5-base.
- **Now:** [snowflake-arctic-embed-xs](https://huggingface.co/Snowflake/snowflake-arctic-embed-xs), [mdbr-leaf-ir](https://huggingface.co/MongoDB/mdbr-leaf-ir) and [bge-micro-v2](https://huggingface.co/TaylorAI/bge-micro-v2) join the baselines. The teacher is [snowflake-arctic-embed-m-v1.5](https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v1.5).
- **Why:** on the same 14 BEIR datasets as in D2, arctic-embed-xs scores 50.9 and the LEAF model 53.9, against 42.3 for MiniLM at the same size. bge-micro-v2 has 17.4M parameters, close to Tiny's 17.04M. The LEAF model learned from this teacher on MiniLM's backbone, so it shows what the method can reach. BGE-base stays as an independent upper reference.
- **Cost:** four more models to evaluate, and ForgeON will probably lose to mdbr-leaf-ir. The result to report is the size of that gap.
- **Revisit if:** a stronger model of this size appears before the baselines are frozen.

## D5. Three technical benchmarks

- **Was:** a technical benchmark was required but not defined. SciFact, FiQA and NFCorpus were the named test sets.
- **Now:** [FreshStack](https://arxiv.org/html/2504.13128v2), three [CQADupStack](https://github.com/D1Doris/CQADupStack) forums, and a hand-judged ForgeON-Docs set. SciFact, FiQA and NFCorpus only check general transfer.
- **Why:** those three cover science, finance and nutrition. Each new benchmark covers a weakness of the others:
  - FreshStack is independent and uses real questions, but its labels come from GPT-4o and a person checked only a LangChain sample.
  - CQADupStack has human labels and 2,454 queries, enough to detect smaller differences, but it matches questions to questions.
  - ForgeON-Docs tests the real use case, but it is small.
- **Caveat:** MiniLM and the snowflake-arctic models trained on Stack Exchange text, and mdbr-leaf-ir on some Stack Exchange queries, so their CQADupStack scores are probably inflated. Section 9 of ROADMAP.md gives the sources.
- **Cost:** hand-judging takes real effort, about 1,250 judgments if each of 50 questions pools about 25 passages. With 50 questions, only large differences can be detected.
- **Revisit if:** the evaluation code cannot reproduce published scores for one of them in Phase 2.

## D6. MS MARCO is for experiments only, and released models never use it

- **Was:** one line of models, probably trained on MS MARCO, with the release license undecided.
- **Now:** Experiments A to C use MS MARCO as research. Released models go from the pretrained encoder to teacher alignment to technical adaptation, on openly licensed text only. Released models and code use Apache 2.0. Any published MS MARCO-trained checkpoint uses CC BY-NC 4.0 with a research-only note. Of the three distillation methods in the brief, embedding alignment becomes the main one, score distillation becomes an optional research run, and ranking distillation is dropped.
- **Why:** [MS MARCO's terms](https://microsoft.github.io/msmarco/Notice.html) allow non-commercial research only and do not say how that applies to trained weights. IBM [avoided it](https://arxiv.org/html/2502.20204) for its Granite embedding models for the same reason, and released them under Apache 2.0. Teacher alignment makes this practical, because the LEAF method needs no relevance labels or hard negatives. It also gives a clean experiment: labeled hard negatives against a strong teacher, from the same starting encoder.
- **Cost:** released models cannot build on Experiment C's checkpoint. Only its negative-mining recipe carries over.
- **Revisit if:** the released model is clearly weaker than the research line.
- **Note:** this is a cautious reading of the terms, not legal advice. [Stack Exchange text](https://huggingface.co/datasets/HuggingFaceH4/stack-exchange-preferences) is CC BY-SA 4.0, so credit it wherever it is shown.

## D7. One vocabulary for every size, Nano added and Base dropped

- **Was:** Small and Base had larger vocabularies than Tiny. Small was listed at 34M parameters but came to 37.6M.
- **Now:** every size shares a 16,384-token vocabulary: Nano 11.71M, Tiny 17.04M, Small 33.74M. Nano has three layers and comes first. Base is dropped.
- **Why:** with one vocabulary, a size comparison measures the encoder and not the tokenizer, and tokenized data can be reused. Small also lands on its intended 34M. Nano has half of MiniLM's encoder, so it can support a speed claim, which larger models cannot. MiniLM's own 6-layer version was made by [keeping every second layer](https://huggingface.co/nreimers/MiniLM-L6-H384-uncased) of a 12-layer model, and Nano follows that recipe.
- **Cost:** a smaller vocabulary can split text into more tokens, which costs speed. The Phase 3 check limits that to 10%.
- **Revisit if:** the check fails. The fallback is 24,576 tokens, which makes Tiny 20.18M.

## D8. Plan around Kaggle's TPU limits

- **Was:** TPU v5e-8, with no limits stated.
- **Now:** v5e-8 stands. The planning ceilings are 20 hours a week, 9 hours per session and one batch session at a time. Runs must resume cleanly, save at least every 30 minutes, and read the TPU type at run time. Kaggle's T4 x2 GPUs are the fallback.
- **Why:** [Kaggle's documentation](https://www.kaggle.com/docs/tpu) confirms 20 hours a week and 9 hours per session, although it still describes the older v3-8. A [guide updated on 26 December 2026](https://fastero.com/blog/kaggle-gpu) reports v5e-8, puts the T4 x2 allowance at about 30 hours, and says both reset on Saturday at 00:00 UTC. A [developer's report](https://github.com/TranBaDat2607/claude-code-kaggle-grandmaster/issues/18) from October 2026 describes the one-session limit and queue waits of 10 to 13 hours, so waiting could shape the schedule more than computing.
- **Access:** Kaggle [requires identity verification](https://www.kaggle.com/discussions/product-announcements/670573) for TPUs, through an outside service called Persona. Only you can decide on that.
- **Cost:** the 14-day plan has at most 40 TPU hours, and queues can reduce that.
- **Revisit if:** the notebook settings show different numbers, or you decide against the identity check. The plan then moves to the T4 x2 GPUs.

## D9. Reuse MultiModelRAG and the sentence-transformers format

- **Was:** a custom SDK, an unnamed RAG project, and EdgeLM as a foundation.
- **Now:** released models use the sentence-transformers format, and the `forgeon` package is an optional thin wrapper. MultiModelRAG is the integration target. No EdgeLM code is assumed.
- **Why:** [sentence-transformers](https://github.com/huggingface/sentence-transformers/blob/main/docs/sentence_transformer/usage/custom_models.rst) loads a model from a local folder or the Hugging Face Hub and already covers most of what the SDK section asks for. MultiModelRAG loads its model through it by name, so switching takes one setting and a rebuilt index. It encodes queries and documents the same way, so ForgeON uses no prefixes. Neither RAG project calculates NDCG, MRR or Recall@k, so ForgeON's evaluation code serves both. For EdgeLM, only the roadmap was found on this machine.
- **Cost:** less custom SDK code to show.
- **Revisit if:** the EdgeLM code turns up. Its tokenizer training would be the first part worth reusing.

## D10. Separate development and sealed test sets

- **Was:** the benchmarks were listed without saying which results may guide decisions, and every baseline was to be measured on them in Phase 2.
- **Now:** all choices use development sets: held-out MS MARCO training queries, CQADupStack android, gis and wordpress, SciFact training queries, and the NFCorpus and FiQA development queries. FreshStack, CQADupStack programmers, unix and webmasters, ForgeON-Docs, and the SciFact, FiQA and NFCorpus test queries stay sealed until one final run in Phase 11. MS MARCO's own development set is reported once per research experiment. The one exception is BM25 on FreshStack in Phase 2, to check the evaluation code.
- **Why:** choosing between training runs on the same sets that get reported would make the results look better than they are.
- **Cost:** three forums can no longer count as test results, and nothing can be tuned after the final run.
- **Revisit if:** a sealed set is opened by mistake. It then becomes a development set and needs a replacement.

## D11. JAX with Flax NNX

- **Was:** JAX, Flax and Optax were proposed, with PyTorch/XLA still to be compared. Experiment tracking was W&B or a local alternative.
- **Now:** JAX with Flax NNX, Optax and Orbax, at the versions in Kaggle's TPU image. ForgeON has its own encoder and a small data loader. Metrics go to local JSON files.
- **Why:** PyTorch/XLA's [README](https://github.com/pytorch/xla) calls the project deprecated and names TorchTPU as its replacement. [TorchTPU](https://pytorch.org/blog/introducing-torchtpu/) was open-sourced in October 2026 and is not in [Kaggle's TPU image](https://github.com/Kaggle/docker-python/tree/main/tpu). In JAX, a loss over the whole global batch needs no hand-written communication. Transformers [dropped its JAX models](https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md) in version 5, so an own encoder is needed anyway.
- **Cost:** weights must be converted to PyTorch for release, and every conversion needs a comparison test.
- **Revisit if:** Kaggle's image drops JAX.

## D12. Stack Exchange text with titles, and a longer exclusion list

- **Was:** the HuggingFaceH4 preferences dataset, and three forum sites kept out of training.
- **Now:** Stack Overflow posts from [mikex86/stackoverflow-posts](https://huggingface.co/datasets/mikex86/stackoverflow-posts), and smaller sites from [Stack Exchange's own archive](https://archive.org/details/stackexchange) of April 2024. Only posts created on or before 2 December 2022 are used. All twelve CQADupStack sites and money.stackexchange.com stay out of training. [Natural Questions](https://huggingface.co/datasets/google-research-datasets/nq_open) adds short general queries. In technical adaptation, the teacher's scores filter the mined negatives.
- **Why:** the first dataset has question bodies but no titles, and titles are the closest thing to real search queries. Ready-made [title and answer pairs](https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_title_best_voted_answer_jsonl) have a non-commercial license. FiQA's documents were [crawled from Stack Exchange's investment posts](https://arxiv.org/html/2104.08663v4), which the first rules missed. Excluding all twelve forums keeps the whole CQADupStack benchmark usable. Filtering with a cross-encoder trained on MS MARCO would have brought that data into the release line.
- **Cost:** larger downloads, about 41 GB, which go to Kaggle and not to the laptop. Cross Validated, a good source of machine-learning text, is lost.
- **Revisit if:** either source disappears. The fallback is the preferences dataset with question bodies as queries.

## D13. Teacher embeddings are projected to 384 numbers

- **Was:** how to map the teacher's 768 numbers to ForgeON's 384 was left open.
- **Now:** a fixed projection onto the 384 directions that carry most of the teacher's embeddings, fitted on training texts. ForgeON learns to match the projected, normalized vectors. Query-like texts use the teacher's query prompt and passages do not, while ForgeON sees no prompt. Scores of the teacher alone on development sets, before any training, can change these choices.
- **Why:** [LEAF](https://arxiv.org/html/2509.12539v1) trains an extra layer and outputs 768 numbers. A fixed projection keeps ForgeON at 384 numbers and 17.04M parameters. No linear map through 384 numbers fits the sampled embeddings more closely in squared error. It also shows the best possible result before TPU time is spent.
- **Cost:** some of the teacher's quality is gone before training starts.
- **Revisit if:** the projected teacher keeps less than 95% of the full teacher's score on development sets. The fallback is LEAF's trained layer, which adds 295,680 parameters.

## D14. One app, with a public demo that runs in the browser

- **Was:** ForgeON Search, the playground and ForgeON Bench as separate demonstrations, on a Hugging Face Space.
- **Now:** one React app. On your laptop it uses a local FastAPI server. The public version is a static page that runs INT8 models in the visitor's browser. It loads four systems by default.
- **Why:** Hugging Face [requires a paid plan](https://huggingface.co/docs/hub/spaces-overview) for Spaces that run Python, while static ones are free. [Transformers.js](https://github.com/huggingface/transformers.js) runs quantized BERT models with the pooling ForgeON uses. MiniLM, BGE-small and mdbr-leaf-ir already publish compatible files of 23 to 34 MB. One app is also less work than three.
- **Cost:** a visitor downloads tens of megabytes before a first live search, and speed depends on their device, so demo timings are not benchmark results.
- **Revisit if:** browser results differ from local ones by more than a small amount.

## D15. pypdfium2 reads PDFs

- **Was:** PyMuPDF or a suitable alternative.
- **Now:** pypdfium2.
- **Why:** [PyMuPDF](https://pypi.org/project/PyMuPDF/) is licensed under the AGPL or a paid license, which conflicts with releasing ForgeON's code under Apache 2.0. [pypdfium2](https://pypi.org/project/pypdfium2/) uses BSD and Apache licenses and has Windows packages.
- **Cost:** fewer layout features.
- **Revisit if:** text comes out badly on common PDFs. pypdf, under a BSD license, is the next choice.

## D16. Four approval gates

- **Was:** acceptance criteria for each phase, without fixed points where you approve.
- **Now:** the gates of your ml-pipeline plugin apply. Gate A approves the data work and the problem definition (Phase 2), Gate B the model choice before any training (Phase 3), Gate C the sealed test (Phase 11) and Gate D each publication (Phase 15). Baselines are measured in Phase 4, after Gate B, instead of Phase 2.
- **Why:** the plugin blocks training code until Gates A and B are approved. Its automatic check does not recognize JAX training, so ForgeON's own training command checks for Gate B as well.
- **Cost:** four points where work waits for you.
- **Revisit if:** you switch the plugin off for this project.

## D17. INT4 is not tested

- **Was:** INT4 "if practically supported".
- **Now:** FP32, FP16 and INT8 only.
- **Why:** MiniLM's published 4-bit file is [54.6 MB, against 23.0 MB for INT8](https://huggingface.co/Xenova/all-MiniLM-L6-v2/tree/main/onnx). The likely reason is that the embedding table stays uncompressed, and more than a third of Tiny's parameters are in that table.
- **Cost:** none expected.
- **Revisit if:** the export tools learn to compress the embedding table to 4 bits.
