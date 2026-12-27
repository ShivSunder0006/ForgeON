# ForgeON phase prompts

Two prompts for each phase in [ROADMAP.md](ROADMAP.md): one to implement it and one to review it. Paste a prompt into a new session opened in the project folder. Don't use any of them before the plan is approved.

## Rules for every implementation prompt

Every implementation prompt relies on these rules. The agent reads them here.

1. Read PROJECT_CONTEXT.md, DECISIONS.md, docs/CURRENT_STATUS.md and the phase's section in ROADMAP.md before anything else. If docs/CURRENT_STATUS.md shows that an earlier phase is unfinished, stop and say so.
2. Build only this phase. Put ideas for later on a list in docs/CURRENT_STATUS.md.
3. Don't change a decision in DECISIONS.md. If one looks wrong, explain why and wait for an answer.
4. Write the test before the code it checks. Use small made-up data, so the local test suite finishes in about a minute.
5. Check current library documentation before using an API. Use the versions pinned in uv.lock.
6. Never invent a number. Every result comes from a file in results/, with its config hash, seed and code version.
7. Never open a sealed test set before Phase 11, and never start training without Gate B in ml_pipeline/PIPELINE.md.
8. Ask before anything leaves this computer for a public place, spends API quota, or changes another project. Private uploads to the project's own Kaggle and Hugging Face storage are fine once set up.
9. Never print, log or commit a token or key.
10. Finish by running all tests, updating docs/CURRENT_STATUS.md, and reporting each acceptance criterion as met or not met, with the command and output that prove it.

## Rules for every review prompt

1. Start in a new session. Read the same documents, then the changes on the phase's branch.
2. Don't edit files. Run the tests and checks yourself, and don't rely on the implementer's report.
3. For each acceptance criterion, state met, not met or not checked, with evidence.
4. List problems by severity, with the file, the line, and an example of what goes wrong.
5. End with one verdict: ready, ready after the listed fixes, or not ready.

---

## Phase 0. Research and feasibility

**Implementation**

```text
You are working on ForgeON. Follow "Rules for every implementation prompt" in PHASE_PROMPTS.md. Do Phase 0 of ROADMAP.md. It involves documents only, no code.

Create docs/DATASETS.md from Section 7 of the roadmap, with one entry per dataset: official link, version or date, license, size, role, limits, and leakage rules. Open every link and check the license on the page itself. Create docs/COMPUTE_BUDGET.md with the caps from Section 17 and empty columns for measured values. Create docs/CURRENT_STATUS.md with the phase, open questions and next step.

Then list what only I can do: approve the plan, complete Kaggle's identity check, create tokens, and decide on the name check. Look up "forgeon" on PyPI, Hugging Face and GitHub only if I say yes in this session.

Also look for embedding models of 30M parameters or fewer that were published after 27 December 2026. If one beats mdbr-leaf-ir, tell me instead of changing the baseline list yourself.
```

**Review**

```text
Review Phase 0 of ForgeON. Follow "Rules for every review prompt" in PHASE_PROMPTS.md.

Open every link in docs/DATASETS.md and compare the license and size with the page. Check that no non-commercial dataset is used in the release line, that all twelve CQADupStack sites and money.stackexchange.com are excluded, and that the 2 December 2022 cut-off is stated. Check that DECISIONS.md has a dated approval that I gave, not one an agent wrote by itself.
```

---

## Phase 1. Repository and TPU environment

**Implementation**

```text
You are working on ForgeON. Follow "Rules for every implementation prompt" in PHASE_PROMPTS.md. Do Phase 1 of ROADMAP.md, using the structure in Section 14.

Set up a Python 3.12 project with uv, pinned to the JAX and Flax versions in Kaggle's TPU image. Build a settings loader that rejects unknown keys and hashes each config, a run record written as JSON lines, and device setup that reads the hardware type and count at start-up. Add a command-line entry point, linting, tests and Linux CI. Don't write any model code.

Write notebooks/kaggle/00_smoke.ipynb. It must record chip type, device count, host memory, CPU count, free disk, package versions and session times. It must run a BF16 calculation across all chips and check the answer, then upload a small file to a private repository and read it back. Read tokens from Kaggle Secrets.

Test the sharded code on eight simulated CPU devices, so it runs on my Windows laptop. Tell me exactly which Kaggle settings to choose and what to run twice.
```

**Review**

```text
Review Phase 1 of ForgeON. Follow "Rules for every review prompt" in PHASE_PROMPTS.md.

Install from a fresh copy and run the tests. Check that versions match those recorded from the Kaggle session, that no device count is hard-coded, and that unknown settings fail with a clear message. Confirm from the saved notebook output that eight TPU devices were seen and that the second session read the first one's file. Search the whole Git history for tokens. Check that docs/COMPUTE_BUDGET.md contains measured values, not copies of the assumptions.
```

---

## Phase 2. Dataset and benchmark infrastructure

**Implementation**

```text
You are working on ForgeON. Follow "Rules for every implementation prompt" in PHASE_PROMPTS.md. Load the ml-pipeline skill if it is available. Do Phase 2 of ROADMAP.md, with the leakage rules in Section 7 and the protocol in Section 9.

Work in this order and stop at the gate:
1. Inspect a 1% sample of each source without changing it. Build the profile table and the required figures, and explain each figure in plain words.
2. Write the problem contract and show it to me. Wait for my yes before recording Gate A.
3. Build cleaning, exclusions, duplicate removal and manifests. Process large files on Kaggle CPU sessions, because my laptop has little free space.
4. Build benchmark loaders, NDCG, MRR, Recall, MAP, the best-window rule, exact search, BM25 and the paired bootstrap.
5. Reproduce published BM25 and MiniLM scores on CQADupStack android, gis and wordpress and on SCIDOCS, and published BM25 scores on FreshStack.
6. Seal the test sets with checksums, a refusal and an access log.
7. Give me a list of candidate Stack Overflow questions dated after 2 December 2022. I choose the final ones.

Plant examples from excluded sites, late dates and benchmark texts in the tests, and show that the filters catch them.
```

**Review**

```text
Review Phase 2 of ForgeON. Follow "Rules for every review prompt" in PHASE_PROMPTS.md. The biggest danger here is a mistake that gives no error.

Recalculate NDCG@10, MRR@10 and Recall for three queries by hand and compare. Check ties, queries with no relevant result, and graded relevance. Rerun the comparison with published scores and confirm the 0.005 limit. Try to load a sealed set through the ordinary commands. Search the frozen training text for excluded sites, for posts after 2 December 2022, and for 100 random benchmark queries. Check that long documents use the same window rule for every model, and that each baseline uses its own recommended prompt and pooling. Confirm that I approved Gate A.
```

---

## Phase 3. Tokenizer and encoder

**Implementation**

```text
You are working on ForgeON. Follow "Rules for every implementation prompt" in PHASE_PROMPTS.md. Load the ml-pipeline skill if it is available. Do Phase 3 of ROADMAP.md, with the calculations in Section 6.

Train a lowercase WordPiece tokenizer with 16,384 tokens on cleaned training text only. Compare token counts with MiniLM's tokenizer on the documentation text, and apply the 10% rule in D7.

Build one BERT-style encoder in Flax NNX that takes its shape from a config. Use exact GELU and a layer-normalization epsilon of 1e-12, because the library defaults differ from BERT. Convert weights to and from the Hugging Face BERT format.

Load nreimers/MiniLM-L6-H384-uncased and snowflake-arctic-embed-m-v1.5, and match PyTorch's outputs within 1e-4 in FP32 on a CPU. If they differ, compare layer by layer and fix the first difference. Don't loosen the limit.

Write the model rationale that the ml-pipeline skill asks for, show it to me, and wait for my yes before recording Gate B. Explain the encoder to me step by step, because I must be able to defend it.
```

**Review**

```text
Review Phase 3 of ForgeON. Follow "Rules for every review prompt" in PHASE_PROMPTS.md.

Derive the three parameter counts yourself and compare them with the code. Rerun the PyTorch comparison with new texts, including empty, very short and longer-than-256-token ones. Check that padding does not change an embedding, that pooling ignores padding and handles special tokens as BERT sentence models do, and that the tokenizer saw no benchmark or documentation text. Check that a converted model loads in plain transformers and gives the same result. Confirm that I approved Gate B.
```

---

## Phase 4. Distributed contrastive training

**Implementation**

```text
You are working on ForgeON. Follow "Rules for every implementation prompt" in PHASE_PROMPTS.md. Do Phase 4 of ROADMAP.md, with "How training handles the difficult parts" in Section 5.

Build the training loop in JAX with global sharded arrays. The InfoNCE loss must score every query against every passage in the global batch, in FP32, and hide other copies of the right passage. Compute in BF16 and keep weights in FP32. Use fixed input shapes only.

Write a small data loader whose position is an epoch and an index. Save weights, optimizer state, step, random state and position with Orbax at least every 30 minutes, and upload in the background to the private repository. Add the masked-word objective for Phase 5.

Prove these before using any TPU time: loss equal to a hand-worked example, gradients on eight simulated devices equal to one device within a relative 1e-5, resumed training equal to uninterrupted training, and 256 pairs memorized. The training command must refuse to start without Gate B.

Then measure the baselines on the dev sets using Kaggle's GPUs, show me the target levels to confirm, and prepare the TPU pilot and the stop-and-resume test.
```

**Review**

```text
Review Phase 4 of ForgeON. Follow "Rules for every review prompt" in PHASE_PROMPTS.md. Assume that something is subtly wrong with the gradients until you have shown otherwise.

Write your own small check of the loss and its gradient with finite differences. Compare eight simulated devices with one, using uneven texts and repeated passages. Check that no gradient is stopped across devices, that the temperature is applied once, and that padding has no effect. Test resuming in the middle of an epoch and across an epoch boundary. Look for changing shapes that would force recompilation. Confirm that the pilot's speed numbers exclude compile time and state the batch and lengths. Confirm that baselines used dev sets only.
```

---

## Phase 5. Pretraining and scratch training

**Implementation**

```text
You are working on ForgeON. Follow "Rules for every implementation prompt" in PHASE_PROMPTS.md. Do Phase 5 of ROADMAP.md, Experiments A and B in Section 8.

First run the pilot: three learning rates for masked-word training, measured tokens per second, and a short check that pretraining helps at all. Show me the numbers and the amount of text you propose, so that the main run fits its cap. Wait for my yes before starting it.

Then prepare the main run and the three contrastive runs from random, pretrained and MiniLM weights. Give each the same data, steps and number of learning-rate trials. MiniLM keeps its own tokenizer.

Report results with 95% intervals on every dev set, next to the TPU hours each run used. Record failed runs too. Write a short, honest conclusion in docs/EXPERIMENTS.md and separate what was measured from what you think explains it.
```

**Review**

```text
Review Phase 5 of ForgeON. Follow "Rules for every review prompt" in PHASE_PROMPTS.md.

Compare the three configs line by line. Only the starting weights, tokenizer and chosen learning rate may differ. Check that masking follows the settings and never hides padding or special tokens. Check that the held-out MS MARCO queries were really kept out of training. Recalculate one interval yourself. Ask whether each conclusion follows from its result file, whether learning rates were chosen on dev data only, and whether a single seed is being presented as certainty.
```

---

## Phase 6. Hard-negative training

**Implementation**

```text
You are working on ForgeON. Follow "Rules for every implementation prompt" in PHASE_PROMPTS.md. Do Phase 6 of ROADMAP.md, Experiment C in Section 8.

Turn the public MS MARCO hard-negative file into compact arrays on Kaggle. Build one sampler with four modes: random, BM25, dense, and filtered by cross-encoder score. Log how many candidates the filter removes. Never sample a labeled passage as a negative.

Show me 50 random hard negatives with their queries so I can count the false ones.

Run the control first: MiniLM's weights with filtered negatives. It must reach 0.310 MRR@10 on MS MARCO dev. If it doesn't, stop and investigate before training anything else. Then run the ForgeON versions with equal steps and batch, and write down the recipe for Phase 8.
```

**Review**

```text
Review Phase 6 of ForgeON. Follow "Rules for every review prompt" in PHASE_PROMPTS.md.

Take 20 training examples from the sampler in each mode and check them against the source file. Confirm that all versions have equal steps, batch and tokens per step. Confirm that the control was scored on all 6,980 MS MARCO dev queries over all 8.84 million passages, not on the reduced set. Check the MRR@10 cut-off. If the control passed only after changes, list them and decide whether they were bug fixes or tuning on the test number.
```

---

## Phase 7. Knowledge distillation

**Implementation**

```text
You are working on ForgeON. Follow "Rules for every implementation prompt" in PHASE_PROMPTS.md. Do Phase 7 of ROADMAP.md, with "The alignment target" in Section 8 and decision D13.

Before any training, score the teacher on the dev sets in four forms: full with its query prompt, full without it, its first 384 numbers, and projected to 384. Show me the table and your proposed target.

Build the mix of about 6 million texts from open sources. Write a manifest check that fails if any MS MARCO text or excluded site appears, and prove it with planted examples. Cut each text to ForgeON's window before the teacher sees it. Fit the projection on training texts only, half queries and half passages.

Pilot on 5% of the texts with three learning rates and two batch sizes, compared at equal text. Show me the result before the main run. Afterwards, report ForgeON's dev scores as a share of the projected teacher's. Compare it with Phase 6's best model at the checkpoint with equal training hours and again at the end, with the teacher's embedding time listed separately.
```

**Review**

```text
Review Phase 7 of ForgeON. Follow "Rules for every review prompt" in PHASE_PROMPTS.md.

Recompute 200 teacher targets with PyTorch and compare them with the stored ones, including the prompt and the projection. Check that the projection was fitted on training texts only, that query-like texts and passages got the right kind of target, and that teacher and student saw the same cut text. Search the mix for MS MARCO passages and excluded sites yourself. Check that the comparison with Phase 6 states the difference in data and TPU hours. Check that the checkpoint was chosen on dev sets only.
```

---

## Phase 8. Domain adaptation

**Implementation**

```text
You are working on ForgeON. Follow "Rules for every implementation prompt" in PHASE_PROMPTS.md. Do Phase 8 of ROADMAP.md, Experiment E in Section 8.

Build pairs of a title with an accepted or well-scored answer, and a title with its question text, from the sources in Section 7. Apply the site exclusions and the 2 December 2022 cut-off to questions and answers separately. Mine negatives with BM25 and the aligned model, and filter them with the teacher's scores. Don't use any model trained on MS MARCO as the filter.

Train three versions: in-batch negatives only, mined negatives, and mined negatives with part of the alignment loss kept. Choose on the technical dev sets, with a limit of 0.01 on the drop in the general dev average. Show me 50 queries whose results changed. If nothing helps after one retry, say so and recommend releasing Phase 7's model.
```

**Review**

```text
Review Phase 8 of ForgeON. Follow "Rules for every review prompt" in PHASE_PROMPTS.md.

Sample 100 pairs. Check their dates, sites and quality, and confirm that no answer is used as its own negative or as a negative for a duplicate question. Rerun the overlap check against every benchmark, including the sealed ones, by checksum or text match only, without scoring any model. Check that no MS MARCO model or data touched this phase. Confirm that the choice was made on dev sets and that the general loss is reported next to the technical gain.
```

---

## Phase 9. Evaluation and ablation studies

**Implementation**

```text
You are working on ForgeON. Follow "Rules for every implementation prompt" in PHASE_PROMPTS.md. Do Phase 9 of ROADMAP.md. Use dev sets only.

List the ablations asked for in Section 13 of PROJECT_CONTEXT.md, find the gaps, and propose the few runs that fill them within the cap. Test embeddings cut to 256 and 128 numbers, and teacher-embedded documents with ForgeON queries. Build every table and figure from result files with one command.

Collect at least 100 failed dev queries. Suggest a cause for each and let me correct it. Write up what the evidence supports, what it doesn't, and what remains unknown. Then propose the release candidates, with checksums, and wait for my yes before freezing them.
```

**Review**

```text
Review Phase 9 of ForgeON. Follow "Rules for every review prompt" in PHASE_PROMPTS.md. Act as a skeptical researcher.

For each conclusion in docs/EXPERIMENTS.md, find the result file and decide whether it supports the claim. Look for comparisons that differ in more than one way, unequal tuning, missing intervals, one seed treated as proof, and results that were left out. Check that baselines which trained on Stack Exchange are marked. Confirm in the access log that no sealed set has been opened.
```

---

## Phase 10. Optional model scaling

**Implementation**

```text
You are working on ForgeON. Follow "Rules for every implementation prompt" in PHASE_PROMPTS.md. Do Phase 10 of ROADMAP.md. Confirm with me first that a fourth week of TPU quota is available.

Build ForgeON-Nano from every second layer of ForgeON-Tiny and align it with the stored teacher targets, within 5 TPU hours. Measure dev quality with intervals, and CPU speed by the method in Section 9, next to Tiny and MiniLM.

Then apply the roadmap's rule for ForgeON-Small. Show me Tiny's loss curve, its gap to the projected teacher, and your recommendation. Don't start Small without my yes. Keep equal-data and equal-compute comparisons in separate tables.
```

**Review**

```text
Review Phase 10 of ForgeON. Follow "Rules for every review prompt" in PHASE_PROMPTS.md.

Check that Nano has 11,714,304 parameters and started from the stated Tiny layers. Check that the speed test used the same runtime, threads, text lengths and power settings for every model, and repeat a small part of it. Decide whether the 90% rule and the rule for Small were applied as written.
```

---

## Phase 11. Compression, deployment and the sealed test

**Implementation**

```text
You are working on ForgeON. Follow "Rules for every implementation prompt" in PHASE_PROMPTS.md. Load the ml-pipeline skill if it is available. Do Phase 11 of ROADMAP.md. The sealed test can only be opened once, so prepare everything on dev sets first.

Export the frozen candidates to PyTorch, sentence-transformers format, ONNX, FP16 and INT8 with the AVX2 setting. Compare each step on 1,000 texts, including token IDs. Measure quality on dev sets, then speed and memory by the method in Section 9.

Rehearse the whole final run on dev sets, end to end, with the same command. Show me the list of models, the baselines, the rehearsal output and the Gate C summary. Wait for my yes.

Then open the sealed test once for all systems. Build the ForgeON-Docs pools, hide which system found each passage, and give me a simple way to score them from 0 to 3. Schedule the 10% repeat for a later day. Generate docs/BENCHMARKS.md and the target table from result files, and mark each target met or missed.
```

**Review**

```text
Review Phase 11 of ForgeON. Follow "Rules for every review prompt" in PHASE_PROMPTS.md.

Before the sealed run: repeat the export comparison with your own texts, check that the final command contains every candidate and baseline with the right prompts, and check that the rehearsal ran without errors. Say clearly whether it is safe to open the test.

After the sealed run: confirm one opening in the access log, unchanged model checksums, and tables that match the result files. Check that ForgeON-Docs scores cover only systems that contributed passages, and that my agreement with myself is reported. Look for any wording that hides a missed target.
```

---

## Phase 12. ForgeON Search

**Implementation**

```text
You are working on ForgeON. Follow "Rules for every implementation prompt" in PHASE_PROMPTS.md. Do Phase 12 of ROADMAP.md, with the features in Section 11 and the design in Section 12.

Build the local server with FastAPI and the interface with React, TypeScript and Tailwind CSS. Use pypdfium2 for PDFs, exact FAISS search, bm25s, and rank fusion with a constant of 60. Reuse the ranking code from the benchmark tool. Put a small search interface between the pages and the server, because Phase 13 adds a version that runs in the browser.

Show encoding time and search time separately, both measured. Highlight the best sentence and exact keyword matches. Listen on this computer only, and make sure everything works with the network off. Follow the brand colors and contrast rules, support the keyboard throughout, and design the empty, loading and error states. Don't add features beyond Section 11. Show me screenshots of each state.
```

**Review**

```text
Review Phase 12 of ForgeON. Follow "Rules for every review prompt" in PHASE_PROMPTS.md.

Use the app like a developer would. Turn the network off, add a PDF, a text file and a Markdown file, search, and delete one. Try an empty file, a scanned PDF without text, a very long document and a query of one word. Compare its top 10 with the benchmark tool for 50 queries. Go through every page with the keyboard only and measure text contrast. Check that uploaded files can't write outside the data folder and that the server doesn't accept connections from other machines.
```

---

## Phase 13. ForgeON Bench

**Implementation**

```text
You are working on ForgeON. Follow "Rules for every implementation prompt" in PHASE_PROMPTS.md. Do Phase 13 of ROADMAP.md, with Section 12 and decision D14.

Build the Benchmarks, Experiments and Compare pages from result files. Add a check that fails if any number on screen differs from its file. Show dev and sealed results separately, with intervals, and link each number to its run.

Then build the static version. Queries run in the browser with Transformers.js on INT8 models, against prebuilt INT8 indexes and a BM25 index in TypeScript. Keep the first view under 2 MB, and download a model only after a click that shows its size. Prepare about 20 saved examples, including at least five failures with short explanations. Label browser timings as the visitor's own device. Compare 100 query embeddings with the local INT8 model.

Test in a private Space. Don't make anything public.
```

**Review**

```text
Review Phase 13 of ForgeON. Follow "Rules for every review prompt" in PHASE_PROMPTS.md.

Serve the static build from a plain file server and use it in Chrome, Edge and Firefox. Measure what the first view downloads. Compare ten numbers on screen with their result files. Check that failures are shown fairly, that scores from different models are never presented as comparable, and that research-only models are labeled. Check that the page works on a narrow screen and with the keyboard, and that a failed download shows a clear message.
```

---

## Phase 14. SDK and RAG integration

**Implementation**

```text
You are working on ForgeON. Follow "Rules for every implementation prompt" in PHASE_PROMPTS.md. Do Phase 14 of ROADMAP.md. This phase touches another project, MultiModelRAG. Ask me before changing it, and work on a branch there.

Load the ForgeON-Docs corpus and build one index with MiniLM and one with ForgeON, changing only the embedding setting. Compare retrieval, context precision and recall, latency, memory and index size, using the judged passages from Phase 11.

Before generating answers, tell me how many Gemini calls you plan and wait for my yes. Never read or print the project's .env file. Generate answers to the same questions with both indexes and give them to me for judging, without saying which is which. Report intervals, and say how small a difference this many questions can detect. Add the forgeon wrapper only if plain sentence-transformers proves awkward, and show me why.
```

**Review**

```text
Review Phase 14 of ForgeON. Follow "Rules for every review prompt" in PHASE_PROMPTS.md.

Compare the settings of the two runs and confirm that only the embedding model and index differ. Check that queries and documents are encoded the same way as in the benchmark tool. Check that I could not tell which system wrote an answer. Confirm that the conclusion about answers is no stronger than the number of questions allows, and that the original MultiModelRAG branch is unchanged.
```

---

## Phase 15. Public release

**Implementation**

```text
You are working on ForgeON. Follow "Rules for every implementation prompt" in PHASE_PROMPTS.md. Load the ml-pipeline skill if it is available. Do Phase 15 of ROADMAP.md. Prepare everything, but publish nothing until I approve each item.

Generate the README, model cards and result tables from result files. State licenses, training data, intended use, limits, exposure caveats and missed targets in plain words. Write the report with the structure in Section 20 of PROJECT_CONTEXT.md. Don't call the work novel research. Write the short monitoring and retraining plan.

Scan the full Git history for secrets, personal paths and private data. Follow the README on a clean container, load the model and reproduce a dev score within 0.002.

Give me a Gate D list: each item to publish, where, under which license, and what becomes visible. Publish only what I approve.
```

**Review**

```text
Review Phase 15 of ForgeON before anything is published. Follow "Rules for every review prompt" in PHASE_PROMPTS.md.

Read the README, model cards and report as a skeptical hiring manager and as a careful researcher. Check every number against its result file and every claim against Section 4 of ROADMAP.md. Follow the installation steps in a clean environment. Check the licenses, attribution for Stack Exchange and documentation text, and the research-only label on MS MARCO models. Scan the history for secrets again with a different tool. Check each criterion in Section 22 of ROADMAP.md. List anything that must not go public.
```

---

## Phase 16. Interview preparation

**Implementation**

```text
You are my interview coach for ForgeON. Read ROADMAP.md, DECISIONS.md, docs/EXPERIMENTS.md, docs/BENCHMARKS.md, docs/LIMITATIONS.md and docs/INTERVIEW_NOTES.md.

Don't write my notes for me. For each topic in Section 20 of ROADMAP.md, ask me to explain it first. Then tell me what was right, what was missing and what was wrong, using our real results. Set me the four functions to write from memory and check them with the project's tests.

Help me shape a two-minute and a ten-minute version of the story, both including what failed. Then run a mock interview with follow-up questions, one at a time, and list my three weakest answers.
```

**Review**

```text
You are a senior ML engineer who is interviewing me about ForgeON and has not seen the plan's suggested answers. Read only the public README, model cards and report.

Ask 20 questions, one at a time: architecture, loss, distributed training, evaluation, leakage, compression, trade-offs and failures. Ask "how do you know?" whenever I state a result. Challenge any claim that the documents don't support. At the end, score each answer as strong, adequate or weak, and tell me which claims I should not put on my resume yet.
```
