# Datasets

Every source ForgeON uses, checked at its official page on 2026-12-27. "Seen version" is the revision that was live that day. Phase 2 records the exact files, counts and checksums in `data/manifests/`.

**Lines:** the *release line* leads to published models and uses openly licensed text only. The *research line* is for experiments and may use MS MARCO (D6).

This page reads licenses as written. It is not legal advice.

## Rules for all training text

1. Use no text from the twelve CQADupStack sites: android, english, gaming, gis, mathematica, physics, softwareengineering (the old programmers), stats, tex, unix, webmasters and wordpress.
2. Use no text from money.stackexchange.com, because FiQA's documents come from Stack Exchange's investment posts.
3. Use no Stack Exchange or Stack Overflow post created after **2 December 2022**.
4. Use no text from FreshStack's repositories or from the six documentation sets.
5. Drop FineWeb-Edu pages whose URL belongs to a Stack Exchange site, one of the six documentation sites, or the website of a FreshStack project (list below).
6. After that, remove every exact or near match with a benchmark query or document.
7. MS MARCO never enters the release line. That includes its queries, passages, labels, negatives and any model used as a filter that was trained on it.

## Training sources

### FineWeb-Edu, 10-billion-token sample
- **Link:** [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), subset `sample-10BT`
- **Seen version:** `87f09149ef`, last changed 2025-07-11
- **License:** ODC-By 1.0. Use is also subject to [Common Crawl's terms](https://commoncrawl.org/terms-of-use)
- **Size:** 9.67 million pages, 28.5 GB. The full dataset is about 5.8 TB, so never download it by accident
- **Role:** release line. Pretraining, and passages for teacher alignment
- **Limits:** web text. Quality and rights to individual pages vary
- **Leakage rules:** 5 and 6

### Stack Overflow posts
- **Link:** [mikex86/stackoverflow-posts](https://huggingface.co/datasets/mikex86/stackoverflow-posts)
- **Seen version:** `9e791fe899`, last changed 2023-08-01
- **License:** CC BY-SA. The version is stored for each post in `ContentLicense`, so keep that column. The dataset page itself says "other"
- **Size:** 58,329,355 posts, 34.1 GB
- **Role:** release line. Pretraining, alignment and technical adaptation
- **Limits:** a third-party copy of the official dump. Only questions have titles. Showing the text requires credit and share-alike
- **Leakage rules:** 3 and 6

### Stack Exchange archive
- **Link:** [archive.org/details/stackexchange](https://archive.org/details/stackexchange), uploaded by Stack Exchange
- **Seen version:** dump of 2024-04-02
- **License:** CC BY-SA 4.0, with attribution
- **Size:** 7.4 GB compressed for the 39 sites below
- **Role:** release line. Pretraining, alignment and technical adaptation
- **Technical sites (21):** askubuntu, superuser, serverfault, datascience, ai, dba, codereview, cs, security, devops, electronics, networkengineering, raspberrypi, sqa, vi, emacs, scicomp, cstheory, reverseengineering, opensource, softwarerecs
- **General sites (18):** cooking, travel, diy, biology, chemistry, history, gardening, academia, law, philosophy, linguistics, astronomy, earthscience, bicycles, mechanics, health, politics, economics
- **Limits:** XML files that need parsing. Showing the text requires credit and share-alike
- **Leakage rules:** 1, 2, 3 and 6. The excluded sites are also in this archive, so select sites from the lists above and never take everything

### Natural Questions, questions only
- **Link:** [google-research-datasets/nq_open](https://huggingface.co/datasets/google-research-datasets/nq_open)
- **Seen version:** `5dd9790a83`, last changed 2024-03-22
- **License:** CC BY-SA 3.0
- **Size:** 87,925 training questions. The 3,610 validation questions are not used
- **Role:** release line. Short general queries for alignment
- **Limits:** general knowledge, not technical
- **Leakage rules:** 6

### MS MARCO passages
- **Links:** [mteb/msmarco](https://huggingface.co/datasets/mteb/msmarco) for text and labels, and [msmarco-hard-negatives](https://huggingface.co/datasets/sentence-transformers/msmarco-hard-negatives) for negatives and scores
- **Seen versions:** `49b09e5f37` and `ace74302cd`
- **License:** [Microsoft's terms](https://microsoft.github.io/msmarco/Notice.html) allow non-commercial research only and extend no license. The negatives page states no license, so the same limit is assumed
- **Size:** 8.84 million passages (1.7 GB), plus 11.6 GB of negatives and scores
- **Role:** **research line only.** Experiments A to C and the control run
- **Limits:** a checkpoint trained on it is published, if at all, under CC BY-NC 4.0 with a research-only note
- **Leakage rules:** 7

## Search corpus and ForgeON-Docs

Phase 2 freezes one commit of each. The commits below only show what was live on 2026-12-27.

| Source | Folder | License | Seen commit |
|---|---|---|---|
| [transformers](https://github.com/huggingface/transformers) | docs/source/en | Apache 2.0 | `f49b28caec` |
| [PyTorch tutorials](https://github.com/pytorch/tutorials) | tutorial and recipe sources | BSD 3-Clause | `1e1809dbe6` |
| [JAX](https://github.com/jax-ml/jax) | docs | Apache 2.0 | `2956d0954a` |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | doc | BSD 3-Clause | `d7914e8043` |
| [FastAPI](https://github.com/fastapi/fastapi) | docs/en/docs | MIT | `a2041abbd9` |
| [Kubernetes website](https://github.com/kubernetes/website) | content/en/docs | CC BY 4.0 | `820d00d529` |

- **Size:** 3,431 files, 35 MB of text, about 44,000 passages [Estimate]
- **Role:** text for ForgeON Search, and the corpus of the hand-judged ForgeON-Docs benchmark. **Never training text**
- **Limits:** keep each license notice with any copy, and credit the Kubernetes authors
- **Leakage rules:** 4 and 5

## Benchmarks

None of these is training text. "Dev" may guide decisions. "Sealed" is opened once, in Phase 11 (D10).

| Benchmark | Use | Queries | Documents | License | Seen version |
|---|---|---|---|---|---|
| [CQADupStack android](https://huggingface.co/datasets/mteb/cqadupstack-android) | Dev | 699 | 22,998 | Apache 2.0 | `e03f271e3f` |
| [CQADupStack gis](https://huggingface.co/datasets/mteb/cqadupstack-gis) | Dev | 885 | 37,637 | Apache 2.0 | `080d0534a7` |
| [CQADupStack wordpress](https://huggingface.co/datasets/mteb/cqadupstack-wordpress) | Dev | 541 | 48,605 | Apache 2.0 | `6117bc4829` |
| [CQADupStack programmers](https://huggingface.co/datasets/mteb/cqadupstack-programmers) | Sealed | 876 | 32,176 | Apache 2.0 | `339629ee11` |
| [CQADupStack unix](https://huggingface.co/datasets/mteb/cqadupstack-unix) | Sealed | 1,072 | 47,382 | Apache 2.0 | `3197b09145` |
| [CQADupStack webmasters](https://huggingface.co/datasets/mteb/cqadupstack-webmasters) | Sealed | 506 | 17,405 | Apache 2.0 | `c691d4af16` |
| FreshStack [queries](https://huggingface.co/datasets/freshstack/queries-oct-2024) and [corpus](https://huggingface.co/datasets/freshstack/corpus-oct-2024) | Sealed, except BM25 in Phase 2 | 672 | 271,842 chunks | CC BY-SA 4.0. The repositories inside keep their own licenses | `023ac3a14c`, `069f66dc32` |
| [SciFact](https://huggingface.co/datasets/mteb/scifact) | Dev on training queries, sealed on test | See Phase 2 | 5,183 | CC BY 4.0 for claims, ODC-By 1.0 for abstracts | `cf10ab6856` |
| [FiQA](https://huggingface.co/datasets/mteb/fiqa) | Dev on dev queries, sealed on test | See Phase 2 | 57,638 | Non-commercial use only | `5e59eeb3a7` |
| [NFCorpus](https://huggingface.co/datasets/mteb/nfcorpus) | Dev on dev queries, sealed on test | See Phase 2 | 3,633 | Free for academic purposes | `52ac3f19d3` |
| [SCIDOCS](https://huggingface.co/datasets/mteb/scidocs) | Checks the evaluation code only | 1,000 | 25,657 | CC BY-SA 4.0 | `490848228d` |

ForgeON-Docs is sealed as well. It gets at least 50 questions in Phase 2.

**License notes**

- **SciFact:** the brief said CC BY-NC 2.0. That comes from an [outdated dataset page](https://huggingface.co/datasets/allenai/scifact), which itself points to the [authors' license file](https://github.com/allenai/scifact/blob/master/LICENSE.md). That file now gives the two open licenses above.
- **FiQA and NFCorpus:** the terms come from the [FiQA organizers](https://sites.google.com/view/fiqa/) and [NFCorpus authors](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/). Some copies on Hugging Face show CC BY-SA 4.0 instead. ForgeON follows the stricter terms: score on them, and never republish or train on their text.
- **CQADupStack:** Apache 2.0 is the [authors' license](https://github.com/D1Doris/CQADupStack). The posts themselves come from Stack Exchange, so credit it if any are shown.

## FreshStack projects to exclude

The repositories come from Table 7 of the [FreshStack paper](https://arxiv.org/html/2504.13128v2). The websites are my own list [Assumption]. Phase 2 checks it against the URLs in the data.

| Topic | Repositories | Websites to drop from FineWeb-Edu |
|---|---|---|
| LangChain | langchain-ai/langchain, langchainjs and langchain-nextjs-template; chroma-core/chroma; openai/openai-cookbook and openai-python; run-llama/llama_index; Azure-Samples/openai and azure-search-openai-demo; huggingface/transformers | langchain.com, trychroma.com, cookbook.openai.com, platform.openai.com, llamaindex.ai, huggingface.co/docs |
| YOLO | ultralytics/ultralytics and docs; pytorch/pytorch; WongKinYiu/yolov7; opencv/opencv | ultralytics.com, pytorch.org, opencv.org |
| Laravel | laravel/framework, laravel, laravel.com, docs and breeze; livewire/livewire; php/php-src, doc-en and web-php | laravel.com, livewire.laravel.com, php.net |
| Angular | angular/angular, components and angular-cli; microsoft/TypeScript | angular.io, angular.dev, typescriptlang.org |
| Godot | godotengine/godot, godot-demo-projects, godot-docs and godot-website; GDQuest/learn-gdscript; dotnet/csharplang | godotengine.org, gdquest.com, the C# pages of learn.microsoft.com |

Also drop pages from github.com and github.io that belong to any repository above.

The six documentation sites are huggingface.co/docs, pytorch.org, jax.readthedocs.io with docs.jax.dev, scikit-learn.org, fastapi.tiangolo.com and kubernetes.io.
