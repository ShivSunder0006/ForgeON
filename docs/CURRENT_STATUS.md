# Current status

**Updated:** 2026-12-27
**Phase:** 1, Repository and TPU environment. Code finished and tested locally. The two Kaggle runs are open.
**Plan in use:** 14 days, as recommended.

## Phase 1 criteria

| Criterion | State | Evidence |
|---|---|---|
| P1-AC1: a fresh copy installs and passes on Windows and in Linux CI | Partly met | Passes from a fresh copy on Windows and in a Linux container. CI itself runs after the first push |
| P1-AC2: the notebook sees eight TPU devices with a correct cross-device result | **Open** | Needs the Kaggle run |
| P1-AC3: COMPUTE_BUDGET.md holds the measured session facts | **Open** | Needs the Kaggle run |
| P1-AC4: the second session reads the first one's file | **Open** | Needs two Kaggle runs. Works with a stand-in for Hugging Face |

## Open for the account owner

1. Decide whether the GitHub repository stays public. The plan keeps it private until Phase 15.
2. Commit and push. The owner does every push.
3. Run `notebooks/kaggle/00_smoke.ipynb` twice on Kaggle, and note the queue wait and the weekly quota before and after.

## Notes from Phase 1

- Windows blocks the unsigned launchers `pytest.exe` and `forgeon.exe` on the owner's laptop. Use `uv run python -m pytest` and `uv run python -m forgeon.cli`.
- The Kaggle notebook uses the package from source. Installing it there could replace Kaggle's TPU build of JAX.
- `src/forgeon/smoke.py` is an addition to the structure in Section 14 of the roadmap.

## Phase 0 criteria

| Criterion | State | Evidence |
|---|---|---|
| P0-AC1: plan approved, with a date | Met | [DECISIONS.md](../DECISIONS.md), 2026-12-27 |
| P0-AC2: TPU v5e-8 can be selected | Met | Confirmed by the owner. The weekly quota shown was not given |
| P0-AC3: DATASETS.md complete | Met | [DATASETS.md](DATASETS.md), checked at the source pages |
| P0-AC4: name result recorded, or declined | Met | See "Name check" below |

## Found in Phase 0

- **SciFact's license is open.** The brief said non-commercial. Corrected in the brief.
- **FiQA is for non-commercial use and NFCorpus for academic use.** Both stay evaluation-only and are never republished.
- **FreshStack's projects have public websites.** The plan excluded their repositories, but web pages could still bring the same text in through FineWeb-Edu. DATASETS.md now lists the sites to drop. This applies D5's rule and does not change it.
- **No newer rival found.** One web search and the recent uploads of five publishers showed no model of 30M parameters or fewer that beats mdbr-leaf-ir. This was not an exhaustive search, so D4's baselines stand and Phase 4 checks again before freezing them.

## Name check

| Place | Result on 2026-12-27 |
|---|---|
| PyPI | No package named `forgeon` or `forge-on` |
| Hugging Face | No account named `forgeon`, and no model or dataset found with that name. One unrelated Space, John92273/Forgeon_3 |
| GitHub | The account name `ForgeOn` is taken: created in 2014, no public repositories. About 105 repositories match the name. The 20 most-starred have 5 stars at most, and none describes an embedding model |

Keep the name. The code can live under the owner's own GitHub account. Names are not reserved until something is published, so check again before Phase 15. This was not a trademark search.

## Ideas for later

None yet.
