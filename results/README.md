# Test results (inspection logs)

Copies of the inspection logs written by `inspection/demo.py` during testing. The original log folders also held the raw camera frames of every item; those were deleted in the clean-up of 2026-12-21. Results are summarised in the project report ("Test results").

Each session folder has:
- `inspection_log.csv`: one row per item (the brief's log format);
- `inspection_log_export.csv`: the same rows plus the ground truth column;
- `evaluation.txt`: error counts, each error type separately;
- `session_info.json`: settings, model version, thresholds, calibration;
- `ground_truth.csv`, `operator_notes.csv`, `suppressed.csv`: ground-truth labels, operator notes, ignored bounce/noise events.

Live sessions also have `evidence/T00xx.jpg`: the crops, measurements and decision of each item.

## Live dry runs in the lab (2026-12-18)
Ground truth was not entered live; the items were checked from the evidence images.

| Folder | Settings | Items | Result |
|---|---|---|---|
| `live/live_20261218_193912` | CNN threshold 1.00 | 3 | 3 marbles accepted, then a display crash (fixed) |
| `live/live_20261218_194449` | | 0 | empty session (restart) |
| `live/live_20261218_194757` | CNN 1.00, no colour check | 42 | 30 accepted, 12 foreign rejected (paper balls, pipe fitting) |
| `live/live_20261218_203031` | CNN 1.15 + colour check | 43 | 38 accepted (all 8 types), 5 foreign rejected |
| `live/live_20261218_204910` | CNN 1.15 + colour check | 49 | 42 accepted, 7 foreign rejected |
| `live/live_20261218_212606` | CNN 1.15 + colour check | 15 | 13 accepted (all 8 types), 2 paper balls rejected |

## Offline replays of recorded drops (`demo.py --replay`)

| Folder | Split | Classifier | Items | Errors |
|---|---|---|---|---|
| `replay/replay_20261216_184811` | test | none (pipeline check) | 94 | (no classifier) |
| `replay/replay_20261216_185023` | test | none | 109 | (no classifier) |
| `replay/replay_20261216_185041` | all | none | 740 | 2 duplicates from late bounces (then fixed) |
| `replay/replay_20261216_185054` | val, 6 drops | none | 6 | (no classifier) |
| `replay/replay_20261216_185523` | all | none | 738 | 738 drops = 738 results |
| `replay/replay_20261216_194154` | test | CNN, first model | 111 | 0 |
| `replay/replay_20261216_204444` | **all** | **CNN, final model** | **738** | **0 (all accepted, correct type)** |
| `replay/replay_20261218_194435` | val, 15 drops | CNN | 15 | 0 |
| `replay/replay_20261218_194719` | test, 9 drops | CNN | 9 | 0 |
| `replay/replay_20261218_202923` | **test** | **CNN + colour check (final)** | **111** | **0** |

Other results:
- `inspection/models/report.txt`: classifier training, test results and the leave-one-type-out test.
- `data/fictional/summary.txt`: the fictional marble test (`dataset_tools/fictional_marbles.py`).
