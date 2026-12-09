# REPRO CHECK (draft; Sun 22 Nov 2026, the lab's laptop)

How the check was made:
- The folder was copied fresh (`cp -cR`) into a scratch directory outside the lab's tree.
- Its own commands were run there, with only these settings:
  - `PY` = the lab's Python 3.14 environment;
  - `LOCK_CMD` = the lab's model lock, so the run waited its turn behind the other lab jobs;
  - `T_HOLD=1140`, so each model step gives the lock back about every 19 minutes;
  - `HF_HUB_OFFLINE=1`, because Qwen3-0.6B revision c1899de2… was already in the cache.
- The sha256 of every file in the copy was recorded when the copy was made.

## Result 1 (one night): the checks without a model, from the fresh copy
| check | result |
|---|---|
| `fetch_bbh.sh` (GitHub, commit 9ee07bd) | 54 files fetched, all sha256 equal to the lab's copy |
| `prep.py 100 40` -> items.json | sha256 273203eb591c77dbafdd098174fb65bb1b9781b0b3b421ecb07a94f0e7771fe0, equal to the lab's (the value its code asserts) |
| stream.json | byte-identical to the lab's |
| `t_prep.py` -> lessons.json | all 7 open-model arms (T323, B323, T148, O148, T8_188, T4_188, T17_188) byte-identical to the lab's arms; the source hashes are equal |
| read_ids.json, gate_ids.json | identical to the lab's (the same 400 + 100 read ids; the same gate ids) |
| `t_report.py read` on the lab's own answer files | 38.5 / 40.25 / 53.25 (plain / B323 / T323), the lab's numbers |
| `t_main.py memgate` (the first model step) | loss 0.4737 (the lab's: 0.4737) in 36.4 s |
| T323 night, step 10 | loss 0.385 (the lab's: 0.385) |

Note: the work folder of the run below already held the fetch, `prep.py` and `t_prep.py` outputs from the checks above, so the script skipped those three steps. They were then checked inside the script itself: `run_result1.sh` was run on an empty work folder with its model steps disabled (`LOCK_CMD=false`). It fetched BBH, wrote items.json (sha256 273203eb…) and wrote lessons.json identical to the checked one, then stopped at the first model step as set.

## Result 1: the run, from the fresh copy
- Command: `sh code/one_night/run_result1.sh <scratch>/work1`.
- It started at 01:56 CET and ended at 05:13 CET (rc 0). That wall time includes waiting for other lab jobs on the machine lock.

**THE NUMBER: T323 53.25, plain 38.50, B323 40.25 (the mean over the 20 jobs on the 400). The lab's row is 53.25 / 38.50 / 40.25.**

| arm | this run | the lab's row | cut at 1,024 (this run / lab) | seven-object of 100 (this run / lab) |
|---|---|---|---|---|
| plain | 38.50 | 38.50 | 7 / 7 | 29 / 29 |
| B323 | 40.25 | 40.25 | 8 / 8 | 15 / 15 |
| T323 | 53.25 | 53.25 | 44 / 44 | 32 / 32 |

- **Item by item, the run equals the lab's.** Every one of the 1,500 answers (3 arms x 500 items) is byte-identical to the lab's answer file: the same reading, the same text, 0 right/wrong flips either way.
- **The nights are identical too.**
  - The T323 night: all 162 logged losses equal the lab's, and the add-on's weight change equals the lab's (largest difference 0.0). Both trained 501,342 answer tokens.
  - The B323 night: 162 steps, the same seed and code.
- **The redraws match.** The paired redraw printed by the folder: T323 minus plain 9.0 to 20.5, B323 minus plain -3.75 to 7.25.
- **Times on this laptop:**
  - the T323 night: 3,130 s of step time (about 52 minutes);
  - the B323 night: 364 s;
  - the reads, in wall time with lock waits: plain (500) about 30 minutes, T323 (500) about 65 minutes, B323 (500) about 5 minutes.
- **The copy was not touched.** Every file of the fresh copy had the same sha256 at the end of the run as at its start.
- **A byte check.** `cmp` of the run's three read files against the lab's `read_plain.jsonl`, `read_T323_s162.jsonl` and `read_B323_s162.jsonl` found them identical.

## Differences between the copy that ran and the final folder
After the run, three lines changed in the folder. None of them changes what the code computes:
- `code/one_night/t_main.py` line 298, a comment: "main, 21 Nov" became "the lab, 21 Nov".
- `code/one_night/t_report.py` line 251, a docstring: the same change.
- `code/fetch_bbh.sh` line 25: the fallback to `sha256sum` now works on machines without `shasum`. On this laptop both forms run `shasum`.

Every other file of result 1 has the same sha256 in the copy and in the final folder: `code/one_night`, `data/ids`, `data/teacher_answers`, `data/bbh_sha256.txt`.

After these edits, the checks without a model were run again from a fresh copy of the final folder, with a fresh fetch from GitHub:
- items.json sha256 273203eb…;
- stream.json identical;
- all 7 lesson arms and the read ids identical;
- `t_report.py` on the lab's answer files prints 38.5 / 40.25 / 53.25.

Files the folder changed after the run that are not part of result 1:
- `code/fast_path/run_result3.sh`: the time line, see below;
- comment rewording in `code/nights/` and `code/chat_demo/`;
- the cp fix in `code/chat_demo/lossless/control1.py`.

## What a stranger needs that this check did not test
- **The first download of Qwen3-0.6B.** This laptop had it cached, so it ran offline.
- **A machine other than Apple silicon.** The device code picks CUDA or the CPU, but neither ran tonight. The lab's own records show that long greedy answers can differ between machines, so another machine's means may move by a little; the lab measured about 0.5 point on a 20-job mean for training across machines.

## Result 2: the report, from a fresh copy, no model
`sh code/nights/run_result2.sh report <scratch>/work3` printed these rows; each equals the lab's row.

| row | the 986 | the sealed 553 |
|---|---|---|
| plain | 38.90 | 37.84 |
| one big night, every item | 49.41 | 49.04 |
| one big night, routed | 50.60 | 51.16 |
| ten short nights, routed | 46.90 | 43.87 |
| ten long nights, routed | 54.80 | 55.35 |
| watcher woke the right day | 1.0 | 1.0 |

This recomputes the rows from the shipped answers. It does not train or read anything again; `retrain` and `control` need a GPU and were not run.

The control's reader, `biglong_table.py --dry`, was fed the 604-step big night's shipped answers (its own path gate). It printed big night routed 50.60 / 51.16 and ten long nights routed 54.80 / 55.35: PASS. So the reader of the empty row works on this folder's layout.

## Result 3: the fast path
- Run from a fresh copy, `run_result3.sh`.
  - The night step was skipped by placing the lab's own day-6 add-on (`alone_d6.pt`) in the work folder, so this checks the conversion and the engine path, not the training.
  - `LLAMA_CPP_SRC` pointed at the lab's llama.cpp source (cd644c395), read only. `BASE_GGUF` pointed at the lab's 8-bit file, which is byte-identical to Qwen/Qwen3-0.6B-GGUF's Q8_0.
- **The conversion worked.** `export_peft.py --gguf` wrote the PEFT folder and a 20.2 MB GGUF adapter (392 tensors) through llama.cpp's own `convert_lora_to_gguf.py`.
- **The engine read through the folder's code gave the lab's numbers** (read 02:47 CET):

| measured | this run | the lab's row |
|---|---|---|
| right of 20, plain / with the add-on | 4 / 20 | 4 / 20 |
| same answer as PyTorch, with the add-on / plain | 20 of 20 / 13 of 20 | 20 of 20 / 13 of 20 |
| tokens a second written, add-on asleep / awake | 146.4 / 118.5 | 150.7 / 118.7 |
| conversion (PEFT + GGUF) | 3.15 s | 2.2 to 3.0 s (the lab's engine step 2) |
| server start | 0.52 s | 1.04 s |

- **A second run from a fresh copy without the lab's add-on, so that the folder trained day 6 itself** (ended 03:27 CET):
  - The night took 188.4 s of training (the lab's: 203.6 s).
  - Its add-on is **bit-identical to the lab's**: every A and B tensor equal (largest difference 0.0), and the same four logged losses.
  - Through the engine: plain 4 / 20, with the add-on 20 / 20, the same answer as PyTorch on 20 of 20; tokens a second asleep / awake 145.0 / 118.1; conversion 3 s.
  - The script's first time line counted the wait for the machine lock as night time. It now prints the night's own seconds from the add-on's log; that is a change to `run_result3.sh` after this run.

## Result 4: the chat demo
- `chat_nights_08b.py --selftest` passed from a fresh copy. It tests the logic with a stand-in body and no model: 11 stored, 2 compactions, the append-only window in both wake modes.
- No talk was run tonight. One talk with its four arms and the control takes hours on the laptop, plus about 400 MB on disk a talk.
