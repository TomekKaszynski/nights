# MANIFEST (draft)

Every file in this folder, where it came from, and who wrote its content.

How to read the columns:
- **Lab path** is relative to the lab's plan folder. `RU` stands for `alt_core_1118/reuse_1119`.
- **new** means the file was written for this release.
- **Who wrote the content** uses these labels:
  - *lab code*: code of the lab's own.
  - *lab rule output*: ids, numbers or settings written by lab code. Some JSON files also carry a short `rule` string describing how they were made; it is lab text, and none of it is a lesson or an answer.
  - *open model output*: text or numbers a named open model produced.
  - *public data*: named, with its licence.
- Edits are listed whenever a lifted file differs from the lab's file.

Licences of what the folder depends on (the licence field of each public model card, read 22 Nov 2026):
- Qwen3-0.6B, 1.7B, 4B, 8B: Apache-2.0.
- sentence-transformers/all-MiniLM-L6-v2: Apache-2.0.
- Big-Bench Hard (github.com/suzgunmirac/BIG-Bench-Hard): MIT.

Big-Bench Hard's own files are **not** in the folder. `code/fetch_bbh.sh` downloads them at commit 9ee07bd481feebf959a6b59d61ea57bdcf30964d and checks their sha256.

## Top level
| file | lab path | who wrote the content |
|---|---|---|
| README.md, DATA_NOTICE.md, LICENSE, MANIFEST.md, REPRO_CHECK.md | new | release documentation and verification notes |

## code/ (shared)
| file | lab path | who wrote the content | edits |
|---|---|---|---|
| code/fetch_bbh.sh | new | lab code | – |

## code/one_night/ (result 1)
| file | lab path | who wrote the content | edits against the lab's file |
|---|---|---|---|
| iv_common.py | RU/inner_voice/iv_common.py | lab code (prompts, answer reader, batched greedy generation) | the BBH cot-prompts folder comes from `BBH_DIR`; the `HF_HUB_OFFLINE=1` default is removed |
| prep.py | RU/inner_voice/prep.py | lab code (stage 0: the item set, roles, stream) | `DATA` from `BBH_DIR`, `OUT` from `IV_OUT` |
| t_prep.py | RU/inner_voice/teacher/t_prep.py | lab code (the lessons, read ids, gate ids) | paths from `IV_OUT`, `IDS_DIR`, `TEACH_OUT`, `TEACHER_ANSWERS` |
| t_main.py | RU/inner_voice/teacher/t_main.py | lab code (the hand-written LoRA night, the gate, the read) | see the list below |
| t_report.py | RU/inner_voice/teacher/t_report.py | lab code (the tables, the paired redraw) | see the list below |
| box_body.py | RU/inner_voice/box_body.py | lab code (the teachers' answers on a rented GPU) | none |
| run_result1.sh | new | lab code | – |

Edits to t_main.py:
- paths come from `TEACH_OUT` and `IDS_DIR`;
- the device comes from `iv_common.device()`, where the lab hard-coded `'mps'`;
- `torch.mps` calls are guarded;
- one read-order branch for a closed-model arm is removed, because that arm is not in the release.

Edits to t_report.py:
- paths come from environment variables;
- `read_all` takes its arms from the read files present, where the lab used its driver's file;
- the closed-model arm's report function and its arm names are removed;
- a paired-redraw print is added for each arm against plain.

## code/nights/ (results 2 and 3)
| file | lab path | who wrote the content | edits |
|---|---|---|---|
| wt_common.py | RU/word_table/wt_common.py | lab code | see the list below |
| lora.py | RU/word_table/lora.py | lab code (the hand-written LoRA: rank 16, alpha 32, seven matrices of 28 blocks) | none |
| routed/rt_common.py | RU/word_table/routed/rt_common.py | lab code (the watcher's states, the cap rule) | `OUT` and `SIB` under `NIGHTS_DATA` |
| routed/rt_report.py | RU/word_table/routed/rt_report.py | lab code (router 1, the routed report) | none |
| routed/router2.py | RU/word_table/routed/router2.py | lab code (router 2) | row folders under `NIGHTS_DATA`; one comment reworded |
| routed/sealed_read.py | RU/word_table/routed/sealed_read.py | lab code (the sealed read) | none |
| routed/rowrun.py | RU/word_table/routed/rowrun.py | lab code (runs a script against one row's folder) | the row folder is under `NIGHTS_DATA` |
| routed/night_rt.py | RU/word_table/routed/night_rt.py | lab code (the one big night) | `'mps'` replaced by `wt_common.DEV`; one comment reworded |
| routed/run_rt.py | RU/word_table/routed/run_rt.py | lab code (plain / habit answers) | none |
| routed/drive_row.sh | RU/word_table/routed/drive_row.sh | lab code | the `cd`, Python and lock paths become `PY`, `LOCK_CMD`, `NIGHTS_DATA`; `timeout` is used only if present |
| routed/tennights/tn_common.py, tn_plan.py, tn_night.py, tn_night_long.py, tn_long.py, tn_watch.py, tn_read.py, tn_report.py, tn_sum.py | RU/word_table/routed/tennights/ (same names) | lab code (the ten nights, the watcher's wake rule, the reads, the report, the sum) | data folders under `NIGHTS_DATA`; devices from `wt_common.DEV` / `TN_DEVICE`; two comments reworded |
| routed/tennights/big_long.py | RU/word_table/routed/tennights/pc/big_long.py | lab code (the same-dose control's night; never run) | default device; usage path in the docstring |
| routed/tennights/biglong_table.py | RU/word_table/routed/tennights/pc/biglong_table.py | lab code (the control's read; never run on a control) | its folders are under `NIGHTS_DATA`; its import path is for the new location |
| run_result2.sh, result2_table.py | new | lab code | – |

Edits to wt_common.py:
- `NIGHTS_DATA` and `IV_OUT` replace the lab's folder layout;
- a device function (`DEV`) replaces five `'mps'` strings;
- the `HF_HUB_OFFLINE=1` default is removed.

## code/fast_path/ (result 3)
| file | lab path | who wrote the content | edits |
|---|---|---|---|
| export_peft.py | RU/chat_compaction/engine/export_peft.py | lab code (add-on -> PEFT folder -> GGUF through llama.cpp's own convert_lora_to_gguf.py) | the llama.cpp source comes from `LLAMA_CPP_SRC` and Python from `PY`; the base folder from `BASE_SNAPSHOT` or the HF cache; the adapter config stores the add-on's file name, not its full path |
| llama_srv.py | RU/chat_compaction/engine/llama_srv.py | lab code | the server binary comes from `LLAMA_SERVER` |
| eng_step1.py | RU/chat_compaction/engine/eng_step1.py | lab code (plain vs add-on through llama-server, beside torch) | the model, adapter and output come from `BASE_GGUF`, `ADAPTER_GGUF`, `FAST_OUT`; data from `NIGHTS_DATA`; the offline default is removed |
| eng_speed.py | RU/chat_compaction/engine/eng_speed.py | lab code (tokens a second) | import path; the offline default is removed |
| run_result3.sh | new | lab code | – |

## code/chat_demo/ (result 4)
| file | lab path | who wrote the content | edits |
|---|---|---|---|
| chat_nights_08b.py | RU/chat_compaction/chat_nights_08b.py | lab code (test fixtures) | see the list below |
| engine/engine_body.py | RU/chat_compaction/engine/engine_body.py | lab code | its import path reaches code/fast_path |
| lossless/lossless.py | RU/chat_compaction/lossless/lossless.py | lab code (test fixtures) | `BASE_GGUF`; the runs folder |
| lossless/keys.py | RU/chat_compaction/lossless/keys.py | lab code (the lamp: all-MiniLM-L6-v2, mean-pooled, unit length) | the lamp model comes from `LAMP_DIR`, defaulting to its hub id; the device; the runs folder |
| lossless/control1.py | RU/chat_compaction/lossless/control1.py | lab code (round 6: arms a-d) | the runs folder |
| lossless/report2.py, report4.py, report5.py | RU/chat_compaction/lossless/ | lab code (the rounds' tables) | the runs folder from `CHAT_RUNS`; one comment reworded |
| lossless/watcher_pick_r5.json | RU/chat_compaction/lossless/watcher_pick_r5.json | lab rule output (the lamp's cut 0.8887) | none |
| lossless/run_arm3.sh, round5_chain.sh, round6_chain.sh, clone.sh, clone2.sh | RU/chat_compaction/lossless/ | lab code | the `cd`, Python and runs paths become `PY` and `CHAT_RUNS`; `cp -c` becomes `cp` |
| run_result4.sh | new | lab code | – |

Edits to chat_nights_08b.py:
- `lora.py` comes from code/nights;
- the watcher files come from `NIGHTS_DATA`, the same bytes as the lab's;
- the lock comes from `CHAT_LOCK`, the runs folder from `CHAT_RUNS`, the device from `CHAT_DEVICE`, the base from `BASE_GGUF`;
- comments naming the lab's coordinator are reworded.

## data/
| file | lab path | who wrote the content |
|---|---|---|
| data/bbh_sha256.txt | new: the sha256 of the lab's BBH copy, equal to upstream at 9ee07bd | lab rule output |
| data/BBH_LICENSE.txt | RU/inner_voice/data/bbh_LICENSE.txt | public data: BBH's MIT licence text (copyright 2022 suzgunmirac) |
| data/ids/body17_items.json | RU/inner_voice/box_home/out_8b/body17_items.json | lab rule output: the 400 lesson items, as stream positions |
| data/ids/fresh.json, data/ids/sealed.json | RU/word_table/routed/out/ | lab rule output: the read ids and the sealed ids (BBH item ids only) |
| data/teacher_answers/out_8b/arm_A400_cap1024.jsonl | RU/inner_voice/box_home/out_8b/ | open model output: **Qwen/Qwen3-8B**'s worked answers to 400 BBH questions (greedy, cap 1,024, thinking off). Per the record `row400_cap1024.json` ("model": "Qwen/Qwen3-8B"), made on 20 Nov 2026 by box_body.py on a rented RTX 4090. Its 323 right answers are the T323 lessons, byte for byte. Fields: id, out, ntok, cap, pred, right. No question text. |
| data/teacher_answers/out_4b/…, out_17b/…, out_06b/… | RU/inner_voice/box_home/ | open model output: Qwen/Qwen3-4B, Qwen/Qwen3-1.7B, Qwen/Qwen3-0.6B, same run and form; each record's "model" field names the body |
| data/teacher_answers/out_*/row400_cap1024.json | same folders | lab rule output: the run's counts |
| data/nights/out/sibling_copies/cot/arm_A.jsonl | RU/word_table/out/sibling_copies/cot/arm_A.jsonl | open model output: Qwen3-0.6B's chain-of-thought answers to the 2,080 stream items (cap 320) |
| data/nights/routed/out/fresh_plain{320,640,1280}.jsonl | RU/word_table/routed/out/ | open model output: Qwen3-0.6B's plain answers on the 986 (+100 seven-object) items at each job's cap |
| data/nights/routed/out/{fresh,sealed,caps,caps_amend,plain_source,split}.json | RU/word_table/routed/out/ | lab rule output |
| data/nights/routed/rows/dose150/out/*.jsonl | RU/word_table/routed/rows/dose150/out/ | open model output: Qwen3-0.6B. check_plain_* and fresh_plain_* are plain; check_habit and fresh_habit carry the one big night's add-on; conf_* are router 2's confidence numbers from the same model |
| data/nights/routed/rows/dose150/out/*.json, steps.txt | same | lab rule output |
| data/nights/routed/rows/sealed/out/*, steps.txt | RU/word_table/routed/rows/sealed/ | the same kinds as dose150, on the sealed set |
| data/nights/routed/sibling_copies/emb_L14.npy, emb_ids.json, centre_vec.npy | RU/word_table/routed/sibling_copies/ | open model output: Qwen3-0.6B's layer-14 hidden states (mean over tokens) of the 6,504 BBH items, their ids, the centre vector (the watcher's states) |
| data/nights/routed/sibling_copies/watcher_choice.json, SHA256.txt | same | lab rule output |
| data/nights/routed/sibling_copies/s2_watcher.py.txt | same | lab code (the watcher's recipe; a copy kept as text) |
| data/nights/routed/tennights/out/plan.json, out_long/plan.json | RU/word_table/routed/tennights/out/, …/tennights/pc/home/out_long/ | lab rule output: days, night and check ids (both identical) |
| data/nights/routed/tennights/out/reads/*.jsonl | RU/word_table/routed/tennights/out/reads/ | open model output: Qwen3-0.6B with the ten SHORT nights' add-ons on the Mac. Includes the stacked, sum and length-test reads |
| data/nights/routed/tennights/out_long/reads/*.jsonl | RU/word_table/routed/tennights/pc/home/out_long/reads/ | open model output: Qwen3-0.6B with the ten LONG nights' add-ons, on an RTX 4060 |

Notes on the data:
- No file under data/ holds a question's text.
- The answers often restate parts of a BBH question.
- No lesson or answer file under data/ holds text written by a closed model or a person. Every answer was written by an open Qwen3 model; the lessons are those answers or BBH's own keys.
- The other files under data/ are ids, numbers, lab `rule` strings, and one copy of lab code (`s2_watcher.py.txt`).

## What was considered and left out
- **The closed-model arm of the teacher study.** The lab's `lessons.json` holds three arms (TA384, TA316, T8_316) made from a closed frontier model's answers, or selected by them, together with that model's source hash. It is not shipped. `t_prep.py` rebuilds only the open-model arms.
- **The other closed-model files.** `t_prep2.py`, the closed-model answer folder under `box_home/` and every read or night of those arms are left out.
- **BBH's own files** (canary-marked). They are fetched at run time.
- **Model weights and add-ons.**
  - The lab's add-ons are not shipped: the T323 night, the one big night, the ten nights. The ten long add-ons are not on this machine.
  - The base GGUF (639 MB) is downloaded by the user.
  - The lamp model (90 MB) is downloaded by the user.
  - The llama.cpp source is cloned by the user.
- **Lab notes.** The RESULT_*.md, CARD_*.md and STATE_*.md files hold internal notes, names and paths. The rows they carry are in README_DRAFT.md with their KNOWN dates.
- **Chat runs.** Every talk's transcript, store, lessons and add-ons (`chat_compaction/runs/`, 14 GB) and every server log.
- **The site material.** `site_*` folders and the chat's site candidates.
- **The 0.8B body.** body_08b.py, w_08b.py, watcher_08b/ and the 0.8B GGUF are not used by any result here.
- **The lab's other lines of work** (other benchmarks' task files, game recordings, video): none is needed by results 1 to 4, and none is in the folder.
- **The PC chains.** pc_chain*.sh, wait_*.sh, the path-gate files and the PC logs: host paths and session names.
