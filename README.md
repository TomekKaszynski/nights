# Nights + Reuse

Code, frozen splits, and measured results from running overnight LoRA consolidation ("nights") alongside disk-backed lookup and file reuse on small open models (`Qwen3-0.6B`, `Qwen3-8B` teacher, `all-MiniLM-L6-v2` router).

![Qwen3-0.6B dose ladder on 800 held-out Big-Bench Hard items](assets/nights_chart_16x9_v2.png)

## Summary of measured results

1. **Dose ladder on 800 held-out Big-Bench Hard items** (`data/dose_ladder/`, `Qwen3-0.6B` student, open `Qwen3-8B` teacher, 20 tasks x 40 held-out items, 2,048-token re-read on cut/unread items):
   - Plain `Qwen3-0.6B`: **38.62%** (`309/800`)
   - + Dose 1 (323 worked lessons): **57.38%** PC (`459/800`) / **58.38%** Mac (`467/800`)
   - + Dose 2 (631 worked lessons, mean of two PC draws): **60.88%** (`489/800` and `485/800`)
   - + Dose 3 (1,259 worked lessons, one PC draw): **64.62%** (`517/800`)
   - Plain `Qwen3-1.7B`: **58.88%** (`471/800`) -> Dose 3 leads by **+5.75 pts** (95% paired redraw `[+1.88, +9.62]`; as run at 1,024 cap: `505` vs `461`, `+5.50 [+1.62, +9.38]`)
   - Plain `Qwen3-4B` (4-bit NF4): **74.62%** (`597/800`)
2. **Format ablation on 400 held-out BBH items** (`code/one_night/`, `Qwen3-0.6B` on MacBook MPS):
   - Plain `0.6B`: **38.50%**
   - Bare right answers (`B323`, 323 items): **40.25%** (`+1.75`, and crashed `multistep_arithmetic_two` from `75%` to `5%`)
   - Teacher worked solutions (`T323`, 323 items): **53.25%** (`+14.75`; at least `+12.5` bounded for 44 cap hits)
   - Matched 148 items both models got right: teacher worked reasoning (`T148`) **51.50%** (`+13.0` vs plain `[+7.5, +18.5]`, `+13.0` vs own `[+7.5, +18.25]`) vs model's **own right answers (`O148`) 38.50% (`0.0 [-4.75, +4.75]`)**
3. **Ten nights in a row: stacked vs isolated adapters + state router** (`code/nights/`):
   - Stacking 10 nights into one adapter forgets earlier days (`date_understanding` dropped from `62.5%` on its own night to `26.2%` by night 5, `37.5%` by night 10; `temporal_sequences` `100% -> 72.5%`).
   - Summing the 10 adapters at full strength collapsed accuracy to **16.27%** (vs `38.67%` plain).
   - Keeping one LoRA adapter per day (2 tasks/day) + a layer-14 hidden-state router woke the right day's adapter **986/986** (dev) and **553/553** (sealed) with `1.00` kept share on earlier days.
   - Equal-dose control (one big 6,966-step night on all 2,415 items together): **57.00% / 55.73%** vs ten isolated long nights **54.80% / 55.35%**. Keeping adapters apart does not beat a single joint retrain at the same dose; it lets you add a day without touching earlier days' answers.
4. **Fast serving path (`llama.cpp`)** (`code/fast_path/`):
   - Converting a 40 MB LoRA to GGUF takes `~3.2s` and matches PyTorch `20/20` on day-6 `temporal_sequences` (`4/20` plain -> `20/20` awake) at `150.7 / 118.7 tok/s` on Apple Silicon (`--cache-ram 0` required because prompt cache does not track adapter swaps).
5. **Reuse control: facts stay on disk** (`code/chat_demo/`, home-made compaction test on `Qwen3-0.6B`):
   - Across 10 chat compactions (60 planted details), nights + 90 MB `all-MiniLM-L6-v2` router + clean second call scored **60/60** exact and **50/60** reworded (vs **0/60** for summary compaction).
   - Head-to-head control on the same questions: plain disk lookup beat the LoRA weights (**65/72 vs 58/72** across three 4-compaction talks; **57/60 vs 50/60** on the 10-compaction talk). The LoRA got zero questions right that disk lookup missed.

## Verify and rerun

Check the 800-item dose ladder from the shipped result files (no GPU needed, <1s):

```sh
python3 code/dose_ladder/verify_dose_ladder.py
```

Recompute all Result 2 rows (ten nights, router wake rate `986/986` and `553/553`, stacked vs isolated, equal-dose control) in seconds with no model:

```sh
sh code/nights/run_result2.sh report work2/
```

Retrain and evaluate Result 1 (`plain` / `B323` / `T323` on `Qwen3-0.6B`, deterministic on Apple Silicon):

```sh
sh code/one_night/run_result1.sh work1/
```

Run the fast GGUF export + `llama-server` check (requires `LLAMA_CPP_SRC` and `Qwen3-0.6B-Q8_0.gguf`):

```sh
LLAMA_CPP_SRC=/path/to/llama.cpp sh code/fast_path/run_result3.sh work3/
```

Run the compaction demo self-test (no model needed):

```sh
python3 code/chat_demo/chat_nights_08b.py --selftest
```

## Setup

- Python 3.11+ with `torch`, `transformers`, `numpy`, `safetensors` (runs tested on Apple Silicon MPS and an 8 GB RTX 4060 spilling to 32 GB host RAM; the initial 323 `Qwen3-8B` teacher answers were generated on a rented RTX 4090 for about `$0.41`).
- Base model: `Qwen/Qwen3-0.6B` (Apache-2.0, revision `c1899de289a04d12100db370d81485cdf75e47ca`).
- Router for Result 4: `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0, 90 MB).
- Benchmark data: `code/fetch_bbh.sh` downloads `suzgunmirac/BIG-Bench-Hard` (MIT) at pinned commit `9ee07bd481feebf959a6b59d61ea57bdcf30964d` and checks SHA-256 hashes against `data/bbh_sha256.txt`.

## Honest limits

- **Task distillation on 20 BBH task families, held out by item.** The 0.6B model saw different items of the same 20 task families, not unseen task types. Whether `Qwen3` saw BBH during pretraining is unknown (both student and teacher share the same family).
- **Not self-improvement at 0.6B.** Training on the model's own right answers (`O148`) gave `0.0 [-4.75, +4.75]`. All lift came from the 8B teacher's worked reasoning.
- **Plain 1.7B had no nights.** Comparing `0.6B + nights` to `plain 1.7B` shows overnight task lessons can outweigh ~2.8x parameters on these tasks; it does not claim small beats an equally trained 1.7B.
- **Single-seed / small-sample caveats.** Dose 3 (`517/800`) is one training draw; Dose 2 is the mean of two draws (`61.12%` and `60.62%`). Result 2's read sets (`986` and `553`) were never trained on, though both were read during development. Result 4 is a synthetic compaction test rather than a public long-memory benchmark.
- **Hardware & determinism notes.** See `REPRO_CHECK.md` for full byte-identical rerun checks (`38.50 / 40.25 / 53.25`, all 1,500 answers byte-identical on one machine) and machine-to-machine differences.

## Related work

- Google, *Language Models Need Sleep* (arXiv:2606.03979)
- *Beyond Inference-Only Deployment: Comparing Weight-Based Consolidation Against Cascading Compaction* (arXiv:2605.24657)
- TMEM, *Scaling Self-Evolving Agents via Parametric Memory* (arXiv:2606.04536)
- SoLA (2026) and ELDER (AAAI 2025) on per-item/routed adapters
- Test-time training on BBH with a shared adapter (arXiv:2411.07279)

## License

Code in this repository is licensed under **Apache-2.0** (`LICENSE`). See `DATA_NOTICE.md` for benchmark and third-party model licensing.
