#!/usr/bin/env python3
"""Print and check the 800-item held-out BBH dose ladder straight from data/dose_ladder/RUNG1.json."""
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data", "dose_ladder")

with open(os.path.join(DATA, "HELDOUT_ids.txt"), "rb") as f:
    ids_sha = hashlib.sha256(f.read()).hexdigest()
print(f"HELDOUT_ids.txt sha256: {ids_sha}")

with open(os.path.join(DATA, "RUNG1.json")) as f:
    d = json.load(f)

order = [
    ("p06", "Qwen3-0.6B plain (bf16)"),
    ("tT323pc_s162", "0.6B + Dose 1 (323 worked lessons, PC)"),
    ("t323", "0.6B + Dose 1 (323 worked lessons, Mac)"),
    ("tD2_s316", "0.6B + Dose 2 draw 1 (631 lessons, PC)"),
    ("tD2b_s316", "0.6B + Dose 2 draw 2 (631 lessons, PC)"),
    ("tD3_s630", "0.6B + Dose 3 (1,259 lessons, PC)"),
    ("p17", "Qwen3-1.7B plain (bf16)"),
    ("p4_nf4", "Qwen3-4B plain (4-bit NF4)"),
    ("p8_nf4", "Qwen3-8B plain (4-bit NF4, teacher)"),
]

print("\n800 held-out Big-Bench Hard items (20 tasks x 40 items):")
print(f"{'Model / arm':<44} {'As-run (1024)':>16} {'With re-read (2048)':>22}")
print("-" * 86)
for key, label in order:
    row = d["tables"][key]
    ar = row["as_run"]
    rr = row["with_reread"]
    print(f"{label:<44} {ar['right']:>3}/800 ({ar['pct']:5.2f}%)   {rr['right']:>3}/800 ({rr['pct']:5.2f}%)")

g_rr = d["gaps"]["with_reread"]["tD3_s630 minus p17"]
g_ar = d["gaps"]["as_run"]["tD3_s630 minus p17"]
print("\nDose 3 (0.6B) minus plain 1.7B:")
print(f"  With 2,048 re-read: {g_rr['points']:+.2f} pts, 95% paired redraw {g_rr['redraw95']}")
print(f"  As run (1,024 cap): {g_ar['points']:+.2f} pts, 95% paired redraw {g_ar['redraw95']}")
