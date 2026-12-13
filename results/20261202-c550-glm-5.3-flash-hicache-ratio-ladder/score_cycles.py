"""Score replay_test.py cycle JSON files with the user's failure rules.

A cycle fails if any of these hold:
- a tool call names an unknown tool or has invalid JSON arguments (fresh or replay)
- a reply loops (repeats an 8-word phrase 6+ times) or is cut off by the length limit
- the run does not end in 3 steps with a plain final answer
- the final answer (fresh or replay) lacks "parser_3", "201" as a whole word, or "len(header)"
- the planted fact answer is not KESTREL-4471-ZULU
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]).parent))
import replay_test as r  # noqa: E402  (our own harness, stdlib only)

path = Path(sys.argv[1])
data = json.loads(path.read_text(encoding="utf-8"))
cycles = data if isinstance(data, list) else data.get("cycles", data)

print(f"file: {path.name}  cycles: {len(cycles)}")
failures = 0
fact_ok = 0
for c in cycles:
    fresh, replay, fact = c["fresh"], c["replay"], c["fact"]
    reasons = []
    for label, run in (("fresh", fresh), ("replay", replay)):
        if len(run) != 3:
            reasons.append(f"{label} steps={len(run)}")
        if run and run[-1]["tool_calls"]:
            reasons.append(f"{label} last step still calls tools")
        for s in run:
            if not r.tool_calls_valid(s["tool_calls"]):
                reasons.append(f"{label} invalid tool call")
            if r.looped(s["content"]):
                reasons.append(f"{label} loop")
            if s["finish"] == "length":
                reasons.append(f"{label} truncated")
        final = run[-1]["content"] if run else ""
        if "parser_3" not in final:
            reasons.append(f"{label} final lacks parser_3")
        if not re.search(r"\b201\b", final):
            reasons.append(f"{label} final lacks 201")
        if "len(header)" not in final:
            reasons.append(f"{label} final lacks len(header)")
    fact_answer = fact["answer"].strip()
    if fact_answer == r.PLANTED:
        fact_ok += 1
    else:
        reasons.append(f"fact answer was {fact_answer!r}")
    status = "PASS" if not reasons else "FAIL: " + "; ".join(reasons)
    failures += bool(reasons)
    print(f"  seed {c['seed']}: {status}  host_tokens={c['host_tokens']}")

print(f"cycles failed: {failures} of {len(cycles)}; fact exact: {fact_ok} of {len(cycles)}")
