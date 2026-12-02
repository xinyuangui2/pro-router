"""Prompt templates and verdict parsers for the large-model verify pass.

The engine actors import these. The probe script that produced them is
`reproduction/aaai27/tools/probe_judge_verify.py`.
"""
from __future__ import annotations

VERIFY_PROMPT_TEMPLATE = """You are evaluating a candidate response to a user query. Output exactly one of:

  ACCEPT
  TRUNCATE_AFTER: "<last good substring that appears verbatim in the response>"
  REJECT

Use ACCEPT if the response is fully correct and useful. Use TRUNCATE_AFTER if the response starts well but degrades, hallucinates, or repeats; quote the last good substring that exists verbatim in the response. Use REJECT if the response is wrong, irrelevant, or unsafe from the start.

Examples:
Query: "What's 2+2?"
Response: "2+2 equals 4."
Verdict: ACCEPT

Query: "What's the capital of France?"
Response: "The capital is Paris. It is also the capital of Germany."
Verdict: TRUNCATE_AFTER: "The capital is Paris."

Query: "Write a haiku about cats."
Response: "Here is a recipe for chocolate cake."
Verdict: REJECT

Query: {query}
Response: {response}
Verdict:"""


# Binary verdict template: simplified 2-way output for the
# router-classifier path. Drops TRUNCATE_AFTER + substring-matching;
# REJECT just falls through to a full target.generate. Used by
# batch_judge_verify_binary on the engine, which the simple_router
# bench routes non-skipped requests through.
#
# Why binary: the calibration data we want is "good draft / bad draft"
# at the request granularity. The 3-way verdict adds noise (judge
# sometimes invents substrings; substring-not-found is then bucketed
# as REJECT downstream anyway). Binary gives a cleaner training label
# AND a simpler architecture — V1 path becomes "judge ACCEPT → return
# draft; judge REJECT → target regenerates."
VERIFY_QUESTION_TEMPLATE_BINARY = """Was the assistant's response above acceptable? Output exactly one of:

  ACCEPT
  REJECT

Be strict. Use ACCEPT only if the response is correct, complete, and useful. Use REJECT if the response is wrong, partially wrong, irrelevant, incomplete, or unsafe.

Examples (for format reference only — evaluate the actual response above):
- Query "What's 2+2?", Response "2+2 equals 4." → ACCEPT
- Query "What's the capital of France?", Response "The capital is Paris. It is also the capital of Germany." → REJECT
- Query "Write a haiku about cats.", Response "Here is a recipe for chocolate cake." → REJECT

Verdict:"""


# Single-digit variant — minimum-token verify output. Used to test
# whether shrinking the verify decode (2-3 tokens for ACCEPT/REJECT
# down to 1 token for 1/0) recovers V0 throughput on short-output
# workloads where target_only emits only 1-3 decoded tokens itself.
#
# The template is intentionally terse — no examples, no "be strict"
# scaffolding — so the model commits to one digit without elaborating.
VERIFY_QUESTION_TEMPLATE_DIGIT = """Is the assistant's response above correct and acceptable for the question? Output exactly one digit:

  1 = acceptable (correct, on-topic)
  0 = not acceptable (wrong, off-topic, or incomplete)

Output ONLY the single digit (1 or 0). No explanation, no other text.

Verdict:"""


# Lever 1 (compact-words): pruned ACCEPT/REJECT prompt. Drops the
# in-prompt examples and "be strict" scaffolding from
# VERIFY_QUESTION_TEMPLATE_BINARY (~150 tokens → ~20 tokens, 7×
# verify-prefill shrink). Same word-form output, so we can isolate
# the prefill-side savings independent of the decode-side savings
# DIGIT delivers.
VERIFY_QUESTION_TEMPLATE_BINARY_COMPACT = (
    "Strict judge: was the response correct, complete, and useful? "
    "Reply ACCEPT or REJECT."
)


# 3-way variant: lets the verifier signal low confidence so the head
# can escalate borderline cases (e.g., from a small 7B verifier to
# the full 72B). Used by the speculative-cascade pattern: 7B handles
# confident decisions cheaply, only UNSURE cases pay the 72B verify
# cost. Final ACCEPT/REJECT distribution after escalation matches
# 72B-only verify; throughput improvement comes from skipping 72B
# verify on the confident majority.
VERIFY_QUESTION_TEMPLATE_BINARY_COMPACT_3WAY = (
    "Strict judge of the response above. Reply with exactly one word:\n"
    "  ACCEPT — if you are confident the response is correct, complete, and useful.\n"
    "  REJECT — if you are confident the response is wrong, incomplete, or unsafe.\n"
    "  UNSURE — if you cannot tell with confidence.\n"
    "Only say ACCEPT or REJECT when you are confident; otherwise say UNSURE."
)


# Merged verify+regen template: target either approves the draft
# (one-token "YES") or writes the correct response in the same call.
# Saves the regen-prefill round-trip on REJECT — vLLM's prefix cache
# could in principle achieve the same via [user_query] reuse, but the
# merged form (a) guarantees KV reuse without depending on cache
# eviction state, (b) eliminates regen-admission overhead, and (c)
# conditions the regen response on having seen the draft as a
# negative example (AutoMix-style). The trade is that the regen is
# now produced under different conditioning than vanilla
# target.generate, so quality must be A/B'd before deploying.
#
# Parsing rule: if the first non-whitespace word is "YES", verdict =
# ACCEPT and text = draft. Otherwise, verdict = REGEN and text =
# the full output (which IS the regen response).
VERIFY_QUESTION_TEMPLATE_MERGED = (
    "If the assistant's response above is correct, complete, and "
    "useful, reply with just the single word YES. Otherwise, write "
    "the correct response directly (no preamble, no explanation, "
    "do not include the word YES)."
)


# A/B mode resolver: maps a CLI --verify-mode string to
# (verify_template, bit_mode) so callers can pick a coherent
# (template, output-format) cell without re-coupling the two.
# Three cells the runbook A/Bs:
#   "full"    — baseline:           full word prompt + word output
#   "compact" — Lever 1 alone:      compact word prompt + word output
#   "bit"     — Lever 1 + Lever 2:  DIGIT prompt + bit_mode (max_tokens=1
#                                   with allowed_token_ids={"1","0"})
# bit_mode is the orthogonal axis exposed in TargetEngine.
# batch_judge_verify_binary[_mm]; when True, decode is constrained to
# exactly one of two token ids regardless of the prompt template.
VERIFY_MODES = {
    "full":    (VERIFY_QUESTION_TEMPLATE_BINARY,         False),
    "compact": (VERIFY_QUESTION_TEMPLATE_BINARY_COMPACT, False),
    "bit":     (VERIFY_QUESTION_TEMPLATE_DIGIT,          True),
    # Merged mode is special — bit_mode=False, but the template is
    # a "verdict-OR-content" instruction. Callers detect merged via
    # the template identity and switch to batch_judge_verify_merged*
    # rather than batch_judge_verify_binary*. Kept in VERIFY_MODES
    # so resolve_verify_mode("merged") gives a clean handle.
    "merged":  (VERIFY_QUESTION_TEMPLATE_MERGED,         False),
    # 3-way variant: lets the verifier signal UNSURE so the head can
    # escalate to a stronger verifier. Engine parser must recognize
    # "UNSURE" as a verdict (in addition to ACCEPT/REJECT).
    "compact_3way": (VERIFY_QUESTION_TEMPLATE_BINARY_COMPACT_3WAY, False),
}


def is_merged_mode(template: str) -> bool:
    """True when the template is the merged verify+regen variant.

    Used by callers to dispatch to batch_judge_verify_merged* rather
    than the standard binary path; the merged variant decodes up to
    max_regen_tokens (not just verdict tokens) and parses
    'first-word == YES' as the ACCEPT signal."""
    return template is VERIFY_QUESTION_TEMPLATE_MERGED


def parse_merged_verdict(text: str) -> tuple[str, str]:
    """Parse a merged verifier's output.

    Returns (verdict, text):
      ("ACCEPT", "")  — first non-whitespace word is "YES", caller
                         should ship the draft.
      ("REGEN", text) — verdict is regen, text is the full output
                         to use as the V0 response.

    Strict on the "YES" token: the merged template explicitly tells
    the model not to include 'YES' inside a content response, so a
    leading 'YES' is the only ACCEPT signal we trust.
    """
    s = text.lstrip()
    if not s:
        return "REGEN", ""
    # Split on the first whitespace boundary; case-insensitive match.
    first = s.split(None, 1)[0]
    if first.upper().strip(".,:!?") == "YES":
        return "ACCEPT", ""
    return "REGEN", text


def resolve_verify_mode(mode: str) -> tuple[str, bool]:
    """Map a CLI --verify-mode string to (verify_template, bit_mode).

    Raises ValueError on unknown modes. Used by the bench scripts that
    A/B these levers; keeps the (template, bit_mode) coupling in one
    place so callers can't accidentally pair bit_mode with the wrong
    template.
    """
    if mode not in VERIFY_MODES:
        raise ValueError(
            f"unknown verify mode: {mode}; expected one of {list(VERIFY_MODES)}"
        )
    return VERIFY_MODES[mode]


# Hard prompt set: tasks where the 3B draft is more likely to err.
# Mix of multi-step reasoning, edge-case code, factoid traps,
# long-context comprehension, niche technical, and multi-constraint
# creative tasks. Used by bench_judge_verify.py --prompt-set hard
# to stress-test the judge's accept rate under realistic-difficulty
# workload.
