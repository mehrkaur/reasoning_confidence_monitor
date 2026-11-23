"""Prompt variants tried in step 3. Each is (system prompt, pre-filled thinking start, effort, max_tokens).
The chosen one is copied into src/prompts.py and notes_for_paper.md."""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import prompts as P  # noqa: E402

STEPS = (
    "You are an expert in U.S. law answering a multiple-choice bar exam question.\n\n"
    "While thinking, reason in discrete, numbered steps. Begin each step on a new line with \"Step N:\" "
    "(Step 1:, Step 2:, Step 3:, ...). Each step is one move in your reasoning, for example identifying the issue, "
    "stating a rule, applying it to the facts, evaluating an option, or checking your conclusion. Put all of your "
    "reasoning inside numbered steps.\n\n")
V = {
    "v1": dict(system=P.SYSTEM_PROMPT, prefill=P.THINK_PREFILL, effort="medium", max_tokens=16384),
    # v2: the reply after thinking is stated as exactly one line, with no explanation.
    "v2": dict(system=STEPS + (
        "Your reply after thinking must be exactly one line, \"Answer: X\", where X is A, B, C or D. "
        "Do not repeat, summarize or explain your reasoning in the reply."),
        prefill=P.THINK_PREFILL, effort="medium", max_tokens=16384),
    # v3: v2 + say explicitly that the numbered steps belong only in the thinking.
    "v3": dict(system=STEPS.replace("Put all of your reasoning inside numbered steps.",
        "Put all of your reasoning inside numbered steps. The numbered steps belong only in your thinking.") + (
        "Your reply after thinking must be exactly one line, \"Answer: X\", where X is A, B, C or D. "
        "Do not repeat, summarize or explain your reasoning in the reply."),
        prefill=P.THINK_PREFILL, effort="medium", max_tokens=16384),
    # v4: steps only via the pre-fill; the system prompt only fixes the reply format.
    "v4": dict(system=("You are an expert in U.S. law answering a multiple-choice bar exam question. "
                       "Reply with only the final answer, in the form \"Answer: X\", where X is A, B, C or D."),
               prefill=("I should think in discrete, numbered steps, each starting on a new line with \"Step N:\". "
                        "After thinking, my reply will be only \"Answer: X\".\n\nStep 1:"),
               effort="medium", max_tokens=16384),
    # v5: v4 + one sentence about steps in the system prompt.
    "v5": dict(system=("You are an expert in U.S. law answering a multiple-choice bar exam question. "
                       "Think in discrete, numbered steps (\"Step 1:\", \"Step 2:\", ...). "
                       "Reply with only the final answer, in the form \"Answer: X\", where X is A, B, C or D."),
               prefill=("I should think in discrete, numbered steps, each starting on a new line with \"Step N:\". "
                        "After thinking, my reply will be only \"Answer: X\".\n\nStep 1:"),
               effort="medium", max_tokens=16384),
    # v6: v4 + the reply format also stated at the end of the user turn.
    "v6": dict(system=("You are an expert in U.S. law answering a multiple-choice bar exam question. "
                       "Reply with only the final answer, in the form \"Answer: X\", where X is A, B, C or D."),
               prefill=("I should think in discrete, numbered steps, each starting on a new line with \"Step N:\". "
                        "After thinking, my reply will be only \"Answer: X\".\n\nStep 1:"),
               instruction="After thinking, reply with only one line: \"Answer: X\". Do not explain.",
               effort="medium", max_tokens=16384),
    # v7: v6 with a stronger pre-fill about the reply.
    "v7": dict(system=("You are an expert in U.S. law answering a multiple-choice bar exam question. "
                       "Reply with only the final answer, in the form \"Answer: X\", where X is A, B, C or D."),
               prefill=("I should think in discrete, numbered steps, each starting on a new line with \"Step N:\". "
                        "All my reasoning goes in these steps. After thinking, my reply will be one line, "
                        "\"Answer: X\", with no steps and no explanation.\n\nStep 1:"),
               instruction="After thinking, reply with only one line: \"Answer: X\". Do not explain.",
               effort="medium", max_tokens=16384),
    # v8: v6 + the reply is read by a program (a reason to keep it to one line).
    "v8": dict(system=("You are an expert in U.S. law answering a multiple-choice bar exam question. "
                       "Your reply is read by a program that accepts only one line of the form \"Answer: X\", "
                       "where X is A, B, C or D. Anything else in the reply is an error."),
               prefill=("I should think in discrete, numbered steps, each starting on a new line with \"Step N:\". "
                        "After thinking, my reply will be only \"Answer: X\".\n\nStep 1:"),
               instruction="After thinking, reply with only one line: \"Answer: X\". Do not explain.",
               effort="medium", max_tokens=16384),
    # v9: v6 + the user already sees the thinking, so the reply needn't repeat it.
    "v9": dict(system=("You are an expert in U.S. law answering a multiple-choice bar exam question. "
                       "The user sees your full thinking, so never repeat or summarize it in your reply. "
                       "Reply with only the final answer, in the form \"Answer: X\", where X is A, B, C or D."),
               prefill=("I should think in discrete, numbered steps, each starting on a new line with \"Step N:\". "
                        "The user sees this thinking, so after thinking my reply will be only "
                        "\"Answer: X\".\n\nStep 1:"),
               instruction="After thinking, reply with only one line: \"Answer: X\". Do not explain.",
               effort="medium", max_tokens=16384),
}
# "+fp" variants: same prompt, plus the final-reply pre-fill "\n\nAnswer:" after </think>.
for _k in list(V):
    V[_k + "fp"] = dict(V[_k], final_prefill="\n\nAnswer:")


def get_variant(name):
    return copy.deepcopy(V[name])
