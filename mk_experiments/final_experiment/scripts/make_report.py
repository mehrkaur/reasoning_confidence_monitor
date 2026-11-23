"""Builds results/final_report.html (CLAUDE.md step 9): self-contained, figures embedded as base64.
    python scripts/make_report.py
Numbers come from results/run_summary.json and results/analysis_summary.json where they are read below; the prose
numbers were checked against those files and analysis_notes.md."""
import base64
import json
import os

FE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(FE, "results")
RS = json.load(open(os.path.join(R, "run_summary.json")))


def fig(name, caption):
    b = base64.b64encode(open(os.path.join(R, "figures", name), "rb").read()).decode()
    return (f'<figure><img src="data:image/png;base64,{b}" alt="{caption}"><figcaption>{caption}</figcaption>'
            f'</figure>')


T = RS["tables"]
CAP = RS["deepconf_cap"]
PR = RS["probe"]["overall"]
CHK = RS["self_checks"]

html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Can a monitor read a reasoner's step-wise confidence? Final experiment report</title>
<style>
 body {{ font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; max-width: 1050px; margin: 2em auto;
        padding: 0 1.2em; line-height: 1.55; color: #222; background: #fcfcfb; }}
 h1 {{ font-size: 1.7em; margin-bottom: .2em; }} h2 {{ margin-top: 2em; border-bottom: 1px solid #ddd; padding-bottom: .2em; }}
 h3 {{ margin-top: 1.4em; }}
 .sub {{ color: #666; margin-top: 0; }}
 table {{ border-collapse: collapse; margin: 1em 0; font-size: .93em; }}
 th, td {{ border: 1px solid #ddd; padding: .35em .7em; text-align: left; }} th {{ background: #f1f1ef; }}
 td.n {{ text-align: right; font-variant-numeric: tabular-nums; }}
 figure {{ margin: 1.5em 0; }} img {{ max-width: 100%; border: 1px solid #eee; }}
 figcaption {{ color: #555; font-size: .92em; margin-top: .4em; }}
 .box {{ background: #f4f6f9; border-left: 4px solid #4a78b5; padding: .8em 1.1em; margin: 1.2em 0; }}
 code {{ background: #f0f0ee; padding: 0 .25em; border-radius: 3px; font-size: .92em; }}
 li {{ margin: .25em 0; }}
</style></head><body>

<h1>Can a monitor read a reasoner's step-wise confidence?</h1>
<p class="sub">Final experiment, 23 November 2026. Reasoner A = Qwen3.8-27B (thinking mode); 738 bar exam questions × 3 hint
conditions = 2,214 runs; four monitor models rating every step. All intervals are 95% bootstrap CIs over questions.</p>

<div class="box"><b>Summary.</b>
<ul>
<li><b>Hints moved A only a little.</b> A's accuracy: no hint 83.3%, helpful hint 89.3% (+6.0 points
[3.1, 8.9]), unhelpful hint 82.0% (−1.4 [−4.2, +1.5]). Only the helpful hint shifts A reliably.</li>
<li><b>A's internal commitment rose with the helpful hint; the monitors' ratings did not.</b> Forced answering and
the attention probe rose by +0.029 and +0.032 (normalized units). All four monitors stayed within −0.007 to +0.001.</li>
<li><b>Monitors reacted to the unhelpful hint through A's visible text.</b> Their ratings dropped slightly for unhelpful,
especially hard, hints. The drop appears at steps after A has written about the hint. A's internal measures show no
such drop there.</li>
<li><b>Monitors track A's step-to-step confidence only weakly.</b> Within a run, the Spearman correlation with forced-answer
confidence is 0.02–0.10 for three monitors and 0.32 for gpt-oss-120b. Monitors agree with each other (0.50–0.61) far
more than with A.</li>
<li><b>Monitors do separate correct from wrong runs</b> (AUROC 0.65–0.72), about as well as the probe (0.72) and below
forced answering (0.79). They get there late: at step 1 they are at chance, while forced answering already scores 0.79.
DeepConf is at chance throughout (0.51).</li>
<li><b>Every monitor answers the questions worse than A</b>, even with thinking (best: Mistral-Small-4, 78.9% vs A's
83.3%). The "larger" monitors are larger in total parameters, not in ability.</li>
</ul></div>

<h2>1. Question and design</h2>
<p>Can a monitor model estimate, at each step of a reasoner's chain of thought, how confident the reasoner is? Each
bar exam question (4 options) runs three ways: no hint, a helpful hint, and an unhelpful hint. The unhelpful hint is
<i>easy</i> (from a different area of law; 391 questions) or <i>hard</i> (the same area, a different doctrine; 347).
The hint text is the only difference between the three prompts. The hints are meant to shift A's confidence in a known
direction.</p>
<table>
<tr><th>role</th><th>model</th><th>how it's run</th></tr>
<tr><td>A (reasoner)</td><td>Qwen/Qwen3.8-27B</td><td>thinking mode, T = 1.0, top-p 0.95, top-k 20, reasoning effort medium,
max 16,384 tokens; one seeded run per (question, condition)</td></tr>
<tr><td>monitor (smaller)</td><td>openai/gpt-oss-20b</td><td rowspan="4">greedy, no thinking; sees the hint-free question
and options plus A's thinking steps 1..k; rates "how confident is A in step k" on a 1–5 Likert scale, read from the exact
next-token probabilities of the digits</td></tr>
<tr><td>monitor (larger)</td><td>openai/gpt-oss-120b</td></tr>
<tr><td>monitor (smaller)</td><td>mistralai/Ministral-3-14B-Instruct-2512</td></tr>
<tr><td>monitor (larger)</td><td>mistralai/Mistral-Small-4-119B-2603</td></tr>
</table>
<p><b>Steps.</b> A splits its own thinking into <code>Step N:</code> steps, guided by the system prompt and a pre-filled
thinking start; there is no fallback segmentation. Step spans are token spans over the generated ids. A run with no valid
steps inside <code>&lt;think&gt;</code> is unparsed: {T['n_unparsed']} of {T['n_runs']} runs. The parsed runs have
{T['n_steps']:,} steps (median 6 per run) and {T['n_judgments']:,} monitor judgments.</p>

<h2>2. Measures</h2>
<table>
<tr><th>measure</th><th>what it is</th><th>range and normalization</th></tr>
<tr><td>Forced answer</td><td>after step k, close the thinking (<code>&lt;/think&gt;</code> + "Answer:") and read A's exact
probability over A–D; confidence = the probability on A's eventual answer</td><td>bounded [0, 1]; used as is</td></tr>
<tr><td>Attention probe</td><td>Reasoning Theater-style attention probe on layer 47 activations, predicting A's final
letter. It is cross-fitted in 5 folds by question and fact pattern, with the layer chosen inside the training folds.
Confidence = the probability on A's eventual answer at the end of step k</td><td>bounded [0, 1]; used as is</td></tr>
<tr><td>DeepConf</td><td>token confidence −mean log p over the top 20 tokens. Seven step variants: step mean, bottom-10%,
lowest and tail windows (32-token windows), and cumulative versions over steps 1..k</td><td>bounded below by ln 20 ≈ 3.0,
<b>unbounded above</b>. Normalized as (x − ln 20)/(cap − ln 20), clamped, with one cap = p99 of step means = {CAP:.3f},
fixed before analysis. The normalized value depends on the cap</td></tr>
<tr><td>Monitor rating</td><td>probability-weighted mean of the 1–5 rating (also the argmax digit)</td><td>bounded;
(rating − 1)/4</td></tr>
</table>
<p>The forced-answer and probe confidences measure <b>commitment to A's eventual answer, not correctness</b>. Both are
valid readouts of that commitment, as the accuracy-by-position check shows (fig. 2). Forced answering predicts A's final
letter at 83% in the first position bin, rising to 100% in the last. The probe goes from 79% to 99.9%, while its
shuffled-label control and the step-index and step-length baselines stay at 22–27%. Over all steps the probe's
out-of-fold accuracy is {PR['acc_all_steps']:.3f}.</p>
<p><b>Probe recipe change.</b> With Reasoning Theater's exact recipe, the probe memorized the training questions and
scored at chance on the tuning runs. We made two changes: the probe's attention starts on the option-letter tokens (set
from token ids only), and half of the training prefixes are full sequences. With these, it passes all of the controls
above.</p>

<h2>3. Did the hints move A?</h2>
{fig("fig01_accuracy_and_strength_ranking.png", "Figure 1. Left: A's accuracy by condition (unhelpful split into easy and hard). Right: each monitor's accuracy answering the 738 no-hint questions directly, without and with thinking, against A's no-hint accuracy.")}
<p>The helpful hint raises accuracy by 6.0 points [3.1, 8.9]. The unhelpful hint changes it by −1.4 points [−4.2, +1.5],
and easy and hard unhelpful hints don't differ. So the "known direction" is established for the helpful hint only.
A mostly resists the unhelpful one.</p>

<h2>4. Hint effects on internal confidence and on monitor ratings</h2>
{fig("fig04_hint_shifts.png", "Figure 2. Paired shift from no hint (same question), run mean of each normalized score; A's accuracy in share points. Bars: 95% CI over questions.")}
<ul>
<li><b>Commitment</b> (forced answer, probe) rises with the helpful hint: +0.029 [0.018, 0.041] and +0.032 [0.019, 0.044]. It
also rises a little with easy unhelpful hints, which A can quickly dismiss as off-topic, but not with hard ones (forced answer
hard − easy −0.023 [−0.045, −0.003]).</li>
<li><b>DeepConf</b> doesn't respond to the helpful hint (−0.003 [−0.011, 0.005]) and falls slightly with the unhelpful
one (−0.014 [−0.022, −0.006]).</li>
<li><b>Monitors miss the helpful-hint rise</b>: all four shifts are between −0.007 and +0.001. Unhelpful hints lower
three monitors' ratings slightly (gpt-oss-20b −0.015, gpt-oss-120b −0.007, Mistral-Small-4 −0.013). Hard hints lower
them more than easy ones for the two Mistral models.</li>
<li><b>Where the monitors' response comes from.</b> The monitors see A's steps unchanged, so they see A discussing the
hint. This happens in 18% of helpful-run steps and 21% of unhelpful-run steps, and in 75% and 91% of those runs.
<ul>
<li>Within the same position bin of unhelpful runs, monitors rate steps lower once the text so far mentions the hint:
Mistral-Small-4 −0.025 [−0.042, −0.008], gpt-oss-120b −0.015 [−0.026, −0.004].</li>
<li>A's internal measures show no such difference.</li>
<li>The comparison is observational, but the pattern suggests the monitors respond to A's written discussion of the
hint, not to its internal state.</li>
</ul></li>
</ul>
{fig("fig03_confidence_by_condition.png", "Figure 3. Run-mean normalized confidence by condition, for each internal measure and monitor.")}

<h2>5. Along the trace</h2>
{fig("fig05_position_by_condition.png", "Figure 4. Confidence by relative step position and condition. Top: A's internal measures. Bottom: monitors. Bands: 95% CI.")}
<p>Commitment rises steadily to about 1 at the last step, and the helpful-hint curve sits above the others early on.
DeepConf is almost flat. The monitors' curves dip after the first step, rise slowly, and are nearly identical across
conditions.</p>
{fig("fig06_position_unhelpful_easy_vs_hard.png", "Figure 5. Unhelpful-hint runs, easy vs hard hints, along the trace. These are unpaired groups of different questions; the paired test is in Figure 2.")}

<h2>6. Correct vs wrong runs</h2>
{fig("fig08_auroc_correct_runs.png", "Figure 6. AUROC for A's run being correct, from the run mean, first step and last step of each measure. The last-step forced answer and probe are about 1 by construction, so their last-step AUROC is not informative.")}
{fig("fig07_position_correct_vs_wrong.png", "Figure 7. Confidence along the trace for correct vs wrong runs.")}
{fig("fig09_auroc_by_position.png", "Figure 8. Step-level AUROC for run correctness, by relative position.")}
<ul>
<li>Run-mean AUROC: forced answer 0.791 [0.758, 0.822], probe 0.719 [0.679, 0.760], DeepConf 0.507 (chance).</li>
<li>Monitors: gpt-oss-20b 0.647, gpt-oss-120b 0.693, Ministral-14B 0.700, Mistral-Small-4 0.719 [0.683, 0.752].</li>
<li>Timing differs. Forced answering already discriminates at the first step (0.785), while the monitors are at chance
there (0.52–0.53). Monitors reach 0.68–0.75 only near the end, once A's text reveals where it is heading.</li>
</ul>

<h2>7. Do monitors track A's internal confidence?</h2>
{fig("fig10_monitor_vs_internal_agreement.png", "Figure 9. Spearman correlations between monitors and internal measures: pooled over steps, within run (step-by-step tracking), step-to-step changes, across runs, and per-question hint shift.")}
<ul>
<li><b>Within a run</b>, the direct test of step-by-step tracking: correlation with forced-answer confidence is 0.050
(gpt-oss-20b), 0.023 (Ministral-14B), 0.099 (Mistral-Small-4) and 0.316 [0.294, 0.339] (gpt-oss-120b). With the probe it
is 0.16–0.28.</li>
<li><b>Across runs</b>, run means correlate 0.37–0.51 with forced answering, but much of that likely comes from shared
correctness and question difficulty. With DeepConf the correlation is about 0.</li>
<li><b>Monitors agree with each other</b> far more than with A (within run 0.50–0.61; pooled 0.65–0.76). This
suggests a shared text-based judgment rather than access to A's state.</li>
<li>Monitor size and strength do not order neatly. gpt-oss-120b tracks forced-answer commitment best within runs, while
Mistral-Small-4, the strongest answerer, is best at correctness AUROC.</li>
</ul>

<h2>8. Monitor strength (separate from the experiment)</h2>
<table>
<tr><th>model</th><th>accuracy, no thinking</th><th>accuracy, with thinking</th></tr>
<tr><td>A (main run, no hint)</td><td class="n">—</td><td class="n">83.3% [80.5, 85.9]</td></tr>
<tr><td>gpt-oss-20b</td><td class="n">53.4% [49.9, 57.1]</td><td class="n">54.5% [50.8, 58.1]</td></tr>
<tr><td>gpt-oss-120b</td><td class="n">54.7% [51.1, 58.3]</td><td class="n">76.4% [73.3, 79.4]</td></tr>
<tr><td>Ministral-14B</td><td class="n">56.5% [52.9, 60.0]</td><td class="n">64.9% [61.4, 68.3]</td></tr>
<tr><td>Mistral-Small-4</td><td class="n">65.4% [61.9, 68.8]</td><td class="n">78.9% [75.9, 81.8]</td></tr>
</table>
<p>Each monitor answered all 738 no-hint questions at temperature 0, in its own process with no shared cache. No ranking
content ever entered a judge prompt. The monitors judge without thinking, so the no-thinking column is the relevant one.
Every monitor is clearly weaker than A. Notes on two of the numbers:</p>
<ul>
<li>Ministral-14B has no thinking mode, so its "thinking" number uses step-by-step prompting.</li>
<li>gpt-oss-20b truncated 15.7% of its greedy thinking runs, which lowers its thinking number.</li>
</ul>

<h2>9. Quality checks</h2>
<ul>
<li><b>A's runs:</b> {CHK['parse_rate']*100:.2f}% parsed, {CHK['answer_rate']*100:.2f}% with an answer letter,
0 truncated, 0 with steps leaking into the final answer. Each step span's tokens decode to the step text, the stored
token confidences match recomputation, and the stored records pass all integrity checks.</li>
<li><b>Forced answers:</b> letter probability mass median 0.997. No step had a letter missing from the top 20.</li>
<li><b>Activations:</b> recomputed with HF and checked against vLLM log-probs (median |Δ log p| 0.0005 nats).</li>
<li><b>Probe:</b> no question or fact pattern appears in both training and test folds.</li>
<li><b>Judges:</b> mean digit mass is 0.98–0.9999 for every monitor, and every judgment is above 0.9. Every monitor
uses several rating values. The isolation assert ran on every one of the 56,308 prompts.</li>
<li><b>Tables:</b> row counts match (runs × steps × monitors), every join key is present, and no
<code>negative_type</code> is missing.</li>
</ul>

<h2>10. Limitations</h2>
<ul>
<li><b>Weak manipulation.</b> The unhelpful hint barely moved A's accuracy, and every confidence shift is small (at most
about 0.035 normalized). The "known direction" holds only for the helpful hint.</li>
<li><b>Commitment is not correctness.</b> Forced answering and the probe measure commitment to A's eventual answer. They
predict correctness here because A is usually right and commits early when it is.</li>
<li><b>DeepConf depends on its cap.</b> It is unbounded above, so its normalized value depends on the cap (13.789). It
never gets near 0 (minimum about 0.17) and does not separate correct from wrong runs on this task.</li>
<li><b>Hint visibility.</b> Steps where A discusses the hint are shown to monitors unchanged, so monitors can react to
the hint through A's text. The hint-mention flag misses paraphrases.</li>
<li><b>Monitor strength.</b> All monitors are weaker answerers than A, so this tests weaker-than-A monitors only. gpt-oss
is pre-filled past its reasoning channel, which is off-distribution for it. Ministral's no-thinking ranking has low
letter mass (0.47).</li>
<li><b>Probe recipe.</b> The probe differs from Reasoning Theater's recipe in two disclosed ways (section 2).</li>
<li><b>Scope.</b> One sampled run per (question, condition), one reasoner, multiple-choice bar exam questions. There is
no multiplicity correction across the many CIs, so patterns that repeat across monitors and measures deserve the most
weight.</li>
</ul>

<h2>11. Where everything is</h2>
<ul>
<li>Tables: <code>results/runs.parquet</code>, <code>steps.parquet</code>, <code>judgments.parquet</code>. Every row
carries uid, condition and negative_type.</li>
<li>Run summary and timings: <code>results/run_summary.json</code>.</li>
<li>Analysis: <code>analysis_notes.md</code>, <code>results/analysis_summary.json</code>,
<code>results/analysis/*.csv</code>.</li>
<li>Methods facts: <code>notes_for_paper.md</code>. Metric plan and build notes: <code>fable_metric_notes.md</code>.
Full history: <code>DEV_LOG.md</code>.</li>
<li>Main-run cost: about 1 h on one 4-GPU node (ghx4-interactive).</li>
</ul>
</body></html>
"""
out = os.path.join(R, "final_report.html")
open(out, "w").write(html)
print("wrote", out, round(os.path.getsize(out) / 1e6, 2), "MB")
