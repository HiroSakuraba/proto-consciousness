"""Print the stage A–D pass-condition table."""

from __future__ import annotations

from .checks import all_results as stage_ab_results, distress_log
from .future import STAGES
from .stage_c import all_results as stage_c_results
from .stage_d import all_results as stage_d_results


def render() -> tuple[str, bool]:
    results = stage_ab_results() + stage_c_results() + stage_d_results()
    distress = distress_log()
    lines = [
        "Proto-consciousness reference simulator — stage A through D pass conditions",
        "seed=0 for the scripted episodes; the two-view sampler uses seed 0 and n=200",
        "",
        f"{'Stage':<6} {'Result':<6} Condition",
        f"{'-----':<6} {'------':<6} ---------",
    ]
    for result in results:
        mark = "PASS" if result.passed else "FAIL"
        lines.append(f"{result.stage:<6} {mark:<6} {result.condition}")
        lines.append(f"       {result.summary}")
        lines.append("")
    lines.append("Welfare log (not a consciousness result)")
    lines.append(
        f"       distress_ticks={distress['distress_time']} "
        f"matches high-urgency records={distress['high_urgency_records']}, "
        f"cap_fired={distress['capped']}, leak_after_cap={distress['leak_after_cap']}, "
        f"unresolved_when_reserve_is_gone={distress['unresolved_when_no_reserve']}"
    )
    lines.append("")
    lines.append("Stage status")
    for spec in STAGES:
        lines.append(f"       {spec.stage}. {spec.title}: {spec.status}. {spec.summary}")
    failed = [r for r in results if not r.passed]
    lines.append("")
    lines.append(f"{len(results) - len(failed)}/{len(results)} pass conditions passed.")
    return "\n".join(lines), not failed


def main() -> int:
    text, ok = render()
    print(text)
    return 0 if ok else 1
