# When is a completed repair worth keeping?

The [paired-repair assay](paired-repair.md) found that a continuing body
paid extra upkeep for its old bridge when a lesion moved to the other
region. Here the same 12–14-unit simulated body can face another lesion
either at the repaired site or in the other region. The comparison asks
when retained physical structure pays for the cost of carrying it.

## Design

The experiment starts with a successful bridge repair after a shortage.
We then restore the primary conduit and fork that same physical body.
At restoration, the future lesion's site and cause have not been used by
the maintenance policy. The lesion gap is 3, 8, 16, 32, or 64 ticks.
Whether the lesion returns or moves is crossed with the second cause
(external shortage or internal brownout).

- **Retire** disconnects the idle bridge once the primary conduit is
  restored. There is no refund of repair energy.
- **Grace** keeps the bridge for 12 healthy ticks and then disconnects it.
- **Retain** keeps paying upkeep while the bridge remains installed.
- **Retain with cold costs** preserves the same physical bridge, while
  the planner evaluates route choices using the costs of a fresh repair.

Repair wallets are pre-funded equally from the shared substrate. This
allows rebuilding under retirement and prevents an exhausted wallet
from deciding the comparison in advance. At the second lesion, the
adaptive controller can buy the same noisy reading as in the preceding
assay, and both route options have the same one-tick actuator startup.
The aware controller uses payoff tables for a preexisting bridge and a
fresh repair fitted on separate development seeds. It observes whether
the bridge actually exists at the currently damaged site. It has no
advance knowledge of the next site, cause, or waiting time. The fixed
grace period is a physiology rule, with no learned recurrence predictor.

Net utility includes work served during the healthy gap and the second
lesion, minus forwarding, upkeep and the paid actions. The first repair
is identical across arms and excluded from the comparison. The bootstrap
resamples complete seeds, keeping the paired conditions together. The
break-even estimate mixes the two tested locations at a specified gap
and with the two second causes equally weighted. Its interval is
conditional on a bootstrap sample having an interior break-even point.

```bash
PYTHONPATH=src python -m proto_consciousness.repair_retention_study \
  --development 24 --seeds 48 --start 700
```

## Held-out results

The 48 seeds yield 3,840 trials across the four policies and matched
conditions. The following gains are for keeping the bridge versus
retiring it immediately.

| Healthy gap | Gain if the lesion returns | Gain if the lesion moves | Break-even probability of return |
| ---: | ---: | ---: | ---: |
| 3 ticks | +2.303 | −0.270 | 10.5% |
| 8 ticks | +2.279 | −0.320 | 12.3% |
| 16 ticks | +2.173 | −0.400 | 15.5% |
| 32 ticks | +2.046 | −0.560 | 21.5% |
| 64 ticks | +1.737 | −0.880 | 33.6% |

At three ticks, the return gain had a 95% seed-bootstrap interval of
2.229 to 2.380 and the break-even probability had an interval of
10.2% to 10.8%. At 64 ticks, the return gain's interval was 1.644 to
1.832 and break-even rose to 32.4% to 34.9%. The moved-lesion penalty
was the upkeep on the idle old bridge throughout the gap and response.

On returning lesions, the aware controller reused the bridge and
recovered in **96/96 trials at every gap**, with recovery in three
ticks by the sustained-service criterion. Retirement recovered in
86–89 of 96 trials depending on the gap. Treating failures as later than
the 24-tick observation window, mean recovery time under retirement was
8.6–9.1 ticks. The aware controller bought no new reads for returning
lesions, compared with 64 reads per gap after retirement. In this
fixture the installed bridge made the same repair worthwhile under both
causes.

Keeping the physical bridge while using cold-repair costs cut reuse to
27–33 of 96 returning trials and reduced net utility by 1.54–1.72 units
relative to the aware controller. The twelve-tick grace period matched
retention in the two short gaps. After expiry it incurred 0.12 units of
upkeep and gave the same repair outcome as immediate retirement.

These results establish a value for retained physical structure when
the task recurs at the same site and the controller accounts for that
structure. The probability thresholds describe this arena, its costs,
and the tested cause mix. Recurrence prediction and adapting the
retirement rule from experience are open.

[Compressed held-out trial data](repair-retention.json.gz)
