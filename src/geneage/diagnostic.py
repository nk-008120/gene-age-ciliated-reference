"""Reference-composition diagnostic.

The paper's claim is that a single-cell gene-age comparison against a pooled
normal reference is not interpretable without reporting that reference's
composition. This module is the check that follows from it, so that a reader
can run on their own data what the paper ran on ours.

For one patient it returns the pooled estimate, the estimate against each
annotated normal type on its own, the spread across those, the estimate with
each type removed in turn, and a flag when any single removal moves the pooled
estimate by more than the pooled estimate's own magnitude. That last flag is
the lung result of this paper expressed as a rule.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .estimator import GeneAgeIndex, shift

#: Default absolute floor for the flag, alongside the ratio test. A fifth of the
#: effect the paper reports in lung. A convention I chose after seeing that the
#: ratio alone fires on any patient whose pooled estimate sits near zero, and
#: exposed here rather than buried so that a user can set their own.
DEFAULT_FLOOR = 0.02


@dataclass
class ReferenceReport:
    """What the diagnostic found for one patient."""
    patient: str
    pooled: float
    per_type: dict            # type -> estimate against that type alone
    cells: dict               # type -> cell count, when known
    transcript_share: dict    # type -> share of the reference's counts
    on_removal: dict          # type -> pooled estimate with that type removed
    flagged: list = field(default_factory=list)
    floor: float = 0.0        # the absolute floor the flag was computed with

    @property
    def spread(self) -> float:
        v = list(self.per_type.values())
        return float(max(v) - min(v)) if v else float("nan")

    @property
    def sd(self) -> float:
        v = list(self.per_type.values())
        return float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")

    @property
    def largest_removal(self) -> float:
        d = [abs(v - self.pooled) for v in self.on_removal.values()]
        return float(max(d)) if d else 0.0

    @property
    def removal_ratio(self) -> float:
        """The largest single removal divided by the pooled estimate's magnitude.

        This is the continuous quantity behind `flagged`, and the one to report.
        A value above 1 means some single cell type's removal moves the estimate
        by more than the estimate itself. It is unbounded as the pooled estimate
        approaches zero, which is why `flagged` also requires an absolute floor:
        read the two together, or set your own threshold on this.
        """
        p = abs(self.pooled)
        if p == 0.0:
            return float("inf") if self.largest_removal > 0 else 0.0
        return self.largest_removal / p

    @property
    def removal_ratios(self) -> dict:
        """Per cell type: its removal's size relative to the pooled magnitude."""
        p = abs(self.pooled)
        out = {}
        for c, v in self.on_removal.items():
            if not np.isfinite(v):
                out[c] = float("nan")
            elif p == 0.0:
                out[c] = float("inf") if abs(v) > 0 else 0.0
            else:
                out[c] = abs(v - self.pooled) / p
        return out

    def line(self) -> str:
        flag = ("  FLAG: " + ", ".join(self.flagged)) if self.flagged else ""
        return (f"{self.patient}: pooled {self.pooled:+.4f}; "
                f"{len(self.per_type)} types spanning {self.spread:.4f}; "
                f"largest single removal {self.largest_removal:+.4f} "
                f"(ratio {self.removal_ratio:.2f}){flag}")


def reference_report(tumour, reference: dict, index: GeneAgeIndex,
                     patient: str = "", cells: dict | None = None,
                     drop=None, floor: float = DEFAULT_FLOOR) -> ReferenceReport:
    """Run the diagnostic for one patient.

    `reference` maps each annotated normal cell type to its summed counts over
    the dataset's gene axis. `cells` optionally maps the same keys to cell
    counts, which are reported but not used in the arithmetic.

    A type is flagged when removing it moves the pooled estimate by more than
    the pooled estimate's own magnitude *and* by more than `floor`. The floor
    exists because the ratio test fires trivially when the pooled estimate sits
    near zero: a patient whose pooled value is -0.01 is flagged by any removal
    worth 0.011. The default of 0.02 is a fifth of the effect this paper
    reports in lung and is a convention I adopted, not a result. Set it to 0.0 for the
    bare ratio test.
    """
    if len(reference) < 1:
        raise ValueError("the reference has no annotated cell types")
    tumour = np.asarray(tumour, dtype=float)
    pooled = shift(tumour, sum(reference.values()), index, drop=drop)

    per_type, on_removal, tx = {}, {}, {}
    total = float(sum(float(np.asarray(v).sum()) for v in reference.values()))
    for ctype, counts in reference.items():
        per_type[ctype] = shift(tumour, counts, index, drop=drop)
        tx[ctype] = float(np.asarray(counts).sum()) / total if total else float("nan")
        rest = [v for c, v in reference.items() if c != ctype]
        on_removal[ctype] = (shift(tumour, sum(rest), index, drop=drop)
                             if rest else float("nan"))

    flagged = [c for c, v in on_removal.items()
               if np.isfinite(v) and abs(v - pooled) > abs(pooled)
               and abs(v - pooled) > floor]
    return ReferenceReport(patient=patient, pooled=pooled, per_type=per_type,
                           cells=dict(cells or {}), transcript_share=tx,
                           on_removal=on_removal, flagged=flagged, floor=float(floor))


def weighted_prediction(report: ReferenceReport) -> float:
    """The transcript-weighted mean of the per-type estimates.

    Add-on 4 found this predicts the pooled estimate with slope 0.945 and
    intercept -0.041 across 23 lung patients in two cohorts. The gap between
    this and `report.pooled` is what the pooling step costs.
    """
    return float(sum(report.transcript_share[c] * report.per_type[c]
                     for c in report.per_type))
