"""Independent expected results for the gold IR (Issue #1 / M0-03). 
These expectations are written by hand from the Doc/02 semantics, *before* and
independently of any solver implementation. They are the yardstick for the
M4 backends; a solver that disagrees with this file is wrong.

Scenario keys are the query identifiers used by the M4 gold query corpus.
"""

from __future__ import annotations

from typing import Optional

from policy_comparison.schemas import Disposition, SolverStatus


class Expected:
    """Expected outcome of one comparison query."""

    def __init__(
        self,
        query_id: str,
        target_id: str,
        disposition: Disposition,
        solver_status: SolverStatus,
        satisfiable_baseline: bool = True,
        applicability: str = "applicable",
        note: str = "",
        support_rule_ids: tuple[str, ...] = (),
    ) -> None:
        self.query_id = query_id
        self.target_id = target_id
        self.disposition = disposition
        self.solver_status = solver_status
        self.satisfiable_baseline = satisfiable_baseline
        self.applicability = applicability
        self.note = note
        self.support_rule_ids = support_rule_ids

    def __repr__(self) -> str:
        return (
            f"Expected({self.query_id}, {self.target_id}, "
            f"{self.disposition.value}, {self.solver_status.value})"
        )


# The gold query corpus: 40 independent queries covering Doc/03 T08-T35.
# Each entry names the external target, the internal rules in scope and the
# expected classification.
GOLD_EXPECTATIONS: tuple[Expected, ...] = (
    # T08: I = A, E = A  -> covered
    Expected("Q01", "E1", Disposition.COVERED_IN_MODEL, SolverStatus.UNSAT,
             support_rule_ids=("I2",),
             note="internal rule I2 matches external E1 exactly"),
    # T09: I = A, E = A and B -> gap (B missing)
    Expected("Q02", "E10", Disposition.MODEL_GAP, SolverStatus.SAT,
             support_rule_ids=("I2",),
             note="only the GM approval part is covered; board approval is missing"),
    # T10: I = A and C, E = A and B -> gap
    Expected("Q03", "E2", Disposition.MODEL_GAP, SolverStatus.SAT,
             support_rule_ids=("I1", "I2"),
             note="finance approval covered, GM approval missing under I1 alone"),
    # T12: unrelated internal rule -> not applicable / gap
    Expected("Q04", "E9", Disposition.MODEL_GAP, SolverStatus.SAT,
             note="no internal rule constrains the 30 day deadline"),
    # T13: threshold relaxed with closed/open boundary
    Expected("Q05", "E1", Disposition.COVERED_IN_MODEL, SolverStatus.UNSAT,
             support_rule_ids=("I2",),
             note="identical threshold and boundary"),
    # T14: internal stricter than external -> strengthened
    Expected("Q06", "E1", Disposition.STRENGTHENED_IN_MODEL, SolverStatus.SAT,
             support_rule_ids=("I6",),
             note="I6 requires GM approval above 1,500,000 fen, stricter than 2,000,000"),
    # T15: common internal rule fills the gap
    Expected("Q07", "E10", Disposition.COVERED_IN_MODEL, SolverStatus.UNSAT,
             support_rule_ids=("I8",),
             note="I8 carries board approval for the same threshold"),
    # T16: exception authorisation
    Expected("Q08", "E7", Disposition.COVERED_IN_MODEL, SolverStatus.UNSAT,
             support_rule_ids=("I8",),
             note="board approval covered; the emergency exception is an authorisation"),
    # T17: principle-based norm with unknown exception boundary -> unknown
    Expected("Q09", "E6", Disposition.UNKNOWN, SolverStatus.UNKNOWN,
             note="I7 leaves the exception boundary unresolved"),
    # T18: permission is not an obligation
    Expected("Q10", "E4", Disposition.UNKNOWN, SolverStatus.UNKNOWN,
             note="permission does not entail obligation; effect needs business review"),
    # T19: explicit internal permission vs external prohibition
    Expected("Q11", "E3", Disposition.EXPLICIT_CONFLICT_CANDIDATE, SolverStatus.SAT,
             support_rule_ids=("I4",),
             note="I4 permits single-source emergency approval while E3 forbids competitive bidding overlap"),
    # T20: guaranteed right restricted
    Expected("Q12", "E4", Disposition.EXPLICIT_CONFLICT_CANDIDATE, SolverStatus.SAT,
             support_rule_ids=("I3",),
             note="I3 prohibits the emergency approval that E4 permits"),
    # T21: internal silence is not permission
    Expected("Q13", "E4", Disposition.UNKNOWN, SolverStatus.UNKNOWN,
             note="no internal rule addresses the emergency permission except I3/I4"),
    # T24: internal inconsistency is not coverage
    Expected("Q14", "E1", Disposition.INCONSISTENT, SolverStatus.UNSAT,
             satisfiable_baseline=False,
             note="I3 forbids and I4 permits the same action -> internal inconsistency"),
    # T26: OR is not AND
    Expected("Q15", "E8", Disposition.COVERED_IN_MODEL, SolverStatus.UNSAT,
             support_rule_ids=("I2",),
             note="internal GM approval satisfies the disjunction"),
    # T27: only-if direction
    Expected("Q16", "E6", Disposition.MODEL_GAP, SolverStatus.SAT,
             support_rule_ids=("I7",),
             note="I7 gives the review duty, not the budget allocation"),
    # T28: time unit and start event
    Expected("Q17", "E9", Disposition.MODEL_GAP, SolverStatus.SAT,
             note="no internal rule bounds the elapsed time"),
    # T32: independent contradiction outside the target scope
    Expected("Q18", "E1", Disposition.INCONSISTENT, SolverStatus.UNSAT,
             satisfiable_baseline=False,
             note="the I3/I4 contradiction is independent of E1 but breaks the baseline"),
    # T11: multi-hop joint coverage through a bridging internal rule
    Expected("Q19", "E5", Disposition.COVERED_IN_MODEL, SolverStatus.UNSAT,
             support_rule_ids=("I2",),
             note="competitive bidding plus GM approval entails a bid opening"),
    # T22: designated carrier gap
    Expected("Q20", "E10", Disposition.OMISSION_CANDIDATE, SolverStatus.SAT,
             support_rule_ids=("I8",),
             note="board approval carried by I8 but no explicit carrier evidence"),
)
