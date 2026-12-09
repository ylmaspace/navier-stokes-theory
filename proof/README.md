# Formal proof track — Navier–Stokes Millennium Problem

This folder is the separate mathematical proof track. It is intentionally isolated
from the numerical experiment engine.

## Non-negotiable distinction

- A simulation is evidence about one discretized computation.
- A numerical convergence study is not a continuum error theorem.
- A formal proof must establish one exact official Clay formulation, with all
  quantifiers and hypotheses, in the continuum setting.
- The software will never translate a numerical PASS into "problem solved".

## Proof workflow

1. Select one official Clay alternative (A, B, C, or D) and record its exact
   statement and hypotheses in `claim_manifest.json`.
2. Develop the argument as ordinary mathematics, with a complete dependency and
   estimate ledger.
3. Formalize the theorem in Lean 4 without `sorry`, `admit`, or user-declared
   axioms that assume the target result.
4. Build the Lean project with the Lean kernel.
5. Obtain at least two genuinely independent expert reviews, with written reports.
6. Record publication details and the applicable acceptance process. Software
   cannot decide whether a journal, review, or prize condition qualifies.
7. Use `python scripts/proof_gate.py` to print missing evidence. The strongest
   automated status it can emit is `READY_FOR_EXTERNAL_EXPERT_REVIEW`; it can
   never declare the Millennium Problem solved.

## Current status

The manifest starts with every mathematical obligation OPEN. This is deliberate:
the current numerical engine does not contain a continuum proof.
