# Mathematical scope and Clay formulation

## Equations

For velocity u(x,t), pressure p(x,t), viscosity nu > 0, and force f, the 3D incompressible equations are

    partial_t u + (u dot grad)u = -grad p + nu Delta u + f,
    div u = 0.

The pressure enforces the divergence-free constraint. On a periodic domain, the Leray projector removes the gradient component in Fourier space.

## What the Millennium problem asks

The official Clay formulation by Charles Fefferman gives four alternatives: global smooth existence without external forcing on R^3 (A) or the periodic torus (B), or breakdown examples with admissible smooth forcing on R^3 (C) or the periodic torus (D). A proof of one alternative is sufficient for the stated problem. The exact decay and energy hypotheses are part of the official PDF and must be checked before claiming that a construction meets the problem.

The solver in this repository is periodic and unforced. It can help explore smooth periodic flows and test numerical methods, but it does not prove (B), and it does not address the forced breakdown alternatives (C)/(D).

## Current public context (checked 2026-12-08)

- Clay's problem page labels Navier-Stokes as Active.
- Clay published a statement on 11 September 2026 referring to an announcement that the problem had "apparently been settled" and saying that evaluation follows the prize rules and will be deliberately unhurried.
- OpenAI published a claimed construction on 8 September 2026, together with a written paper and Lean formalization. This repository does not independently verify that work.
- The public announcement and a formalization are not the same thing as Clay's final recognition or a prize award. This project must not claim the problem is solved or unsolved beyond what primary sources establish.

## Key distinction

Numerical evidence at finite resolution is not a proof of finite-time blow-up. A computation can be affected by truncation, aliasing, under-resolution, time-integration error, and loss of floating-point accuracy. Any apparent growth must survive systematic refinement and independent analysis; even then, a mathematical argument is required.
