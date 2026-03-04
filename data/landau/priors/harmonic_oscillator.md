# Harmonic Oscillator (HO) Priors

## Energy
For HO with x(t), v(t)=dx/dt, omega:
E = 1/2 * ( v^2 + (omega^2) * x^2 )

For an ideal HO, E should be conserved.
In numerical integration, energy drift indicates integration error.

## Practical check
Given simulation results:
- drift_max_abs = max_t |E(t)-E(0)|
Lower is better (but smaller dt increases steps and runtime).

## Dimensional sanity
[x] = position, [v] = position/time, [omega] = 1/time.
E has units position^2/time^2.