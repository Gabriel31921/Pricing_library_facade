# Pricing Library — Public API

A derivatives pricing library covering the binomial model, Black–Scholes
(analytical and Monte Carlo), FX and futures options, geometric Asian
options, Greeks, and a finite-difference heat-equation solver.

This repository publishes the **public facade** (`api.py`) — the only stable,
supported entry point. Every function below is a plain Python function that
takes floats or NumPy arrays and returns floats or arrays; there are no
objects to construct and no state to manage. The underlying implementation
(models, engines, pricers) is private and may change between versions, so
build against these functions and nothing else.

## Contents

- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Lattice methods](#lattice-methods) — binomial tree
- [Black–Scholes family](#blackscholes-family) — European, dividends, FX, futures, Asian
- [Sensitivities](#sensitivities) — Greeks
- [Volatility surfaces](#volatility-surfaces) — static-arbitrage checks
- [PDE methods](#pde-methods) — heat equation
- [Errors](#errors)
- [Stability](#stability)

## Requirements

- Python 3.13
- NumPy ≥ 2.4.3

## Quick start

Everything is reached through the `api` module. A closed-form European call is
a single call:

```python
from hesperides import api

price = api.get_price_bs_european(
    St=100.0, K=100.0, T=1.0, r=0.02, sigma=0.20, call=True,
)
print(price)   # 8.916...
```

Swapping the analytical engine for Monte Carlo is a matter of two keyword
arguments — the rest of the signature is unchanged:

```python
price = api.get_price_bs_european(
    St=100.0, K=100.0, T=1.0, r=0.02, sigma=0.20, call=True,
    engine="mc", n_paths=100_000, seed=0,
)
```

That two-engine pattern (`engine="analytical"` vs `engine="mc"`, with
`n_paths`/`seed` for reproducibility) recurs across the whole Black–Scholes
family below.

---

## Lattice methods

### Binomial European option

Prices a European call or put on a recombining binomial tree by backward
induction from the payoffs at maturity. This is the discrete-time model: you
supply the up/down factors and the per-period rate directly, and `T` counts
*steps* rather than years. It is useful as a transparent, dependency-free
reference and as a sanity check against the continuous-time prices below.

```python
get_price_binomial_european(St, K, T, R, u, d, call) -> float
```

| Param | Type | Meaning |
|-------|------|---------|
| `St` | float | Spot at time *t* |
| `K` | float | Strike |
| `T` | int | Number of time steps to maturity |
| `R` | float | Risk-free rate per period |
| `u`, `d` | float | Up / down factors per step |
| `call` | bool | `True` for a call, `False` for a put |

```python
api.get_price_binomial_european(St=100, K=100, T=3, R=0.01, u=1.1, d=0.9, call=True)
```

---

## Black–Scholes family

All five pricers below share the same continuous-time engine and the same
`engine` / `n_paths` / `seed` conventions. They differ only in the carry term
and payoff, so once you know one you know them all.

### European option

The core Black–Scholes pricer for a European call or put on a
non-dividend-paying underlying. With `engine="analytical"` it returns the
closed-form price; with `engine="mc"` it simulates terminal values under the
risk-neutral measure and discounts the mean payoff. Pass a `seed` under Monte
Carlo to make results reproducible.

```python
get_price_bs_european(St, K, T, r, sigma, call,
                      engine="analytical", n_paths=None, seed=None) -> float
```

- `T` — time to maturity, in years
- `r` — continuously compounded risk-free rate
- `sigma` — annualized volatility
- `engine` — `"analytical"` (closed form) or `"mc"` (Monte Carlo)
- `n_paths` — number of paths; required when `engine="mc"`
- `seed` — optional RNG seed for reproducible Monte Carlo

```python
api.get_price_bs_european(100, 100, 1.0, 0.02, 0.2, call=True)
```

### European option with continuous dividend

Extends the European pricer to an underlying paying a continuous dividend
yield `q`. The risk-neutral drift becomes `r − q` while discounting still uses
`r`, which lowers a call and raises a put relative to the no-dividend case.
Setting `q = 0` recovers `get_price_bs_european` exactly, so this is a strict
generalization.

```python
get_price_bs_european_dividend(St, K, T, r, sigma, call, q=0.0,
                               engine="analytical", n_paths=None, seed=None) -> float
```

- `q` — continuous dividend yield (default `0.0`)
- all other parameters as in `get_price_bs_european`

```python
api.get_price_bs_european_dividend(100, 100, 1.0, 0.02, 0.2, call=True, q=0.03)
```

### FX option (Garman–Kohlhagen)

Prices a European option on an exchange rate. `St` is the FX spot quoted as
domestic per unit of foreign currency, and the two interest rates enter
symmetrically: the foreign rate `r_f` plays the role of a dividend yield while
the domestic rate `r_d` is used for discounting. The result is expressed in
domestic currency.

```python
get_price_fx_option(St, K, T, r_d, r_f, sigma, call,
                    engine="analytical", n_paths=None, seed=None) -> float
```

- `St` — FX spot (domestic per unit foreign)
- `r_d`, `r_f` — domestic / foreign continuously compounded rates
- returns the premium in domestic currency

```python
api.get_price_fx_option(1.10, 1.10, 0.5, r_d=0.03, r_f=0.01, sigma=0.10, call=True)
```

### Future option (Black-76)

Prices a European option written on a futures contract. Under the risk-neutral
measure a future has zero drift, so only the current futures price `F0` and the
discount rate `r` are needed — there is no separate spot or carry. For a call
the closed form reduces to `e^{−rT}(F0 · N(d₊) − K · N(d₋))`.

```python
get_price_future_option(F0, K, T, r, sigma, call,
                        engine="analytical", n_paths=None, seed=None) -> float
```

- `F0` — current futures price
- all other parameters as in `get_price_bs_european`

```python
api.get_price_future_option(F0=100, K=100, T=1.0, r=0.02, sigma=0.2, call=True)
```

### Geometric Asian option

Prices an option on the geometric average of the underlying over the life of
the contract. Because the geometric average of a lognormal process is itself
lognormal, a closed form exists and is returned under `engine="analytical"`.
The Monte Carlo engine additionally needs `n_steps`, the number of averaging
points on the simulated path.

```python
get_price_bs_geometric_asian(St, K, T, r, sigma, call,
                             engine="analytical",
                             n_paths=None, n_steps=None, seed=None) -> float
```

- `n_steps` — time steps in the Monte Carlo grid; required when `engine="mc"`
- all other parameters as in `get_price_bs_european`

```python
api.get_price_bs_geometric_asian(100, 100, 1.0, 0.02, 0.2, call=True)
api.get_price_bs_geometric_asian(100, 100, 1.0, 0.02, 0.2, call=True,
                                 engine="mc", n_paths=100_000, n_steps=252, seed=0)
```

---

## Sensitivities

### European Greek

Computes a first- or second-order sensitivity of a European Black–Scholes
option. Two independent axes control the calculation: `greek` selects *which*
sensitivity, and `greek_engine` selects *how* it is obtained — either the
exact closed-form derivative (`"analytical"`) or a finite-difference
bump-and-reprice (`"fd"`) layered on top of the chosen pricing `engine`. Under
Monte Carlo, the bumped repricings reuse common random numbers, so a fixed
`seed` is required to keep the estimate stable.

```python
get_greek_bs_european(St, K, T, r, sigma, call, greek,
                      engine="analytical", greek_engine="analytical",
                      fd_scheme="central", h=None,
                      n_paths=None, seed=None) -> float
```

- `greek` — `"delta"`, `"gamma"`, `"vega"`, or `"rho"`
- `greek_engine` — `"analytical"` (closed-form derivative) or `"fd"`
  (finite differences)
- `engine` — pricing engine wrapped by the FD method, `"analytical"` or
  `"mc"` (used only when `greek_engine="fd"`)
- `fd_scheme` — `"forward"` or `"central"` for first-order Greeks; gamma always
  uses a central second difference
- `h` — bump size; a sensible per-parameter default is chosen when `None`
- `n_paths`, `seed` — required when `greek_engine="fd"` and `engine="mc"`

```python
api.get_greek_bs_european(100, 100, 1.0, 0.02, 0.2, call=True, greek="delta")
api.get_greek_bs_european(100, 100, 1.0, 0.02, 0.2, call=True, greek="vega",
                          greek_engine="fd", engine="mc",
                          n_paths=200_000, seed=1)
```

---

## Volatility surfaces

### Static-arbitrage check

Evaluates the Carr–Madan static no-arbitrage conditions on a grid of call
prices. Given a surface indexed by strike (rows) and expiry (columns), it
returns the vertical, butterfly, or calendar spread grid; a surface is free of
static arbitrage precisely when every entry of all three grids is
non-negative. This is a diagnostic on quoted or fitted surfaces rather than a
pricer.

```python
compute_static_arbitrage_quantity(surface, strikes=None, quantity="vertical") -> np.ndarray
```

- `surface` — call prices, shape `(nK, nT)` (strike × expiry)
- `strikes` — strictly increasing strikes; required for `"vertical"` and
  `"butterfly"`, ignored for `"calendar"`
- `quantity` — `"vertical"`, `"butterfly"`, or `"calendar"`

```python
import numpy as np
surface = np.array([[10.0, 11.0], [6.0, 7.0], [3.0, 4.0]])
strikes = np.array([90.0, 100.0, 110.0])
api.compute_static_arbitrage_quantity(surface, strikes, quantity="butterfly")
```

---

## PDE methods

### Heat equation solver

A general finite-difference solver for the one-dimensional heat equation
`v_t = kappa · v_xx` on `[0, M] × (0, T]`. You provide the initial profile as a
callable and pick either the explicit scheme (fast, but stable only when the
mesh ratio `r ≤ ½`) or the implicit scheme (unconditionally stable).
Dirichlet or Neumann boundaries may be given as constants or as functions of
time. It underpins the PDE pricer below but is exposed on its own for reuse.

```python
solve_heat_equation(initial_condition, kappa, M, T, n_x, n_t,
                    scheme="explicit",
                    left_boundary=0.0, right_boundary=0.0,
                    boundary_type="dirichlet") -> tuple[np.ndarray, np.ndarray]
```

- `initial_condition` — callable `f(x: ndarray) -> ndarray`, the profile `v(0, ·)`
- `kappa` — diffusion coefficient (> 0)
- `M`, `T` — spatial extent and final time
- `n_x`, `n_t` — spatial / temporal cells (the grid has `n_x + 1` nodes)
- `scheme` — `"explicit"` (FTCS) or `"implicit"` (BTCS)
- `left_boundary`, `right_boundary` — constant or callable of time `t`
- `boundary_type` — `"dirichlet"` (values) or `"neumann"` (fluxes)
- returns `(x_grid, u_T)`: the spatial grid and the solution `u(T, ·)` on it

```python
import numpy as np
x, u = api.solve_heat_equation(
    initial_condition=lambda x: np.sin(np.pi * x),
    kappa=0.5, M=1.0, T=0.1, n_x=200, n_t=400, scheme="implicit",
)
```

### European option via the heat equation

Prices a European option by mapping the Black–Scholes PDE onto the heat
equation and solving it numerically with `solve_heat_equation` on a truncated
domain with asymptotic Dirichlet boundaries. The result matches
`get_price_bs_european` up to discretization error, which makes it a good
end-to-end check of the PDE machinery and a template for pricing payoffs that
have no closed form. Accuracy is controlled by the grid resolution `n_x`,
`n_t`.

```python
get_price_bs_european_heat(St, K, T, r, sigma, call,
                           n_x=400, n_t=400, scheme="implicit") -> float
```

- `n_x`, `n_t` — spatial / temporal grid resolution (higher is more accurate)
- `scheme` — `"explicit"` or `"implicit"` (default)
- all other parameters as in `get_price_bs_european`

```python
api.get_price_bs_european_heat(100, 100, 1.0, 0.02, 0.2, call=True)
```

---

## Errors

Every function validates its selectors and market inputs up front and raises
`ValueError` on an invalid combination — an unrecognized `engine`, a missing
`n_paths` when `engine="mc"`, a missing `seed` for a Monte Carlo Greek, or a
non-positive `St`, `K`, `sigma`, or `T`. Messages name the offending argument
and its value.

## Stability

`api.py` is the only supported interface. Internal modules are not part of the
public contract and may change without notice, so import from `hesperides.api`
and treat everything underneath as private.

`api.py` is the only supported interface. Internal modules are not part of the
public contract and may change without notice.
