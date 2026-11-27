# src

The engine and the test problem. 

## The test problem

Bayesian logistic regression, with $\eta = X\beta$ and $\sigma(t) = 1 / (1 + e^{-t})$:

$$\log p(\beta \mid X, y) = \sum_{i=1}^{n} \Big[ y_i \eta_i - \log\big(1 + e^{\eta_i}\big) \Big] - \frac{\lVert \beta \rVert^2}{2\tau^2}$$

$$\nabla_\beta \log p(\beta \mid X, y) = X^{\top}\big(y - \sigma(X\beta)\big) - \frac{\beta}{\tau^2}$$

## Who uses whom

```
                 ┌──────────┐
                 │ config.h │   (included by the checks and, later, the benchmark)
                 └──────────┘

   test problem (model/)                     engine
  ┌────────────┐
  │  data_gen  │──────────────────────────────────────────┐
  └────────────┘                                          │
        │ (sigmoid)                                       ▼
        ▼                                           ┌──────────┐
  ┌────────────┐                                    │          │
  │   model    │───────────────────────────────────▶│  linalg  │
  └────────────┘                                    │          │
                                                    └──────────┘
  ┌────────────┐          ┌──────────┐                    ▲
  │ model_tape │─────────▶│   tape   │────────────────────┘
  └────────────┘          └──────────┘
```

`model` is the reference, the tests compare `model_tape` against it.

## The tape data structure

A `Tape` is three flat arrays. Each `Record` is one operation - its `Op`, the indices of its input records (`a`, `b`, or -1), and the slice of `values` and `grads` it owns (`offset`, `size`). A `TapeVar` is just a tape pointer plus a record index.

```
TapeVar { Tape* tape; int index; } ──┐
                                     ▼
records:  [ rec 0 ][ rec 1 ][ rec 2 ][ rec 3 ] ...
                                │
                    offset ─────┘  size = 3
                       ▼
values:   [ . . . . | x x x | . . . . . . ]     forward values
grads:    [ . . . . | g g g | . . . . . . ]     gradients
```

Recording appends to the end of all three arrays, so the record order is already in valid evaluation order, and `backward` is a single reverse loop over `records`.

### Example: `tape_log_posterior` at n = 1000, d = 32

```
lp = dot(y, eta) - sum(softplus(eta)) - c * dot(beta, beta),   eta = X beta,   c = 1 / (2 tau^2)
```

| index | op       | a  | b  | offset | size | holds                 |
| ----- | -------- | -- | -- | ------ | ---- | --------------------- |
| 0     | INPUT    | -1 | -1 | 0      | 32   | beta                  |
| 1     | INPUT    | -1 | -1 | 32     | 1000 | y                     |
| 2     | INPUT    | -1 | -1 | 1032   | 1    | c                     |
| 3     | MATVEC   | 0  | -1 | 1033   | 1000 | eta = X beta (X by pointer) |
| 4     | DOT      | 1  | 3  | 2033   | 1    | y . eta               |
| 5     | SOFTPLUS | 3  | -1 | 2034   | 1000 | softplus(eta)         |
| 6     | SUM      | 5  | -1 | 3034   | 1    | sum of softplus       |
| 7     | DOT      | 0  | 0  | 3035   | 1    | beta . beta           |
| 8     | MUL      | 2  | 7  | 3036   | 1    | c * (beta . beta)     |
| 9     | SUB      | 4  | 6  | 3037   | 1    | y . eta - sum         |
| 10    | SUB      | 9  | 8  | 3038   | 1    | lp                    |

11 records and 3039 doubles in each of `values` and `grads`. Record 7 has `a = b = 0`: both halves of its backward rule add into beta's slice, which gives the 2 beta of the prior's gradient.

Backward seeds `grads[3038] = 1` and walks the records from 10 down to 0. Each record adds into the slices of its inputs.
