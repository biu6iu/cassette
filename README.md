# Cassette

This repo contains the code for a reverse-mode automatic differentiation engine in C++, and uses it to answer one question - How much does the way a computation is recorded affect the cost of computing gradients for a statistical model?

## Background
Automatic differentiation \(autodiff\) is essentially a method to compute derivatives by repeatedly applying the chain rule to elementary operations, proposed by R. E. Wengert in 1964. This method avoids many problems that arise from other differentiation methods such as round-off errors in numerical differentiation and exponential expression swell in symbolic differentiation (Baydin et al, 2018). Hence, autodiff is commonly used in neural networks to compute the gradient of the loss function. 

The general idea behind autodiff is to decompose complex functions into elementary operations \(addition, multiplication, exponents, and trigonometry\) with known derivatives. This allows us to propogate the derivatives of each decomposed section into a single derivative of the overall function. 

There are two ways to evaluate the derivatives - forward mode and reverse mode. The key difference between forward mode and reverse mode is that forward mode can only compute the derivative with respect to one parameter at a time, so with $n$ parameters, you'd need $n$ passes. Whereas with reverse mode, you just need one backward pass to compute all $n$ derivatives. Especially in neural networks with billions of parameters, forward mode lacks the scalability in order to perform efficiently. The details of forward mode will not be discussed further as we will be focusing on reverse mode autodiff. 

As for reverse mode, given $f: \mathbb{R}^n \rightarrow \mathbb{R}^m$, we define adjoints $\bar{v}_i$ as the partial derivative of an output $y_j$ w.r.t. an intermediate value $v_i$. Then, in a forward pass, we apply elementary operations to calculate the final output and at each intermediate operation and value, we store it. This allows us to perform a reverse pass, in which we start from the output variable and compute each adjoint using the intermediate values and derivatives of the intermediate operations we stored.

## Two designs
The two most common designs for a reverse mode autodiff engine is either a tape or a computation graph. Both are built from the forward pass to store the intermediate components and differ in the execution of the reverse pass.

The computation graph design builds a directed acyclic graph (DAG) where the nodes are the intermediate components and the elementary options that built it, and the edges are the previous components used to build this node. Before running the reverse pass, we have to perform a topological sort to ensure that the nodes that 'consume' the current node has been processed completely. Then we run depth-first search from the output node, compute the adjoints, and arrive at the gradients of the input nodes. Autodiff engines like Andrej Karpathy's micrograd implement this design. 

The tape design, also known as a Wengert list, sequentially builds a list of the intermediate components and during the reverse mode, we simply traverse the list in reverse to compute the adjoints. Autodiff engines like TensorFlow's gradientTape implement this design. 

Modern autodiff engines like JAX use a hybrid approach to maximise the benefits of both designs, with several extensions. An extension is the ability to record and reuse the resulting data structure as many algorithms evaluate the same function many times but with different parameter values. We will explore optimisation further in this project.

## Research question
When the gradient of a statistical model's log-posterior is computed many times, does the time saved by reusing the recording depend on whether the computation is represented as a graph or as a tape?

## Hypotheses
First we define the metric we use as the speed-up of design B over design A, calculated using the ratio of median times: 
$$S_{B/A} = \frac{\hat{M}_A}{\hat{M}_B}$$
so $S > 1$ means design B is faster. 

| | Hypothesis | 
| --- | --- |
| H1 (reuse)| Reusing a recording is faster than rebuilding it, for both representations: S(reuse/rebuild) > 1 for the graph and for the tape.| 
| H2 (interaction) | Reuse saves more time for the graph than for the tape, because recording a graph (one heap allocation per node) costs more than recording a tape. |
| H3 (layout) | Even when both representations are reused, the tape is faster than the graph: S(tape/graph) > 1 with no recording in either. |

## Methodology
For this project, we will be using the Bayesian logistic regression as our statistical model. The reason is because its gradient has a closed-form solution, so our answers can be checked directly. Like the standard logistic regression, the Bayesian logistic regression models the probability of a binary outcome using the logit function (Johnson et al., 2022, Chapter 13):
$$\text{logit}(\pi_i) = \log{\frac{\pi_i}{1 - \pi_i}} $$
where 
$$\pi_i = P(Y_i = 1| X_i).$$

The key difference is that each binary observation follows a Bernoulli distribution, $Y_i \sim \text{Bernoulli}(\pi_i)$. The probability $\pi_i$ is linked to the predictors through a linear predictor
$$\eta_i = X_i^\top \beta, \qquad \text{logit}(\pi_i) = \eta_i,$$
where $\beta \in \mathbb{R}^d$ is the vector of coefficients. Inverting the logit gives the logistic function,
$$\pi_i = \sigma(\eta_i) = \frac{1}{1 + e^{-\eta_i}}.$$

### Log posterior

Since $Y_i \sim \text{Bernoulli}(\pi_i)$, the mass function is $p(y_i \mid \beta) = \pi_i^{y_i}(1-\pi_i)^{1-y_i}$. Assuming the observations are conditionally independent given $\beta$, the log-likelihood is
$$\log p(y \mid X, \beta) = \sum_{i=1}^{n} \Big[ y_i \eta_i - \log\big(1 + e^{\eta_i}\big) \Big].$$
The Bayesian formulation places a prior on the coefficients. We use an independent normal prior,
$$\beta \sim \mathcal{N}(0, \tau^2 I_d),$$
where $\tau^2$ controls the strength of regularisation. By Bayes' theorem, 
$$p(\beta \mid X, y) \propto p(y \mid X, \beta)\, p(\beta),$$
so the log posterior, up to an additive constant that does not depend on $\beta$, is
$$\log p(\beta \mid X, y) = \sum_{i=1}^{n} \Big[ y_i \eta_i - \log\big(1 + e^{\eta_i}\big) \Big] - \frac{\|\beta\|^2}{2\tau^2}.$$

### Gradient

The gradient of the log posterior has the closed form
$$\nabla_\beta \log p(\beta \mid X, y) = X^\top \big(y - \sigma(X\beta)\big) - \frac{\beta}{\tau^2}.$$
This is the key property for our purposes. The gradient computed by the reverse-mode automatic differentiation engine, applied to the log posterior above, can be compared against this exact expression, which gives a direct measure of correctness.

### Numerical stability

Evaluating $\log(1 + e^{\eta})$ naively overflows for large $\eta$. We instead use the algebraically equivalent form
$$\log\big(1 + e^{\eta}\big) = \max(\eta, 0) + \text{log1p}\big(e^{-|\eta|}\big),$$
in which the exponent is never positive. This matters for the project because the recorded computational graph must be built from stable elementary operations, so that any difference between the engine's gradient and the exact gradient reflects the recording strategy and not floating-point error. 

### Data-generating process

The data are synthetic and generated from a fixed random seed, so every experiment is exactly reproducible. Synthetic data are used because the model is then fully specified: the generating mechanism is known, and the exact gradient can be computed in closed form at any point. The generating process is

$$X_{ij} \overset{\text{iid}}{\sim} \mathcal{N}(0, 1), \qquad \beta^\ast \sim \mathcal{N}(0, \tau^2 I_d),$$
$$\eta_i = X_i^\top \beta^\ast, \qquad \pi_i = \sigma(\eta_i), \qquad Y_i \mid X_i, \beta^\ast \sim \text{Bernoulli}(\pi_i), \qquad i = 1, \dots, n,$$

where $X_i \in \mathbb{R}^d$ is the $i$-th row of the design matrix $X \in \mathbb{R}^{n \times d}$ and $\beta^\ast$ is the true coefficient vector.

### Experimental design

The experiment times one gradient computation under four conditions at a single, fixed model size, after verifying that every condition returns the correct gradient. Two factors are crossed in a $2 \times 2$ factorial design, giving the conditions graph, graph with reuse, tape, and tape with reuse. Crossing the factors is what allows the interaction (H2) to be estimated, since it compares the effect of reuse across the two representations.

| Factor | Levels |
|---|---|
| Representation | Graph of objects and tape |
| Reuse | Rebuilt on every call |

Both representations use the same definition of reuse. The computation is recorded once at the start. On every later call, the new input values are written, every forward value is recomputed in the stored order, every gradient is set to zero and the backward pass is run. No value from a previous call is carried over, and the time per call excludes the one-off recording.

#### Variables

The **dependent variables** are the time per gradient evaluation (forward plus backward pass) in microseconds, the peak memory allocated by the engine during one evaluation in bytes (measured with a counting allocator), and the number of recorded operations (tape length or node count), which helps interpret the recording cost.

The following are **controlled**, meaning they are held constant across all conditions:

- **Model and data.** The model is written in the vector formulation ($X\beta$ recorded as one matrix-vector operation), with $n = 1000$ observations, $d = 32$ predictors and $\tau = 1$. This size is realistic for a regression model, and small enough that recording overhead should be a visible share of the cost. Conclusions therefore apply at this size only. The data are generated from a fixed seed and are identical in every condition.
- **Evaluation point.** The gradient is evaluated at a fixed $\beta_0 \sim \mathcal{N}(0, \tau^2 I_d)$, drawn from a fixed seed independently of $\beta^\ast$, so that every condition computes the same exact gradient.
- **Environment.** One machine, plugged in with other programs closed (CPU model and memory recorded), and one compiler version with fixed flags (for example `-O2`).

#### Verification

Every condition must pass three checks before it is timed. Define the relative error of a gradient $g$ against a reference $g_{\text{ref}}$ as
$$\varepsilon(g, g_{\text{ref}}) = \frac{\lVert g - g_{\text{ref}} \rVert_\infty}{\lVert g_{\text{ref}} \rVert_\infty}.$$

1. **Closed form:** the engine's gradient has $\varepsilon < 10^{-10}$ against the closed-form gradient, in double precision.
2. **Central finite differences:** the closed-form gradient and each condition's gradient have $\varepsilon < 10^{-6}$ against $\big[f(\beta + h e_j) - f(\beta - h e_j)\big]/(2h)$ with $h = 10^{-6}$, where $e_j$ is the $j$-th standard basis vector. This checks the closed-form code itself.
3. **Across conditions:** every pair of the four conditions agrees to within $10^{-12}$.

The benchmark runs these checks first, writes every error to `data/raw/verification.csv`, and refuses to produce timings if any check fails.

#### Measurement protocol

For each condition, the first 10 evaluations are discarded as warm-up, since they include cache and memory start-up effects. Because a single evaluation can be shorter than the timer's resolution, $K$ consecutive evaluations are timed together and the total is divided by $K$, with $K$ chosen so that a batch lasts at least 10 ms. This gives $R = 30$ batch measurements per condition. The order of the conditions is shuffled in each repetition, so that slow drift (for example, the processor heating up) is not mistaken for a difference between designs. Time is measured with `std::chrono::steady_clock`, which is unaffected by adjustments to the system clock. Raw measurements are written to CSV files and never edited, and every table and figure is generated from them by a script.

#### Statistical analysis

Each design is summarised by the median $\hat{M}$ of its $R = 30$ batch times, which is robust to occasional slow outliers caused by other activity on the machine. Using the speed-up $S_{B/A}$ defined earlier, three quantities are estimated:

- the speedup from reuse for each representation, $S_{\text{graph reuse}} = \hat{M}_{\text{graph}} / \hat{M}_{\text{graph reuse}}$ and $S_{\text{tape reuse}} = \hat{M}_{\text{tape}} / \hat{M}_{\text{tape reuse}}$ (H1)
- the interaction ratio (H2),
$$I = \frac{S_{\text{graph reuse}}}{S_{\text{tape reuse}}} = \frac{\hat{M}_{\text{graph}} \,/\, \hat{M}_{\text{graph reuse}}}{\hat{M}_{\text{tape}} \,/\, \hat{M}_{\text{tape reuse}}},$$

- the layout speedup with both representations reused, $S_{\text{tape/graph}} = \hat{M}_{\text{graph reuse}} / \hat{M}_{\text{tape reuse}}$ (H3).

A 95% confidence interval for each is obtained by the percentile bootstrap. The 30 measurements of each condition are resampled with replacement, the quantity is recomputed from the new medians (every quantity, including $I$, comes from the same resample of all four conditions), and this is repeated 10,000 times, taking the 2.5th and 97.5th percentiles. A hypothesis is supported if its interval lies entirely above 1, and not supported if the interval includes or falls below 1. H1 needs both reuse speedups.
## Results

The full run used $R = 30$ batches of $K = 512$ calls per condition, on an Apple M2 (8 GB, macOS 26.5.2) with Apple clang 21.0.0 and `-std=c++17 -Wall -Wextra -O2 -DNDEBUG`, at commit `a2f8f85`. The seeds and other settings are in the header of every file in `data/raw/` and `results/`.

### Verification

Every condition passed all three checks before it was timed ([Table 1](results/table1.md)). Against the closed form, each engine's gradient had a relative error of $3.0 \times 10^{-16}$ (tolerance $10^{-10}$). Against central finite differences, the closed form and every condition had an error of $1.2 \times 10^{-8}$ (tolerance $10^{-6}$). All four conditions agreed exactly with each other (error 0), and so did the gradient after every timed batch.

### Timing

| Condition | Median time per gradient (µs) | 95% interval |
| --- | ---: | ---: |
| Graph | 86.29 | [86.24, 86.33] |
| Graph reused | 82.13 | [82.10, 82.16] |
| Tape | 78.08 | [78.05, 78.15] |
| Tape reused | 77.11 | [77.06, 77.15] |

![Figure 1](results/figure1.png)

Taking the recording cost as the rebuilt median minus the reused median, recording the graph cost 4.16 µs per call and recording the tape cost 0.97 µs per call. Most of each call is execution (the forward and backward passes), not recording (Figure 3).

![Figure 3](results/figure3.png)

### Hypotheses

| Hypothesis | Quantity | Estimate [95% interval] | Outcome |
| --- | --- | --- | --- |
| H1 (reuse) | $S_{\text{graph reuse}}$ | 1.0507 [1.0498, 1.0514] | supported |
| | $S_{\text{tape reuse}}$ | 1.0125 [1.0118, 1.0137] | |
| **H2 (interaction, main)** | $I$ | 1.0376 [1.0361, 1.0387] | supported |
| H3 (layout) | $S_{\text{tape/graph}}$ | 1.0651 [1.0643, 1.0661] | supported |

![Figure 2](results/figure2.png)

All three hypotheses are supported, since every interval lies entirely above 1 ([Table 3](results/table3.md)). Reuse made the graph about 5.1% faster and the tape about 1.3% faster, so reuse saved more time for the graph than for the tape ($I \approx 1.04$). With both reused, the tape was about 6.5% faster than the graph. However, all of these effects are small, with the largest difference between any two conditions being about 9 µs per call.

### Memory and recorded operations

| Condition | Allocations | Peak bytes | Retained bytes | Recorded operations |
| --- | ---: | ---: | ---: | ---: |
| Graph | 68 | 51136 | 0 | 11 |
| Graph reused | 0 | 0 | 50720 | 11 |
| Tape | 0 | 0 | 66560 | 11 |
| Tape reused | 0 | 0 | 66560 | 11 |

The rebuilt graph is the only condition that allocates during a call, with 68 allocations and 51,136 bytes per call ([Table 2](results/table2.md)). The rebuilt tape makes no allocations after its first call, because `clear()` keeps its memory between calls. All four conditions record the same 11 operations, including the 3 inputs.

## Limitations
Some production-grade autodiff engines use a hybrid of the tape and the graph representation. For example, the Stan Math Library gives each variable a pointer to a node object allocated in a memory arena, pushes the nodes onto a stack in the order they are created, and runs the backward pass by walking that stack in reverse and calling each node's `chain()` method (Carpenter et al., 2015). This gives graph-like nodes stored in tape order, with no heap allocation per node. Furthermore, these engines are highly optimised for fast memory allocation (arenas) and vectorised operations with hand-written gradients, such as matrix products, hence this simplistic comparison is not directly applicable to real-world engines, but rather provides a clear comparison between the two alternative representations of reverse-mode autodiff.

Secondly, the tests were run locally on my laptop (an Apple M2), whereas production-grade engines are often run on servers and GPUs. So the results are not directly comparable to the speeds of production-grade engines. The graph's recording cost comes mostly from its 68 heap allocations per call, and how expensive an allocation is depends on the operating system's memory allocator and the processor's caches, so on another machine the graph's recording cost, and therefore $I$, could be larger or smaller. The results also hold only at $n = 1000$ and $d = 32$, and at larger sizes the matrix-vector product would dominate each call, and recording would be a smaller share of the cost.

Thirdly, the bootstrap measures noise but does not remove it, and it only sees part of the noise. It resamples the 30 batches from a single process, so its intervals only capture variation within that run. Six separate runs of the same code and seeds gave $I$ between 1.005 and 1.056, a spread much wider than the reported interval [1.036, 1.039], likely because the memory layout changes between processes. The experiment was run once, so the intervals understate the true uncertainty.

Finally, the experiment fixes the function we are differentiating, and does not provide all the necessary operations for a general-purpose autodiff engine. Here only 11 operations are recorded, each doing a lot of vector work, so recording is a small share of each call. A function made of many small scalar operations would record thousands of nodes, and the graph would make thousands of allocations per call, so we would expect the tape's advantage and the savings from reuse to grow, although this experiment did not test it. Reuse also only works when the sequence of operations is the same on every call, so a function with a branch that depends on $\beta$ could not be reused by either engine.

## Conclusion
For the gradient of a Bayesian logistic regression log-posterior at $n = 1000$ and $d = 32$, reusing the recording saved more time for the graph than for the tape, supporting the main hypothesis H2: reuse made the graph about 5.1% faster and the tape about 1.3% faster. Reuse gave statistically significant speedups for both representations (H1), and with both reused, the tape was about 6.5% faster than the graph (H3). These effects are small - a few microseconds per call - and the intervals only reflect variation within a single run. In memory, the rebuilt graph is the only condition that allocates during a call, while the tape holds slightly more memory between calls than the reused graph. The run is reproducible from its recorded seeds, commit and settings, but since it was run once on my MacBook at a single model size, the results may not generalise to other machines, sizes or functions. All in all, this experiment provided insights into the efficiency of different data structures for reverse-mode autodiff in terms of both speed and memory.

## Requirements and how to reproduce

You need a C++17 compiler (`c++`, for example Clang or GCC), `make`, and Python 3 for the tables and figures. Set up the Python environment once:

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Then:

```
make test       # every unit test and verification check. each line prints PASS or FAIL (should all pass inshallah)
make results    # rebuild, verify, time, measure memory, bootstrap, then write the tables and figures
```

`make results` writes the raw measurements to `data/raw/` and everything derived from them to `results/`. Raw files are never overwritten, so move the old ones out of `data/raw/` before running it again. For a clean run, commit first (every file records the commit and whether the code had uncommitted changes), plug the laptop in and close other programs. `./build/benchmark --calibrate` reports the batch size K to put in `src/config.h`.

The run records the machine, compiler, flags, seeds, n, d, R and Git commit at the top of every raw file, and every table and figure states them.

## Project structure

```
src/                  the two engines and the foundational vector and matrix types
src/model/            the test problem: data generation, the log-posterior model, and its tape and graph versions
tests/                unit tests and the verification checks (written with the help of Claude)
benchmark/            the verification gate, the four conditions, and the metadata header shared by both programs
benchmark/timing/     the timed benchmark: batching, repetition and randomised order
benchmark/memory/     the counting allocator and memory measurement 
analysis/             the bootstrap, the tables and the figures (also written with the help of Claude lol)
data/raw/             raw CSV files from the benchmark 
results/              generated tables and figures
```

See `src/README.md` for how the files depend on each other and how the tape and graph are laid out, `benchmark/README.md` for the measurement protocol, and `analysis/README.md` for how the results are computed.


## Sources
[what is automatic differentiation](https://huggingface.co/blog/andmholm/what-is-automatic-differentiation)  
[Automatic differentiation in machine learning: a survey](https://arxiv.org/abs/1502.05767)  
[A simple automatic derivative evaluation program](https://dl.acm.org/doi/10.1145/355586.364791)  
[The Stan Math Library](https://arxiv.org/html/1509.07164v1#S12)  
[Karpathy's Micrograd](https://github.com/karpathy/micrograd)
