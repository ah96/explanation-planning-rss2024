# explanation-planning-rss2024

Companion code (archival, not under active development) for *Towards Probabilistic Planning of Explanations for Robot
Navigation* (Halilovic, Krivic, Canal — RSS 2024 workshop; arXiv:2411.05022).

Two things live here:

1. **`rddl/explanation_navigation.rddl`** — a reconstruction of the paper's
   discrete RDDL model (the original files were lost) from Figures 1–3:
   Bernoulli preference variables, their propagation cpfs, and the
   robot-librarian scenario, plus the task preconditions (fetch the book
   where it is, explain once at the visitor's location with the book in
   hand) that make the Figure 3 plan the one a planner has to produce.
   Parses with [rddlsim](https://github.com/ssanner/rddlsim)
   (`./run rddl.parser.parser <file>` from the rddlsim directory).

2. **The continuous extension** — the framework needed to make a 2D/3D
   critical-point solver applicable, and to answer the question *"after how
   many interactions does personalization beat one generic explanation
   style?"*:
   - `rddl/explanation_continuous.rddl` — explanation attributes as
     continuous fluents; reward = belief-weighted mixture of Gaussian
     ideal-point utilities (also parses with rddlsim).
   - `explanation_model/` — the Python implementation (see below).

## Model

- **Attribute space**: detail level and duration (optionally scope) relaxed
  from binary to `x ∈ [0,1]²`˒`³` (`preferences.py`).
- **User types**: ideal points `μ_k` with Gaussian satisfaction responses
  `U_k(x) = exp(-½ (x-μ_k)ᵀ Σ_k⁻¹ (x-μ_k))`; the population is a weighted
  mixture — the continuous analogue of the paper's Bernoulli parameters
  (a user with `RICH=0.3, LONG=0.8` would map to an ideal point near
  `(0.3, 0.8)`; the librarian population in `run_experiment.py` is an
  illustrative three-type mixture, not a transcription of the paper's
  single `human_1`).
- **Critical-point solver** (`critical_points.py`): symbolic gradient/Hessian
  (sympy) + multistart numeric root-finding (scipy); classification by
  Hessian eigenvalues, cross-checked in 2D against the closed-form
  second-derivative test `D = f_xx f_yy − f_xy²`. This is the slot an
  external hybrid symbolic-numeric solver would occupy. A **saddle between
  two type modes** is the structural signature that a single generic
  explanation style is a compromise.
- **Belief updating** (`belief.py`): Bayesian posterior over user types from
  either noisy satisfaction ratings or binary accept/reject feedback
  (`Bernoulli(U_k(x))`, mirroring the paper's Bernoulli spirit).
- **Experiment** (`simulation.py`): Monte Carlo over explainees drawn from
  the population; the personalized policy presents the argmax of the
  belief-expected surface and updates after each interaction; the generic
  policy always presents the population argmax. Reports `N*` (first
  interaction ahead) and `n90` (interactions to 90 % of the final gain).

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # numpy, sympy, scipy, matplotlib
python tests/test_model.py            # solver verified vs. closed forms
python run_experiment.py              # writes results/ (plots + report.txt)
```

## Result snapshot (librarian population, seed 0)

The population surface has two maxima — novice mode `(0.80, 0.74)` and
staff mode `(0.22, 0.16)` — with a saddle at `(0.58, 0.37)` between them,
so the generic style (the novice mode, population utility 0.46) leaves the
staff type poorly served. Personalization pulls ahead at the **2nd
interaction** and reaches 90 % of its final gain by the **3rd**, for both
rating and binary feedback (well-separated types make the belief converge
fast; closer types or larger feedback noise stretch these numbers — both
are config knobs).

## Notes

- The Bayesian update deliberately lives outside the RDDL planner: after
  each interaction the posterior is written into `BELIEF(?t)` non-fluents,
  which is exactly the paper's "modify the non-fluents" customization
  recipe, now carrying a learned posterior instead of hand-set constants.
- To plan with [PROST](https://github.com/prost-planner/prost), point it at
  the discrete instance via an rddlsim server as usual; the continuous domain is a modeling template —
  most off-the-shelf RDDL planners do not handle continuous action fluents,
  which is why the optimization is done numerically in Python here.
