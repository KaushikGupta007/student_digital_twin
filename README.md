# StudyTwin

**A student digital twin that runs on your own Moodle coursework.**

StudyTwin keeps a running, uncertainty-aware estimate of how a student is doing
**compared with their own normal**, updates it every week, explains in plain
language what moved it, and looks a few weeks ahead. Students connect their
Moodle account; the app turns their deadlines, submissions, grades and activity
into:

- **Look at this first**: overdue work, deadlines in the next 48 hours, courses
  where grades are falling, courses not opened in two weeks.
- **A study plan**: every upcoming Moodle deadline becomes a goal with dated tasks
  on a Today screen, closed automatically when Moodle shows it submitted.
- **Live Twin**: a latent state-space model, fitted on 29,814 real student
  enrolments (OULAD), run on the student's own weeks. Engagement and capability
  against the student's usual range, the reasons for each week's movement, a
  four-week forecast, and the chance of meeting the next deadline on time.
- **Mentor view**: students who opt in appear on a mentor's list, most in need of
  a check-in first, with the reasons.

| Model result (OULAD, forward-chained, held-out weeks) | AUC |
|---|---|
| **StudyTwin state readout** | **0.736** |
| Gradient boosting on engineered features | 0.676 |
| Rolling features (logistic) | 0.668 |
| Last assessment score | 0.663 |

---

## Quick start

Requires **Python 3.11+**.

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[api,dev]"        # macOS/Linux: .venv/bin/python

.venv\Scripts\python -m student_twin.store.migrate          # create / upgrade the database
.venv\Scripts\python scripts\ingest_run.py --adapter oulad  # fit the model once (needs OULAD, below)
.venv\Scripts\python -m uvicorn student_twin.api.app:app --port 8000
```

Open <http://127.0.0.1:8000>, click **Create your Twin**, then **Moodle** in the
sidebar.

No OULAD download? `scripts\ingest_run.py --students 250 --weeks 20` fits the
model on the built-in synthetic cohort instead, so everything runs; the UI then
labels every model number as synthetic.

| Address | What |
|---|---|
| `http://127.0.0.1:8000` | the app |
| `http://127.0.0.1:8000/#/mentor` | mentor view (access code, see below) |
| `http://127.0.0.1:8000/api/docs` | the API, explorable |

---

## Connecting Moodle

| Option | Gets | When to use |
|---|---|---|
| **Moodle login** | everything | your college uses a Moodle username and password |
| **Paste a token** | everything | you sign in with Google or Microsoft: Moodle > Preferences > Security keys, "Moodle mobile web service" |
| **Calendar link** | deadlines only | web services are switched off at your college: Calendar > Import or export calendars > Export > Get calendar URL |
| **Sample data** | a labelled, made-up student | demos and trying it out |

The password goes only to the student's own Moodle, once, to obtain a token, and
is never stored. StudyTwin uses the same web service and functions as the
official Moodle mobile app, so it needs no administrator setup. If a step fails
(for example, completion tracking switched off), the rest still loads, and the
missing source is shown as unavailable rather than as zero.

**Sync** pulls fresh data. **Disconnect** erases everything fetched from Moodle.

---

## How it works

### 1. The model, learned once from real students

The Open University Learning Analytics Dataset (OULAD) holds weekly activity,
submissions, scores and withdrawals for 29,814 enrolments across 22 course
presentations. From it the pipeline learns:

$$z_{t+1} = z_t + \alpha \odot (\theta_i - z_t) + B u_t + \varepsilon_t,\qquad \varepsilon_t \sim \mathcal N(0, Q)$$

- `z_t`: a two-dimensional hidden state per student per week, named
  *engagement* and *capability*.
- `α`: how fast a student drifts back toward their own normal `θ_i`.
- `Q`: how much they naturally wobble week to week.
- **Emissions**, how each signal relates to the state: negative-binomial counts
  for activity (pages, files, forums, quizzes), Bernoulli for on-time
  submission, Gaussian-on-logit for grades.
- `θ_i`: each student's personal normal, by empirical Bayes with an *estimated*
  shrinkage constant.

### 2. The weekly filter

Every week has two steps. **Predict**: the estimate drifts toward the student's
normal and the uncertainty grows. **Update**: the week's evidence pulls the
estimate toward what best explains it (a Laplace-approximate Bayesian update)
and the uncertainty shrinks. Last week's answer is this week's starting point;
history is never replayed (test T1).

### 3. The live twin, on a student's own Moodle

`src/student_twin/moodle/twin.py` groups the student's Moodle items into
complete weeks (the current, unfinished week is never modelled) and runs the
same filter with the OULAD-fitted dynamics and sensitivities. One adjustment:
a college Moodle records far fewer events than the Open University platform, so
each signal's **baseline level is re-anchored to the student's own average**.
The rules for how things move transfer; what counts as "a normal amount" comes
from the student. This is an assumption, and the page lists it.

Each week then gets a status against the student's usual range (around, a
little below, below, well below, and the same above), the evidence that moved
it, and how sure the twin is. A four-week forecast runs 400 simulated futures
and reports the chance of submitting on time.

Study minutes logged in the Today check-in join as an extra signal after two
weeks. Its weight is assumed (copied from page activity), not fitted, and the
page says so.

### 4. What the live twin does not claim

- The state is the model's estimate from Moodle activity, **not** a measure of a
  student's knowledge, intelligence or motivation (test T4 has not been run).
- The forecast assumes the coming weeks resemble recent ones. It is a pattern,
  not a promise, and not a causal estimate of any action.

---

## Architecture

```
OULAD / synthetic ─► adapters ─► pipeline (fit, filter, evaluate) ─► store/ingest ─┐
                                                                                   ▼
Student's Moodle ─► moodle/client + fetch ─► moodle_items ──┐        SQLite (data/studytwin.db)
                                                            ▼                      │
                              moodle/twin.py: fitted parameters + student's weeks ◄┘
                                                            │
                         api/ (FastAPI)  ◄──────────────────┘   planner, check-ins, mentor
                                │
                         web/ (vanilla JS, hand-drawn SVG charts)
```

| Folder | Role |
|---|---|
| `src/student_twin/adapters/` | OULAD and synthetic data into one canonical event schema |
| `src/student_twin/features/` | weekly observations and the self-relative features the baselines use |
| `src/student_twin/state/` | the model: fitting, emissions, Laplace filter, smoother |
| `src/student_twin/models/` | withdrawal-hazard readout and the baseline ladder |
| `src/student_twin/simulation/` | forward simulation and hypothetical scenarios |
| `src/student_twin/evaluation/` | metrics, leakage controls, capability tests T1-T4 |
| `src/student_twin/moodle/` | Moodle client, fetch, calendar parser, sample account, live twin |
| `src/student_twin/planner/` | rule-based study plans for goals |
| `src/student_twin/daily/` | daily records and check-ins |
| `src/student_twin/store/` | SQLite migrations, ingest, repository |
| `src/student_twin/api/` | FastAPI routes |
| `web/` | the frontend: no framework, no build step |

**Design rules kept in code**

- The model runs in exactly one place. The API stores and shapes results; it
  never re-implements the maths in JavaScript.
- Every model-derived row carries a `run_id`, so every number traces back to a
  seed, a configuration and a code version.
- Missing data is absent, never zero: a channel a dataset or a student lacks has
  no rows, so nothing can draw it as a zero.
- Student data hangs off a profile and is erased with it.

---

## Validation

| Check | Result |
|---|---|
| Twin vs baselines on OULAD | twin 0.736 AUC; best baseline 0.676 |
| Leakage: shuffle student identities | AUC collapses to 0.384, so no leakage |
| T1 sufficiency: carried state equals full replay | **pass** (difference 0.00e+00) |
| T2 generativity: forecast spread matches reality | **pass** on OULAD (coverage 89.6%, dispersion 1.80); **fails** on the synthetic fixture (2.29) |
| Ground-truth recovery (synthetic) | personal normal recovered at r = 0.935 (engagement), 0.663 (capability) |
| T3 intervention stability, T4 identifiability | not implemented |

Full treatment, with every formula tied to the file that implements it:
[`docs/STUDYTWIN_ML_TECHNICAL_REPORT.md`](docs/STUDYTWIN_ML_TECHNICAL_REPORT.md).

---

## Known limitations

1. **The OULAD-to-Moodle transfer is an assumption.** Dynamics fitted on Open
   University students are applied to college students, with levels re-anchored
   per student. It has not yet been validated on a cohort of college students;
   that is the next step.
2. **Level-driven.** Shuffling week order costs only about 7% of the twin's lift
   over chance on OULAD: it mostly reads *where* a student is, less *how they are
   moving*.
3. **Scenario effects are assumed.** The "what if" sensitivities in the
   research screens are declared, not fitted; their outputs are not causal.
4. **T3 and T4 are not implemented**, so the dimension names are labels, not
   validated constructs.
5. **No user accounts.** A profile is identified by an id kept in the browser.
   Moodle tokens are stored in plain text in SQLite. Run it on your own machine,
   or add authentication and encrypt tokens before any public deployment.
6. **No fairness or subgroup analysis** yet.

---

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `STUDYTWIN_DB` | `data/studytwin.db` | SQLite path |
| `STUDYTWIN_MENTOR_CODE` | `mentor1234` | access code for the mentor view; **change it** anywhere others can reach |
| `STUDYTWIN_WEB_DIR` | `web/` | static frontend directory |
| `STUDYTWIN_SERVE_WEB` | `1` | serve the frontend from the API process |
| `STUDYTWIN_CORS_ORIGINS` | localhost 8777 + 8000 | comma-separated; never `*` |
| `STUDYTWIN_ALLOW_PROFILES` | `1` | allow creating profiles |
| `STUDYTWIN_MAX_PAGE_SIZE` | `500` | hard cap on `limit` |
| `STUDYTWIN_LOG_LEVEL` | `INFO` | logging level |

---

## Data

**OULAD** is not included. Download it from the Open University
(<https://analyse.kmi.open.ac.uk/open_dataset>) into `data/raw/oulad/`, as
described in [`data/README.md`](data/README.md). If the files are missing, the
OULAD adapter raises an error; it never falls back to synthetic data.

**Synthetic** data is generated from a known process. It exists to test whether
the estimator recovers what it should, so its numbers describe the estimator,
never students.

---

## Tests

```bash
.venv\Scripts\python -m pytest
```

| File | Covers |
|---|---|
| `test_moodle.py` | Moodle client, fetch, calendar parsing, live twin, planner import, mentor view |
| `test_planner.py`, `test_api_goals.py` | study plans, goals, tasks, check-ins |
| `test_daily.py`, `test_api_daily.py` | daily records, week arithmetic, student isolation |
| `test_state.py` | filter, predict/update, smoother |
| `test_recovery.py` | ground-truth recovery and asserted known limitations |
| `test_prediction_and_simulation.py` | forward simulation, T1, T2 |
| `test_readout_regimes.py` | hazard readout under different signal regimes |
| `test_schema.py`, `test_adapters.py`, `test_features.py` | data contracts and features |
| `test_store.py`, `test_api.py` | migrations, constraints, cascades, routes, errors |

Two tests in `test_recovery.py` deliberately assert current limitations, so they
fail when someone fixes one.

---

## Documentation

| Document | For |
|---|---|
| [`STUDYTWIN_ML_TECHNICAL_REPORT.md`](docs/STUDYTWIN_ML_TECHNICAL_REPORT.md) | the complete model: maths, validation, limits, the live twin |
| [`API_SPEC.md`](docs/API_SPEC.md) | every route, error and security control |
| [`DATABASE_SCHEMA.md`](docs/DATABASE_SCHEMA.md) | every table, key, index and constraint |
| [`DAILY_RECORDS.md`](docs/DAILY_RECORDS.md) | daily records and check-ins, and what feeds the model |
| [`DATA_CONTRACT.md`](docs/DATA_CONTRACT.md) | what the frontend receives |
| [`BACKEND_EXPLAINED.md`](docs/BACKEND_EXPLAINED.md) | the backend from zero, no assumed knowledge |
| [`architecture.md`](docs/architecture.md) | design decisions, including rejected dependencies |
| [`assumptions.md`](docs/assumptions.md) | every modelling assumption, and the claims the project never makes |
