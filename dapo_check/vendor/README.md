# Independent reference implementations (verbatim copies)

The files here are unmodified copies of third-party code, all under the Apache License 2.0. Their
copyright and license headers are kept; the full license text is in `LICENSE-Apache-2.0`. They are
vendored so that the package runs and self-tests offline, for example on an air-gapped cluster.

| File | Source | Commit | Use |
|---|---|---|---|
| `dapo_official_math_dapo.py` | BytedTsinghua-SIA/DAPO, `eval/math_dapo.py` | `33fe317` | The DAPO authors' own answer verifier (`is_equivalent` of Eq. 7). It is **the verifier the DAPO baseline uses at run time** (`dapo_check/reward.py`, variant `strict`) and the reference for test C1 |
| `miles_math_utils.py` | radixark/miles, `miles/backends/training_utils/loss/hub/math_utils.py` | `14704e3` | Only `compute_policy_loss` and its helpers are extracted with `ast`, without importing miles. Second independent implementation for test C7 |
| `miles_rm_math_utils.py` | radixark/miles, `miles/rollout/rm_hub/math_utils.py` (itself adapted from deepscaler) | `14704e3` | miles' `math` grader (`grade_answer_verl`). Used only by the learning benchmark that reproduces miles' CI test (`reward.py`, variant `miles_math`) |
