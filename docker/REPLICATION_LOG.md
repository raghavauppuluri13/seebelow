---
venue: IROS
year: 2024
repo: raghavauppuluri13__seebelow
url: https://github.com/raghavauppuluri13/seebelow
commit: 79c3a7f
paper: "SeeBelow: Sub-dermal 3D Reconstruction of Tumors with Surgical Robotic Palpation and Tactile Exploration"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/demo/run_demo.py, docker/demo/experiment.py, docker/demo/phantom.py, docker/demo/check_release.py, docker/patches
base_image: python:3.9-slim-bookworm
gpu_required: "no"
data: "synthetic (our own simulated phantom); no trial data or ground-truth scan published; tumour STL models from the authors' git history (commit c99547b)"
demo: "authors' surface grid, random search, Bayesian optimisation and F-score script on a simulated phantom, 20 seeds, with controls"
run_command: docker build -t seebelow-demo . && docker run --rm seebelow-demo
result: partial
result_detail: "Borderline. Table I cannot be tested: robot, sensors and phantom needed, no recorded data published. On our simulated phantom (20 seeds) our criterion passes in two runs, once narrowly: contour following gains +0.052 and +0.062 (random), +0.078 and +0.105 (BO) in hemisphere F-score, about 0 for the crescent, and BO is not better than random, as in the paper; absolute hemisphere scores are far higher (0.93 vs 0.61). A flat plate with no tumour scores 0.63 (hemisphere) and 0.90 (crescent) with the released F-score against our synthetic ground truth. The released GP posterior is not standard GP regression (gp.py:55 and 63)"
fixes: "click and rerun-sdk missing in setup.py -> installed; packages pinned to early 2024; robot and camera drivers left out; blocking 3D windows of the evaluation -> stubbed; Open3D Poisson hangs under docker --cpus -> process tied to 1 core; robot, sensor, camera and phantom -> our simulation; --use_glob statistics wrong -> trials evaluated one by one"
image_size: 1.54 GB
build_minutes: 5
work_minutes: 190
date: "2026-12-23"
---

## Summary

SeeBelow presses a force-sensing probe, held by a Franka arm, on a layered tissue phantom. Bayesian optimisation (BO) or
random search (RS) chooses the points; at each contact the probe follows the contour, and the points give a 3D surface of the
hidden tumour, scored with an F-score at 3 mm.

**The paper's numbers (Table I) could not be tested.** They need the robot, the force sensor, the camera and the phantom, and
the authors have published no recorded trial and no ground-truth scan. What we ran is the authors' search and evaluation code
on a phantom that we simulated. It shows how that code behaves; it does not confirm or refute the paper's results.

What we found:

1. On the simulated phantom the *pattern* of Table I appears, and our criterion passes in both full runs, in the first one narrowly
   (+0.052 against a limit of +0.05). The absolute hemisphere scores do not match (0.93 against 0.61).
2. Against our synthetic ground truth, the F-score says little about the crescent: a flat plate with no tumour scores 0.90, and
   palpating every cell scores 0.88 to 0.90. For the hemisphere the flat plate scores 0.63.
   We cannot say whether this holds for the authors' scan.
3. `gp_posterior` does not compute the standard GP posterior: it uses only the diagonal of the inverse covariance
   (`gp.py:55`) and adds the variance reduction instead of subtracting it (`gp.py:63`).
4. The evaluation script prints wrong statistics when it evaluates all trials at once, and stops with an error in its combined
   mode.

The result is `partial`, close to `not_replicable`: no number of the paper was tested.

## Repository

- `scripts/exploration_policy_curved_with_force.py`: the experiment (robot). `scripts/generate_ground_truth.py`: camera scan.
- `seebelow/algorithms/`: surface grid, random search, BO, GP. Active area search is unfinished (`NotImplementedError`);
  `lse.py` is a copy of the BO file.
- `scripts/eval_dataset.py`: the F-scores of Table I.
- One branch, no releases, three issues (installation, and a question on `active_area_search.py`); none reports
  the points below.

## Steps

**Search for data.** `data/` and `meshes/` are in `.gitignore`. We read the full history (44 commits): no trial or scan was ever committed. It does contain the tumour models (`rpal/meshes/*.stl`) and the job list of the
experiments (`rpal/experiment_logs/3_8_24.txt`, no results). The project page shows no link to
data. The Onshape link of the README asks for a login, so we used the
models from the history.

**Criterion**, written before the first run (at most `partial`, whatever the outcome):

| | Check | Paper (Table I) |
| --- | --- | --- |
| C1 | released F-score within 0.02 of the known answer on five simple shapes | - |
| C2 | hemisphere, RS and BO: contour following gains at least 0.05, Wilcoxon p < 0.05 | +0.13, +0.11 |
| C3 | crescent, RS and BO: contour following changes F by at most 0.05 | 0.00, -0.01 |
| C4 | BO minus RS at most +0.02, in all four cases | -0.04, -0.02, -0.05, -0.04 |

**Simulated phantom (ours).** From the paper and the released constants: 19 mm of skin and fat, 5 mm tip, 5 N and 21 mm limits,
7 s and 2 mm oscillation, 2.5 mm grid, 50 and 80 palpations, crop polygons, the authors' tumour models. Our choices: stiffness of
the tissues (0.1, 1 and 20 N/mm), curvature 100 mm, noise (force 0.05 N, position 0.1 mm, aim 0.5 mm, camera 0.3 mm), and how
the tip slides down a slope. We used the regions of March 2024, when the paper was submitted; see "Released constants".

**Problems on the way.**

- `scripts/eval_dataset.py` imports `click` and `rerun`, which are not in `setup.py`.
- Open3D's Poisson reconstruction hung with `docker run --cpus=2` (more than 4 minutes, against 1 s with `--cpuset-cpus`).
  The launcher now ties the process to a core before loading Open3D.
- With two cores a short repeat run (2 seeds) ended with a segmentation fault after two trials, inside or near the mesh
  reconstruction. It did not come back in two later control runs. We repeated the full run on one core, now the default.
- The controls were run first, as planned, and showed an error in *our* recorder: the evaluation takes the first contact from
  the sample before the contact flag, and ours held the skin point there. Fixed before any RS or BO run. Criterion and phantom
  did not change.

## Result

Two full runs of 20 seeds, about 40 minutes each: run 1 on two cores, run 2 on one core, same code. The seeds are the same, but
the scores differ a little (about 0.01 for the same input), because Open3D does not repeat exactly. Mean F-score of run 1, with /
without contour following (CF):

| | Hemisphere, ours | Paper | Crescent, ours | Paper |
| --- | --- | --- | --- | --- |
| Random search | 0.931 / 0.879 | 0.61 / 0.48 | 0.889 / 0.901 | 0.94 / 0.94 |
| BO, as released | 0.928 / 0.850 | 0.57 / 0.46 | 0.891 / 0.900 | 0.89 / 0.90 |
| *Control: flat plate, no tumour* | 0.632 | - | 0.899 | - |
| *Control: every cell palpated (3 seeds)* | 0.938 / 0.954 | - | 0.896 / 0.882 | - |
| *Our variant: BO with textbook GP* | 0.935 / 0.925 | - | 0.895 / 0.905 | - |

Run 2, same order: RS 0.941 / 0.879 and 0.884 / 0.901; BO 0.914 / 0.809 and 0.890 / 0.893; textbook GP 0.932 / 0.926 and
0.895 / 0.904; flat plate 0.633 and 0.901. Checks of run 1:

```
[check] ok   C1 F-score code correct on known shapes
[check] ok   C2 hemisphere, random: contour following gains +0.052 (needs >= +0.05, p = 8.4e-05 < 0.05)
[check] ok   C2 hemisphere, bo: contour following gains +0.078 (needs >= +0.05, p = 6.7e-06 < 0.05)
[check] ok   C3 crescent, random: contour following changes F by -0.012 (needs |.| <= 0.05)
[check] ok   C3 crescent, bo: contour following changes F by -0.010 (needs |.| <= 0.05)
[check] ok   C4 hemisphere, with CF: BO minus random -0.003 (needs <= +0.02)
[check] ok   C4 hemisphere, without CF: BO minus random -0.029 (needs <= +0.02)
[check] ok   C4 crescent, with CF: BO minus random +0.002 (needs <= +0.02)
[check] ok   C4 crescent, without CF: BO minus random -0.001 (needs <= +0.02)
[demo] RESULT: PASS
```

- Run 2 passes too: C2 +0.062 and +0.105, C3 -0.017 and -0.004, C4 -0.027, -0.070, +0.005 and -0.007.
- The first C2 check is marginal: the 95 % interval of the gain is +0.031 to +0.072 in run 1, +0.044 to +0.080 in run 2.
- C3 says little, because even the flat plate scores 0.90 on the crescent.
- With our sliding speed halved or doubled (hemisphere, RS, 20 seeds, done afterwards) the gain is +0.076 and +0.064.

**The F-score.** It is computed correctly for what it is. But the script moves both surfaces to a common centre, and crops them
with a polygon drawn around the tumour, so position errors disappear and a tumour that was never found still scores high. In
our setup the flat plate reaches 0.63 for the hemisphere, above the paper's means for that shape (0.46 to 0.61). This was
measured against *our* synthetic ground truth. Whether it holds for the authors' scan cannot be checked without that scan.

**The GP.** With 20 random observations between 0.05 and 0.2:

| | Released | Textbook |
| --- | --- | --- |
| variance at visited cells | 6.91 | 0.010 |
| variance at the least known cell | 1.24 | 0.84 |
| rms error of the mean at visited cells | 1.318 | 0.002 |

The released uncertainty is therefore *highest* next to visited cells. In the simulation BO moved to a neighbouring cell in
45 % (hemisphere) and 38 % (crescent) of its steps; with the textbook GP in 0 and 1 %. The paper reports sampling "in close
proximity to last sampled point instead of covering the total cropped ROI" and suggests errors in the surface normals. Could
these two lines be the cause? Not confirmed; the lines were already in the code in November 2023, before the trials.
The effect is not only negative: released BO visited 70 % (run 2: 60 %) of the cells above the hemisphere, random search 25 %. The textbook version
spreads over the region (23 %), probably because the prior variance of 1 is large against stiffness values below 0.2.
It scored higher than released BO without CF on the hemisphere (+0.075, 95 % interval +0.032 to +0.125; run 2: +0.116, +0.067 to +0.170); in the
other three cases there is no clear difference.

**Released constants and evaluation script** (`check_release.py`):

- `constants.py` defines both regions twice, and the later definition is active. The later ones appeared on 21 March 2024, after the
  version of 14 March, so they may belong to another position of the phantom; this is not necessarily an error. We used the earlier ones.
- The active `ROI_HEMISPHERE` (line 172) is about 17 x 11 mm. It gives 39 cells on our surface, and 35 to 50 on other
  simulated surfaces (flat, curved with radius 30 to 100 mm, tilted by up to 40 degrees). Cells are not repeated, so on our surface random
  search stops after 39 of the 50 palpations of Table I (`ValueError: high <= 0`). On the real phantom the number may be different.
- The active `ROI_CRESCENT` (line 205; y from 0.002 to 0.030 m) does not overlap the crescent's evaluation polygon (y from -0.050
  to -0.032 m). This compares two sets of released constants and does not depend on our phantom.
- `eval_dataset.py --use_glob True` prints the same number as mean, maximum and minimum. The inner loop at line 298 reuses the
  loop variable `i`, so every trial with the same number of palpations is stored in the same row (lines 437-441). With two of our
  trials of 50 palpations, both go to row 48; as the array then has two rows, the script stops with an `IndexError`. With all 80 trials:
  `MEAN hemisphere,bo #20: [0.876 0.827]`, `MAX ... [0.876 0.827]`, `MIN ... [0.876 0.827]`, and the same for random search.
  The real means of those trials are 0.927 / 0.850. The version of March 2024 did not have this loop, and Table I has
  different means and maxima, so the table does not come from this error. We evaluated the trials one by one.
- `--combine True`, the mode for the paper's combined scores (0.72 and 0.92), stops: `NameError: name 'gt_tumors_scan_mesh' is
  not defined` (line 452). The version of March 2024 did define this variable, so the combined scores do not come from this error.

**Optional patches** (`docker/patches`, not applied; added after the runs above).

- `gp_posterior.patch` (2 lines of `gp.py`): full inverse in line 55, minus sign in line 63. On the example above and on random sets of
  1, 50 and 80 observations, mean and variance equal scikit-learn's `GaussianProcessRegressor` and a direct formula within 1e-13.
  In six BO trials, each run twice (660 decisions), it always chose the same cell as our textbook version for the same input.
  So its scores should be those of the "textbook GP" row: clearly better than the released code in only one of the four cases.
- `eval_dataset_glob_combine.patch` (3 lines of `eval_dataset.py`): another name for the inner loop variable, and `gt_tumors_mesh[tumor]` in
  the combined mode. On the 80 trials of run 1, `--use_glob` then gives the means 0.928 / 0.849 (hemisphere, BO), 0.931 / 0.879
  (hemisphere, random), 0.891 / 0.900 (crescent, BO) and 0.889 / 0.901 (crescent, random), the same as one by one within 0.001.
  `--combine` finishes too.

To use them: `git apply docker/patches/*.patch`, then build the image again.

**Paper and code.**

| Paper | Code |
| --- | --- |
| Contour following ends when depth exceeds and force falls below a threshold | ends at 21 mm depth or after 7 s; force is not checked (`exploration_policy_curved_with_force.py:158`) |
| Contour following only where a tumour is detected | started after every indentation; without a tumour it ends at once by the depth limit (lines 193-206) |
| 10 to 20 way-points per palpation | recorded at 50 Hz for up to 7 s, so up to 350 |
| "Without CF" is a separate approach | `eval_dataset.py:303` takes the first contacts of the *same* trials |
| Grid by cubic interpolation | grid grown cell by cell along the surface from one corner (`grid.py`) |
| - | the first 10 BO points are random |

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/raghavauppuluri13__seebelow.git
cd raghavauppuluri13__seebelow
docker build -t seebelow-demo .
docker run --rm seebelow-demo python docker/demo/run_demo.py --controls   # controls only, about 2 minutes
mkdir -p out && chmod 777 out
docker run --rm -v "$PWD/out:/out" -e SEEBELOW_OUT=/out seebelow-demo      # full run, about 40 minutes
docker run --rm -v "$PWD/out:/out" -e SEEBELOW_OUT=/out seebelow-demo \
    python docker/demo/run_demo.py --script check_release.py
```

CPU only. The optional patches are only in the branch of the pull request.
To test the paper's own numbers, the trial folders (`data/`) and the scan `tumors_gt_03-22-2024_18-48-42.ply` are needed.

## Limitations / notes

- Phantom, probe, sliding, noise and camera are our simulation. The absolute scores and the size of the contour-following gain
  depend on them. Real errors (friction, tissue moving, camera calibration) are missing, which may explain the higher scores.
- Not run: robot control, force controller, calibration, camera code, ground-truth scan.
- Times are indicative.
- The blocking 3D windows of the evaluation script were replaced by a function that does nothing.
- Upstream files are unchanged.

## Reviewer note (2026-12-23)

- Result `partial` kept as a borderline case: **no number of the paper was tested.** The authors' grid, search and F-score code ran end to end, but on a phantom, probe and camera simulated by us.
- All means were recomputed from `scores.csv` of both runs and agree with the tables (20 seeds per cell, 3 for the dense control). The criterion was written before the first run and did not change; its first contour-following check passes only just (+0.052 against +0.05).
- **The two lines in `gp.py` were confirmed.** Line 55 (`"ijk,jj->ijk"`) takes only the diagonal of the inverse covariance, and line 63 adds the variance reduction to the prior variance. `bayesian_optimization.py` uses the square root of this value as the uncertainty in expected improvement, so it needs the usual sign: no other convention makes the code right. Whether this affected the robot experiments is not known.
- The flat plate without a tumour (0.63 and 0.90) is scored against our synthetic ground truth. It is a warning about the metric, not a statement about the paper's scores.
