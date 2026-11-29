# Reality Check policy: goal-aware heuristic v2

Submit this branch's commit with the public [heuristic weights](https://huggingface.co/yuvanth-ravuri/reality-check-heuristic-v2), revision `224bd150654a70610e562fe3536fb3d0f4751985`. The schema-v3 entry point `policy.agent:HeuristicPolicy` uses RGB observations, goal images, instructions and proprioception. It reads three NumPy archives from `/weights` and needs no network or GPU for inference.

Public GPU practice on seeds 45–50 completed 6/6 tray and 5/6 fixture runs. These are practice results, not a hidden-task score.

## Previous policy: π0.5 fine-tuned on Reality Check data

Previous entry point: `policy.pi05_rc:Pi05RealityCheck` (schema v3). The checkpoint notes below apply only to that entry point.

**π0.5 weights:** model `https://huggingface.co/ashuMaths/reality-check-pi05`, revision
`4035e05fac9c9df7e870f04679d80fa530c488ed` (tag `pi05_v2-step-012500`). `manifest.json` has no model field (the schema
allows only `contract`, `schema_version` and `entry_point`), so the model and its commit are chosen on the submit form.

Practice on Modal for `pi05_v2` (public engine with the 28 Nov safety limits, safety filter on; public tasks, seeds 0-15):

| Revision | bolt_to_tray | bolt_and_nut_to_fixture | Public mean | Solved: tray, fixture |
|---|---|---|---|---|
| `pi05_v2-step-012500` (`4035e05f`) | 104.06 | 5.67 | 54.86 | 16/16, 0/16 |
| `pi05_v2-step-015000` (`10ec1bae`) | 98.43 | 15.58 | 57.01 | 15/16, 2/16 |
| `pi05_v2-step-010000` (`39f1ac15`) | 98.26 | 14.59 | 56.42 | 15/16, 2/16 |
| `pi05_v2-step-002500` (`dd447b95`) | 90.53 | 0.70 | 45.62 | 14/16, 0/16 |

Seeds 0-7 only: `pi05_v2-step-007500` (`130c5f5b`) 78.41 / 2.45, `pi05_v2-step-005000` (`7b2d3c34`) 76.29 / 1.79.
Judged (engine-v2, 4 repetitions per task, overall score): 12.5k 17.33 (tray 104.94, fixture 22.41), 15k 14.13,
10k 7.95, `pi05_sim_v1-step-002500` 13.55. Practice is noisy at this sample size, so 12.5k is pinned on its judged score.
Most unsolved fixture repetitions with 10k still score 7.5-9.3 partial credit (nut seated, bolt near its bore).

Earlier checkpoints (seeds 0-3; `bolt_to_tray` also seeds 4-15):

| Revision | bolt_to_tray | bolt_and_nut_to_fixture | Public mean | bolt_to_tray solved, seeds 0-15 |
|---|---|---|---|---|
| `pi05_sim_v1-step-002500` (`4a3a89f1`), safety filter | 52.32 | 0.32 | 26.32 | 14/16 |
| `pi05_sim_v1-step-002500` (`4a3a89f1`), no filter | 104.41 | 0.26 | 52.34 | 14/16 |
| `pi05_sim_v1-step-005000` (`9bfe5cfb`), safety filter | 79.90 | 0.00 | 39.95 | 15/16 |
| `pi05_mixed_v1-step-005000` (`819146f0`), safety filter | 71.64 | 0.22 | 35.93 | 11/16 |
| `pi05_mixed_v1-step-002500` (`afb66730`), safety filter | 65.04 | 0.00 | 32.52 | 8/16 |
| `pi05_v1-step-010000` (`51f8a3af`) | 0.00 | 0.00 | 0.00 | |

`pi05_mixed_v1` fine-tunes `pi05_v1-step-005000` on the team dataset `PinkyyyC/reality-check-sim-mixed` (real episodes plus
scripted demos with wider scene variation); its solves take 260-970 steps against about 150 for `pi05_sim_v1`.

No repetition ended in a protective stop. Seeds 0-3 swing between 2/4 and 4/4 solved from run to run (π0.5 samples
noise), so compare the 16-seed column.

- **Model:** [`lerobot/pi05_base`](https://huggingface.co/lerobot/pi05_base) fully fine-tuned for 5k steps on
  [`w3joe/reality-check-dataset`](https://huggingface.co/datasets/w3joe/reality-check-dataset) (v3.0) (`pi05_v1`), then 5k steps on
  1,150 scripted `bolt_to_tray` demos recorded in the public engine (`pi05_sim_v1`), with
  [`training/modal_train_pi05.py`](https://github.com/AshuMaths1729/RealityCheck/blob/main/training/modal_train_pi05.py)
  (recipe of [`tomandethan-rc/rc-policy`](https://huggingface.co/tomandethan-rc/rc-policy): chunk 50, relative joint actions with an
  absolute gripper, quantile normalisation). Cameras: left, wrist, right → `base_0_rgb`, `left_wrist_0_rgb`, `right_wrist_0_rgb`.
- **`pi05_v2`:** continues from `pi05_sim_v1-step-005000` for 10k steps on 4,136 scripted demos (1.26M frames): the 1,100
  `bolt_to_tray` demos (×2) plus 2,001 new ones for `bolt_and_nut_to_fixture` and 24 variant tasks built from the public engine's
  parts (M16/M24/M30 bolts into their bores, with decoys; M24/M30/M36 nuts into their pockets; bolt plus nut; nuts, bolts
  and the washer into the tray), all with the public scene randomisation
  ([`training/fixture_expert.py`](https://github.com/AshuMaths1729/RealityCheck/blob/main/training/fixture_expert.py),
  [`training/sim_variants.py`](https://github.com/AshuMaths1729/RealityCheck/blob/main/training/sim_variants.py)).
- **Weights:** [`ashuMaths/reality-check-pi05`](https://huggingface.co/ashuMaths/reality-check-pi05) (Gemma licence), mounted at
  `/weights`: `pi05/` (bf16 checkpoint and processors) and `paligemma_tokenizer/`. Every training checkpoint is a commit
  tagged `<run>-step-<N>`.
- **Actions:** the postprocessor returns absolute joint targets. `act()` tracks the commanded target from `HOME_Q`, turns the
  first 16 predictions into increments clipped to ±0.05 rad, and returns them as an `action_chunk`. The gripper command is
  scaled from the dataset's range (open = 0.8) to the simulator's (open = 1.0); the gripper state is 0–1 in both.
- **Safety:** every increment then passes `policy/safety.py`, which keeps the commanded target inside the limits of
  `contestants/SAFETY.md` (a breach is a protective stop that ends the repetition): J1 within HOME ±90° and J3 within
  −160° to −30° (4° margin), every UR joint origin 3 cm inside the safety box, and the commanded flange speed ≤ 0.42 m/s
  (the stop is at 0.6 m/s; the arm lags its target and can overshoot). Forward kinematics follow the engine's `ur12e.xml`.

```sh
huggingface-cli download ashuMaths/reality-check-pi05 --revision <tag> --local-dir /tmp/rc-weights
python3 scripts/selftest.py --weights /tmp/rc-weights   # must end with ALL PASS
```

The earlier SmolVLA policy is still in `policy/smolvla_rc.py` (`policy.smolvla_rc:SmolVLARealityCheck`, weights
[`ashuMaths/reality-check-smolvla`](https://huggingface.co/ashuMaths/reality-check-smolvla)).

# Reality Check policy starter

Copy this folder into a new public GitHub repository; it becomes your policy
project. Rules and limits are in [`contestants/RULES.md`](../contestants/RULES.md),
the full submission guide in [`contestants/SUBMIT.md`](../contestants/SUBMIT.md)
and the HTTP contract in [`docs/api.md`](../docs/api.md).

Judging runs your policy in the published image with no internet access. Use its installed packages
or permissible pure-Python code included in your repository; requirements files do not install new
dependencies. Load all model files from the mounted `/weights` snapshot. See the
[image package list](../contestants/KNOWN-ISSUES.md#packages) and
[submission guide](../contestants/SUBMIT.md#import-paths-working-directory-and-the-sandbox).

## The path

1. **Edit `policy/example.py`.** `load()` reads your model from `/weights`
   (your Hugging Face snapshot, mounted read-only); `act(obs)` returns one
   action per control step. `manifest.json` names the class:
   `"entry_point": "policy.example:ExamplePolicy"`.
2. **Upload your weights** to your own public, ungated Hugging Face model repo (safetensors
   recommended; no archives). Gated repos cannot be submitted. Upload pretrained weights even when unchanged.
   Everything `load()` reads goes in that one repo; the
   repo root is `/weights` and several models go in subfolders (`/weights/<subfolder>`,
   [your model](../contestants/SUBMIT.md#your-model)). Every judged run downloads the
   pinned commit again, so keep the repo public and the commit intact until results
   are final. To try the
   flow before you have a model, `python3 scripts/make_example_weights.py OUT_DIR`
   writes a checkpoint the example loads (standard library only; no torch needed);
   practice runs it with `--weights-dir OUT_DIR` and no `--model`.
3. **Test locally.** `python3 scripts/selftest.py --weights DIR` (your model snapshot) must end with
   `ALL PASS`: it runs your `load()` and `act()` on a real step-0 observation. `CONTRACT ONLY: …`
   means they did not run here, and says why and what to do; `FAILED: …` names the first failed check.
   Optional: run your real model on the public tasks with the practice tool
   ([PRACTICE.md](../contestants/PRACTICE.md)).
4. **Push and submit.** Push to public GitHub, then submit the repository URL,
   a branch, tag or commit, and the model link in the dashboard
   ([SUBMIT.md, Steps](../contestants/SUBMIT.md#steps)).

Never commit weights; `.gitignore` already excludes common checkpoint files.

## What is in here

| Path | What it is |
|---|---|
| `policy/example.py` | The policy you edit: a tiny linear model loaded from `/weights/model.safetensors` |
| `manifest.json` | `contract`, `schema_version` and `entry_point`. The model link you submit in the dashboard selects the model |
| `scripts/selftest.py` | Checks the manifest, your entry point and the HTTP contract; never downloads a model |
| `scripts/make_example_weights.py` | Writes the example checkpoint |
| `scripts/sample_obs/` | The six step-0 current and goal JPEGs the self-test sends to your `act()` |
| `rc_sdk/` | Serves `/healthz`, `/readyz` and `/act` around your `Policy` class. Keep it; judging uses the image's own copy |
| `examples/` | Optional alternatives, below |

## Optional

- **Serve HTTP yourself.** Set `entry_point` to a program (`"serve.py"`) that
  listens on `0.0.0.0:$RC_POLICY_PORT` and implements the contract. Copy both
  files of `examples/server_fastapi/` or `examples/server_stdlib/` to the
  repository root. The self-test starts both examples and checks them.
- **LeRobot SmolVLA.** `examples/smolvla/smolvla.py` wraps `lerobot/smolvla_base`.
  Copy it to `policy/` and set `entry_point` to
  `policy.smolvla:ExamplePolicy`.

The examples show the contract; they are not score baselines.
