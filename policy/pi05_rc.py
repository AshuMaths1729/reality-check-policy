"""π0.5 (lerobot/pi05_base, fine-tuned on Reality Check data) behind the Reality Check v0 contract.

The model predicts a 50-step chunk of absolute 7-D joint targets (6 arm joints + gripper; trained on
targets relative to the current joints, converted back by the postprocessor). act() turns the first 16
into clamped joint increments from the tracked commanded target and returns them as an action_chunk.

Weights layout (the HF snapshot mounted at /weights):
    pi05/                 π0.5 checkpoint (config.json, model.safetensors, policy_*processor*.json/.safetensors)
    paligemma_tokenizer/  PaliGemma tokenizer files
"""

import base64
import io
import os
import threading
from typing import Any, Dict

import numpy as np
import torch
from PIL import Image

from rc_sdk.policy import Policy

from policy.safety import safe_delta

HOME_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)
MAX_JOINT_DELTA = 0.05
JOINT_LIMITS = np.array((6.28319, 6.28319, 2.792526803190927, 6.28319, 6.28319, 6.28319))
CHUNK = 16
DATASET_GRIPPER_OPEN = 0.8  # the dataset's gripper command when fully open; the simulator uses 1.0 (state is 0-1 in both)
CAMERAS = {
    "left": "observation.images.base_0_rgb",
    "wrist": "observation.images.left_wrist_0_rgb",
    "right": "observation.images.right_wrist_0_rgb",
}


def _jpeg_chw(b64: str) -> torch.Tensor:
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()


class Pi05RealityCheck(Policy):
    def load(self) -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        root = os.environ.get("RC_WEIGHTS_DIR", "/weights")
        policy_dir, tokenizer_dir = os.path.join(root, "pi05"), os.path.join(root, "paligemma_tokenizer")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        config = PreTrainedConfig.from_pretrained(policy_dir)
        config.device = self.device
        config.text_tokenizer_name = tokenizer_dir
        config.compile_model = False
        self.policy = PI05Policy.from_pretrained(policy_dir, config=config).to(self.device).eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            config,
            pretrained_path=policy_dir,
            preprocessor_overrides={
                "device_processor": {"device": self.device},
                "tokenizer_processor": {"tokenizer_name": tokenizer_dir},
            },
        )
        self._lock = threading.Lock()
        self._episodes: Dict[str, Dict[str, Any]] = {}

    def _predict(self, obs: Dict[str, Any]) -> np.ndarray:
        proprio = obs["proprio"]
        state = list(proprio["joint_pos"]) + [float(proprio["gripper"])]
        frame: Dict[str, Any] = {
            "observation.state": torch.tensor(state, dtype=torch.float32),
            "task": obs["instruction"],
        }
        for view, key in CAMERAS.items():
            frame[key] = _jpeg_chw(obs["images"][view])
        batch = self.preprocess(frame)
        with torch.inference_mode(), torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
            actions = self.policy.predict_action_chunk(batch)
        actions = self.postprocess(actions.float())
        return actions.reshape(-1, actions.shape[-1])[:CHUNK].float().cpu().numpy()

    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        episode, step = str(obs["episode_id"]), int(obs["step"])
        with self._lock:
            ep = self._episodes.get(episode)
            if ep is not None and ep["step"] == step:
                return ep["response"]  # repeated request: same action
            if step == 0:
                target = np.array(HOME_Q, dtype=np.float64)
            elif ep is not None and ep["next_step"] == step:
                target = ep["target"].copy()
            else:  # lost track (e.g. a held step): the joints are the best estimate of the target
                target = np.array(obs["proprio"]["joint_pos"], dtype=np.float64)
            if len(self._episodes) > 64:
                self._episodes.clear()

            actions = []
            for row in self._predict(obs):
                goal = np.clip(row[:6], -JOINT_LIMITS, JOINT_LIMITS)  # the runner clamps the target sum the same way
                delta = np.clip(goal - target, -MAX_JOINT_DELTA, MAX_JOINT_DELTA)
                delta = safe_delta(target, delta, MAX_JOINT_DELTA)  # J1/J3, safety box, flange speed
                target += delta
                gripper = float(np.clip(row[6] / DATASET_GRIPPER_OPEN, 0.0, 1.0)) if row.shape[0] > 6 else 1.0
                actions.append({"type": "joint_delta", "values": [float(v) for v in delta], "gripper": gripper})
            response = {"type": "action_chunk", "actions": actions}
            self._episodes[episode] = {"step": step, "next_step": step + len(actions), "target": target, "response": response}
            return response
