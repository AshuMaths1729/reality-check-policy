"""Heuristic policy (no weights): fixture pose and parts from camera geometry, instruction parsing,
deterministic UR12e IK, safety-filtered joint deltas. Entry point: policy.heuristic_rc:HeuristicRealityCheck"""
from __future__ import annotations

from typing import Any, Dict

from rc_sdk.policy import Policy


class HeuristicRealityCheck(Policy):
    def load(self) -> None:
        from .heuristic.hpolicy import HeuristicPolicy
        self.impl = HeuristicPolicy()

    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        return self.impl.act(obs)
