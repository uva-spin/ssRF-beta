"""Headless RL control package for high-level ssrf_loop tensor polarization control.

Future LoopEngine integration hook (v2):
  Add ``LoopEngine.command('policy', action: LoopAction)`` to gate
  ``_apply_models(..., enqueue=not action.skip_rf)`` and apply
  ``action.apply(packet, masks)`` inside ``_begin``, mirroring
  ``LoopControlEnv.step`` semantics. Alarm selects the hardcoded
  data-timeout wait; normal steps use ``normal_rf_delay``.
"""
from ssrf_loop.rl.actions import ActionSpace, HEAD_NAMES, LoopAction
from ssrf_loop.rl.env import EnvConfig, FrozenModels, LoopControlEnv, load_frozen_models
from ssrf_loop.rl.observe import ObsState, ObservationBuilder, RunningNorm, SCALAR_NAMES
from ssrf_loop.rl.policy import FactoredActorCritic, load_policy, save_policy
from ssrf_loop.rl.rf_masks import RFMasks, RF_REGIONS, build_rf_masks, masks_from_model

__all__ = [
    'ActionSpace',
    'EnvConfig',
    'FactoredActorCritic',
    'FrozenModels',
    'HEAD_NAMES',
    'LoopAction',
    'LoopControlEnv',
    'ObsState',
    'ObservationBuilder',
    'RFMasks',
    'RF_REGIONS',
    'RunningNorm',
    'SCALAR_NAMES',
    'build_rf_masks',
    'load_frozen_models',
    'load_policy',
    'masks_from_model',
    'save_policy',
]
