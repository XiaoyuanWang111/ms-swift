"""Rollout corrections and vLLM sampling parameters (CPU only, no model is loaded).

With ``use_vllm``, the rollout logprobs are vLLM's processed logprobs, taken after top_p / top_k / min_p, structured
outputs and repetition_penalty, while GRPO recomputes the old logprobs over the full vocabulary with only the
temperature applied. ``rollout_importance_sampling_mode`` and ``off_policy_sequence_mask_delta`` consume
``old - rollout``, so with any of those sampling settings they would read the sampling transform as
training-inference mismatch. The argument check must reject that combination and leave every other one alone.

Run standalone:
    python tests/train/test_grpo_rollout_correction_sampling.py
Or with pytest:
    pytest tests/train/test_grpo_rollout_correction_sampling.py
"""
import dataclasses
import unittest

from swift.arguments import RLHFArguments

TRANSFORMS = [
    {
        'top_p': 0.9
    },
    {
        'top_k': 50
    },
    {
        'min_p': 0.05
    },
    {
        'repetition_penalty': 1.1
    },
    {
        'structured_outputs_regex': r'\d+'
    },
]
CORRECTIONS = [
    {
        'rollout_importance_sampling_mode': 'token_truncate'
    },
    {
        'rollout_importance_sampling_mode': 'sequence_mask'
    },
    {
        'off_policy_sequence_mask_delta': 0.01
    },
]


def _grpo_args(**kwargs):
    """RLHFArguments with the dataclass defaults, without __post_init__ (no model or dataset is touched)."""
    cls = RLHFArguments
    args = cls.__new__(cls)
    for field in dataclasses.fields(cls):
        if field.default is not dataclasses.MISSING:
            setattr(args, field.name, field.default)
        elif field.default_factory is not dataclasses.MISSING:
            setattr(args, field.name, field.default_factory())
    args.rlhf_type = 'grpo'
    args.use_vllm = True
    args.vllm_mode = 'colocate'
    args._teacher_use_disable_adapter = False  # set by _check_teacher in __post_init__
    for key, value in kwargs.items():
        setattr(args, key, value)
    return args


class TestRolloutCorrectionSampling(unittest.TestCase):

    def test_correction_with_sampling_transform_is_rejected(self):
        for transform in TRANSFORMS:
            for correction in CORRECTIONS:
                with self.subTest(**transform, **correction):
                    args = _grpo_args(**transform, **correction)
                    with self.assertRaisesRegex(ValueError, 'kept probability mass'):
                        args._check_grpo()

    def test_correction_without_sampling_transform_is_allowed(self):
        for correction in CORRECTIONS:
            with self.subTest(**correction):
                _grpo_args(**correction)._check_grpo()
        # top_k <= 0 disables top-k in vLLM
        _grpo_args(top_k=0, rollout_importance_sampling_mode='token_truncate')._check_grpo()

    def test_sampling_transform_without_correction_is_allowed(self):
        for transform in TRANSFORMS:
            with self.subTest(**transform):
                _grpo_args(**transform)._check_grpo()

    def test_without_vllm_rollout_logprobs_are_not_used(self):
        # Without vLLM no rollout logprobs are stored, and the off-policy mask falls back to the trainer's own
        # old logprobs, so nothing is compared across the two distributions.
        args = _grpo_args(use_vllm=False, vllm_mode=None, top_p=0.9, off_policy_sequence_mask_delta=0.01)
        args._check_grpo()

    def test_offpolicy_metrics_only_warns(self):
        args = _grpo_args(top_p=0.9, log_rollout_offpolicy_metrics=True)
        with self.assertLogs('swift', level='WARNING') as logs:
            args._check_grpo()
        self.assertTrue(any('log_rollout_offpolicy_metrics' in line and 'top_p=0.9' in line for line in logs.output))


if __name__ == '__main__':
    unittest.main()
