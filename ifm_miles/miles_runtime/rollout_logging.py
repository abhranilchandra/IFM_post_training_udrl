from __future__ import annotations

import logging
from typing import Any

import numpy as np

from miles.ray.rollout.metrics import (
    _compute_metrics_from_samples,
    _compute_passrate_from_samples,
    _compute_perf_metrics_from_samples,
)
from miles.utils.metric_utils import compute_rollout_step, compute_statistics, dict_add_prefix
from miles.utils.tracking_utils.tracking import log as log_tracking


logger = logging.getLogger(__name__)


def _is_aux(sample: Any) -> bool:
    metadata = sample.train_metadata or sample.metadata or {}
    return metadata.get("ifm_sample_role") == "mentor_sft_aux"


def log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    """Log source-policy quality plus UDRL diagnostics without polluting GRPO groups."""

    sources = [sample for sample in samples if not _is_aux(sample)]
    auxiliaries = [sample for sample in samples if _is_aux(sample)]
    if not sources:
        return False

    log_dict = dict(rollout_extra_metrics or {})
    log_dict |= dict_add_prefix(_compute_metrics_from_samples(args, sources), "rollout/")
    log_dict |= dict_add_prefix(
        _compute_perf_metrics_from_samples(args, sources, rollout_time), "perf/"
    )
    if args.log_passrate:
        log_dict |= dict_add_prefix(_compute_passrate_from_samples(args, sources), "passrate/")

    checks = [(sample.metadata or {}).get("ifm_final_answer_check") or {} for sample in sources]
    verify_times = [
        float((sample.metadata or {}).get("ifm_verification_seconds") or 0.0) for sample in sources
    ]
    log_dict["verification/error_rate"] = float(
        np.mean([bool(check.get("verification_error")) for check in checks])
    )
    log_dict["verification/parsing_failure_rate"] = float(
        np.mean([bool(check.get("parsing_failure")) for check in checks])
    )
    log_dict["verification/fallback_normalized_match_rate"] = float(
        np.mean([bool(check.get("fallback_normalized_answer_match")) for check in checks])
    )
    log_dict |= dict_add_prefix(compute_statistics(verify_times), "verification/seconds/")

    outcomes = [(sample.train_metadata or {}).get("ifm_udrl_outcome") for sample in auxiliaries]
    log_dict["udrl/aux_samples"] = len(auxiliaries)
    log_dict["udrl/aux_per_source"] = len(auxiliaries) / len(sources)
    log_dict["udrl/wrong_samples"] = sum(outcome == "wrong" for outcome in outcomes)
    log_dict["udrl/correct_samples"] = sum(outcome == "correct" for outcome in outcomes)
    log_dict["udrl/active_target_tokens"] = sum(
        sum(sample.loss_mask or []) for sample in auxiliaries
    )
    log_dict["udrl/terminal_eos_masked"] = sum(
        bool((sample.train_metadata or {}).get("ifm_udrl_terminal_eos_masked"))
        for sample in auxiliaries
    )
    frozen = [
        sample.train_metadata or {}
        for sample in auxiliaries
        if (sample.train_metadata or {}).get("ifm_udrl_cache_epoch") is not None
    ]
    if frozen:
        ids = [item["ifm_udrl_source_id"] for item in frozen]
        if len(ids) != len(set(ids)):
            raise ValueError("A frozen UDRL source row appeared twice in one GRPO rollout")
        epochs = {int(item["ifm_udrl_cache_epoch"]) for item in frozen}
        if len(epochs) != 1:
            raise ValueError("A GRPO rollout mixed UDRL caches from different epochs")
        log_dict["udrl/cache_epoch"] = epochs.pop()
        log_dict["udrl/cache_rows"] = int(frozen[0]["ifm_udrl_cache_rows"])
        log_dict["udrl/unique_source_ids"] = len(ids)

    step = compute_rollout_step(args, rollout_id)
    log_dict["rollout/step"] = step
    logger.info("perf %s: %s", rollout_id, log_dict)
    log_tracking(args, log_dict, step_key="rollout/step")
    return True
