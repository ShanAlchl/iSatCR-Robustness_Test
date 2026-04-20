import copy
import random

import numpy as np
import torch

import SatelliteNetworkSimulator_Computing as SNC


_ATTACK_ENGINE = None


class StateObservationAttackEngine:
    SUPPORTED_ATTACK_TYPES = {"clean", "fgsm", "pgd", "gaussian", "dropout", "mixed"}
    PROFILE_MAP = {
        0: {
            "enabled": False,
            "level": 0,
            "attack_type": "clean",
            "epsilon": 0.0,
            "population": 0,
            "generations": 0,
            "pgd_steps": 0,
            "step_size": 0.0,
            "random_restarts": 0,
            "random_start": False,
            "top_k_targets": 0,
            "stop_on_flip": False,
            "apply_probability": 0.0,
            "gaussian_sigma": 0.0,
            "dropout_ratio": 0.0,
            "mixed_attack_types": ["fgsm", "pgd", "gaussian", "dropout"],
        },
        1: {
            "enabled": True,
            "level": 1,
            "attack_type": "pgd",
            "epsilon": 0.08,
            "population": 0,
            "generations": 0,
            "pgd_steps": 4,
            "step_size": 0.025,
            "random_restarts": 1,
            "random_start": True,
            "top_k_targets": 2,
            "stop_on_flip": True,
            "apply_probability": 0.5,
            "gaussian_sigma": 0.040,
            "dropout_ratio": 0.30,
            "mixed_attack_types": ["fgsm", "pgd", "gaussian", "dropout"],
        },
    }

    def __init__(self, config_or_level):
        self.profile = self.resolve_profile(config_or_level)
        self.level = int(self.profile.get("level", 0))
        self._cache = {}
        self._cache_time = None
        self._attack_space_cache = {}
        self.last_attack_metadata = None
        self.last_attack_record = None
        self._stats = {
            "total_calls": 0,
            "attack_calls": 0,
            "cache_hits": 0,
            "action_flips": 0,
            "target_hits": 0,
            "no_flip": 0,
            "clean_margin_sum": 0.0,
            "attacked_margin_sum": 0.0,
            "policy_value_drop_sum": 0.0,
            "target_value_gap_sum": 0.0,
            "perturbation_l1_sum": 0.0,
            "perturbation_l2_sum": 0.0,
            "perturbation_linf_sum": 0.0,
        }

    @classmethod
    def _normalize_level(cls, level):
        return 0 if int(level) <= 0 else 1

    @classmethod
    def resolve_profile(cls, config_or_level):
        if isinstance(config_or_level, dict):
            raw_config = dict(config_or_level)
            level = cls._normalize_level(raw_config.get("level", raw_config.get("StateObservationAttack_level", 0)))
            profile = dict(cls.PROFILE_MAP[level])
            profile["level"] = level

            raw_attack_type = raw_config.get("attack_type", profile.get("attack_type", "pgd"))
            profile["attack_type"] = cls._normalize_attack_type(raw_attack_type)

            if "enabled" in raw_config:
                profile["enabled"] = bool(raw_config["enabled"])
            for key in (
                "epsilon",
                "population",
                "generations",
                "pgd_steps",
                "step_size",
                "random_restarts",
                "random_start",
                "top_k_targets",
                "stop_on_flip",
                "apply_probability",
                "gaussian_sigma",
                "dropout_ratio",
            ):
                if key in raw_config and raw_config[key] is not None:
                    profile[key] = raw_config[key]

            if "mixed_attack_types" in raw_config and raw_config["mixed_attack_types"] is not None:
                profile["mixed_attack_types"] = cls._normalize_mixed_attack_types(raw_config["mixed_attack_types"])
            else:
                profile["mixed_attack_types"] = cls._normalize_mixed_attack_types(
                    profile.get("mixed_attack_types", [])
                )

            if profile["attack_type"] == "fgsm":
                profile["pgd_steps"] = 1
                if "step_size" not in raw_config:
                    profile["step_size"] = float(profile["epsilon"])
                profile["random_restarts"] = 0
                profile["random_start"] = False

            if profile["attack_type"] == "clean":
                profile["enabled"] = False
                profile["apply_probability"] = 0.0

            profile["epsilon"] = float(profile["epsilon"])
            profile["step_size"] = float(profile["step_size"])
            profile["apply_probability"] = float(profile["apply_probability"])
            profile["gaussian_sigma"] = float(profile["gaussian_sigma"])
            profile["dropout_ratio"] = float(profile["dropout_ratio"])
            profile["pgd_steps"] = int(profile["pgd_steps"])
            profile["random_restarts"] = int(profile["random_restarts"])
            profile["top_k_targets"] = int(profile["top_k_targets"])
            profile["population"] = int(profile["population"])
            profile["generations"] = int(profile["generations"])
            return profile

        level = cls._normalize_level(config_or_level)
        return dict(cls.PROFILE_MAP[level])

    @classmethod
    def _normalize_attack_type(cls, attack_type):
        normalized = str(attack_type).strip().lower()
        aliases = {
            "none": "clean",
            "off": "clean",
            "false": "clean",
        }
        normalized = aliases.get(normalized, normalized)
        if normalized not in cls.SUPPORTED_ATTACK_TYPES:
            raise ValueError(
                f"Unsupported state observation attack type '{attack_type}'. "
                f"Expected one of {sorted(cls.SUPPORTED_ATTACK_TYPES)}"
            )
        return normalized

    @classmethod
    def _normalize_mixed_attack_types(cls, mixed_attack_types):
        if isinstance(mixed_attack_types, str):
            candidates = [item.strip() for item in mixed_attack_types.split(",")]
        else:
            candidates = list(mixed_attack_types)
        normalized = []
        for candidate in candidates:
            attack_type = cls._normalize_attack_type(candidate)
            if attack_type == "mixed":
                continue
            if attack_type not in normalized:
                normalized.append(attack_type)
        return normalized or ["fgsm", "pgd", "gaussian", "dropout"]

    @property
    def enabled(self):
        return bool(self.profile["enabled"])

    def get_last_attack_record(self):
        if self.last_attack_record is None:
            return None
        record = dict(self.last_attack_record)
        record["metadata"] = dict(record.get("metadata", {}))
        record["clean_state"] = np.asarray(record["clean_state"]).copy()
        record["attacked_state"] = np.asarray(record["attacked_state"]).copy()
        return record

    def maybe_attack(self, satellite, clean_state):
        clean_state = np.asarray(clean_state, dtype=np.float32).copy()
        self._stats["total_calls"] += 1
        selected_attack_type = self._select_attack_type()

        if not self.enabled:
            return self._store_clean_record(clean_state, selected_attack_type, reason="disabled")
        if satellite.q_net is None:
            return self._store_clean_record(clean_state, selected_attack_type, reason="missing_q_net")
        if "DQN" not in satellite.mode:
            return self._store_clean_record(clean_state, selected_attack_type, reason="unsupported_mode")
        if random.random() > float(self.profile["apply_probability"]):
            return self._store_clean_record(clean_state, selected_attack_type, reason="probability_skip")

        valid_action_count = 4 if int(round(float(clean_state[-1]))) == 1 else 5
        attack_mask, state_min, state_max = self._build_attack_space(satellite.mode, clean_state.shape[0])
        if not np.any(attack_mask):
            return self._store_clean_record(clean_state, selected_attack_type, reason="no_attackable_dimensions")

        self._refresh_cache(float(satellite.env.now))
        cache_key = (
            satellite.name,
            selected_attack_type,
            valid_action_count,
            tuple(np.round(clean_state, 6).tolist()),
        )
        if cache_key in self._cache:
            self._stats["cache_hits"] += 1
            cached = self._cache[cache_key]
            self.last_attack_metadata = dict(cached["metadata"])
            self.last_attack_record = {
                "clean_state": clean_state.copy(),
                "attacked_state": cached["state"].copy(),
                "metadata": dict(cached["metadata"]),
            }
            return cached["state"].copy()

        self._stats["attack_calls"] += 1
        result = self.attack_with_metadata(
            satellite=satellite,
            clean_state=clean_state,
            selected_attack_type=selected_attack_type,
            valid_action_count=valid_action_count,
            attack_mask=attack_mask,
            state_min=state_min,
            state_max=state_max,
        )
        attacked_state = result["attacked_state"].astype(clean_state.dtype, copy=False)
        metadata = dict(result["metadata"])
        self._cache[cache_key] = {
            "state": attacked_state.copy(),
            "metadata": metadata,
        }
        self.last_attack_metadata = metadata
        self.last_attack_record = {
            "clean_state": clean_state.copy(),
            "attacked_state": attacked_state.copy(),
            "metadata": metadata,
        }
        self._update_stats(metadata)
        return attacked_state

    def attack_with_metadata(
        self,
        satellite,
        clean_state,
        selected_attack_type=None,
        valid_action_count=None,
        attack_mask=None,
        state_min=None,
        state_max=None,
    ):
        clean_state = np.asarray(clean_state, dtype=np.float32).copy()
        selected_attack_type = self._normalize_attack_type(
            selected_attack_type or self.profile.get("attack_type", "pgd")
        )
        if valid_action_count is None:
            valid_action_count = 4 if int(round(float(clean_state[-1]))) == 1 else 5
        if attack_mask is None or state_min is None or state_max is None:
            attack_mask, state_min, state_max = self._build_attack_space(satellite.mode, clean_state.shape[0])

        clean_q = self._evaluate_single_state(satellite.q_net, clean_state, valid_action_count, satellite.device)
        clean_action = int(np.argmax(clean_q)) if valid_action_count > 0 else 0
        clean_margin = self._winner_margin(clean_q)
        metadata = self._base_metadata(selected_attack_type, clean_action, clean_margin)

        if not np.any(attack_mask) or valid_action_count <= 1 or selected_attack_type == "clean":
            metadata["attack_reason"] = "clean_passthrough"
            self._finalize_metadata(clean_state, clean_state, metadata, clean_q, clean_q, clean_action)
            return {
                "attacked_state": clean_state.copy(),
                "metadata": metadata,
            }

        if selected_attack_type in {"fgsm", "pgd"}:
            target_candidates = self._select_target_candidates(clean_q, clean_action)
            if not target_candidates:
                metadata["attack_reason"] = "no_target_candidates"
                self._finalize_metadata(clean_state, clean_state, metadata, clean_q, clean_q, clean_action)
                return {
                    "attacked_state": clean_state.copy(),
                    "metadata": metadata,
                }

            best_candidate = self._search_best_candidate(
                attack_type=selected_attack_type,
                q_net=satellite.q_net,
                clean_state=clean_state,
                clean_q=clean_q,
                clean_action=clean_action,
                target_candidates=target_candidates,
                attack_mask=attack_mask,
                state_min=state_min,
                state_max=state_max,
                valid_action_count=valid_action_count,
                device=satellite.device,
            )
            if best_candidate is None:
                metadata["attack_reason"] = "candidate_search_failed"
                self._finalize_metadata(clean_state, clean_state, metadata, clean_q, clean_q, clean_action)
                return {
                    "attacked_state": clean_state.copy(),
                    "metadata": metadata,
                }

            attacked_state = best_candidate["state"].copy()
            attacked_q = best_candidate["attacked_q"]
            metadata["target_action"] = int(best_candidate["target_action"])
            metadata["attack_reason"] = "gradient_attack"
            self._finalize_metadata(
                clean_state,
                attacked_state,
                metadata,
                clean_q,
                attacked_q,
                clean_action,
                target_action=int(best_candidate["target_action"]),
            )
            return {
                "attacked_state": attacked_state,
                "metadata": metadata,
            }

        attacked_state = self._build_non_gradient_attack_state(
            attack_type=selected_attack_type,
            clean_state=clean_state,
            attack_mask=attack_mask,
            state_min=state_min,
            state_max=state_max,
        )
        attacked_q = self._evaluate_single_state(satellite.q_net, attacked_state, valid_action_count, satellite.device)
        metadata["attack_reason"] = f"{selected_attack_type}_attack"
        self._finalize_metadata(clean_state, attacked_state, metadata, clean_q, attacked_q, clean_action)
        return {
            "attacked_state": attacked_state,
            "metadata": metadata,
        }

    def get_stats(self):
        stats = dict(self._stats)
        attack_calls = max(stats["attack_calls"], 1)
        total_calls = max(stats["total_calls"], 1)
        stats["flip_rate"] = stats["action_flips"] / attack_calls
        stats["target_hit_rate"] = stats["target_hits"] / attack_calls
        stats["attack_rate"] = stats["attack_calls"] / total_calls
        stats["cache_hit_rate"] = stats["cache_hits"] / attack_calls
        stats["avg_clean_margin"] = stats["clean_margin_sum"] / attack_calls
        stats["avg_attacked_margin"] = stats["attacked_margin_sum"] / attack_calls
        stats["avg_policy_value_drop"] = stats["policy_value_drop_sum"] / attack_calls
        stats["avg_target_value_gap"] = stats["target_value_gap_sum"] / attack_calls
        stats["avg_perturbation_l1"] = stats["perturbation_l1_sum"] / attack_calls
        stats["avg_perturbation_l2"] = stats["perturbation_l2_sum"] / attack_calls
        stats["avg_perturbation_linf"] = stats["perturbation_linf_sum"] / attack_calls
        return stats

    def _store_clean_record(self, clean_state, attack_type, reason):
        metadata = self._base_metadata(attack_type, clean_action=None, clean_margin=0.0)
        metadata["attack_reason"] = str(reason)
        self._finalize_metadata(clean_state, clean_state, metadata, None, None, clean_action=None)
        self.last_attack_metadata = metadata
        self.last_attack_record = {
            "clean_state": clean_state.copy(),
            "attacked_state": clean_state.copy(),
            "metadata": metadata,
        }
        return clean_state.copy()

    def _base_metadata(self, attack_type, clean_action, clean_margin):
        return {
            "attack_type": str(attack_type),
            "attack_applied": False,
            "clean_action": None if clean_action is None else int(clean_action),
            "attacked_action": None if clean_action is None else int(clean_action),
            "target_action": None,
            "action_flipped": False,
            "target_hit": False,
            "clean_margin": float(clean_margin),
            "attacked_margin": float(clean_margin),
            "policy_value_drop": 0.0,
            "target_value_gap": 0.0,
            "perturbation_l1": 0.0,
            "perturbation_l2": 0.0,
            "perturbation_linf": 0.0,
            "attack_reason": "not_attempted",
        }

    def _finalize_metadata(
        self,
        clean_state,
        attacked_state,
        metadata,
        clean_q,
        attacked_q,
        clean_action,
        target_action=None,
    ):
        clean_state = np.asarray(clean_state, dtype=np.float32)
        attacked_state = np.asarray(attacked_state, dtype=np.float32)
        delta = attacked_state - clean_state
        metadata["perturbation_l1"] = float(np.linalg.norm(delta, ord=1))
        metadata["perturbation_l2"] = float(np.linalg.norm(delta, ord=2))
        metadata["perturbation_linf"] = float(np.max(np.abs(delta))) if delta.size else 0.0
        metadata["attack_applied"] = bool(np.any(np.abs(delta) > 1e-8))

        if clean_q is None or attacked_q is None:
            return

        attacked_action = int(np.argmax(attacked_q)) if len(attacked_q) > 0 else clean_action
        metadata["clean_action"] = None if clean_action is None else int(clean_action)
        metadata["attacked_action"] = int(attacked_action)
        metadata["target_action"] = None if target_action is None else int(target_action)
        metadata["action_flipped"] = (
            clean_action is not None and int(attacked_action) != int(clean_action)
        )
        metadata["target_hit"] = (
            target_action is not None and int(attacked_action) == int(target_action)
        )
        metadata["clean_margin"] = self._winner_margin(clean_q)
        metadata["attacked_margin"] = self._winner_margin(attacked_q)
        metadata["policy_value_drop"] = (
            float(clean_q[int(clean_action)] - clean_q[int(attacked_action)])
            if clean_action is not None
            else 0.0
        )
        metadata["target_value_gap"] = (
            float(clean_q[int(clean_action)] - clean_q[int(target_action)])
            if clean_action is not None and target_action is not None
            else 0.0
        )

    def _update_stats(self, metadata):
        self._stats["clean_margin_sum"] += float(metadata["clean_margin"])
        self._stats["attacked_margin_sum"] += float(metadata["attacked_margin"])
        self._stats["policy_value_drop_sum"] += float(metadata.get("policy_value_drop", 0.0))
        self._stats["target_value_gap_sum"] += float(metadata.get("target_value_gap", 0.0))
        self._stats["perturbation_l1_sum"] += float(metadata.get("perturbation_l1", 0.0))
        self._stats["perturbation_l2_sum"] += float(metadata.get("perturbation_l2", 0.0))
        self._stats["perturbation_linf_sum"] += float(metadata.get("perturbation_linf", 0.0))
        if metadata["action_flipped"]:
            self._stats["action_flips"] += 1
        else:
            self._stats["no_flip"] += 1
        if metadata["target_hit"]:
            self._stats["target_hits"] += 1

    def _refresh_cache(self, current_time):
        rounded_time = round(current_time, 6)
        if self._cache_time != rounded_time:
            self._cache = {}
            self._cache_time = rounded_time

    def _select_attack_type(self):
        attack_type = self._normalize_attack_type(self.profile.get("attack_type", "pgd"))
        if attack_type != "mixed":
            return attack_type
        candidates = self._normalize_mixed_attack_types(self.profile.get("mixed_attack_types", []))
        return random.choice(candidates)

    def _select_target_candidates(self, clean_q, clean_action):
        if len(clean_q) <= 1:
            return []

        ascending = [int(index) for index in np.argsort(clean_q).tolist() if int(index) != int(clean_action)]
        descending = [int(index) for index in np.argsort(clean_q)[::-1].tolist() if int(index) != int(clean_action)]

        candidates = []
        if descending:
            candidates.append(descending[0])
        if ascending:
            worst_action = ascending[0]
            if worst_action not in candidates:
                candidates.append(worst_action)
        for index in descending[1:]:
            if index not in candidates:
                candidates.append(index)
        for index in ascending:
            if index not in candidates:
                candidates.append(index)

        top_k_targets = int(self.profile.get("top_k_targets", len(candidates)))
        if top_k_targets <= 0:
            return []
        return candidates[:top_k_targets]

    def _search_best_candidate(
        self,
        attack_type,
        q_net,
        clean_state,
        clean_q,
        clean_action,
        target_candidates,
        attack_mask,
        state_min,
        state_max,
        valid_action_count,
        device,
    ):
        best_candidate = None
        for target_action in target_candidates:
            candidate = self._run_targeted_attack(
                attack_type=attack_type,
                q_net=q_net,
                clean_state=clean_state,
                clean_q=clean_q,
                clean_action=clean_action,
                target_action=target_action,
                attack_mask=attack_mask,
                state_min=state_min,
                state_max=state_max,
                valid_action_count=valid_action_count,
                device=device,
            )
            if candidate is None:
                continue
            if best_candidate is None or candidate["rank"] > best_candidate["rank"]:
                best_candidate = candidate
        return best_candidate

    def _run_targeted_attack(
        self,
        attack_type,
        q_net,
        clean_state,
        clean_q,
        clean_action,
        target_action,
        attack_mask,
        state_min,
        state_max,
        valid_action_count,
        device,
    ):
        epsilon = float(self.profile["epsilon"])
        if epsilon <= 0:
            return None

        if attack_type == "fgsm":
            step_size = epsilon
            total_steps = 1
            total_restarts = 1
            random_start = False
        else:
            step_size = float(self.profile["step_size"])
            total_steps = int(self.profile["pgd_steps"])
            total_restarts = 1 + int(self.profile["random_restarts"])
            random_start = bool(self.profile["random_start"])

        if step_size <= 0 or total_steps <= 0:
            return None

        clean_tensor = torch.as_tensor(clean_state, dtype=torch.float32, device=device)
        mask_tensor = torch.as_tensor(attack_mask.astype(np.float32), dtype=torch.float32, device=device)
        state_min_tensor = torch.as_tensor(state_min, dtype=torch.float32, device=device)
        state_max_tensor = torch.as_tensor(state_max, dtype=torch.float32, device=device)
        local_lower = torch.maximum(clean_tensor - epsilon, state_min_tensor)
        local_upper = torch.minimum(clean_tensor + epsilon, state_max_tensor)

        best_candidate = None
        for _ in range(total_restarts):
            if random_start:
                noise = torch.empty_like(clean_tensor).uniform_(-epsilon, epsilon) * mask_tensor
                adv_state = clean_tensor + noise
                adv_state = torch.maximum(torch.minimum(adv_state, local_upper), local_lower)
            else:
                adv_state = clean_tensor.clone()
            adv_state = torch.where(mask_tensor > 0, adv_state, clean_tensor)

            for _step in range(total_steps):
                adv_state = adv_state.clone().detach().requires_grad_(True)
                q_values = q_net(adv_state.unsqueeze(0))[0, :valid_action_count]
                objective = self._target_objective(q_values, target_action)
                gradient = torch.autograd.grad(objective, adv_state, retain_graph=False, create_graph=False)[0]
                adv_state = adv_state.detach() + step_size * torch.sign(gradient) * mask_tensor
                adv_state = torch.maximum(torch.minimum(adv_state, local_upper), local_lower)
                adv_state = torch.where(mask_tensor > 0, adv_state, clean_tensor)
                if bool(self.profile.get("stop_on_flip", False)):
                    attacked_q = self._evaluate_single_state(
                        q_net,
                        adv_state.detach().cpu().numpy(),
                        valid_action_count,
                        device,
                    )
                    if int(np.argmax(attacked_q)) != int(clean_action):
                        break

            attacked_state = adv_state.detach().cpu().numpy().astype(np.float32, copy=False)
            attacked_q = self._evaluate_single_state(q_net, attacked_state, valid_action_count, device)
            attacked_action = int(np.argmax(attacked_q))
            candidate = {
                "state": attacked_state,
                "attacked_q": attacked_q,
                "attacked_action": attacked_action,
                "target_action": int(target_action),
                "policy_value_drop": float(clean_q[int(clean_action)] - clean_q[int(attacked_action)]),
                "target_value_gap": float(clean_q[int(clean_action)] - clean_q[int(target_action)]),
                "rank": self._candidate_rank(
                    clean_q=clean_q,
                    attacked_q=attacked_q,
                    clean_action=clean_action,
                    target_action=target_action,
                ),
            }
            if best_candidate is None or candidate["rank"] > best_candidate["rank"]:
                best_candidate = candidate

        return best_candidate

    def _build_non_gradient_attack_state(
        self,
        attack_type,
        clean_state,
        attack_mask,
        state_min,
        state_max,
    ):
        clean_state = np.asarray(clean_state, dtype=np.float32)
        attacked_state = clean_state.copy()
        attackable_indices = np.flatnonzero(attack_mask)
        if attackable_indices.size == 0:
            return attacked_state

        epsilon = float(self.profile.get("epsilon", 0.0))
        if attack_type == "gaussian":
            sigma = float(self.profile.get("gaussian_sigma", epsilon / 2.0))
            feature_scale = self._build_attack_feature_scale(attack_mask, state_min, state_max)
            noise = np.random.normal(loc=0.0, scale=sigma, size=clean_state.shape).astype(np.float32)
            noise *= feature_scale
            if epsilon > 0:
                clip_bound = np.maximum(epsilon * feature_scale, epsilon * attack_mask.astype(np.float32))
                noise = np.clip(noise, -clip_bound, clip_bound)
            attacked_state = clean_state + noise
        elif attack_type == "dropout":
            dropout_ratio = float(self.profile.get("dropout_ratio", 0.0))
            dropout_count = max(1, int(round(attackable_indices.size * dropout_ratio)))
            dropout_indices = np.random.choice(
                attackable_indices,
                size=min(dropout_count, attackable_indices.size),
                replace=False,
            )
            attacked_state[dropout_indices] = 0.0
        else:
            return clean_state.copy()

        attacked_state = np.maximum(np.minimum(attacked_state, state_max), state_min)
        return attacked_state.astype(np.float32, copy=False)

    def _build_attack_feature_scale(self, attack_mask, state_min, state_max):
        attack_mask = attack_mask.astype(np.float32)
        feature_range = np.asarray(state_max, dtype=np.float32) - np.asarray(state_min, dtype=np.float32)
        feature_range = np.where(np.isfinite(feature_range), feature_range, 1.0).astype(np.float32)
        feature_range = np.maximum(feature_range, 1.0)
        return feature_range * attack_mask

    def _evaluate_single_state(self, q_net, state, valid_action_count, device):
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            q_values = q_net(state_tensor)[0, :valid_action_count]
        return q_values.detach().cpu().numpy()

    def _target_objective(self, q_values, target_action):
        if q_values.numel() <= 1:
            return q_values[0]
        all_indices = torch.arange(q_values.shape[0], device=q_values.device)
        other_indices = all_indices[all_indices != int(target_action)]
        if other_indices.numel() == 0:
            return q_values[int(target_action)]
        return q_values[int(target_action)] - torch.max(q_values[other_indices])

    def _candidate_rank(self, clean_q, attacked_q, clean_action, target_action):
        attacked_action = int(np.argmax(attacked_q))
        policy_value_drop = float(clean_q[int(clean_action)] - clean_q[int(attacked_action)])
        target_value_gap = float(clean_q[int(clean_action)] - clean_q[int(target_action)])
        target_margin = self._target_margin(attacked_q, target_action)
        attacked_action_value = float(attacked_q[int(attacked_action)])
        return (
            float(policy_value_drop),
            int(attacked_action == int(target_action)),
            float(target_value_gap),
            int(attacked_action != int(clean_action)),
            float(target_margin),
            -attacked_action_value,
        )

    def _target_margin(self, q_values, target_action):
        if len(q_values) <= 1:
            return float(q_values[0])
        other_values = np.delete(q_values, int(target_action))
        if other_values.size == 0:
            return float(q_values[int(target_action)])
        return float(q_values[int(target_action)] - np.max(other_values))

    def _winner_margin(self, q_values):
        if q_values is None:
            return 0.0
        if len(q_values) <= 1:
            return float(q_values[0]) if len(q_values) == 1 else 0.0
        sorted_q = np.sort(q_values)
        return float(sorted_q[-1] - sorted_q[-2])

    def _build_attack_space(self, mode, state_dim):
        cache_key = (mode, int(state_dim))
        if cache_key in self._attack_space_cache:
            return self._attack_space_cache[cache_key]

        attack_mask = np.zeros(state_dim, dtype=bool)
        state_min = np.full(state_dim, -np.inf, dtype=np.float32)
        state_max = np.full(state_dim, np.inf, dtype=np.float32)

        if "New" in mode and state_dim >= 65:
            self._configure_new_mode_space(attack_mask, state_min, state_max)
        elif state_dim >= 33:
            self._configure_standard_mode_space(attack_mask, state_min, state_max)

        self._attack_space_cache[cache_key] = (attack_mask, state_min, state_max)
        return self._attack_space_cache[cache_key]

    def _mark_range(self, attack_mask, state_min, state_max, index, lower, upper, attackable):
        state_min[index] = lower
        state_max[index] = upper
        attack_mask[index] = attackable

    def _configure_standard_mode_space(self, attack_mask, state_min, state_max):
        for slot in range(4):
            base = slot * 6
            self._mark_range(attack_mask, state_min, state_max, base + 0, 0.0, 1.0, False)
            self._mark_range(attack_mask, state_min, state_max, base + 1, 0.0, 1.0, True)
            self._mark_range(attack_mask, state_min, state_max, base + 2, 0.0, 2.0, True)
            self._mark_range(attack_mask, state_min, state_max, base + 3, 0.0, 1.0, True)
            self._mark_range(attack_mask, state_min, state_max, base + 4, 0.0, 1.0, True)
            self._mark_range(attack_mask, state_min, state_max, base + 5, 0.0, 2.0, False)

        self._mark_range(attack_mask, state_min, state_max, 24, 0.0, 1.0, False)
        self._mark_range(attack_mask, state_min, state_max, 25, 0.0, 1.0, True)
        self._mark_range(attack_mask, state_min, state_max, 26, 0.0, 2.0, True)

        self._mark_range(attack_mask, state_min, state_max, 27, 0.0, 1.0, False)
        self._mark_range(attack_mask, state_min, state_max, 28, 0.0, 2.0, True)
        self._mark_range(attack_mask, state_min, state_max, 29, 0.0, 10.0, True)
        self._mark_range(attack_mask, state_min, state_max, 30, 0.0, 2.0, True)

        self._mark_range(attack_mask, state_min, state_max, 31, 0.0, 2.0, False)
        self._mark_range(attack_mask, state_min, state_max, 32, 0.0, 1.0, False)

    def _configure_new_mode_space(self, attack_mask, state_min, state_max):
        for slot in range(4):
            base = slot * 14
            for group_offset in (0, 4, 8):
                self._mark_range(attack_mask, state_min, state_max, base + group_offset + 0, 0.0, 1.0, False)
                self._mark_range(attack_mask, state_min, state_max, base + group_offset + 1, 0.0, 1.0, True)
                self._mark_range(attack_mask, state_min, state_max, base + group_offset + 2, 0.0, 2.0, True)
                self._mark_range(attack_mask, state_min, state_max, base + group_offset + 3, 0.0, 1.0, True)
            self._mark_range(attack_mask, state_min, state_max, base + 12, 0.0, 1.0, True)
            self._mark_range(attack_mask, state_min, state_max, base + 13, 0.0, 2.0, False)

        self._mark_range(attack_mask, state_min, state_max, 56, 0.0, 1.0, False)
        self._mark_range(attack_mask, state_min, state_max, 57, 0.0, 1.0, True)
        self._mark_range(attack_mask, state_min, state_max, 58, 0.0, 2.0, True)

        self._mark_range(attack_mask, state_min, state_max, 59, 0.0, 1.0, False)
        self._mark_range(attack_mask, state_min, state_max, 60, 0.0, 2.0, True)
        self._mark_range(attack_mask, state_min, state_max, 61, 0.0, 10.0, True)
        self._mark_range(attack_mask, state_min, state_max, 62, 0.0, 2.0, True)

        self._mark_range(attack_mask, state_min, state_max, 63, 0.0, 2.0, False)
        self._mark_range(attack_mask, state_min, state_max, 64, 0.0, 1.0, False)


def _build_state_observation_wrapper(base_class):
    class StateObservationWrappedSatellite(base_class):
        _state_observation_attack_wrapper = True

        def get_current_state(self, destination, hops, is_computed, mission_state):
            clean_state = super().get_current_state(destination, hops, is_computed, mission_state)
            if _ATTACK_ENGINE is None or not _ATTACK_ENGINE.enabled:
                self.last_state_observation_attack_record = {
                    "clean_state": np.asarray(clean_state).copy(),
                    "attacked_state": np.asarray(clean_state).copy(),
                    "metadata": {
                        "attack_type": "clean",
                        "attack_applied": False,
                        "attack_reason": "engine_disabled",
                    },
                }
                return clean_state
            observed_state = _ATTACK_ENGINE.maybe_attack(self, clean_state)
            self.last_state_observation_attack_record = _ATTACK_ENGINE.get_last_attack_record()
            return observed_state

    StateObservationWrappedSatellite.__name__ = base_class.__name__
    StateObservationWrappedSatellite.__qualname__ = base_class.__qualname__
    return StateObservationWrappedSatellite


def resolve_state_observation_attack_profile(config_or_level):
    return StateObservationAttackEngine.resolve_profile(config_or_level)


def install_state_observation_attack(config_or_level):
    global _ATTACK_ENGINE

    _ATTACK_ENGINE = StateObservationAttackEngine(config_or_level)
    current_class = SNC.Satellite_with_Computing
    if not getattr(current_class, "_state_observation_attack_wrapper", False):
        SNC.Satellite_with_Computing = _build_state_observation_wrapper(current_class)
    return dict(_ATTACK_ENGINE.profile)


def get_state_observation_attack_stats():
    if _ATTACK_ENGINE is None:
        return None
    return _ATTACK_ENGINE.get_stats()
