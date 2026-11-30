"""L4b/L4c runtime probes (experiment 05): check, during a real verl run, that what executes is DAPO.

Installed in every Ray worker process (TaskRunner, actor workers, reward workers, rollout workers) by
  +ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=dapo_check.probes.install
and enabled only when DAPO_PROBE_DIR is set. Each probe calls the production function unchanged and
only observes its inputs and outputs; records go to $DAPO_PROBE_DIR/<kind>_<pid>.jsonl and
dapo_check.probe_report applies the pass criteria afterwards.

  reward     DAPORewardManager.run_single (reward loop): reward == score + Eq. 13 of the valid length
  advantage  trainer_utils.compute_advantage: per training group, accuracies are not all equal
             (Eq. 11 reached the batch) and advantages == oracle.group_advantages of the rewards
  loss       POLICY_LOSS_REGISTRY["vanilla"]: pg_loss == -(oracle Eq. 8 terms of this micro-batch)
             / batch_num_tokens * dp_size, plus the token counts for the global-normaliser check;
             the first micro-batches of the first steps are saved for an offline replay (L4c)
"""
import functools
import json
import os
import sys
import threading

PROBE_DIR = os.environ.get("DAPO_PROBE_DIR")
_lock = threading.Lock()
_counts = {"loss": 0}


def _write(kind, rec):
    rec["pid"] = os.getpid()
    with _lock, open(os.path.join(PROBE_DIR, f"{kind}_{os.getpid()}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


# ------------------------------------------------------------------ reward
def _probe_reward():
    from verl.experimental.reward_loop.reward_manager import dapo as mod

    from . import oracle
    cls = mod.DAPORewardManager
    orig = cls.run_single
    if getattr(orig, "_dapo_probe", False):
        return

    @functools.wraps(orig)
    async def run_single(self, data):
        out = await orig(self, data)
        try:
            item = data[-1:][0]
            resp_len = item.batch["responses"].shape[-1]
            valid = int(item.batch["attention_mask"][-resp_len:].sum())
            extra = out["reward_extra_info"]
            cfg = self.overlong_buffer_cfg
            rec = {"valid_len": valid, "max_resp_len": self.max_resp_len, "score": float(extra.get("score", float("nan"))),
                   "acc": bool(extra.get("acc", False)), "reward": float(out["reward_score"]),
                   "acc_strict": extra.get("acc_strict"), "acc_lenient": extra.get("acc_lenient"),
                   "overlong_cfg": None if cfg is None else {"enable": bool(cfg.enable), "len": int(cfg.len),
                                                             "factor": float(cfg.penalty_factor)}}
            pen = 0.0
            if cfg is not None and cfg.enable:
                pen = oracle.overlong_penalty(valid, self.max_resp_len, int(cfg.len), float(cfg.penalty_factor))
            rec["expected"] = rec["score"] + pen
            _write("reward", rec)
        except Exception as e:  # a probe must never break training
            _write("reward", {"probe_error": repr(e)})
        return out

    run_single._dapo_probe = True
    cls.run_single = run_single


# ------------------------------------------------------------------ advantage + dynamic sampling
def _probe_advantage():
    import sys

    from verl.trainer.ppo import trainer_utils

    from . import oracle
    orig = trainer_utils.compute_advantage
    if getattr(orig, "_dapo_probe", False):
        return

    @functools.wraps(orig)
    def compute_advantage(data, *args, **kwargs):
        out = orig(data, *args, **kwargs)
        try:
            uid = list(out.non_tensor_batch["uid"])
            mask = out.batch["response_mask"]
            scores = out.batch["token_level_rewards"].sum(-1).double().tolist()
            first = mask.float().argmax(-1)
            adv = out.batch["advantages"][range(len(uid)), first].double().tolist()
            acc = out.non_tensor_batch.get("acc")
            acc_source = "acc"
            if acc is None:
                # v1 trainer passes only uid/rm_scores here. With DAPO rewards (+1/-1 plus an overlong
                # penalty in [-factor, 0], factor <= 1) a response is correct iff its reward >= 0.
                acc = [s >= -1e-9 for s in scores]
                acc_source = "reward>=0"
            groups = {}
            for i, u in enumerate(uid):
                groups.setdefault(u, []).append(i)
            worst, uniform_acc, sizes = 0.0, 0, []
            for idx in groups.values():
                sizes.append(len(idx))
                if len(idx) > 1:
                    want = oracle.group_advantages([scores[i] for i in idx])
                    worst = max(worst, max(abs(adv[i] - w) / max(1.0, abs(w)) for i, w in zip(idx, want)))
                if acc is not None and len({bool(acc[i]) for i in idx}) == 1:
                    uniform_acc += 1
            _write("advantage", {"n": len(uid), "groups": len(groups), "group_sizes": sorted(set(sizes)),
                                 "max_rel_err": worst, "groups_with_uniform_acc": uniform_acc,
                                 "acc_source": acc_source,
                                 "acc_mean": float(sum(bool(a) for a in acc) / len(acc)),
                                 "score_mean": sum(scores) / len(scores)})
        except Exception as e:
            _write("advantage", {"probe_error": repr(e)})
        return out

    compute_advantage._dapo_probe = True
    trainer_utils.compute_advantage = compute_advantage
    v1u = sys.modules.get("verl.trainer.ppo.v1.utils")
    if v1u is None:
        import verl.trainer.ppo.v1.utils as v1u
    if hasattr(v1u, "compute_advantage"):
        v1u.compute_advantage = compute_advantage


# ------------------------------------------------------------------ policy loss
def expected_loss(term_rows, mode, gbi):
    """verl's loss for one micro-batch, given each sequence's per-token surrogate terms, and the scale of
    its summands (a float32 sum of many O(1) terms that nearly cancel has an absolute error ~ eps32 * sum|t|,
    so the relative error of a near-zero loss is meaningless; errors are judged against this scale).
      token-mean            -sum_all t / batch_num_tokens * dp_size          (DAPO, D2)
      seq-mean-token-mean   -sum_seq mean_t t / global_batch_size * dp_size  (GRPO / miles default)
    """
    dp = gbi["dp_size"]
    if mode == "token-mean":
        flat = [t for row in term_rows for t in row]
        n = gbi["batch_num_tokens"]
        return -sum(flat) / n * dp, sum(abs(t) for t in flat) / n * dp
    if mode == "seq-mean-token-mean":
        rows = [r for r in term_rows if r]
        g = gbi["global_batch_size"]
        return (-sum(sum(r) / len(r) for r in rows) / g * dp,
                sum(sum(abs(t) for t in r) / len(r) for r in rows) / g * dp)
    raise ValueError(f"probe has no expectation for loss_agg_mode {mode!r}")


def _probe_loss():
    import torch
    from verl.trainer.ppo import core_algos

    from . import oracle
    orig = core_algos.POLICY_LOSS_REGISTRY["vanilla"]
    if getattr(orig, "_dapo_probe", False):
        return
    n_dump = int(os.environ.get("DAPO_PROBE_DUMPS", "4"))

    @functools.wraps(orig)
    def vanilla(old_log_prob, log_prob, advantages, response_mask, loss_agg_mode="token-mean", config=None,
                rollout_is_weights=None, **kw):
        pg_loss, metrics = orig(old_log_prob=old_log_prob, log_prob=log_prob, advantages=advantages,
                                response_mask=response_mask, loss_agg_mode=loss_agg_mode, config=config,
                                rollout_is_weights=rollout_is_weights, **kw)
        try:
            with torch.no_grad():
                gbi = dict(config.global_batch_info)
                m = response_mask.bool()
                lp, olp, adv = log_prob.detach()[m].double().tolist(), old_log_prob[m].double().tolist(), \
                    advantages[m].double().tolist()
                rows = [(log_prob.detach()[i][m[i]].double().tolist(), old_log_prob[i][m[i]].double().tolist(),
                         advantages[i][m[i]].double().tolist()) for i in range(m.shape[0])]
                lo = config.clip_ratio_low if config.clip_ratio_low is not None else config.clip_ratio
                hi = config.clip_ratio_high if config.clip_ratio_high is not None else config.clip_ratio
                cc = config.get("clip_ratio_c", 3.0)
                term_rows = [[oracle.token_objective(a, b, c, lo, hi, cc)[0] for a, b, c in zip(*r)] for r in rows]
                want, scale = expected_loss(term_rows, loss_agg_mode, gbi)
                got = float(pg_loss.detach())
                kl = [b - a for a, b in zip(lp, olp)]
                rank = int(os.environ.get("RANK", "-1"))
                k = _counts["loss"]
                _counts["loss"] += 1
                _write("loss", {"call": k, "rank": rank, "local_tokens": len(lp), "batch_num_tokens": gbi["batch_num_tokens"],
                                "dp_size": gbi["dp_size"], "loss_agg_mode": loss_agg_mode, "eps": [lo, hi, cc],
                                "pg_loss": got, "oracle": want, "abs_err": abs(got - want),
                                "rel_err": abs(got - want) / max(abs(want), 1e-12), "scale": scale,
                                "scaled_err": abs(got - want) / max(scale, 1e-30),
                                "ppo_kl": sum(kl) / max(len(kl), 1), "max_abs_log_ratio": max((abs(x) for x in kl), default=0.0),
                                "pg_clipfrac": metrics.get("actor/pg_clipfrac")})
                if k < n_dump and rank in (0, -1):
                    torch.save({"old_log_prob": old_log_prob.cpu(), "log_prob": log_prob.detach().cpu(),
                                "advantages": advantages.cpu(), "response_mask": response_mask.cpu(),
                                "global_batch_info": gbi, "eps": [lo, hi, cc], "loss_agg_mode": loss_agg_mode,
                                "pg_loss": got},
                               os.path.join(PROBE_DIR, f"loss_dump_{os.getpid()}_{k}.pt"))
        except Exception as e:
            _write("loss", {"probe_error": repr(e)})
        return pg_loss, metrics

    vanilla._dapo_probe = True
    core_algos.POLICY_LOSS_REGISTRY["vanilla"] = vanilla


# Patch each target module right after it is first imported, never at hook time: the setup hook runs
# when a Ray worker starts, before Ray sets CUDA_VISIBLE_DEVICES for a GPU actor, and importing verl
# then runs torch.cuda.is_available() (verl/utils/device.py:61), which fixes the visible devices of the
# process. Every rank then saw GPU 0 (observed: NCCL "Multiple Ranks are using the same GPU").
_TARGETS = {
    "verl.experimental.reward_loop.reward_manager.dapo": _probe_reward,
    "verl.trainer.ppo.v1.utils": _probe_advantage,
    "verl.trainer.ppo.core_algos": _probe_loss,
}


def _apply(name):
    try:
        _TARGETS[name]()
        _write("install", {"probe": name, "ok": True})
    except Exception as e:
        _write("install", {"probe": name, "error": repr(e)})


class _PostImportLoader:
    def __init__(self, loader, name):
        self._loader, self._name = loader, name

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        _apply(self._name)

    def __getattr__(self, item):
        return getattr(self._loader, item)


class _PostImportFinder:
    def find_spec(self, name, path, target=None):
        if name not in _TARGETS:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None:
                spec.loader = _PostImportLoader(spec.loader, name)
                return spec
        return None


def install():
    """Ray worker_process_setup_hook (no-op without DAPO_PROBE_DIR). Imports nothing from verl/torch."""
    if not PROBE_DIR:
        return
    os.makedirs(PROBE_DIR, exist_ok=True)
    for name in _TARGETS:
        if name in sys.modules:  # already imported (not expected in a fresh worker)
            _apply(name)
    if not any(isinstance(f, _PostImportFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _PostImportFinder())
    _write("install", {"hook": True})
