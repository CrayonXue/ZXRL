import pytorch_lightning as pl
import torch


class AutoMixWeightsCallback(pl.Callback):
    def __init__(
        self,
        enabled: bool,
        every_n_steps: int,
        target_tag: str,
        up_threshold: float,
        down_threshold: float,
        transfer_step: float,
        target_weight_min: float,
        target_weight_max: float,
    ):
        super().__init__()
        self.enabled = bool(enabled)
        self.every_n_steps = max(1, int(every_n_steps))
        self.target_tag = str(target_tag)
        self.up_threshold = float(up_threshold)
        self.down_threshold = float(down_threshold)
        self.transfer_step = float(max(0.0, transfer_step))
        self.target_weight_min = float(target_weight_min)
        self.target_weight_max = float(target_weight_max)
        self._last_step = -1

    @staticmethod
    def _to_float(x):
        if x is None:
            return None
        if torch.is_tensor(x):
            if x.numel() == 0:
                return None
            return float(x.detach().float().mean().item())
        try:
            return float(x)
        except Exception:
            return None

    @staticmethod
    def _normalize(weights: dict[str, float]) -> dict[str, float]:
        vals = {k: max(0.0, float(v)) for k, v in weights.items()}
        s = float(sum(vals.values()))
        if s <= 0.0:
            n = max(1, len(vals))
            return {k: 1.0 / n for k in vals.keys()}
        return {k: float(v) / s for k, v in vals.items()}

    def _move_weight(self, weights: dict[str, float], delta: float, to_target: bool):
        if self.target_tag not in weights:
            return weights
        w = dict(weights)
        if to_target:
            donors = sorted([k for k in w.keys() if k != self.target_tag], key=lambda x: w[x], reverse=True)
            remain = float(delta)
            for d in donors:
                take = min(remain, max(0.0, w[d]))
                w[d] -= take
                w[self.target_tag] += take
                remain -= take
                if remain <= 1e-12:
                    break
        else:
            receivers = sorted([k for k in w.keys() if k != self.target_tag], key=lambda x: w[x])
            give = min(float(delta), max(0.0, w[self.target_tag]))
            w[self.target_tag] -= give
            if receivers:
                per = give / float(len(receivers))
                for r in receivers:
                    w[r] += per
        return self._normalize(w)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self.enabled:
            return
        if not hasattr(pl_module, "vec") or pl_module.vec is None:
            return

        step = int(trainer.global_step)
        if step <= 0 or step == self._last_step or (step % self.every_n_steps != 0):
            return
        self._last_step = step

        weights = pl_module.vec.get_source_weights()
        if not isinstance(weights, dict) or not weights:
            return
        weights = self._normalize(weights)
        if self.target_tag not in weights:
            return

        metric_key = f"rollout/source_success_rate_{self.target_tag}"
        target_sr = self._to_float(trainer.callback_metrics.get(metric_key))
        if target_sr is None:
            return

        cur_target_w = float(weights.get(self.target_tag, 0.0))
        next_weights = dict(weights)
        if target_sr >= self.up_threshold and cur_target_w < self.target_weight_max:
            delta = min(self.transfer_step, self.target_weight_max - cur_target_w)
            next_weights = self._move_weight(next_weights, delta=delta, to_target=True)
        elif target_sr <= self.down_threshold and cur_target_w > self.target_weight_min:
            delta = min(self.transfer_step, cur_target_w - self.target_weight_min)
            next_weights = self._move_weight(next_weights, delta=delta, to_target=False)

        if any(abs(float(next_weights.get(k, 0.0)) - float(weights.get(k, 0.0))) > 1e-12 for k in weights.keys()):
            pl_module.vec.set_source_weights(next_weights)
            if trainer.is_global_zero:
                print(
                    f"[AutoMix][step={step}] target={self.target_tag}, sr={target_sr:.4f}, "
                    f"weight {cur_target_w:.3f} -> {float(next_weights.get(self.target_tag, 0.0)):.3f}"
                )

        for tag, w in next_weights.items():
            pl_module.log(f"mix/weight_{tag}", float(w), prog_bar=False, on_step=True, logger=True)
