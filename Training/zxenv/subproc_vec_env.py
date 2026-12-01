# subproc_vec_env.py
import multiprocessing as mp
import pickle
import numpy as np

# Optional: robust pickling of closures
class CloudpickleWrapper:
    def __init__(self, fn):
        self.fn = fn
    def __getstate__(self):
        import cloudpickle
        return cloudpickle.dumps(self.fn)
    def __setstate__(self, state):
        import pickle
        self.fn = pickle.loads(state)
    def __call__(self):
        return self.fn()

def _send_payload(conn, payload):
    """Serialize results as bytes to avoid torch FD-passing ancdata failures."""
    conn.send_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))


def _recv_payload(conn):
    return pickle.loads(conn.recv_bytes())


def _worker(remote, parent_remote, env_fn_wrapper):
    parent_remote.close()
    env = env_fn_wrapper()
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                data,mask = env.reset()  # (Data, mask)
                _send_payload(remote, (data, mask,0,0,{}))  # unify return signature
            elif cmd == "step":
                action = int(data)
                action_name = env.decode_action(action)["action_name"]
                data_, mask_, r, d, info = env.step(action)
                info["action_name"] = action_name
                # unify semantics: always return next obs, and if done happened, immediately reset
                if d:
                    # do a reset after done
                    data2, mask2 = env.reset()
                    # send a single tuple including info
                    _send_payload(remote, (data2, mask2, float(r), True, info))
                else:
                    # send a single tuple including info
                    _send_payload(remote, (data_, mask_, float(r), False, info))
            elif cmd == "close":
                remote.close()
                break
            elif cmd == "set_hard_ratio":
                ratio = float(data)
                if hasattr(env, "resetter") and hasattr(env.resetter, "set_hard_ratio"):
                    env.resetter.set_hard_ratio(ratio)
                _send_payload(remote, True)
            elif cmd == "get_hard_ratio":
                ratio = 0.0
                if hasattr(env, "resetter") and hasattr(env.resetter, "get_hard_ratio"):
                    ratio = float(env.resetter.get_hard_ratio())
                _send_payload(remote, float(ratio))
            elif cmd == "set_source_weights":
                weights = data if isinstance(data, dict) else {}
                if hasattr(env, "resetter") and hasattr(env.resetter, "set_source_weights"):
                    env.resetter.set_source_weights(weights)
                _send_payload(remote, True)
            elif cmd == "get_source_weights":
                weights = {}
                if hasattr(env, "resetter") and hasattr(env.resetter, "get_source_weights"):
                    weights = dict(env.resetter.get_source_weights())
                _send_payload(remote, weights)
            elif cmd == "get_source_sample_counts":
                counts = {}
                if hasattr(env, "resetter") and hasattr(env.resetter, "get_source_sample_counts"):
                    counts = dict(env.resetter.get_source_sample_counts())
                _send_payload(remote, counts)
            else:
                raise RuntimeError(f"Unknown cmd: {cmd}")
    except KeyboardInterrupt:
        pass

class SubprocVecEnv:
    def __init__(self, env_fns, start_method="spawn"):
        self.n = len(env_fns)
        ctx = mp.get_context(start_method)
        self.parent_conns, self.child_conns = zip(*[ctx.Pipe() for _ in range(self.n)])
        self.ps = []
        for c, p, fn in zip(self.child_conns, self.parent_conns, env_fns):
            proc = ctx.Process(target=_worker, args=(c, p, CloudpickleWrapper(fn)))
            proc.daemon = True
            proc.start()
            c.close()  # child end closed in parent
            self.ps.append(proc)
        self._ep_ret = np.zeros(self.n, dtype=np.float32)
        self._ep_len = np.zeros(self.n, dtype=np.int32)

    def reset(self):
        for pr in self.parent_conns:
            pr.send(("reset", None))
        results = [_recv_payload(pr) for pr in self.parent_conns]
        # list of tuples: (Data, mask)
        datas = [data for (data,_, _, _, _) in results] # shape (n,)
        masks = [mask for (_,mask, _, _, _) in results] # shape (n,)
        return datas, masks

    def step(self, actions):
        # actions: iterable length n
        for pr, a in zip(self.parent_conns, actions):
            pr.send(("step", int(a)))
        results = [_recv_payload(pr) for pr in self.parent_conns] #[(Data, mask, r, d, info)]
        datas = [data for (data,_, _, _, _) in results] # shape (n,)
        masks = [mask for (_,mask, _, _, _) in results] # shape (n, mask)
        rewards = np.array([r for (_,_, r, _, _) in results], dtype=np.float32) # shape (n,)
        dones   = np.array([d for (_,_, _, d, _) in results], dtype=np.bool_) # shape (n,)
        infos = [info for (_, _, _, _, info) in results]
        return datas, masks, rewards, dones, infos

    def close(self):
        for pr in self.parent_conns:
            pr.send(("close", None))
        for p in self.ps:
            p.join(timeout=1)

    def set_hard_ratio(self, ratio: float):
        ratio = float(ratio)
        for pr in self.parent_conns:
            pr.send(("set_hard_ratio", ratio))
        return [_recv_payload(pr) for pr in self.parent_conns]

    def get_hard_ratio(self):
        for pr in self.parent_conns:
            pr.send(("get_hard_ratio", None))
        return [float(_recv_payload(pr)) for pr in self.parent_conns]

    def set_source_weights(self, weights: dict):
        payload = dict(weights) if isinstance(weights, dict) else {}
        for pr in self.parent_conns:
            pr.send(("set_source_weights", payload))
        return [_recv_payload(pr) for pr in self.parent_conns]

    def get_source_weights(self):
        for pr in self.parent_conns:
            pr.send(("get_source_weights", None))
        items = [_recv_payload(pr) for pr in self.parent_conns]
        if not items:
            return {}
        return dict(items[0]) if isinstance(items[0], dict) else {}

    def get_source_sample_counts(self):
        for pr in self.parent_conns:
            pr.send(("get_source_sample_counts", None))
        all_counts = [_recv_payload(pr) for pr in self.parent_conns]
        merged = {}
        for d in all_counts:
            if not isinstance(d, dict):
                continue
            for k, v in d.items():
                merged[k] = int(merged.get(k, 0)) + int(v)
        return merged


class SerialVecEnv:
    """VecEnv-compatible fallback for tiny CPU smoke tests.

    Production PPO runs should prefer `SubprocVecEnv`, but this class keeps the
    same public methods without requiring `cloudpickle` or multiprocessing.
    """

    def __init__(self, env_fns):
        self.envs = [fn() for fn in env_fns]
        self.n = len(self.envs)
        self._ep_ret = np.zeros(self.n, dtype=np.float32)
        self._ep_len = np.zeros(self.n, dtype=np.int32)

    def reset(self):
        results = [env.reset() for env in self.envs]
        datas = [data for (data, _) in results]
        masks = [mask for (_, mask) in results]
        return datas, masks

    def step(self, actions):
        results = []
        for env, action in zip(self.envs, actions):
            data, mask, reward, done, info = env.step(int(action))
            if done:
                data, mask = env.reset()
                results.append((data, mask, float(reward), True, info))
            else:
                results.append((data, mask, float(reward), False, info))

        datas = [data for (data, _, _, _, _) in results]
        masks = [mask for (_, mask, _, _, _) in results]
        rewards = np.array([r for (_, _, r, _, _) in results], dtype=np.float32)
        dones = np.array([d for (_, _, _, d, _) in results], dtype=np.bool_)
        infos = [info for (_, _, _, _, info) in results]
        return datas, masks, rewards, dones, infos

    def close(self):
        return None

    def set_hard_ratio(self, ratio: float):
        ratio = float(ratio)
        out = []
        for env in self.envs:
            if hasattr(env, "resetter") and hasattr(env.resetter, "set_hard_ratio"):
                env.resetter.set_hard_ratio(ratio)
            out.append(True)
        return out

    def get_hard_ratio(self):
        out = []
        for env in self.envs:
            ratio = 0.0
            if hasattr(env, "resetter") and hasattr(env.resetter, "get_hard_ratio"):
                ratio = float(env.resetter.get_hard_ratio())
            out.append(float(ratio))
        return out

    def set_source_weights(self, weights: dict):
        payload = dict(weights) if isinstance(weights, dict) else {}
        out = []
        for env in self.envs:
            if hasattr(env, "resetter") and hasattr(env.resetter, "set_source_weights"):
                env.resetter.set_source_weights(payload)
            out.append(True)
        return out

    def get_source_weights(self):
        if not self.envs:
            return {}
        resetter = getattr(self.envs[0], "resetter", None)
        if resetter is not None and hasattr(resetter, "get_source_weights"):
            return dict(resetter.get_source_weights())
        return {}

    def get_source_sample_counts(self):
        merged = {}
        for env in self.envs:
            resetter = getattr(env, "resetter", None)
            if resetter is None or not hasattr(resetter, "get_source_sample_counts"):
                continue
            counts = resetter.get_source_sample_counts()
            if not isinstance(counts, dict):
                continue
            for k, v in counts.items():
                merged[k] = int(merged.get(k, 0)) + int(v)
        return merged
