"""Evaluate optimizer ensembles using the current ZXRL environments.

External inputs only: --bank (a pickle list of PyZX circuits), --checkpoints
and --extractor-checkpoint. No bundled datasets, historical source tree,
compatibility loader, or extractor service is required. This is an adaptation
of the Large evaluation flow, not a bit-for-bit historical reproduction.
All candidates are recorded alongside per-input selections using the four
objectives from scripts/reproduce/paper_metrics.py in the source project.
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
from dataclasses import asdict
from pathlib import Path

SELECTION_SCHEMES = ('t_heavy_guard', 'cnot_heavy_guard', 'tc_guard', 'tcg_guard')


def candidate_score(counts, scheme):
    """Paper selector: raw reductions, penalties, then lexicographic ties."""
    t, c, g = (float(counts[key]['reduced']) for key in ('t', 'twoqubit', 'gates'))
    neg_c, neg_g = max(0.0, -c), max(0.0, -g)
    if scheme == 't_heavy_guard':
        return (t + .10*c + .02*g - .20*neg_c - .06*neg_g, t, c, g)
    if scheme == 'cnot_heavy_guard':
        return (c + .20*t + .05*g - 2.*neg_c - .45*neg_g, c, t, g)
    if scheme == 'tc_guard':
        return (t + c + .05*g - 3.*neg_c - .80*neg_g, t, c, g)
    if scheme == 'tcg_guard':
        return (t + c + .25*g - 3.*neg_c - 1.20*neg_g, t, c, g)
    raise ValueError(f'Unknown selection scheme: {scheme}')


def select_candidates(candidates, reference, schemes, method='learned'):
    """Select only equivalent successful candidates; never fall back to PyZX.

    Counts use basic gates throughout. Exact
score ties retain the first candidate in model/mode iteration order.
"""
    valid = [row for row in candidates if row[method]['extracted'] and row[method]['equivalent']]
    selected = {}
    for scheme in schemes:
        if not valid:
            selected[scheme] = None
            continue
        picked = max(valid, key=lambda row: candidate_score(row[method]['counts'], scheme))
        selected[scheme] = dict(
            candidate_index=picked['candidate_index'], model=picked['model'], mode=picked['mode'],
            method=method, score=list(candidate_score(picked[method]['counts'], scheme)),
            result=picked[method],
            # Positive values mean fewer output gates than the PyZX reference.
            gap_vs_pyzx={metric: reference[metric] - picked[method]['counts'][metric]['final']
                         for metric in ('t', 'twoqubit', 'gates')})
    return selected


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, nargs='+', required=True)
    parser.add_argument('--extractor-checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Output JSON file.')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--selection-schemes', nargs='+', choices=SELECTION_SCHEMES,
                        default=list(SELECTION_SCHEMES))
    parser.add_argument('--selection-method', choices=['learned', 'classical'], default='learned')
    parser.add_argument('--modes', nargs='+', default=['greedy', '1.2', '1.8', '2.8'],
                        help='greedy or positive sampling temperatures.')
    parser.add_argument('--env-max-steps', type=int, default=160)
    parser.add_argument('--valid-stop-step', type=int, default=128)
    parser.add_argument('--extractor-max-steps', type=int, default=300)
    parser.add_argument('--max-graph-nodes', type=int, default=6000)
    parser.add_argument('--max-graph-edges', type=int, default=12000)
    parser.add_argument('--optimizer-reward-config', type=Path,
                        help='Optional JSON object of current RewardConfig fields.')
    parser.add_argument('--extractor-reward-config', type=Path,
                        help='Optional JSON object of current RewardConfig fields.')
    return parser


def seed_all(seed, torch, np):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_policy(path, device):
    import torch
    from Training.model_arch.net_utils import (
        build_network, extract_pretrained_net_state, load_pretrained_checkpoint,
        infer_pretrained_network_config,
    )
    payload = load_pretrained_checkpoint(str(path), torch.device('cpu'))
    state = extract_pretrained_net_state(payload)
    config = infer_pretrained_network_config(payload, state)
    net = build_network(**config, device=device)
    net.load_state_dict(state, strict=True)
    net.eval().requires_grad_(False)
    # Keep only inference metadata, not checkpoint weights or optimizer state.
    metadata = {
        'hyper_parameters': payload.get('hyper_parameters', payload.get('config', {})),
        'state_dict': {'ppo_update_idx': int(payload.get('state_dict', {}).get('ppo_update_idx', 0))},
    }
    return net, metadata


def rollout(env, net, payload, device, max_steps, greedy, temperature):
    import torch
    from Training.model_arch.policy_utils import (
        obs_to_batch, require_policy_output, scale_policy_output_temperature,
        apply_action_name_bias, parse_action_name_bias,
        select_flat_action_from_policy_outputs, summarize_raw_obs,
    )
    hparams = payload.get('hyper_parameters', payload.get('config', {}))
    bias = hparams.get('action_name_bias') or {}
    if isinstance(bias, str):
        bias = parse_action_name_bias(bias)
    anneal = int(hparams.get('action_name_bias_anneal_updates', 0))
    update = int(payload.get('state_dict', {}).get('ppo_update_idx', 0))
    scale = max(0.0, 1.0 - max(0, update - 1) / anneal) if anneal > 0 else 1.0
    data, mask = env.reset()
    hidden = net.init_history_state(1, device, dtype=torch.float32)
    stack = max(0, int(net.abstract_obs_stack_len) - 1)
    prev_obs = torch.zeros(1, stack, 2 * net.gnn_in_dim, device=device)
    prev_action = torch.zeros(1, device=device)
    prev_reward = torch.zeros(1, device=device)
    prev_done = torch.zeros(1, device=device)
    total_reward, info, done = 0.0, {}, False
    with torch.no_grad():
        for step in range(max_steps):
            batch, masks = obs_to_batch([data], [mask], device)
            out = require_policy_output(net(
                batch, h_in=hidden, prev_obs=prev_obs, prev_action=prev_action,
                prev_reward=prev_reward, prev_done=prev_done, B=1, T=1,
            ))
            hidden = out.h_out
            out = scale_policy_output_temperature(out, temperature=temperature)
            out = apply_action_name_bias(out, bias, scale=scale)
            action, _, _, _ = select_flat_action_from_policy_outputs(
                policy_output=out, mask_padded=masks, greedy=greedy)
            action_id = int(action[0].item())
            data, mask, reward, done, info = env.step(action_id)
            total_reward += float(reward)
            if done:
                break
            if stack:
                prev_obs = torch.roll(prev_obs, shifts=1, dims=1)
                prev_obs[:, 0, :] = summarize_raw_obs(data, feat_dim=net.gnn_in_dim).to(device)
            prev_action.fill_(action_id)
            prev_reward.fill_(float(reward))
    return dict(steps=step + 1, total_reward=total_reward,
                done=bool(done), truncated=bool(info.get('truncated', not done)))


def counted_result(circuit, initial, equivalent):
    counts = circuit.to_basic_gates().stats_dict() if circuit is not None and equivalent else None
    return dict(equivalent=bool(equivalent), extracted=circuit is not None,
                counts={metric: {'final': int(counts[key]) if counts else None,
                                 'reduced': int(initial[key] - counts[key]) if counts else None}
                        for metric, key in [('t', 'tcount'), ('twoqubit', 'twoqubit'), ('gates', 'gates')]})


def compute_pyzx_reference(circuit):
    """Independent baseline, once per input; no policy/model dependency."""
    import pyzx as zx
    graph = circuit.to_basic_gates().to_graph()
    zx.hsimplify.from_hypergraph_form(graph)
    zx.simplify.full_reduce(graph)
    final = zx.extract_circuit(graph, up_to_perm=False).to_basic_gates()
    counts = final.stats_dict()
    return dict(t=int(counts['tcount']), twoqubit=int(counts['twoqubit']),
                gates=int(counts['gates']), nodes=len(graph.vertices()))


def save_progress(args, cases, opt_reward, ext_reward, complete=False):
    result = dict(
        complete=complete, counting_basis='basic_gates',
        config={k: str(v) if isinstance(v, Path) else
                [str(x) for x in v] if k == 'checkpoints' else v for k, v in vars(args).items()},
        optimizer_reward=asdict(opt_reward), extractor_reward=asdict(ext_reward), cases=cases,
        selection_summary={scheme: dict(
            inputs=len(cases), completed_inputs=sum(case['complete'] for case in cases),
            successes=sum(case['complete'] and case['selected'][scheme] is not None for case in cases),
            failures=sum(case['complete'] and case['selected'][scheme] is None for case in cases))
            for scheme in args.selection_schemes})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + '.tmp')
    temporary.write_text(json.dumps(result, indent=2), encoding='utf-8')
    temporary.replace(args.output)
    return result


def evaluate(args):
    import numpy as np
    import torch
    from Training.zxenv.env_configs import ZXEnvConfig, RewardConfig, OptCircuitEnvConfig, Extract2CircuitEnvConfig
    from Training.zxenv.Resetters_Circuit import Resetter_Circuit
    from Training.zxenv.Resetters_Graph import Resetter_graph
    from Training.zxenv.env_optimize_circuit import OptCircuitEnv
    from Training.zxenv.env_extract2circuit import Extract2CircuitEnv

    class EvaluationEnv(OptCircuitEnv):
        def __init__(self, config, reference):
            self.evaluation_reference = reference
            super().__init__(config)

        def compute_reference_stats(self):
            # Reuse the independent baseline for existing reward/info fields.
            return self.evaluation_reference

    if min(args.episodes, args.env_max_steps, args.extractor_max_steps) <= 0 or args.start < 0:
        raise ValueError('Positive episode/step limits and nonnegative start are required.')
    modes = [(mode == 'greedy', 1.0 if mode == 'greedy' else float(mode)) for mode in args.modes]
    if any(not np.isfinite(temp) or temp <= 0 for _, temp in modes):
        raise ValueError('Sampling temperatures must be finite and positive.')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable.')
    with args.bank.open('rb') as stream:
        circuits = pickle.load(stream)
    if not isinstance(circuits, list) or args.start + args.episodes > len(circuits):
        raise ValueError('Bank must be a circuit list containing the requested interval.')

    def reward_config(path, defaults):
        values = json.loads(path.read_text(encoding='utf-8')) if path else defaults
        return RewardConfig(**values)

    opt_reward = reward_config(args.optimizer_reward_config, dict(
        step_penalty=.003, cnot_reward=1., t_reward=1., gate_reward=0.,
        finish_bonus_base=1., reward_normalized=True, amplify=10.))
    ext_reward = reward_config(args.extractor_reward_config, {})
    models = [(path, *load_policy(path, device)) for path in args.checkpoints]
    ext_net, ext_payload = load_policy(args.extractor_checkpoint, device)
    ext_hparams = ext_payload.get('hyper_parameters', ext_payload.get('config', {}))
    cases = []
    for index in range(args.start, args.start + args.episodes):
        circuit = circuits[index]
        initial = circuit.to_basic_gates().stats_dict()
        reference = compute_pyzx_reference(circuit)
        candidates = []
        case = dict(index=index, complete=False,
                    initial={k: int(initial[k]) for k in ('tcount', 'twoqubit', 'gates')},
                    reference=reference, candidates=candidates,
                    selected={scheme: None for scheme in args.selection_schemes})
        cases.append(case)
        save_progress(args, cases, opt_reward, ext_reward)
        for model_index, (path, net, payload) in enumerate(models):
            for mode_index, (greedy, temperature) in enumerate(modes):
                candidate_index = model_index * len(modes) + mode_index
                seed = args.seed + 2 * (index * len(models) * len(modes) + candidate_index)
                seed_all(seed, torch, np)
                env = EvaluationEnv(OptCircuitEnvConfig(
                    base=ZXEnvConfig(resetter=Resetter_Circuit(circuit.copy()),
                        max_steps=args.env_max_steps, valid_stop_step=args.valid_stop_step,
                        max_graph_nodes=args.max_graph_nodes or None,
                        max_graph_edges=args.max_graph_edges or None, model_extractor=None),
                    reward=opt_reward), reference)
                opt_run = rollout(env, net, payload, device, args.env_max_steps, greedy, temperature)
                classical = getattr(env, 'final_circuit', None)
                classical_ok = classical is not None and bool(circuit.verify_equality(classical))
                graph = getattr(env, 'graph_before_extraction', None)
                if graph is None:
                    raise RuntimeError('Optimizer ended without a pre-extraction graph.')
                seed_all(seed + 1, torch, np)
                ext_env = Extract2CircuitEnv(Extract2CircuitEnvConfig(
                    base=ZXEnvConfig(resetter=Resetter_graph(circuit.copy(), graph.copy()),
                                     max_steps=args.extractor_max_steps),
                    reward=ext_reward, score_normalized=True))
                ext_run = rollout(ext_env, ext_net, ext_payload, device, args.extractor_max_steps,
                                  False, float(ext_hparams.get('action_temperature', 1.0)))
                learned = getattr(ext_env, 'final_circuit', None)
                learned_ok = learned is not None and bool(circuit.verify_equality(learned))
                candidates.append(dict(model=str(path), mode=args.modes[mode_index],
                    candidate_index=candidate_index, optimizer_seed=seed, extractor_seed=seed + 1,
                    optimizer=opt_run, extractor=ext_run,
                    classical=counted_result(classical, initial, classical_ok),
                    learned=counted_result(learned, initial, learned_ok)))
                case['selected'] = select_candidates(candidates, reference, args.selection_schemes,
                                                     args.selection_method)
                save_progress(args, cases, opt_reward, ext_reward)
        case['complete'] = True
        save_progress(args, cases, opt_reward, ext_reward)
    return save_progress(args, cases, opt_reward, ext_reward, complete=True)


def main():
    args = build_parser().parse_args()
    result = evaluate(args)
    print(f'Saved {len(result["cases"])} cases to {args.output}')


if __name__ == '__main__':
    main()
