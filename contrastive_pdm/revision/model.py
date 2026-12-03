"""Revision experiments: the published contrastive PDM, with explicit controls.

Activities have shape (neurons, examples); forward matrices map lower to higher
layers, feedback matrices higher to lower. Updates are upward in-place sweeps.
This module specializes the published ReLU / no-gating benchmark. Full clamp
uses lambda=1, for which its covariance/mean terms have exactly zero coefficient.
No autograd, weight tying, bias, normalization, or extra stabilizer is added.
"""
from __future__ import annotations
import math
import torch


class RevisionPDM:
    def __init__(self, architecture, *, seed=0, mask_seed=1000, density=1.0,
                 learning='all', clamp='weak', beta=0.0025, device='cpu',
                 dtype=torch.float32, sparse_rescale=False):
        if len(architecture) < 3 or any(n <= 0 for n in architecture):
            raise ValueError('At least one positive-width hidden layer is required')
        if not 0 < density <= 1 or learning not in {'all', 'output_only'}:
            raise ValueError('Invalid density or learning control')
        if clamp not in {'weak', 'full'} or beta <= 0:
            raise ValueError('Clamp must be weak/full and beta positive')
        self.architecture = list(architecture)
        self.device, self.dtype = torch.device(device), dtype
        self.learning, self.clamp, self.beta = learning, clamp, beta
        self.gamma_forward = self.gamma_backward = 0.5
        self.density, self.sparse_rescale = density, sparse_rescale
        # Reproduce legacy CPU random-number consumption (including its unused
        # feedback-to-input matrix); separate RNG keeps masks independent.
        # Legacy CUDA code initializes on GPU; there we match the distribution
        # rather than claiming bitwise equality from the same integer seed.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.ff = []
            for n_in, n_out in zip(architecture[:-1], architecture[1:]):
                w = torch.randn(n_out, n_in)
                torch.nn.init.xavier_uniform_(w)
                self.ff.append(w.to(device=self.device, dtype=dtype))
            self.fb = []
            for n_in, n_out in zip(architecture[:-1], architecture[1:]):
                w = torch.eye(n_in, n_out)
                torch.nn.init.xavier_uniform_(w)
                self.fb.append(w.to(device=self.device, dtype=dtype))
        self.fb[0] = None  # The input is externally fixed: no feedback-to-input.
        gen = torch.Generator().manual_seed(mask_seed)
        def mask(w):
            return (torch.rand(w.shape, generator=gen) < density).to(self.device)
        self.ff_masks = [mask(w) for w in self.ff]
        self.fb_masks = [None] + [mask(w) for w in self.fb[1:]]
        scale = 1 / math.sqrt(density) if sparse_rescale else 1.0
        for weights, masks in [(self.ff, self.ff_masks), (self.fb, self.fb_masks)]:
            for w, m in zip(weights, masks):
                if w is not None:
                    w.mul_(m).mul_(scale)

    def initial_states(self, batch_size):
        return [torch.zeros(n, batch_size, device=self.device, dtype=self.dtype)
                for n in self.architecture[1:]]

    @torch.no_grad()
    def relax(self, x, states, *, target=None, steps=30, neural_lr=None):
        """A finite number of sequential sweeps; no convergence is assumed.

        A newly updated lower layer and previous-sweep upper layer enter each
        hidden update. Weak nudging enters the output equation; hard clamp fixes
        the output before the first sweep and skips its dynamic update.
        """
        states = list(states)
        neural_lr = (1.6 if self.clamp == 'weak' else 0.6) if neural_lr is None else neural_lr
        if target is not None and self.clamp == 'full':
            states[-1] = target.clone()
        for t in range(steps):
            step = max(neural_lr / (1 + 0.01 * t), 0.02) if self.clamp == 'weak' else neural_lr
            for j in range(len(states)):
                lower = x if j == 0 else states[j-1]
                if j == len(states)-1:
                    if target is not None and self.clamp == 'full':
                        continue
                    drift = -self.gamma_forward * (states[j] - self.ff[j] @ lower)
                    if target is not None:
                        drift = drift - self.beta * (states[j] - target)
                else:
                    drift = -(states[j] - self.gamma_forward * (self.ff[j] @ lower)
                              - self.gamma_backward * (self.fb[j+1] @ states[j+1]))
                states[j] = torch.relu(states[j] + step * drift)
        return states

    @torch.no_grad()
    def train_batch(self, x, target, *, epoch=0, ff_lr=None, fb_lr=None,
                    neural_lr=None, free_steps=30, nudged_steps=10):
        free = self.relax(x, self.initial_states(x.shape[1]), steps=free_steps, neural_lr=neural_lr)
        nudged = self.relax(x, free, target=target, steps=nudged_steps, neural_lr=neural_lr)
        a, b = [x] + free, [x] + nudged
        depth = len(self.ff)
        ff_lr = ([0.006] * (depth-1) + [0.003] if self.clamp == 'weak'
                 else [0.045] * (depth-1) + [0.022]) if ff_lr is None else ff_lr
        fb_lr = [0.] + [0.003 if self.clamp == 'weak' else 0.015] * (depth-1) if fb_lr is None else fb_lr
        if len(ff_lr) != depth or len(fb_lr) != depth:
            raise ValueError('Learning-rate lists must contain one entry per non-input layer')
        decay = (0.95 if epoch < 20 else 0.9) ** epoch
        denominator = x.shape[1] * (self.beta if self.clamp == 'weak' else 1.0)
        # Compute ALL errors before changing any weight. Matrix products are
        # algebraically the same batch-averaged outer products as legacy code,
        # without allocating batch_size copies of every weight matrix.
        ef = [a[j+1] - w @ a[j] for j, w in enumerate(self.ff)]
        en = [b[j+1] - w @ b[j] for j, w in enumerate(self.ff)]
        bf = [None] + [a[j] - self.fb[j] @ a[j+1] for j in range(1, depth)]
        bn = [None] + [b[j] - self.fb[j] @ b[j+1] for j in range(1, depth)]
        for j, w in enumerate(self.ff):
            if self.learning == 'output_only' and j != depth-1:
                continue
            delta = (en[j] @ b[j].T - ef[j] @ a[j].T) / denominator
            w.add_(delta * (ff_lr[j] * decay) * self.ff_masks[j])
            w.mul_(self.ff_masks[j])
        if self.learning == 'all':
            for j in range(1, depth):
                delta = (bn[j] @ b[j+1].T - bf[j] @ a[j+1].T) / denominator
                self.fb[j].add_(delta * (fb_lr[j] * decay) * self.fb_masks[j])
                self.fb[j].mul_(self.fb_masks[j])
        return free, nudged

    @torch.no_grad()
    def diagnostics(self, x, target, *, free_steps=30, nudged_steps=10, neural_lr=None):
        free = self.relax(x, self.initial_states(x.shape[1]), steps=free_steps, neural_lr=neural_lr)
        nudged = self.relax(x, free, target=target, steps=nudged_steps, neural_lr=neural_lr)
        continued_free = self.relax(x, free, steps=nudged_steps, neural_lr=neural_lr)
        alternative = self.relax(x, free, target=torch.roll(target, shifts=1, dims=0),
                                 steps=nudged_steps, neural_lr=neural_lr)
        extra_free = self.relax(x, free, steps=1, neural_lr=neural_lr)
        extra_nudged = self.relax(x, nudged, target=target, steps=1, neural_lr=neural_lr)
        rms = lambda a: a.square().mean().sqrt().item()
        return {
            'phase_change_rms_by_layer': [rms(n-f) for n, f in zip(nudged, free)],
            'nudge_minus_equal_length_free_continuation_rms_by_layer': [rms(n-c) for n,c in zip(nudged,continued_free)],
            'alternative_target_sensitivity_rms_by_layer': [rms(n-a) for n,a in zip(nudged,alternative)],
            'target_sensitivity_note': 'Target changed to (label+1) mod n_classes; both trajectories start from the identical free state. Raw phase change alone also includes continuing relaxation.',
            'free_extra_sweep_rms_by_layer': [rms(n-f) for n, f in zip(extra_free, free)],
            'nudged_extra_sweep_rms_by_layer': [rms(n-f) for n, f in zip(extra_nudged, nudged)],
            'activity_max_abs_by_layer': [s.abs().max().item() for s in nudged],
            'extra_sweep_note': 'One extra sweep uses the phase initial step size; this is a drift diagnostic, not a convergence proof.'}

    def counts(self):
        nff = [int(m.sum()) for m in self.ff_masks]
        nfb = [0] + [int(m.sum()) for m in self.fb_masks[1:]]
        return {'active_forward_by_layer': nff, 'active_feedback_by_layer': nfb,
                'active_connections': sum(nff)+sum(nfb),
                'trainable_connections': nff[-1] if self.learning == 'output_only' else sum(nff)+sum(nfb),
                'dense_connections': connection_count(self.architecture)}

    def state_dict(self):
        return {key: getattr(self, key) for key in ['ff','fb','ff_masks','fb_masks']}

    def load_state_dict(self, state):
        for key in ['ff','fb','ff_masks','fb_masks']:
            setattr(self, key, [None if x is None else x.to(self.device) for x in state[key]])


def connection_count(architecture):
    """Count active model weights, excluding the unused feedback to input."""
    forward = sum(a*b for a,b in zip(architecture[:-1],architecture[1:]))
    feedback = sum(a*b for a,b in zip(architecture[1:-1],architecture[2:]))
    return forward + feedback


def matched_width(input_size, hidden_layers, output_size, target_count, density):
    """Equal widths approximating the dense baseline's expected active count."""
    lo, hi = 1, max(2, int(target_count / (density * input_size)) + 1)
    while lo < hi:
        mid=(lo+hi)//2
        n=density*connection_count([input_size]+[mid]*hidden_layers+[output_size])
        if n < target_count: lo=mid+1
        else: hi=mid
    options={max(1,lo-1),lo}
    return min(options,key=lambda w:abs(density*connection_count([input_size]+[w]*hidden_layers+[output_size])-target_count))
