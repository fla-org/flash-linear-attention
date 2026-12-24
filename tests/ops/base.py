# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch


def _as_seq(out):
    return out if isinstance(out, (tuple, list)) else (out,)


def _substitute(value, leaves):
    if isinstance(value, torch.Tensor):
        return leaves.get(id(value), value)
    if isinstance(value, tuple):
        return tuple(_substitute(v, leaves) for v in value)
    if isinstance(value, list):
        return [_substitute(v, leaves) for v in value]
    return value


class ChunkOpTestBase:
    """Shared forward/backward comparison helpers for operator tests."""

    def _run_once(self, fn, kwargs, loss_fn, grad_inputs):
        leaves = {
            lbl: t.detach().clone().requires_grad_(bool(t.requires_grad))
            for lbl, t in grad_inputs.items()
        }
        by_id = {id(grad_inputs[lbl]): leaf for lbl, leaf in leaves.items()}
        bound_kwargs = {k: _substitute(v, by_id) for k, v in kwargs.items()}
        out = fn(**bound_kwargs)
        loss = loss_fn(_as_seq(out))
        labels = [lbl for lbl, t in grad_inputs.items() if t.requires_grad]
        gvals = torch.autograd.grad(loss, [leaves[lbl] for lbl in labels], allow_unused=True) if labels else []
        grads = dict.fromkeys(grad_inputs)
        grads.update(zip(labels, gvals))
        return out, grads

    def autograd(
        self,
        ref_fn,
        tri_fn,
        grad_inputs,
        ref_kwargs,
        tri_kwargs,
        loss_fn,
        out_names=('o',),
        tri_loss_fn=None,
    ):
        """Run `ref_fn` and `tri_fn` on fresh leaf clones and pair outputs and gradients.

        `grad_inputs` maps gradient labels (e.g. `'dq'`) to their input tensors. Tensors in
        `ref_kwargs`/`tri_kwargs` identical to a `grad_inputs` value are replaced by fresh clones, so
        keyword names may differ (`g` vs `gk`, `h0` vs `initial_state`). `out_names` labels outputs by
        position. Every label in `grad_inputs` must have a gradient on both sides. Tolerances belong to
        the caller's `assert_close` calls.
        """
        tri_loss_fn = loss_fn if tri_loss_fn is None else tri_loss_fn
        ref_out, ref_grads = self._run_once(ref_fn, ref_kwargs, loss_fn, grad_inputs)
        tri_out, tri_grads = self._run_once(tri_fn, tri_kwargs, tri_loss_fn, grad_inputs)
        ref_seq, tri_seq = _as_seq(ref_out), _as_seq(tri_out)
        pairs = {name: (ref_seq[i], tri_seq[i]) for i, name in enumerate(out_names)}
        for label in grad_inputs:
            rg, tg = ref_grads[label], tri_grads[label]
            assert rg is not None and tg is not None, f'{label}: expected gradient on both sides'
            pairs[label] = (rg.detach(), tg.detach())
        return pairs
