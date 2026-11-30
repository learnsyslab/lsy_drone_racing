"""Samplers of action sequences for the MPPI update, see `SampleFunction`.

Every sampler draws sequences around the nominal one, clips them to the input limits and keeps the
anchor samples (`with_anchor_samples`): the unperturbed nominal sequence and hovering, so the update
can keep the current plan or stop if every perturbation is worse.
"""

import jax
import jax.numpy as jnp
from jax import Array


def gaussian_samples(
    key: Array, U_nom: Array, *, sigma: Array, n_samples: int, lo: Array, hi: Array, U_hover: Array
) -> Array:
    """Independent Gaussian noise per step and channel around the nominal sequence."""
    noise = jax.random.normal(key, (n_samples, *U_nom.shape), dtype=jnp.float32)
    samples = jnp.clip(U_nom + sigma * noise, lo, hi)

    return with_anchor_samples(samples, U_nom, U_hover)


def with_anchor_samples(samples: Array, U_nom: Array, U_hover: Array) -> Array:
    """Replace the first samples with the nominal and the hover sequence."""
    return samples.at[0].set(U_nom).at[1].set(U_hover)
