#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Point group hard projection module for third-order piezoelectric tensors."""

from functools import lru_cache
from typing import Dict, Optional

import numpy as np
import torch


def kronecker3(R: torch.Tensor) -> torch.Tensor:
    """Calculate R⊗R⊗R for third-order tensor symmetry operations."""
    return torch.kron(R, torch.kron(R, R))


def find_hall_number_for_sgnum(sgnum: int) -> int:
    """Find the first Hall number corresponding to a space group number (1-230)."""
    try:
        import spglib
    except ImportError:
        raise ImportError("Need to install spglib library: pip install spglib")

    for hall_number in range(1, 531):
        try:
            sg_type = spglib.get_spacegroup_type(hall_number)
            if sg_type and getattr(sg_type, "number", None) == sgnum:
                return hall_number
        except Exception:
            continue

    raise ValueError(f"Could not find Hall number for space group {sgnum}")


def build_pointgroup_projector_from_structure(
    lattice: np.ndarray,
    frac_coords: np.ndarray,
    atomic_numbers: np.ndarray,
    device: torch.device,
    symprec: float = 1e-3,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Build crystal-frame Cartesian Reynolds projector P = (1/|G|) sum R⊗R⊗R."""
    import spglib

    lat = np.asarray(lattice, dtype=np.float64).reshape(3, 3)
    frac = np.asarray(frac_coords, dtype=np.float64).reshape(-1, 3)
    nums = np.asarray(atomic_numbers, dtype=np.int32).reshape(-1)
    out_dtype = dtype if dtype is not None else torch.get_default_dtype()

    sym = spglib.get_symmetry((lat, frac, nums), symprec=symprec)
    if sym is None or len(sym["rotations"]) == 0:
        return torch.eye(27, dtype=out_dtype, device=device)

    lat_inv = np.linalg.inv(lat)
    seen = set()
    unique_cart = []
    for W in sym["rotations"]:
        key = tuple(np.asarray(W, dtype=np.int64).reshape(-1).tolist())
        if key not in seen:
            seen.add(key)
            R_cart = lat.T @ np.asarray(W, dtype=np.float64) @ lat_inv.T
            unique_cart.append(R_cart)

    Rs = [torch.tensor(R, dtype=torch.float64, device=device) for R in unique_cart]
    P = torch.stack([kronecker3(R) for R in Rs], dim=0).mean(dim=0)
    return P.to(dtype=out_dtype)


@lru_cache(maxsize=None)
def build_pointgroup_projector_from_sgnum(sgnum: int, device: torch.device) -> torch.Tensor:
    """Build point group projector from space group number in standard setting."""
    import spglib

    hall_number = find_hall_number_for_sgnum(sgnum)
    symm = spglib.get_symmetry_from_database(hall_number)
    if symm is None:
        raise ValueError(f"Could not get symmetry operations for Hall number {hall_number} (space group {sgnum})")

    seen = set()
    unique_rotations = []
    for R in symm["rotations"]:
        key = tuple(R.reshape(-1).tolist())
        if key not in seen:
            seen.add(key)
            unique_rotations.append(R.astype(float))

    if not unique_rotations:
        raise ValueError(f"Space group {sgnum} has no valid rotation operations")

    Rs = [torch.tensor(R, dtype=torch.get_default_dtype(), device=device) for R in unique_rotations]
    return torch.stack([kronecker3(R) for R in Rs], dim=0).mean(dim=0)


def apply_pointgroup_projection(
    tensor: torch.Tensor,
    space_group_numbers: torch.Tensor,
    device: torch.device,
    projectors: Optional[torch.Tensor] = None,
    lattice: Optional[torch.Tensor] = None,
    pos: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    batch: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply Cartesian point-group Reynolds projection to [B, 27] or [B, 3, 3, 3] tensors."""
    orig_dim = tensor.dim()
    B = tensor.shape[0]
    tensor_flat = tensor.reshape(B, 27)

    if projectors is not None:
        P = projectors.to(device=device, dtype=tensor_flat.dtype).reshape(B, 27, 27)
        projected_flat = torch.einsum("bij,bj->bi", P, tensor_flat)
    elif lattice is not None and pos is not None and z is not None:
        lat_all = lattice.detach().cpu().numpy().reshape(B, 3, 3)
        pos_all = pos.detach().cpu().numpy()
        z_all = z.detach().cpu().numpy()
        b_idx = batch.detach().cpu().numpy() if batch is not None else np.zeros(len(pos_all), dtype=np.int64)
        projs = []
        for b in range(B):
            mask = b_idx == b
            lat_b = lat_all[b]
            frac_b = np.linalg.solve(lat_b.T, pos_all[mask].T).T % 1.0
            projs.append(
                build_pointgroup_projector_from_structure(
                    lat_b, frac_b, z_all[mask], device=device, dtype=tensor_flat.dtype
                )
            )
        P = torch.stack(projs, dim=0)
        projected_flat = torch.einsum("bij,bj->bi", P, tensor_flat)
    else:
        projected_flat = torch.empty_like(tensor_flat)
        for b in range(B):
            sgnum = int(space_group_numbers[b].item())
            P = build_pointgroup_projector_from_sgnum(sgnum, device).to(dtype=tensor_flat.dtype)
            projected_flat[b] = tensor_flat[b] @ P.T

    if orig_dim == 4:
        return projected_flat.reshape(B, 3, 3, 3)
    return projected_flat


def get_pointgroup_statistics(
    tensor: torch.Tensor,
    space_group_numbers: torch.Tensor,
    device: torch.device,
    projectors: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Compute point group projection statistics."""
    tensor_3d = tensor.reshape(-1, 3, 3, 3)
    B = tensor_3d.shape[0]
    original_nonzero = (tensor_3d.abs() > 1e-10).float().sum(dim=(1, 2, 3))
    projected = apply_pointgroup_projection(tensor_3d, space_group_numbers, device, projectors=projectors)
    projected_nonzero = (projected.abs() > 1e-10).float().sum(dim=(1, 2, 3))
    diff = torch.norm(projected.reshape(B, 27) - tensor_3d.reshape(B, 27), dim=1)
    return {
        "original_nonzero": original_nonzero,
        "projected_nonzero": projected_nonzero,
        "projection_difference": diff,
        "nonzero_change": projected_nonzero - original_nonzero,
    }
