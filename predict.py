#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inference script for predicting piezoelectric tensors from CIF structures using TopoTENet."""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import spglib
import torch
from ase.atoms import Atom
from ase.neighborlist import neighbor_list
from jarvis.core.specie import Specie
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from sklearn.preprocessing import OneHotEncoder
from torch_geometric.data import Batch, Data

from network_classes import EDGE_LABEL_TO_ID, Network
from symmetry import build_pointgroup_projector_from_structure
from utils import build_edge_shift_from_jimages, parse_slices_2010


def build_magpie_features() -> np.ndarray:
    try:
        enc = OneHotEncoder(max_categories=6, sparse_output=False)
    except TypeError:
        enc = OneHotEncoder(max_categories=6, sparse=False)
    raw = [Specie(Atom(i).symbol, source="magpie").get_descrp_arr for i in range(1, 102)]
    return np.asarray(enc.fit_transform(raw), dtype=np.float32)


def shifts_to_edge_label_ids(shifts: np.ndarray) -> torch.Tensor:
    s = np.clip(np.rint(shifts).astype(np.int64), -1, 1) + 1
    return torch.tensor(s[:, 0] * 9 + s[:, 1] * 3 + s[:, 2], dtype=torch.long)


def encode_slices(structure: Structure) -> Optional[str]:
    try:
        from slices.core import SLICES
    except ImportError:
        return None
    backend = SLICES()
    return backend.structure2SLICES(structure)


def structure_to_graph(
    structure: Structure,
    atom_features: np.ndarray,
    cutoff: float = 7.0,
    slices_string: Optional[str] = None,
) -> Data:
    atoms = AseAtomsAdaptor.get_atoms(structure)
    lat = np.asarray(atoms.cell.array, dtype=np.float64)
    pos = np.asarray(atoms.get_positions(), dtype=np.float64)
    frac = np.asarray(atoms.get_scaled_positions(), dtype=np.float64)
    z = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)

    ds = spglib.get_symmetry_dataset((lat, frac, z.astype(np.int32)), symprec=1e-3)
    sg_num = int(ds.number) if ds is not None else 1

    if slices_string is None:
        slices_string = encode_slices(structure)

    if slices_string:
        edge_indices, edge_labels, jimages = parse_slices_2010(slices_string)
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_shift_t = build_edge_shift_from_jimages(jimages)
        edge_label_id = torch.tensor([EDGE_LABEL_TO_ID[lbl] for lbl in edge_labels], dtype=torch.long)
    else:
        edge_src, edge_dst, edge_shift = neighbor_list("ijS", atoms, cutoff=cutoff, self_interaction=False)
        edge_index = torch.tensor(np.vstack([edge_src, edge_dst]), dtype=torch.long)
        edge_shift_t = torch.tensor(edge_shift, dtype=torch.float32)
        edge_label_id = shifts_to_edge_label_ids(edge_shift)

    x = torch.tensor(atom_features[np.clip(z - 1, 0, len(atom_features) - 1)], dtype=torch.float32)
    proj = build_pointgroup_projector_from_structure(lat, frac, z, device=torch.device("cpu")).unsqueeze(0)

    return Data(
        x=x,
        pos=torch.tensor(pos, dtype=torch.float32),
        z=torch.tensor(z, dtype=torch.long),
        lattice=torch.tensor(lat, dtype=torch.float32).unsqueeze(0),
        edge_index=edge_index,
        edge_shift=edge_shift_t,
        edge_label_id=edge_label_id,
        space_group_number=torch.tensor([sg_num], dtype=torch.long),
        reynolds_proj=proj,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict 3x3x3 piezoelectric tensor from a CIF file.")
    parser.add_argument("--cif", type=Path, required=True, help="Path to input CIF file")
    parser.add_argument("--slices", type=str, default=None, help="Optional precomputed SLICES string")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("pretrained/topotenet_piezo.pt"),
        help="Path to pretrained TopoTENet checkpoint",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]

    model = Network(**cfg, num_nodes=12).to(device).eval()
    model.load_state_dict(ckpt["model_state"], strict=True)

    structure = Structure.from_file(str(args.cif))
    atom_features = build_magpie_features()
    data = structure_to_graph(
        structure,
        atom_features,
        cutoff=float(cfg.get("max_radius", 7.0)),
        slices_string=args.slices,
    )
    batch = Batch.from_data_list([data]).to(device)

    with torch.no_grad():
        pred = model(batch)[0].cpu().numpy()

    print(f"Structure: {structure.composition.reduced_formula} (SG {int(data.space_group_number.item())})")
    print(f"Frobenius norm: {np.linalg.norm(pred):.4f} C/m^2")
    print("Predicted piezoelectric tensor (3x3x3, C/m^2):")
    print(np.round(pred, 4))


if __name__ == "__main__":
    main()
