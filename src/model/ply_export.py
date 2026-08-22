from typing import Optional
from pathlib import Path

import numpy as np
import torch
from einops import einsum, rearrange
from jaxtyping import Float
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation as R
from torch import Tensor
import math


def construct_list_of_attributes(num_rest: int) -> list[str]:
    attributes = ["x", "y", "z", "nx", "ny", "nz"]
    for i in range(3):
        attributes.append(f"f_dc_{i}")
    for i in range(num_rest):
        attributes.append(f"f_rest_{i}")
    attributes.append("opacity")
    for i in range(3):
        attributes.append(f"scale_{i}")
    for i in range(4):
        attributes.append(f"rot_{i}")
    return attributes


def export_ply(
    extrinsics: Float[Tensor, "v 4 4"],
    means: Float[Tensor, "gaussian 3"],
    scales: Float[Tensor, "gaussian 3"],
    rotations: Float[Tensor, "gaussian 4"],
    harmonics: Float[Tensor, "gaussian 3 d_sh"],
    opacities: Float[Tensor, " gaussian"],
    path: Path,
    align_idx: Optional[int] = None,  # index of view to use as identity cam
    save_gaussian_npz: bool = False,
):
    # model returns rotations in camera space for each view
    # first convert all rotations to world space
    v = extrinsics.shape[0]
    c2w = extrinsics.detach().cpu().numpy()
    rotations = rearrange(rotations, "(v hw) x -> v hw x", v=v)
    rotations_mat = R.from_quat(rotations.detach().cpu().numpy()).as_matrix()
    rotations_mat = c2w[:, None, :3, :3] @ rotations_mat
    rotations_mat = rearrange(rotations_mat, "v hw x y -> (v hw) x y")

    means_np = means.detach().cpu().numpy()

    if align_idx is not None:
        w2c = np.linalg.inv(c2w[align_idx])

        # apply w2c rotation and translation to gaussian means
        means_np_hom = np.concatenate([means_np, np.ones_like(means_np[:, :1])], axis=-1)
        means_np = (w2c @ means_np_hom.T).T[:, :3]

        # apply w2c rotation to the gaussian rotations
        rotations_mat = w2c[:3, :3] @ rotations_mat

        # note: SH coefficients will now be incorrect for updated world coordinate space

    rotations_quat = R.from_matrix(rotations_mat).as_quat(scalar_first=True)

    num_rest = 3 * (harmonics.shape[-1] - 1)

    dtype_full = [(attribute, "f4") for attribute in construct_list_of_attributes(num_rest)]
    elements = np.empty(means.shape[0], dtype=dtype_full)
    attributes = (
        means_np,
        torch.zeros_like(means).detach().cpu().numpy(),
        harmonics[..., 0].detach().cpu().contiguous().numpy(),
        harmonics[..., 1:].flatten(start_dim=1).detach().cpu().contiguous().numpy(),
        torch.logit(opacities[..., None]).detach().cpu().numpy(),
        scales.log().detach().cpu().numpy(),
        rotations_quat,
    )

    if save_gaussian_npz:
        gaussian_dict = {
            'mean': attributes[0],
            'log_scale': attributes[-2],
            'rotation': attributes[-1],
            'logit_opacity': attributes[-3],
            'color': attributes[3],
        }

        path.parent.mkdir(exist_ok=True, parents=True)

        npz_path = str(path)[:-3] + 'npz'
        np.savez(npz_path, gaussian_dict)

    
    attributes = np.concatenate(attributes, axis=1)
    elements[:] = list(map(tuple, attributes))
    path.parent.mkdir(exist_ok=True, parents=True)
    PlyData([PlyElement.describe(elements, "vertex")]).write(path)
    

def save_gaussian_ply(gaussians, visualization_dump, example, save_path, 
    save_all_gaussians=True,  # no trim
    no_align_to_view=False,
    save_gaussian_npz=False,
    ):

    v, _, h, w = example["context"]["image"].shape[1:]

    if gaussians.means.shape[1] != v * h * w:
        # latent gaussians
        scale = v * h * w / gaussians.means.shape[1]
        scale = int(math.sqrt(scale))
        h = h // scale
        w = w // scale

    # Transform means into camera space.
    means = rearrange(
        gaussians.means, "() (v h w spp) xyz -> h w spp v xyz", v=v, h=h, w=w
    )

    # Create a mask to filter the Gaussians. Throw away Gaussians at the
    # borders, since they're generally of lower quality.
    mask = torch.zeros_like(means[..., 0], dtype=torch.bool)
    GAUSSIAN_TRIM = 2
    mask[GAUSSIAN_TRIM:-GAUSSIAN_TRIM, GAUSSIAN_TRIM:-GAUSSIAN_TRIM, :, :] = 1

    def trim(element):
        element = rearrange(
            element, "() (v h w spp) ... -> h w spp v ...", v=v, h=h, w=w
        )
        return element[mask][None]

    if save_all_gaussians:
        world_rotations = gaussians.rotations[0]
        export_ply(
            example["context"]["extrinsics"][0],
            gaussians.means[0],
            gaussians.scales[0],
            world_rotations,
            gaussians.harmonics[0],
            gaussians.opacities[0],
            save_path,
            align_idx=None if no_align_to_view else v // 2,
            save_gaussian_npz=save_gaussian_npz,
        )
    else:
        world_rotations = trim(gaussians.rotations)[0]

        export_ply(
            example["context"]["extrinsics"][0],
            trim(gaussians.means)[0],
            trim(gaussians.scales)[0],
            world_rotations,
            trim(gaussians.harmonics)[0],
            trim(gaussians.opacities)[0],
            save_path,
            align_idx=None if no_align_to_view else v // 2,
            save_gaussian_npz=save_gaussian_npz,
        )
