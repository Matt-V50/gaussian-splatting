"""TSDF mesh of a trained 3DGS-family model, for the TnT geometry evaluation of the baseline reproduction
(logs/2026-12-28/repro_progress.md). Copied into each method's fork and run there with the fork's own env:

    python tsdf_mesh.py -m <model> --iteration 30000 [--voxel_size 0.004 --sdf_trunc 0.016 --depth_trunc 3.0]

Same fusion as 2DGS render.py (hbb1/2d-gaussian-splatting utils/mesh_utils.py, used by the user's TnT geometry
script): render every training view, integrate RGB-D into an Open3D ScalableTSDFVolume, extract the mesh, keep the
largest connected cluster (--num_cluster 1) -> <model>/train/ours_<it>/fuse_post.ply (raw fuse.ply not saved).
--num_cluster 0 (DTU main result, logs/2026-12-26/repro_plan.md "DTU 几何"): no cluster filtering, the raw mesh is
written as fuse_nomask.ply (3DGS-family training applies no mask, so this matches 2DGS render.py --no_mask_background).
Needs open3d 0.18.0 in the method env: 0.20 integrates nothing (empty mesh, even for a synthetic plane).

3DGS-family rasterizers mostly have no depth output, so depth comes from the fork's own renderer with override_color:
once with every Gaussian coloured by its camera-space z (alpha-blended z, bg 0), once with colour 1 (alpha). Expected
depth = blended z / alpha, set to 0 (not integrated) where alpha < --min_alpha. No change to any rasterizer.
"""
import gc
import os
import sys
from argparse import ArgumentParser

import numpy as np
import open3d as o3d
import torch
from tqdm import tqdm

sys.path.insert(0, os.getcwd())
from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from gaussian_renderer import render  # noqa: E402
from scene import Scene, GaussianModel  # noqa: E402


def make_gaussians(dataset):
    try:
        return GaussianModel(dataset.sh_degree)
    except TypeError:  # CoR-GS-style forks take the args
        return GaussianModel(dataset)


def o3d_camera(cam):
    W, H = cam.image_width, cam.image_height
    ndc2pix = torch.tensor([[W / 2, 0, 0, (W - 1) / 2], [0, H / 2, 0, (H - 1) / 2], [0, 0, 0, 1]]).float().cuda().T
    K = (cam.projection_matrix @ ndc2pix)[:3, :3].T
    intr = o3d.camera.PinholeCameraIntrinsic(width=W, height=H, cx=K[0, 2].item(), cy=K[1, 2].item(),
                                             fx=K[0, 0].item(), fy=K[1, 1].item())
    return intr, np.asarray(cam.world_view_transform.T.cpu().numpy())


@torch.no_grad()
def rgb_depth(cam, gaussians, pipe, min_alpha):
    black = torch.zeros(3, device="cuda")
    rgb = render(cam, gaussians, pipe, black)["render"]
    xyz = gaussians.get_xyz
    z = (xyz @ cam.world_view_transform[:3, :3] + cam.world_view_transform[3, :3])[:, 2:3]
    # renderers of the 2024 3DGS code (GDAGS, ...) clamp the output to [0, 1]: render z / zmax (<= 1, and the blend
    # <= alpha <= 1) and scale back. Gaussians behind the camera are culled, their colour does not matter
    zmax = z.max().clamp_min(1.0)
    zsum = render(cam, gaussians, pipe, black, override_color=(z.clamp_min(0) / zmax).repeat(1, 3))["render"][0] * zmax
    alpha = render(cam, gaussians, pipe, black, override_color=torch.ones_like(xyz))["render"][0]
    depth = torch.where(alpha > min_alpha, zsum / alpha.clamp_min(1e-6), torch.zeros_like(alpha))
    return rgb, depth, alpha


def post_process_mesh(mesh, cluster_to_keep=1):
    """2DGS utils/mesh_utils.py post_process_mesh: keep the largest clusters (at least 50 triangles)."""
    clusters, n_tri, _ = mesh.cluster_connected_triangles()
    clusters, n_tri = np.asarray(clusters), np.asarray(n_tri)
    keep = max(np.sort(n_tri.copy())[-cluster_to_keep], 50)
    mesh.remove_triangles_by_mask(n_tri[clusters] < keep)
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    return mesh


def main():
    ap = ArgumentParser()
    model, pipeline = ModelParams(ap, sentinel=True), PipelineParams(ap)
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--voxel_size", type=float, default=0.004)
    ap.add_argument("--sdf_trunc", type=float, default=0.016)
    ap.add_argument("--depth_trunc", type=float, default=3.0)
    ap.add_argument("--num_cluster", type=int, default=1)
    ap.add_argument("--min_alpha", type=float, default=0.5)
    args = get_combined_args(ap)
    dataset, pipe = model.extract(args), pipeline.extract(args)
    gaussians = make_gaussians(dataset)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=args.voxel_size, sdf_trunc=args.sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    for cam in tqdm(scene.getTrainCameras(), desc="TSDF"):
        rgb, depth, _ = rgb_depth(cam, gaussians, pipe, args.min_alpha)
        intr, extr = o3d_camera(cam)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray((rgb.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))),
            o3d.geometry.Image(np.ascontiguousarray(depth.cpu().numpy().astype(np.float32))),
            depth_trunc=args.depth_trunc, convert_rgb_to_intensity=False, depth_scale=1.0)
        volume.integrate(rgbd, intrinsic=intr, extrinsic=extr)
    mesh = volume.extract_triangle_mesh()
    del volume  # the TSDF volume is ~25 GB on a TnT scene; free it before the cluster pass (~10 GB more)
    gc.collect()
    out = os.path.join(dataset.model_path, "train", f"ours_{args.iteration}")
    os.makedirs(out, exist_ok=True)
    n_raw = len(mesh.vertices)
    if args.num_cluster == 0:
        o3d.io.write_triangle_mesh(os.path.join(out, "fuse_nomask.ply"), mesh)
        print(f"mesh: {n_raw} vertices, no cluster filtering -> {out}/fuse_nomask.ply")
        return
    mesh = post_process_mesh(mesh, args.num_cluster)  # the raw fuse.ply (~1 GB on TnT) is not kept, only fuse_post.ply
    o3d.io.write_triangle_mesh(os.path.join(out, "fuse_post.ply"), mesh)
    print(f"mesh: {n_raw} raw -> {len(mesh.vertices)} vertices after keeping {args.num_cluster} cluster(s) -> {out}/fuse_post.ply")


if __name__ == "__main__":
    main()
