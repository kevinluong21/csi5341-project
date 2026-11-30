import csv
import json
from pathlib import Path
import numpy as np
import open3d as o3d
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation_skeletons import evaluate
from load_inference import load_prediction_ply
from DiffTS.tree_utils.operations import sample_o3d_lineset

PROJECT_ROOT = Path(r"C:\Users\xhn20\dev\diffts\DiffTS\DiffTS\csi5341-project")
DATASETS_ROOT = PROJECT_ROOT / "datasets"
VESSEL_DATA_ROOT = DATASETS_ROOT / "dvn"
WIRE_PT_ROOT = PROJECT_ROOT.parent / "datasets"
OUTPUT_DIR = PROJECT_ROOT / "output_skeletons"
SAMPLES_PER_GRAPH = 4096

PATHS = [
    (
        "vessel_orchard",
        "vessel",
        "orchard_vessel_inference",
        "point_vessel_orchard_scale_values.csv",
    ),
    (
        "vessel_synthetic",
        "vessel",
        "synthetic_vessel_inference",
        "point_vessel_synthetictree_scale_values.csv",
    ),
    (
        "wire_orchard",
        "wire",
        "orchard_wire_inference",
        "PointWireDiffTSOrchard",
    ),
    (
        "wire_synthetic",
        "wire",
        "synthetic_wire_inference",
        "PointWireDiffTSSynthetictree",
    ),
    (
        "wire_treenet",
        "wire",
        "treenet_wire_inference",
        "PointWireDiffTSTreenet3d",
    ),
    (
        "vessel_treenet",
        "vessel",
        "treenet_vessel_inference",
        "point_vessel_treenet3d_scale_values.csv",
    ),
]

def sample_edges(nodes, edges, count=SAMPLES_PER_GRAPH):
    lines = o3d.geometry.LineSet()
    lines.points = o3d.utility.Vector3dVector(nodes)
    lines.lines = o3d.utility.Vector2iVector(edges)
    return sample_o3d_lineset(lines, 0.001)

def load_prediction(ply, sample_id):
    graph = load_prediction_ply(ply)
    raw_path = ply.with_name(f"{sample_id}_0_pred.ply")
    raw_nodes = np.asarray(o3d.io.read_point_cloud(str(raw_path)).points)
    return {
        "raw_nodes": raw_nodes,
        "sampled": sample_edges(graph["nodes"], graph["edges"]),
    }

def runner_vessel(pred_dir, data_root, scale_csv):
    with scale_csv.open(newline="", encoding="utf-8") as file:
        scales = {
            (int(row["set_id"]), int(row["sample_id"])): float(row["scale_factor"])
            for row in csv.DictReader(file)
        }

    samples = []
    predictions = {}
    for ply in sorted(pred_dir.glob("*_0_pred_pp_edges.ply")):
        set_id, frame_id = ply.name.split("_", 2)[:2]
        sample_id = f"{set_id}_{frame_id}"
        folder = data_root / set_id

        points = np.load(folder / "pcl_2048" / f"pcl_{frame_id}.npy")
        with np.load(folder / "skeletons" / f"{frame_id}.npz") as graph:
            nodes = np.asarray(graph["nodes"], dtype=np.float64)
            adjacency = graph["adj"]

        scale = scales[(int(set_id), int(frame_id))]
        nodes = (nodes - points.min(axis=0)) * scale
        points = (points - points.min(axis=0)) * scale
        edges = np.column_stack(np.nonzero(np.triu(adjacency, k=1)))
        diagonal = float(np.linalg.norm(np.ptp(points, axis=0)))

        samples.append({
            "sample_id": sample_id,
            "gt_nodes": nodes,
            "gt_sampled": sample_edges(nodes, edges),
            "diagonal": diagonal,
        })
        predictions[sample_id] = load_prediction(ply, sample_id)

    return evaluate(samples, predictions, "vessel")

def runner_wire(pred_dir, pt_dir):
    samples = []
    predictions = {}
    for ply in sorted(pred_dir.glob("*_0_pred_pp_edges.ply")):
        set_id, frame_id = ply.name.split("_", 2)[:2]
        sample_id = f"{set_id}_{frame_id}"

        data = torch.load(pt_dir / f"{sample_id}.pt", weights_only=False)
        nodes = np.asarray(data["skeleton_vertices"], dtype=np.float64)
        adjacency = np.asarray(data["skeleton_edges"])
        points = np.asarray(data["scan_points"], dtype=np.float64)
        edges = np.column_stack(np.nonzero(np.triu(adjacency, k=1)))

        samples.append({
            "sample_id": sample_id,
            "gt_nodes": nodes,
            "gt_sampled": sample_edges(nodes, edges),
            "diagonal": float(np.linalg.norm(np.ptp(points, axis=0))),
        })
        predictions[sample_id] = load_prediction(ply, sample_id)

    return evaluate(samples, predictions, "wire")

def main():
    for name, kind, folder, reference in PATHS:
        print(f"Evaluating {name}...", flush=True)

        pred_dir = DATASETS_ROOT / folder / "generated_pcd"

        if kind == "vessel":
            result = runner_vessel(
                pred_dir, VESSEL_DATA_ROOT, DATASETS_ROOT / folder / reference
            )
        else:
            result = runner_wire(pred_dir, WIRE_PT_ROOT / reference / "test")

        result["run"] = name
        result["samples_per_graph"] = SAMPLES_PER_GRAPH

        output = OUTPUT_DIR / f"{name}_skeleton_results.json"
        
        output.write_text(
            json.dumps(result, indent=2), 
            encoding="utf-8"
        )

        cd = result["dataset_metrics"]["full_skeleton_cd"]["mean_over_input_diagonal"]
        print(f"{name}: {result['number_of_samples']} samples, full CD / diagonal = {cd:.6f}; saved {output}", flush=True)


if __name__ == "__main__":
    main()
