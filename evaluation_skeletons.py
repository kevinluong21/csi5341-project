import numpy as np
import open3d as o3d

from DiffTS.utils.metrics import ChamferDistance, PrecisionRecall


def point_cloud(points):
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))


def chamfer(gt, predicted, diagonal):
    metric = ChamferDistance()
    metric.update(point_cloud(gt), point_cloud(predicted))
    mean, pred_to_gt, gt_to_pred = map(float, metric.compute())
    return {
        "mean": mean,
        "pred_to_gt": pred_to_gt,
        "gt_to_pred": gt_to_pred,
        "mean_over_input_diagonal": mean / diagonal,
    }


def precision_recall_auc(gt, predicted, threshold_scale=1.0):
    metric = PrecisionRecall(0, 0.05, 100)
    metric.update(
        point_cloud(gt / threshold_scale),
        point_cloud(predicted / threshold_scale),
    )
    precision, recall, fscore = map(float, metric.compute_auc())
    return {"precision": precision, "recall": recall, "fscore": fscore}


def get_metrics(gt_nodes, gt_sampled, pred_nodes, pred_sampled, diagonal):
    return {
        # diffts matrics
        "node_chamfer_distance": chamfer(gt_nodes, pred_nodes, diagonal),
        "pp_skeleton_cd": chamfer(gt_nodes, pred_sampled, diagonal),
        "pp_skeleton_precision_recall_auc": precision_recall_auc(gt_nodes, pred_sampled),
        # sample ground truth edges as well
        "full_skeleton_cd": chamfer(gt_sampled, pred_sampled, diagonal),
        "full_skeleton_precision_recall_auc_5pct_diagonal": precision_recall_auc(gt_sampled, pred_sampled, threshold_scale=diagonal),
    }


def evaluate(samples, predictions, kind):
    sample_results = []

    for sample in samples:
        sample_id = sample["sample_id"]
        prediction = predictions[sample_id]
        metrics = get_metrics(
            sample["gt_nodes"],
            sample["gt_sampled"],
            prediction["raw_nodes"],
            prediction["sampled"],
            sample["diagonal"],
        )
        sample_results.append({
            "sample_id": sample_id,
            "gt_nodes": len(sample["gt_nodes"]),
            "predicted_nodes": len(prediction["raw_nodes"]),
            "metrics": metrics,
        })

    assert sample_results, "no samples"
    dataset_metrics = {
        name: {
            field: float(np.mean([r["metrics"][name][field] for r in sample_results]))
            for field in sample_results[0]["metrics"][name]
        }
        for name in sample_results[0]["metrics"]
    }

    return {
        "kind": kind,
        "number_of_samples": len(samples),
        "dataset_metrics": dataset_metrics,
        "sample_results": sample_results,
    }
