from __future__ import annotations

from app.schemas import BoundingBox, ClassMetric, DetectionMetrics, MatchedPair


def compute_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """Compute exact Intersection over Union (IoU) between two axis-aligned boxes."""
    inter_x1 = max(box_a.x1, box_b.x1)
    inter_y1 = max(box_a.y1, box_b.y1)
    inter_x2 = min(box_a.x2, box_b.x2)
    inter_y2 = min(box_a.y2, box_b.y2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0.0:
        return 0.0

    area_a = (box_a.x2 - box_a.x1) * (box_a.y2 - box_a.y1)
    area_b = (box_b.x2 - box_b.x1) * (box_b.y2 - box_b.y1)
    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def _safe_div(num: float, den: float) -> float:
    return round(num / den, 4) if den > 0 else 0.0


def evaluate_detections(
    image_id: str,
    ground_truth: list[BoundingBox],
    predictions: list[BoundingBox],
    iou_threshold: float = 0.5,
) -> DetectionMetrics:
    """Evaluate predicted detections against ground truth using confidence-sorted greedy IoU matching."""
    indexed_preds = sorted(
        enumerate(predictions),
        key=lambda item: item[1].confidence,
        reverse=True,
    )

    matched_gt: set[int] = set()
    matches: list[MatchedPair] = []

    labels = sorted({b.label for b in ground_truth} | {b.label for b in predictions})
    class_tp = {label: 0 for label in labels}
    class_fp = {label: 0 for label in labels}
    class_gt_total = {label: 0 for label in labels}

    for gt in ground_truth:
        class_gt_total[gt.label] += 1

    for pred_idx, pred in indexed_preds:
        best_gt_idx: int | None = None
        best_iou = 0.0

        for gt_idx, gt in enumerate(ground_truth):
            if gt_idx in matched_gt or gt.label != pred.label:
                continue
            iou = compute_iou(pred, gt)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_gt_idx is not None:
            matched_gt.add(best_gt_idx)
            class_tp[pred.label] += 1
            matches.append(
                MatchedPair(
                    label=pred.label,
                    gt_index=best_gt_idx,
                    pred_index=pred_idx,
                    iou=round(best_iou, 4),
                    confidence=round(pred.confidence, 4),
                )
            )
        else:
            class_fp[pred.label] += 1

    tp = len(matches)
    fp = len(predictions) - tp
    fn = len(ground_truth) - tp

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    mean_iou = _safe_div(sum(m.iou for m in matches), len(matches))

    per_class: list[ClassMetric] = []
    for label in labels:
        c_tp = class_tp[label]
        c_fp = class_fp[label]
        c_fn = class_gt_total[label] - c_tp
        c_prec = _safe_div(c_tp, c_tp + c_fp)
        c_rec = _safe_div(c_tp, c_tp + c_fn)
        c_f1 = _safe_div(2.0 * c_prec * c_rec, c_prec + c_rec)
        per_class.append(
            ClassMetric(
                label=label,
                true_positives=c_tp,
                false_positives=c_fp,
                false_negatives=c_fn,
                precision=c_prec,
                recall=c_rec,
                f1_score=c_f1,
            )
        )

    return DetectionMetrics(
        image_id=image_id,
        iou_threshold=iou_threshold,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f1_score=f1,
        mean_iou=mean_iou,
        matches=matches,
        per_class=per_class,
    )
