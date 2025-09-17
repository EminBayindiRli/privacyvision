from typing import List, Tuple, Dict

Box = Tuple[int,int,int,int]  # x,y,w,h

def iou(a: Box, b: Box) -> float:
    ax1, ay1, aw, ah = a; ax2, ay2 = ax1+aw, ay1+ah
    bx1, by1, bw, bh = b; bx2, by2 = bx1+bw, by1+bh
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, inter_x2-inter_x1), max(0, inter_y2-inter_y1)
    inter = iw*ih
    if inter == 0: return 0.0
    area_a, area_b = aw*ah, bw*bh
    return inter / (area_a + area_b - inter + 1e-9)

def ema_box(prev: Box, cur: Box, alpha: float) -> Box:
    return tuple(int(round(alpha*c + (1-alpha)*p)) for p, c in zip(prev, cur))  # type: ignore

def smooth_boxes(prev_boxes: List[Box], cur_boxes: List[Box], alpha: float = 0.6, iou_thresh: float = 0.3) -> List[Box]:
    used_prev = set()
    out: List[Box] = []
    for cb in cur_boxes:
        best_iou, best_idx = 0.0, -1
        for i, pb in enumerate(prev_boxes):
            if i in used_prev: continue
            v = iou(pb, cb)
            if v > best_iou:
                best_iou, best_idx = v, i
        if best_iou >= iou_thresh:
            out.append(ema_box(prev_boxes[best_idx], cb, alpha))
            used_prev.add(best_idx)
        else:
            out.append(cb)
    return out

def update_persistence(prev_persist: Dict[Box,int], boxes: List[Box]) -> Dict[Box,int]:
    new_persist: Dict[Box,int] = {}
    for b in boxes:
        best, best_key = 0.0, None
        for k in prev_persist.keys():
            v = iou(k, b)
            if v > best:
                best, best_key = v, k
        if best >= 0.3 and best_key is not None:
            new_persist[b] = prev_persist[best_key] + 1
        else:
            new_persist[b] = 1
    return new_persist
