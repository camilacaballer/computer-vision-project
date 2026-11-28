"""Compare counted line crossings with the hand count (ground truth).

The same logic as in notebook 01, section 8, shared here so notebooks 04 (LLM)
and 05 (tracking) score every method in exactly the same way.

An event is one person crossing the counting line, with three columns:
    time_s     when the person crosses the line, in seconds
    direction  "up" (away from the bridge) or "down" (toward the bridge)
    class      "cyclist", "runner" or "walker"
"""
import pandas as pd

CLASS_ORDER = ["cyclist", "runner", "walker"]
DIRECTIONS = ["up", "down"]


def count_table(events, class_col="class"):
    """Counts per class (rows) and direction (columns), plus a total column."""
    table = (events.groupby([class_col, "direction"]).size().unstack(fill_value=0)
             .reindex(index=CLASS_ORDER, columns=DIRECTIONS, fill_value=0))
    table["total"] = table.sum(axis=1)
    table.index.name = "class"
    return table


def match_events(pred, true, tol):
    """Match each true event to at most one predicted event.

    A match needs the same direction and a crossing time within `tol` seconds.
    The closest unused prediction is taken. Every row of the result is one case:
      correct      matched, same class
      wrong class  matched, other class
      missed       a true event with no prediction (false negative)
      extra        a prediction with no true event (false positive)
    `pred` and `true` both need the columns time_s, direction and class.
    """
    pred = pred.reset_index(drop=True)
    rows, used = [], set()
    for _, t in true.sort_values("time_s").iterrows():
        cand = pred[(pred["direction"] == t["direction"])
                    & ((pred["time_s"] - t["time_s"]).abs() <= tol)
                    & ~pred.index.isin(used)]
        if cand.empty:
            rows.append(dict(time_s=t["time_s"], direction=t["direction"], true=t["class"], pred="", case="missed"))
            continue
        j = (cand["time_s"] - t["time_s"]).abs().idxmin()
        used.add(j)
        case = "correct" if pred.loc[j, "class"] == t["class"] else "wrong class"
        rows.append(dict(time_s=t["time_s"], direction=t["direction"], true=t["class"],
                         pred=pred.loc[j, "class"], case=case))
    for j, e in pred[~pred.index.isin(used)].iterrows():
        rows.append(dict(time_s=e["time_s"], direction=e["direction"], true="", pred=e["class"], case="extra"))
    return pd.DataFrame(rows).sort_values("time_s").reset_index(drop=True)


def summary(pred, true, tol):
    """One row of the results table: counts, absolute error and event cases."""
    p, t = count_table(pred), count_table(true)
    cases = match_events(pred, true, tol)["case"].value_counts()
    return {
        "cyclists (up/down)": f"{p.loc['cyclist', 'up']} / {p.loc['cyclist', 'down']}",
        "runners (up/down)": f"{p.loc['runner', 'up']} / {p.loc['runner', 'down']}",
        "walkers (up/down)": f"{p.loc['walker', 'up']} / {p.loc['walker', 'down']}",
        "total": int(p["total"].sum()),
        "abs. error": int((p - t)[DIRECTIONS].abs().to_numpy().sum()),
        **{c: int(cases.get(c, 0)) for c in ["correct", "wrong class", "extra", "missed"]},
    }


def read_mot_gt(path):
    """Read a MOT 1.1 ground truth (CVAT export): gt.txt inside the zip, or the gt.txt itself.

    Columns: frame (from 1), id, x, y, width, height, not_ignored, class_id, visibility.
    Rows with not_ignored = 0 are dropped.
    """
    import io
    import zipfile
    from pathlib import Path

    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith("gt.txt"))
            text = z.read(name).decode()
    else:
        text = path.read_text()
    cols = ["frame", "id", "x", "y", "w", "h", "not_ignored", "class_id", "visibility"]
    gt = pd.read_csv(io.StringIO(text), header=None).iloc[:, :9]
    gt.columns = cols[:gt.shape[1]]
    if "not_ignored" in gt:
        gt = gt[gt["not_ignored"] != 0]
    return gt


def mot_metrics(gt, tracks, start_frame, iou_min=0.5, keep=None):
    """IDF1, MOTA and their parts for the tracker against a MOT ground truth.

    gt          output of read_mot_gt: frames numbered from 1 in the short clip
    tracks      output of pipeline.run_tracker on the full video (frame, id, x1, y1, x2, y2)
    start_frame frame of the full video that is frame 1 of the clip (data/tracking/clip_info.json)
    iou_min     a tracked box matches a true box if their IoU is at least 0.5
    keep        optional function (cx, cy) -> bool applied to both sides (the ROI)

    IDF1 = 2 IDTP / (2 IDTP + IDFP + IDFN): the share of boxes given the right
    identity, once each true person is paired with one track for the whole clip.
    MOTA = 1 - (FN + FP + IDSW) / (number of true boxes): misses, false boxes and
    identity switches, counted frame by frame.
    """
    import numpy as np
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)  # motmetrics still calls it (removed in NumPy 2)
    import motmetrics as mm

    n = int(gt["frame"].max())
    pred = tracks[(tracks["frame"] >= start_frame) & (tracks["frame"] < start_frame + n)].copy()
    pred["frame"] = pred["frame"] - start_frame + 1
    pred["x"], pred["y"] = pred["x1"], pred["y1"]
    pred["w"], pred["h"] = pred["x2"] - pred["x1"], pred["y2"] - pred["y1"]
    if keep is not None:
        gt = gt[[keep(x + w / 2, y + h / 2) for x, y, w, h in zip(gt["x"], gt["y"], gt["w"], gt["h"])]]
        pred = pred[[keep(x + w / 2, y + h / 2) for x, y, w, h in zip(pred["x"], pred["y"], pred["w"], pred["h"])]]

    acc = mm.MOTAccumulator(auto_id=False)
    g_by, p_by = dict(list(gt.groupby("frame"))), dict(list(pred.groupby("frame")))
    for f in range(1, n + 1):
        g, p = g_by.get(f, gt.iloc[:0]), p_by.get(f, pred.iloc[:0])
        dist = mm.distances.iou_matrix(g[["x", "y", "w", "h"]].to_numpy(), p[["x", "y", "w", "h"]].to_numpy(),
                                       max_iou=1 - iou_min)
        acc.update(g["id"].tolist(), p["id"].tolist(), dist, frameid=f)
    names = ["idf1", "idp", "idr", "mota", "motp", "num_switches", "num_misses", "num_false_positives",
             "num_objects", "num_unique_objects", "num_predictions", "mostly_tracked", "mostly_lost"]
    res = mm.metrics.create().compute(acc, metrics=names, name="tracker")
    res["motp"] = 1 - res["motp"]  # motmetrics gives the mean distance (1 - IoU); report the mean IoU
    return res.rename(columns={"motp": "mean IoU"})
