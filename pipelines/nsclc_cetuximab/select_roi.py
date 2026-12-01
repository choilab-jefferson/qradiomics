#!/usr/bin/env python
"""Per-patient ROI manifest for NSCLC-Cetuximab (GTV -> ITV -> CTV; PTV never).

Rule and tiers: ``qradiomics/io/roi_select.py`` (numbered duplicates -> lowest
number, 4D -> GTV50/exhale, MIP GTV in the ITV tier: smaller volume of ITV and
MIP GTV wins, the only volume comparison). Reads Slicer ``*_tv.seg.nrrd``; writes ``roi_manifest.csv``
with patient_id, seg_path, segments, roi_used, tier, layer_index and the
roi_volume_cc (informational) and, when both ITV and MIP GTV exist, both volumes. Patients with no usable target are tier
``excluded``; ``flag`` = ambiguous_exhale marks patients whose several exhale-like GTVs could not be ordered. Numbered duplicates: the intent is the LARGEST contour (the main
tumour), which is usually drawn first, so the lowest number is the rule;
piece_volumes_cc records every piece and lowest_not_largest=1 flags patients
whose lowest-numbered GTV is not the largest, for manual review. With a label directory the binary label NRRD
``<pid>_target-label.nrrd`` is also written.

    python select_roi.py <nrrd_dir> roi_manifest.csv [label_dir] [jobs]
"""
import csv
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from qradiomics.io.roi_select import (
    classify,
    contour_name,
    exhale_ambiguous,
    phase_path,
    select_target_roi,
)
from qradiomics.io.seg_label import load_seg, mask_volume_cc, read_segments, write_target_label


def _one(args):
    seg, label_dir = args
    segs = read_segments(seg)
    names = [n for _, n in segs]
    index = {n: i for i, n in segs}
    cache = {}

    def vol(name):
        if "d" not in cache:
            cache["d"] = load_seg(seg)
        return mask_volume_cc(*cache["d"], [index[name]])

    sel = select_target_roi(names, volume=vol)
    itv = next((n for n in names if n.strip().lower() == "itv"), None)
    mip = next((n for n in names if classify(n) == "itv" and n != itv), None)
    row = {
        "patient_id": seg.parts[-3],
        "seg_path": str(seg),
        "segments": "|".join(names),
        "roi_used": "",
        "tier": "excluded",
        "layer_index": "",
        "roi_volume_cc": "",
        "itv_volume_cc": round(vol(itv), 3) if itv and mip else "",
        "mip_volume_cc": round(vol(mip), 3) if itv and mip else "",
        "piece_volumes_cc": "",
        "lowest_not_largest": "",
        "phase_path": "",
        "flag": "ambiguous_exhale" if exhale_ambiguous(names) else "",
    }
    if sel:
        layer = index[contour_name(sel[0])]
        vol(contour_name(sel[0]))
        loaded = cache["d"]
        row.update(
            roi_used=sel[0],
            tier=sel[1],
            layer_index=str(layer),
            roi_volume_cc=round(mask_volume_cc(*loaded, [layer]), 3),
        )
        if sel[1] == "gtv_numbered":
            pv = {n: vol(n) for n in sel[0].split(" of ", 1)[1].split("|")}
            row["piece_volumes_cc"] = "|".join(f"{n}:{v:.3f}" for n, v in pv.items())
            row["lowest_not_largest"] = int(max(pv, key=pv.get) != contour_name(sel[0]))
        if sel[1] == "gtv_4d":
            row["phase_path"] = phase_path(sel[0])
        if label_dir:
            write_target_label(
                seg,
                [layer],
                Path(label_dir) / f"{row['patient_id']}_target-label.nrrd",
                loaded=loaded,
            )
    return row


def main(root, out, label_dir=None, jobs=1):
    segs = sorted(Path(root).glob("*/*/*_tv.seg.nrrd"))
    with Pool(int(jobs)) as pool:
        rows = pool.map(_one, [(s, label_dir) for s in segs], chunksize=4)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "patients;", dict(Counter(r["tier"] for r in rows)))


if __name__ == "__main__":
    main(*sys.argv[1:5])
