"""Mini-Project 10 - What does a Dice score actually see?
Controlled segmentation errors on a real head-CT volume (skimage brain).

Run from a folder that contains brain.tiff:  python analysis.py
All figures and the metrics table are written to ./out
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import io
from skimage.filters import threshold_multiotsu
from skimage.morphology import disk, binary_erosion as erode2d, binary_dilation as dilate2d
from skimage.measure import label, find_contours
from scipy import ndimage as ndi

import os
OUT = "out"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- data
vol = io.imread("brain.tiff").astype(float)   # == data.brain(), (10,256,256)
vol /= np.percentile(vol, 99.5)
Z, R, C = vol.shape

# ---------------------------------------------------------------- Task 1
t = threshold_multiotsu(vol, classes=3)
middle = (vol > t[0]) & (vol <= t[1])          # soft tissue class (skull = top class)

brain = np.zeros_like(middle)
for z in range(Z):
    m = erode2d(middle[z], disk(3))             # cut thin bridges to scalp / skull
    lab = label(m)
    if lab.max() == 0:
        continue
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    m = lab == sizes.argmax()                   # largest component
    m = dilate2d(m, disk(3)) & middle[z]        # dilate back, restricted to class
    brain[z] = ndi.binary_fill_holes(m)

zz, rr, cc = np.meshgrid(np.arange(Z), np.arange(R), np.arange(C), indexing="ij")
ellipsoid = ((zz - 5) / 1.6) ** 2 + ((rr - 160) / 7) ** 2 + ((cc - 125) / 7) ** 2 <= 1
lesion = ellipsoid & brain

refs = {"Large (intracranial)": brain, "Small (lesion)": lesion}
counts = {k: int(v.sum()) for k, v in refs.items()}
per_slice = {k: [int(v[z].sum()) for z in range(Z)] for k, v in refs.items()}
print("thresholds", t, "\nvoxel counts", counts, "\nper slice", per_slice)

# figure: outlines on slice 5
fig, ax = plt.subplots(1, 2, figsize=(10, 5))
ax[0].imshow(vol[5], cmap="gray", vmin=0, vmax=1)
ax[0].set_title("Head CT, slice 5"); ax[0].axis("off")
ax[1].imshow(vol[5], cmap="gray", vmin=0, vmax=1)
for c in find_contours(brain[5].astype(float), 0.5):
    ax[1].plot(c[:, 1], c[:, 0], color="#1f9e89", lw=1.6)
for c in find_contours(lesion[5].astype(float), 0.5):
    ax[1].plot(c[:, 1], c[:, 0], color="#e8590c", lw=1.8)
ax[1].set_title(f"Reference masks (large: {counts['Large (intracranial)']:,} vox, "
                f"small: {counts['Small (lesion)']:,} vox)", fontsize=10)
ax[1].axis("off")
ax[1].plot([], [], color="#1f9e89", label="Large: intracranial soft tissue")
ax[1].plot([], [], color="#e8590c", label="Small: simulated lesion")
ax[1].legend(loc="lower center", fontsize=8, frameon=True)
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_references_slice5.png", dpi=200); plt.close()


# ---------------------------------------------------------------- Figures 1a-1c: Task 1 step by step

# ======================================================================
# ======================================================================
from matplotlib.colors import ListedColormap

classes = np.digitize(vol, t)

def pipeline_steps(z):
    m0 = middle[z]
    m1 = erode2d(m0, disk(3))                        # erode
    lab = label(m1)
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    m2 = lab == sizes.argmax()
    m3 = dilate2d(m2, disk(3)) & m0
    m4 = ndi.binary_fill_holes(m3)                   # fill holes
    return m0, m1, lab, m2, m3, m4

for z, fname in [(5, "fig1a_steps_slice5.png"), (8, "fig1b_steps_slice8.png")]:
    m0, m1, lab, m2, m3, m4 = pipeline_steps(z)
    assert (m4 == brain[z]).all()
    fig, ax = plt.subplots(2, 4, figsize=(16, 9.6)); ax = ax.ravel()

    ax[0].imshow(vol[z], cmap="gray", vmin=0, vmax=1); ax[0].set_title(f"0. CT slice {z}\n(normalised)")
    ax[1].imshow(classes[z], cmap=ListedColormap(["#111111", "#3a9e8f", "#f2f2f2"]), vmin=0, vmax=2)
    ax[1].set_title("1. Multi-Otsu, 3 classes\nblack=air  teal=soft tissue  white=bone")
    ax[2].imshow(m0, cmap="gray"); ax[2].set_title("2. Keep middle class\n(brain + scalp + muscle + orbits)")
    ax[3].imshow(m1, cmap="gray"); ax[3].set_title("3. Erode, disk(3)\n(cut thin bridges)")

    big = np.bincount(lab.ravel()); big[0] = 0; big_id = big.argmax()
    rgb = np.zeros(lab.shape + (3,)); rgb[lab == big_id] = (0.12, 0.62, 0.54)
    small_cols = [(0.98, 0.80, 0.08), (0.93, 0.25, 0.60), (0.35, 0.65, 1.0), (1.0, 0.45, 0.1),
                  (0.7, 0.4, 1.0), (1, 1, 1), (0.6, 1, 0.4), (1, 0.6, 0.6)]
    frag = [(i, np.where(lab == i)) for i in range(1, lab.max() + 1) if i != big_id]
    for k, (i, (rr_, cc_)) in enumerate(frag):
        col = small_cols[k % len(small_cols)]
        rgb[lab == i] = col
        ax[4].add_patch(plt.Circle((cc_.mean(), rr_.mean()), 7, fill=False, color=col, lw=1.8))
    ax[4].imshow(rgb)
    if frag:
        r0 = int(np.median([f[1][0].mean() for f in frag])); c0 = int(np.median([f[1][1].mean() for f in frag])); h = 9
        ins = ax[4].inset_axes([0.66, 0.01, 0.33, 0.33])
        ins.imshow(rgb, interpolation="nearest")
        ins.set_xlim(c0 - h, c0 + h); ins.set_ylim(r0 + h, r0 - h)
        for i, (rr_, cc_) in frag:
            y, x = rr_.mean(), cc_.mean()
            if abs(y - r0) < h and abs(x - c0) < h:
                ins.text(x + 1.3, y + 0.3, f"{len(rr_)} vox", color="white", fontsize=6.5, fontweight="bold")
        ins.set_xticks([]); ins.set_yticks([])
        for sp in ins.spines.values(): sp.set_color("white")
        ax[4].indicate_inset_zoom(ins, edgecolor="white")
    ax[4].text(128, 128, f"{int(big[big_id]):,}", color="white", fontsize=11, fontweight="bold", ha="center")
    ax[4].set_title(f"4. Label pieces ({lab.max()} components)\nteal = largest, circles = small fragments")

    ax[5].imshow(m2, cmap="gray"); ax[5].set_title("5. Keep the largest piece")
    ax[6].imshow(m3, cmap="gray"); ax[6].set_title("6. Dilate back, disk(3)\n(only inside middle class)")
    ax[7].imshow(vol[z], cmap="gray", vmin=0, vmax=1)
    for c in find_contours(m4.astype(float), 0.5):
        ax[7].plot(c[:, 1], c[:, 0], color="#1f9e89", lw=1.5)
    ax[7].set_title(f"7. Fill holes = final mask\n({int(m4.sum()):,} voxels on this slice)")
    for a in ax: a.axis("off")
    plt.suptitle(f"Task 1, large structure: step by step on slice {z}", fontsize=15)
    plt.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3); plt.savefig(f"{OUT}/{fname}", dpi=110); plt.close()

fig, ax = plt.subplots(1, 4, figsize=(16, 4.6))
for a, z in zip(ax, [3, 4, 5, 6]):
    a.imshow(vol[z][130:190, 95:155], cmap="gray", vmin=0, vmax=1)
    for c in find_contours(lesion[z][130:190, 95:155].astype(float), 0.5):
        a.plot(c[:, 1], c[:, 0], color="#e8590c", lw=2)
    a.set_title(f"slice {z}: {int(lesion[z].sum())} voxels"); a.axis("off")
plt.suptitle("Task 1, small structure: ellipsoid centre (5, 160, 125), semi-axes 1.6 × 7 × 7 → 343 voxels on slices 4–6 (zoomed)", fontsize=12)
plt.tight_layout(rect=(0, 0, 1, 0.9)); plt.savefig(f"{OUT}/fig1c_lesion_slices.png", dpi=110); plt.close()
# ---------------------------------------------------------------- Task 2
def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2 * np.logical_and(a, b).sum() / s

def iou(a, b):
    u = np.logical_or(a, b).sum()
    return 1.0 if u == 0 else np.logical_and(a, b).sum() / u

def rve(pred, ref):
    """relative volume error, signed: (|P| - |R|) / |R|"""
    return (pred.sum() - ref.sum()) / ref.sum()

def surface(m):
    return m & ~ndi.binary_erosion(m)       # mask minus its (3D, 6-connected) erosion

def hausdorff(a, b):
    """symmetric HD95 and HDmax between mask surfaces, in voxels"""
    sa, sb = surface(a), surface(b)
    if not sa.any() or not sb.any():
        return np.inf, np.inf
    d_ab = ndi.distance_transform_edt(~sb)[sa]   # each surface voxel of a -> nearest surface of b
    d_ba = ndi.distance_transform_edt(~sa)[sb]
    hd95 = max(np.percentile(d_ab, 95), np.percentile(d_ba, 95))
    hdmax = max(d_ab.max(), d_ba.max())
    return hd95, hdmax

def all_metrics(pred, ref):
    hd95, hdmax = hausdorff(pred, ref)
    return dict(Dice=dice(pred, ref), IoU=iou(pred, ref), HD95=hd95, HDmax=hdmax, RVE=rve(pred, ref))

selftest = {k: all_metrics(v, v) for k, v in refs.items()}
print("self-test", selftest)
for k, m in selftest.items():
    assert m["Dice"] == 1 and m["IoU"] == 1 and m["HD95"] == 0 and m["HDmax"] == 0 and m["RVE"] == 0

# ---------------------------------------------------------------- Task 3
inplane = np.zeros((3, 3, 3), bool); inplane[1] = ndi.generate_binary_structure(2, 1)  # 1-voxel, in-plane only

def e_dilate(m):  return ndi.binary_dilation(m, structure=inplane)
def e_erode(m):   return ndi.binary_erosion(m, structure=inplane)
def e_shift(m):
    out = np.zeros_like(m); out[:, :, 2:] = m[:, :, :-2]; return out   # +2 voxels along columns
def e_delete_mid(m):
    zs = np.where(m.any(axis=(1, 2)))[0]
    mid = zs[len(zs) // 2]
    out = m.copy(); out[mid] = False; return out
FP = (slice(0, 3), slice(2, 5), slice(2, 5))   # 3x3x3 blob in a corner of the volume
def e_fp(m):
    out = m.copy(); out[FP] = True; return out

errors = {"Dilate 1 vox": e_dilate, "Erode 1 vox": e_erode, "Shift 2 vox (cols)": e_shift,
          "Delete middle slice": e_delete_mid, "Far false-positive blob": e_fp}

# check FP blob is far from both structures
fpmask = np.zeros_like(brain); fpmask[FP] = True
fp_dist = {k: float(ndi.distance_transform_edt(~v)[fpmask].min()) for k, v in refs.items()}
mid_slice = {k: int(np.where(v.any(axis=(1, 2)))[0][len(np.where(v.any(axis=(1, 2)))[0]) // 2]) for k, v in refs.items()}
print("FP blob distance to structures", fp_dist, "deleted slice", mid_slice)

rows = []
for en, ef in errors.items():
    for sn, ref in refs.items():
        pred = ef(ref)
        m = all_metrics(pred, ref)
        rows.append(dict(Error=en, Structure=sn, Ref_vox=int(ref.sum()), Pred_vox=int(pred.sum()), **m))
df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/metrics_table.csv", index=False)
pd.set_option("display.width", 200)
print(df.round(4).to_string(index=False))

# grouped bar charts
order = list(errors)
labels = ["Dilate\n1 vox", "Erode\n1 vox", "Shift\n2 vox", "Delete\nmid slice", "Far FP\nblob"]
colors = {"Large (intracranial)": "#1f9e89", "Small (lesion)": "#e8590c"}
x = np.arange(len(order)); w = 0.38
for metric, fname, ylab in [("Dice", "fig2_dice_bars.png", "Dice (higher = better)"),
                            ("HD95", "fig3_hd95_bars.png", "HD95 (voxels, lower = better)")]:
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for i, sn in enumerate(refs):
        vals = [df[(df.Error == e) & (df.Structure == sn)][metric].item() for e in order]
        b = ax.bar(x + (i - 0.5) * w, vals, w, label=sn, color=colors[sn])
        if metric == "Dice":
            labs = [f"{v:.4f}" if 0.9995 <= v < 1 else f"{v:.3f}" for v in vals]
        else:
            labs = [f"{v:.2f}" for v in vals]
        ax.bar_label(b, labels=labs, fontsize=7.5, padding=2)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(ylab)
    if metric == "Dice":
        ax.set_ylim(0, 1.18)
    else:
        cap = 6
        ax.set_ylim(0, cap)
        for bar in ax.patches:
            h = bar.get_height()
            if h > cap:
                bar.set_height(cap); bar.set_hatch("//")
                ax.text(bar.get_x() + bar.get_width() / 2, cap * 0.55, f"{h:.1f}\n(off\nscale)",
                        ha="center", va="center", color="white", fontsize=8.5, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="#e8590c", ec="none"))
    ax.set_title(f"{metric} for five controlled errors: large vs small structure")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    plt.tight_layout(); plt.savefig(f"{OUT}/{fname}", dpi=200); plt.close()

# extra: visual of the errors on the lesion, slice 5 zoom (+ deleted slice shows empty)
fig, axs = plt.subplots(1, 5, figsize=(13, 3))
crop = (slice(140, 180), slice(105, 145))
for a, (en, ef) in zip(axs, errors.items()):
    pred = ef(lesion)
    a.imshow(vol[5][crop], cmap="gray", vmin=0, vmax=1)
    for c in find_contours(lesion[5][crop].astype(float), 0.5):
        a.plot(c[:, 1], c[:, 0], color="#e8590c", lw=2, label="reference")
    for c in find_contours(pred[5][crop].astype(float), 0.5):
        a.plot(c[:, 1], c[:, 0], color="#3b82f6", lw=1.5, ls="--", label="error")
    d = df[(df.Error == en) & (df.Structure == "Small (lesion)")].iloc[0]
    a.set_title(f"{en}\nDice {d.Dice:.2f} | HD95 {d.HD95:.1f}", fontsize=9)
    a.axis("off")
axs[0].legend(*[h[:2] for h in axs[0].get_legend_handles_labels()], loc="lower left", fontsize=7)
plt.suptitle("The five errors on the small lesion (slice 5, orange = reference, blue = corrupted)", fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.9)); plt.savefig(f"{OUT}/fig4_errors_on_lesion.png", dpi=200); plt.close()

json.dump(dict(thresholds=t.tolist(), counts=counts, per_slice=per_slice, fp_dist=fp_dist,
               deleted_slice=mid_slice, selftest={k: {m: float(x) for m, x in v.items()} for k, v in selftest.items()}),
          open(f"{OUT}/summary.json", "w"), indent=1)


# ---------------------------------------------------------------- extra figures: how the errors were made


# ======================================================================
# ======================================================================
from matplotlib.colors import ListedColormap
diff_cmap = ListedColormap(["white", "#9ca3af", "#dc2626", "#2563eb"])   # empty, both, added, removed
grid_cmap = ListedColormap(["white", "#e8590c"])
zc = (slice(150, 171), slice(115, 136))   # 21x21 window around the lesion centre

def show_grid(a, img, cmap, vmax):
    a.imshow(img, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
    n = img.shape[0]
    a.set_xticks(np.arange(-0.5, n, 1), minor=True); a.set_yticks(np.arange(-0.5, n, 1), minor=True)
    a.grid(which="minor", color="#d1d5db", lw=0.4); a.tick_params(which="both", length=0)
    a.set_xticks([]); a.set_yticks([])

fig, axs = plt.subplots(5, 3, figsize=(9.5, 16))
for row, (en, ef) in enumerate(errors.items()):
    pred = ef(lesion)
    r, p = lesion[5][zc], pred[5][zc]
    d = np.zeros(r.shape, int)
    d[r & p] = 1; d[p & ~r] = 2; d[r & ~p] = 3
    show_grid(axs[row, 0], r.astype(int), grid_cmap, 1)
    show_grid(axs[row, 1], p.astype(int), grid_cmap, 1)
    show_grid(axs[row, 2], d, diff_cmap, 3)
    added, removed = int((pred & ~lesion).sum()), int((lesion & ~pred).sum())
    axs[row, 0].set_ylabel(en, fontsize=11, fontweight="bold")
    axs[row, 0].set_title(f"R: {int(r.sum())} vox on slice 5", fontsize=9)
    axs[row, 1].set_title(f"P: {int(p.sum())} vox on slice 5", fontsize=9)
    axs[row, 2].set_title(f"whole lesion: +{added} added, −{removed} removed", fontsize=9)
fig.suptitle("How each error changes the lesion (slice 5, 1 square = 1 voxel)\n"
             "grey = in both, red = added, blue = removed", fontsize=12)
plt.tight_layout(rect=(0, 0, 1, 0.96)); plt.savefig(f"{OUT}/extra_errors_voxel_grid.png", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(6.5, 6.5))
ax.imshow(vol[1], cmap="gray", vmin=0, vmax=1)
for c in find_contours(brain[1].astype(float), 0.5):
    ax.plot(c[:, 1], c[:, 0], color="#1f9e89", lw=1.4)
for c in find_contours(lesion[5].astype(float), 0.5):   # lesion lives on slice 5; outline drawn for reference
    ax.plot(c[:, 1], c[:, 0], color="#e8590c", lw=1.6, ls="--")
ax.add_patch(plt.Rectangle((1.5, 1.5), 3, 3, color="#dc2626"))
ax.add_patch(plt.Circle((3.5, 3.5), 9, fill=False, color="#dc2626", lw=2))
ax.annotate("3×3×3 blob\n(rows 2–4, cols 2–4,\nslices 0–2)", (10, 8), (28, 40), color="white", fontsize=9,
            arrowprops=dict(arrowstyle="->", color="white"))
ax.annotate("", (125, 160), (5, 5), arrowprops=dict(arrowstyle="<->", color="#facc15", lw=1.5, ls="--"))
ax.text(70, 95, f"≈{fp_dist['Small (lesion)']:.0f} vox\nto lesion", color="#facc15", fontsize=10, fontweight="bold")
ax.set_title(f"The far false-positive blob (slice 1)\n"
             f"{fp_dist['Large (intracranial)']:.0f} vox from the brain mask (teal), "
             f"{fp_dist['Small (lesion)']:.0f} vox from the lesion (orange, drawn from slice 5)", fontsize=9.5)
ax.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/extra_far_blob_location.png", dpi=150); plt.close()

# ---------------------------------------------------------------- Figure 5 (report): each error on the CT image


# ======================================================================
# ======================================================================
def overlay(a, img, ref2d, pred2d, line_color, crop=None):
    if crop is not None:
        img, ref2d, pred2d = img[crop], ref2d[crop], pred2d[crop]
    a.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    rgba = np.zeros(img.shape + (4,))
    rgba[pred2d & ~ref2d] = (0.86, 0.15, 0.15, 0.85)
    rgba[ref2d & ~pred2d] = (0.15, 0.39, 0.92, 0.85)
    a.imshow(rgba, interpolation="nearest")
    for c in find_contours(ref2d.astype(float), 0.5):
        a.plot(c[:, 1], c[:, 0], color=line_color, lw=1)
    a.axis("off")

edge_crop = (slice(150, 200), slice(20, 70))
les_crop = (slice(145, 176), slice(110, 141))

def mtxt(en, sn):
    d = df[(df.Error == en) & (df.Structure == sn)].iloc[0]
    dice_s = f"{d.Dice:.4f}" if 0.9995 <= d.Dice < 1 else f"{d.Dice:.3f}"
    return f"Dice {dice_s} | HD95 {d.HD95:.2f} | HDmax {d.HDmax:.2f} | RVE {d.RVE*100:+.2f}%" if abs(d.RVE) < 0.001 else f"Dice {dice_s} | HD95 {d.HD95:.2f} | HDmax {d.HDmax:.2f} | RVE {d.RVE*100:+.1f}%"

fig, axs = plt.subplots(5, 3, figsize=(15, 26))
for row, (en, ef) in enumerate(errors.items()):
    pb, pl = ef(brain), ef(lesion)
    zb = 1 if en.startswith("Far") else 5
    overlay(axs[row, 0], vol[zb], brain[zb], pb[zb], "#1f9e89")
    axs[row, 0].set_title(f"{en}: LARGE (slice {zb})\n{mtxt(en, 'Large (intracranial)')}", fontsize=10)
    if en.startswith("Far"):
        axs[row, 0].add_patch(plt.Circle((3, 3), 10, fill=False, color="#dc2626", lw=2.5))
        overlay(axs[row, 1], vol[zb], brain[zb], pb[zb], "#1f9e89", (slice(0, 30), slice(0, 30)))
        axs[row, 1].set_title("LARGE zoom: the blob in the corner\n(far from the brain)", fontsize=10)
    else:
        overlay(axs[row, 1], vol[zb], brain[zb], pb[zb], "#1f9e89", edge_crop)
        axs[row, 1].set_title("LARGE zoom on the brain edge\n(1 square = 1 voxel)", fontsize=10)
    overlay(axs[row, 2], vol[5], lesion[5], pl[5], "#e8590c", les_crop)
    axs[row, 2].set_title(f"{en}: SMALL zoom (slice 5)\n{mtxt(en, 'Small (lesion)')}", fontsize=10)
    if en.startswith("Far"):
        axs[row, 2].text(15, 28, "lesion unchanged here:\nthe 27 extra voxels are\n191 voxels away", color="white",
                         ha="center", fontsize=9, bbox=dict(fc="black", alpha=0.6, ec="none"))
fig.suptitle("Each error on the CT image (red = added, blue = removed, line = reference outline)",
             fontsize=14)
plt.tight_layout(rect=(0, 0, 1, 0.975)); plt.savefig(f"{OUT}/fig5_errors_on_ct.png", dpi=110); plt.close()