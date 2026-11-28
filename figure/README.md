# Chibi seated figure: 3D-printable model

A ~74 mm tall chibi figure sitting with knees pulled up, hands on the knees and head tipped back. It's built procedurally from signed distance fields (`model.py`), so every shape is smooth and rounded.

![views](out/preview_views.png)
![close-up](out/preview_closeup.png)

## Files (`out/`)

| File | Use |
|---|---|
| `figure_single_color.stl` | One fused, watertight solid. Print in one colour and paint, or print in grey primer-friendly PLA. |
| `figure_multicolor.3mf` | All colour parts, pre-aligned, as separate objects. Open in Bambu Studio / OrcaSlicer / PrusaSlicer and assign a filament to each part. |
| `parts/*.stl` | The same colour parts as individual STLs. Load them all at once and choose "load as a single object with multiple parts". |

Size: 56 × 51 × 74 mm (W × D × H). Volume ≈ 47 cm³. To print bigger, scale uniformly. 150 % (≈110 mm tall) makes the eyes and trim much easier to resolve.

## Colour parts

| Part | Colour | Covers |
|---|---|---|
| `hair` | Hot pink / magenta | Hair, eyebrows |
| `skin` | Pale peach | Face, ears, neck, hands |
| `uniform` | Mint / teal green | Jacket and pants |
| `dark_trim` | Dark navy | Sleeve and hem stripes, collar edge, placket, lash lines, mouth |
| `shoe` / `sole` | Navy-royal blue / lighter blue | Shoes |
| `lens` | **Translucent** lime green (PETG/PLA) | Glasses lenses. The eyes are inlaid underneath, so they show through. |
| `frame` | Silver / pearl white | Glasses rims, X bridge, temple arms, antenna stalks |
| `clip` | White | Antenna clips, shirt strip under the collar |
| `teal` | Teal | Stepped marks on the clips |
| `ball` | Pale pink | Antenna balls |
| `iris`, `pupil`, `eye_white` | Brown-taupe, dark brown, white | Eyes, shine spots on the antenna balls |

With fewer filaments, merge similar ones. For example, print `shoe` + `sole` + `dark_trim` in navy, `clip` + `frame` + `eye_white` in white, and paint the eyes. The cheek blush is left for paint (a soft pink dry-brush or pastel).

## Printing notes

- The base is flat at z = 0, so print upright with no rotation.
- Supports are needed under the chin and head, the hair spikes and the antenna stalks and balls. Tree/organic supports work best. Using "support on build plate only" isn't enough because the head overhangs the knees.
- Layer height: 0.08–0.12 mm for the face details at 100 % scale.
- The antenna stalks are about 2.2 mm thick. If they feel fragile at 100 %, scale the model up, or print the stalks solid with 3+ walls.
- For a resin printer, use `figure_single_color.stl`, hollowed with a drain hole in the base.

## Regenerating / tweaking

```bash
pip install numpy scipy scikit-image trimesh manifold3d fast-simplification matplotlib
```

```bash
python3 build.py 0.25 out        # voxel size in mm (smaller = finer, slower; ~2 min at 0.25)
```

```bash
python3 render.py out out/preview_views.png
```

Pose and proportions are set by the joint constants in `model.py` (`HEAD_TILT`, `KNEE`, `HAND`, …). The hair spikes are in `hair_spikes()`.
