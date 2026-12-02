from pathlib import Path
import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
import trimesh

# Dossier contenant le .tif NASADEM extrait ou chemin vers un .tif unique
TIF_SOURCE = Path("src/MNT/nasadem/")
OUT_GLB = Path("assets/models/reunion.glb")

# Emprise autour de La Réunion en WGS84 (lon_min, lat_min, lon_max, lat_max)
BOUNDS_WGS84 = (55.18, -21.42, 55.86, -20.85)

# Cible de résolution de grille pour garder un .glb léger et fluide sur le web
MAX_GRID_DIM = 220

tif_files = sorted(TIF_SOURCE.rglob("*.tif")) if TIF_SOURCE.is_dir() else [TIF_SOURCE]
if not tif_files:
    raise FileNotFoundError(f"Aucun fichier .tif trouvé dans {TIF_SOURCE}")

datasets = [rasterio.open(p) for p in tif_files]
try:
    crs = datasets[0].crs
    if crs is not None and str(crs) != "EPSG:4326":
        bounds = transform_bounds("EPSG:4326", crs, *BOUNDS_WGS84)
    else:
        bounds = BOUNDS_WGS84

    if len(datasets) == 1:
        src = datasets[0]
        window = from_bounds(*bounds, transform=src.transform)
        elev = src.read(1, window=window, boundless=True, fill_value=0.0).astype(np.float32)
        nodata = src.nodata
    else:
        mosaic, _ = merge(datasets, bounds=bounds, nodata=0.0)
        elev = mosaic[0].astype(np.float32)
        nodata = 0.0
finally:
    for ds in datasets:
        ds.close()

if nodata is not None:
    elev[elev == nodata] = 0.0

elev = np.where(np.isfinite(elev), elev, 0.0)
elev = np.clip(elev, 0.0, None)

# Sous-échantillonnage régulier
rows, cols = elev.shape
step_r = max(1, rows // MAX_GRID_DIM)
step_c = max(1, cols // MAX_GRID_DIM)
elev_sub = elev[::step_r, ::step_c]
r_sub, c_sub = elev_sub.shape

# Altitude max calée sur le maximum réel de la grille
max_alt = float(elev_sub.max())
if max_alt <= 0.0:
    max_alt = 1.0

h_norm = np.clip(elev_sub / max_alt, 0.0, 1.0)
h_shaped = np.power(h_norm, 0.85)

# Dimensions de la scène Three.js
span_x = 2.7
span_z = 2.35
base_y = -0.10
max_elevation = 0.78

xs = np.linspace(-span_x * 0.5, span_x * 0.5, c_sub, dtype=np.float32)
zs = np.linspace(-span_z * 0.5, span_z * 0.5, r_sub, dtype=np.float32)
xx, zz = np.meshgrid(xs, zs)
yy = base_y + h_shaped * max_elevation

vertices = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

idx = np.arange(r_sub * c_sub, dtype=np.int32).reshape(r_sub, c_sub)
tl = idx[:-1, :-1].ravel()
tr = idx[:-1, 1:].ravel()
bl = idx[1:, :-1].ravel()
br = idx[1:, 1:].ravel()

faces = np.vstack([
    np.column_stack([tl, bl, tr]),
    np.column_stack([tr, bl, br]),
])

# Dégradé de couleurs par altitude : sombre -> turquoise (#29c5c5) -> crêtes claires
c_low = np.array([8, 17, 28, 255], dtype=np.float32)
c_mid = np.array([22, 74, 92, 255], dtype=np.float32)
c_cyan = np.array([41, 197, 197, 255], dtype=np.float32)
c_peak = np.array([123, 245, 245, 255], dtype=np.float32)

t = h_shaped.ravel()
colors = np.empty((t.size, 4), dtype=np.uint8)

m1 = t < 0.25
k1 = np.clip(t[m1] / 0.25, 0.0, 1.0)[:, None]
colors[m1] = np.round(c_low * (1.0 - k1) + c_mid * k1).astype(np.uint8)

m2 = (t >= 0.25) & (t < 0.72)
k2 = np.clip((t[m2] - 0.25) / 0.47, 0.0, 1.0)[:, None]
colors[m2] = np.round(c_mid * (1.0 - k2) + c_cyan * k2).astype(np.uint8)

m3 = t >= 0.72
k3 = np.clip((t[m3] - 0.72) / 0.28, 0.0, 1.0)[:, None]
colors[m3] = np.round(c_cyan * (1.0 - k3) + c_peak * k3).astype(np.uint8)

# Calcul vectorisé des normales de sommets en numpy pur (sans scipy)
v0 = vertices[faces[:, 0]]
v1 = vertices[faces[:, 1]]
v2 = vertices[faces[:, 2]]
face_normals = np.cross(v1 - v0, v2 - v0)

v_normals = np.zeros_like(vertices, dtype=np.float32)
np.add.at(v_normals, faces[:, 0], face_normals)
np.add.at(v_normals, faces[:, 1], face_normals)
np.add.at(v_normals, faces[:, 2], face_normals)

norms = np.linalg.norm(v_normals, axis=1, keepdims=True)
v_normals = np.divide(v_normals, norms, out=np.zeros_like(v_normals), where=norms > 1e-12)

mesh = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    vertex_colors=colors,
    vertex_normals=v_normals,
    process=False,
)

OUT_GLB.parent.mkdir(parents=True, exist_ok=True)
mesh.export(OUT_GLB, file_type="glb")

print(
    f"OK -> {OUT_GLB} | grille={c_sub}x{r_sub} | "
    f"sommets={len(vertices)} | triangles={len(faces)} | alt_max={max_alt:.1f}m"
)
