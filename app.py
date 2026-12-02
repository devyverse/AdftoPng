from pathlib import Path
import numpy as np
from PIL import Image
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

# Remplace par le chemin réel vers ton fichier .grd
GRD_PATH = Path("src/MNT/MNT_REU100m_HOMONIM_WGS84_PBMA_ZNEG.grd")
OUT_PNG = Path("assets/img/reunion-heightmap.png")

# Emprise approximative autour de La Réunion en WGS84 (lon_min, lat_min, lon_max, lat_max)
BOUNDS_WGS84 = (55.15, -21.45, 55.90, -20.80)

with rasterio.open(GRD_PATH) as src:
    if src.crs is not None and str(src.crs) != "EPSG:4326":
        bounds = transform_bounds("EPSG:4326", src.crs, *BOUNDS_WGS84)
    else:
        bounds = BOUNDS_WGS84

    window = from_bounds(*bounds, transform=src.transform)
    data = src.read(1, window=window, boundless=True, fill_value=np.nan).astype(np.float32)

    if src.nodata is not None:
        data[data == src.nodata] = np.nan

valid_min = np.nanmin(data)
valid_max = np.nanmax(data)
data = np.nan_to_num(data, nan=valid_min)

# Normalisation 0..255
norm = (data - valid_min) / max(valid_max - valid_min, 1e-6)
img_u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)

# Redimensionnement léger pour le web (ex. 220 px de large en gardant le ratio)
img = Image.fromarray(img_u8, mode="L")
target_w = 220
target_h = max(1, int(round(img.height * (target_w / img.width))))
img_resized = img.resize((target_w, target_h), Image.Resampling.BILINEAR)

OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
img_resized.save(OUT_PNG, optimize=True)
print(f"Généré : {OUT_PNG} ({target_w}x{target_h}) | min={valid_min:.1f}, max={valid_max:.1f}")
