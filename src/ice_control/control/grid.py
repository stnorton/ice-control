"""Attack-oriented rink grid and spatial region masks."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

RINK_HALF_LENGTH_FT = 100.0
RINK_HALF_WIDTH_FT = 42.5
CORNER_RADIUS_FT = 28.0
CORNER_X_START_FT = RINK_HALF_LENGTH_FT - CORNER_RADIUS_FT  # 72.0
CORNER_Y_START_FT = RINK_HALF_WIDTH_FT - CORNER_RADIUS_FT  # 14.5
ATTACKED_NET_X_FT = 89.0
ATTACKED_NET_Y_FT = 0.0
DEFENDED_NET_X_FT = -89.0
DEFENDED_NET_Y_FT = 0.0
BLUE_LINE_X_FT = 25.0

HOME_PLATE_VERTICES: tuple[tuple[float, float], ...] = (
    (89.0, -3.5),
    (89.0, 3.5),
    (69.0, 22.0),
    (52.0, 0.0),
    (69.0, -22.0),
)


def in_rink_mask(x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
    """Return boolean mask of points inside the rounded NHL rink boundary."""
    ax = np.abs(np.asarray(x, dtype=np.float64))
    ay = np.abs(np.asarray(y, dtype=np.float64))
    in_rect = (ax <= RINK_HALF_LENGTH_FT) & (ay <= RINK_HALF_WIDTH_FT)
    in_corner_box = (ax > CORNER_X_START_FT) & (ay > CORNER_Y_START_FT)
    in_corner_arc = (ax - CORNER_X_START_FT) ** 2 + (
        ay - CORNER_Y_START_FT
    ) ** 2 <= CORNER_RADIUS_FT**2
    return in_rect & (~in_corner_box | in_corner_arc)


def in_home_plate_mask(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return boolean mask of points inside the home-plate polygon."""
    x_arr = np.asarray(x, dtype=np.float64)
    abs_y = np.abs(np.asarray(y, dtype=np.float64))
    in_low = (x_arr >= 52.0) & (x_arr <= 69.0) & (abs_y <= 22.0 * (x_arr - 52.0) / 17.0 + 1e-12)
    in_high = (
        (x_arr > 69.0)
        & (x_arr <= 89.0)
        & (abs_y <= 22.0 - 18.5 * (x_arr - 69.0) / 20.0 + 1e-12)
    )
    return in_low | in_high


@dataclass(frozen=True)
class RinkGrid:
    """Discretized attack-oriented NHL rink grid with spatial region masks."""

    resolution_ft: float
    cell_id: np.ndarray
    x: np.ndarray
    y: np.ndarray
    area_sqft: np.ndarray
    in_offensive_zone: np.ndarray
    in_shootable_oz: np.ndarray
    behind_net: np.ndarray
    in_slot: np.ndarray
    in_home_plate: np.ndarray
    xs: np.ndarray
    ys: np.ndarray
    grid_mask: np.ndarray

    @property
    def n_cells(self) -> int:
        return int(self.cell_id.shape[0])

    @property
    def total_area_sqft(self) -> float:
        return float(self.area_sqft.sum())

    def to_2d(self, values: np.ndarray, fill_value: float = np.nan) -> np.ndarray:
        """Map a 1D per-cell array onto a 2D array of shape (len(ys), len(xs))."""
        arr = np.asarray(values, dtype=np.float64)
        if arr.shape != (self.n_cells,):
            raise ValueError(f"Expected shape ({self.n_cells},), got {arr.shape}")
        out = np.full(self.grid_mask.shape, fill_value, dtype=np.float64)
        out[self.grid_mask] = arr
        return out

    def to_dataframe(self) -> pd.DataFrame:
        """Return grid cells and region masks as a DataFrame."""
        return pd.DataFrame(
            {
                "cell_id": self.cell_id,
                "x": self.x,
                "y": self.y,
                "area_sqft": self.area_sqft,
                "in_offensive_zone": self.in_offensive_zone,
                "in_shootable_oz": self.in_shootable_oz,
                "behind_net": self.behind_net,
                "in_slot": self.in_slot,
                "in_home_plate": self.in_home_plate,
            }
        )


def _symmetric_centers(half_span: float, resolution_ft: float) -> np.ndarray:
    """Compute symmetric cell centers within [-half_span + res/2, half_span - res/2]."""
    full_span = 2.0 * half_span
    n_cells = int(np.floor(full_span / resolution_ft + 1e-9))
    if n_cells < 1:
        raise ValueError(f"resolution_ft={resolution_ft} exceeds rink span {full_span}")
    half_extent = 0.5 * (n_cells - 1) * resolution_ft
    return np.linspace(-half_extent, half_extent, n_cells, dtype=np.float64)


def build_rink_grid(resolution_ft: float = 5.0) -> RinkGrid:
    """Build an attack-oriented RinkGrid at the specified resolution in feet."""
    if resolution_ft <= 0:
        raise ValueError(f"resolution_ft must be positive, got {resolution_ft}")
    xs = _symmetric_centers(RINK_HALF_LENGTH_FT, float(resolution_ft))
    ys = _symmetric_centers(RINK_HALF_WIDTH_FT, float(resolution_ft))
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    grid_mask = in_rink_mask(xx, yy)

    x_flat = xx[grid_mask].astype(np.float64)
    y_flat = yy[grid_mask].astype(np.float64)
    n_cells = x_flat.shape[0]
    cell_id = np.arange(n_cells, dtype=np.int64)
    area_sqft = np.full(n_cells, float(resolution_ft) ** 2, dtype=np.float64)

    in_offensive_zone = x_flat >= BLUE_LINE_X_FT
    in_shootable_oz = (x_flat >= BLUE_LINE_X_FT) & (x_flat <= ATTACKED_NET_X_FT)
    behind_net = x_flat > ATTACKED_NET_X_FT

    dx_net = ATTACKED_NET_X_FT - x_flat
    dist_net = np.hypot(dx_net, y_flat)
    angle_deg = np.abs(np.degrees(np.arctan2(y_flat, dx_net)))
    in_slot = (dist_net < 25.0) & (angle_deg < 30.0) & (x_flat <= ATTACKED_NET_X_FT)
    in_home_plate = in_home_plate_mask(x_flat, y_flat)

    return RinkGrid(
        resolution_ft=float(resolution_ft),
        cell_id=cell_id,
        x=x_flat,
        y=y_flat,
        area_sqft=area_sqft,
        in_offensive_zone=in_offensive_zone,
        in_shootable_oz=in_shootable_oz,
        behind_net=behind_net,
        in_slot=in_slot,
        in_home_plate=in_home_plate,
        xs=xs,
        ys=ys,
        grid_mask=grid_mask,
    )
