# Extracted verbatim from Statsyuk notebook, revision 24aad466db6cfee6fe73b2d52f78a9a85ef126d0.
# Copyright Statsyuk contributors; MIT license in THIRD_PARTY_NOTICES.md.
import numpy as np
import pandas as pd

def time_to_seconds(t_str):
    try:
        mm, ss = t_str.split(':')
        return int(mm) * 60 + int(ss)
    except Exception:
        return np.nan

def add_prior_event_features(df):
    df = df.copy()
    df["current_time_s"] = df["time_in_period"].apply(time_to_seconds)
    df["prev_time_s"] = df["prev_event_time"].apply(time_to_seconds)

    same_period = df["period_number"] == df["prev_event_period"]
    df["time_since_last_event"] = np.where(
        same_period,
        df["current_time_s"] - df["prev_time_s"],
        np.nan,
    )

    valid_coords = (
        same_period
        & df[["xCoord", "yCoord", "prev_event_x", "prev_event_y"]].notnull().all(axis=1)
    )
    df["distance_from_last_event"] = np.where(
        valid_coords,
        np.sqrt(
            (df["xCoord"] - df["prev_event_x"]) ** 2
            + (df["yCoord"] - df["prev_event_y"]) ** 2
        ),
        np.nan,
    )

    df["delta_x"] = np.where(valid_coords, df["xCoord"] - df["prev_event_x"], np.nan)
    df["delta_y"] = np.where(valid_coords, df["yCoord"] - df["prev_event_y"], np.nan)

    df["movement_angle"] = np.degrees(np.arctan2(df["delta_y"], df["delta_x"]))
    df["movement_speed"] = df["distance_from_last_event"] / df["time_since_last_event"]
    return df

def clean_and_calculate_coords(df):
    df = df.copy()
    mask = df["xCoord"] < 0
    df.loc[mask, "xCoord"] = -df.loc[mask, "xCoord"]
    df.loc[mask, "yCoord"] = -df.loc[mask, "yCoord"]

    df = df[(df["xCoord"].between(-99, 99)) & (df["yCoord"].between(-42, 42))]
    df = df.dropna(subset=["xCoord", "yCoord"])

    x_abs = df["xCoord"].abs()
    df["shot_distance_calc"] = np.sqrt((89 - x_abs) ** 2 + df["yCoord"] ** 2)
    df["shot_angle_signed"] = np.degrees(
        np.arctan2(df["yCoord"], (89 - df["xCoord"]))
    )
    df["shot_angle_calc"] = df["shot_angle_signed"]
    return df

def compute_binned_score_diff(row):
    diff = row.get("homeScore", 0) - row.get("awayScore", 0)
    if diff <= -2:
        return "down2+"
    elif diff == -1:
        return "down1"
    elif diff == 0:
        return "tie"
    elif diff == 1:
        return "up1"
    else:
        return "up2+"

def point_in_polygon(x, y, polygon):
    num_points = len(polygon)
    inside = False
    p1x, p1y = polygon[0]
    for i in range(num_points + 1):
        p2x, p2y = polygon[i % num_points]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    xinters = (
                        (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1y != p2y
                        else p1x
                    )
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    return inside

def build_feature_matrix(df):
    df = df.copy()
    y = df["shot_made"].astype(int)

    numeric_cols = [
        "shot_distance_calc",
        "shot_angle_calc",
        "is_forward",
        "time_since_last_event",
        "distance_from_last_event",
        "delta_x",
        "delta_y",
        "movement_angle",
        "movement_speed",
    ]
    for col in numeric_cols:
        if col not in df.columns:
            df[col] = 0

    X_num = df[numeric_cols].fillna(0)

    # Non-linear transforms
    X_num["distance_sq"] = X_num["shot_distance_calc"] ** 2
    X_num["log_distance"] = np.log1p(X_num["shot_distance_calc"])
    X_num["angle_sq"] = X_num["shot_angle_calc"] ** 2
    X_num["dist_x_angle"] = X_num["shot_distance_calc"] * X_num["shot_angle_calc"]

    # Cross-terms & higher-order
    X_num["movement_speed_sq"] = X_num["movement_speed"] ** 2
    X_num["time_since_last_event_sq"] = X_num["time_since_last_event"] ** 2
    X_num["dist_x_speed"] = X_num["shot_distance_calc"] * X_num["movement_speed"]

    # Distance bin
    bins = [0, 10, 20, 30, 50, 200]
    labels = [1, 2, 3, 4, 5]
    X_num["dist_bin"] = (
        pd.cut(
            X_num["shot_distance_calc"],
            bins=bins,
            labels=labels,
        )
        .astype(float)
        .fillna(0)
    )

    # "Slot" indicator
    X_num["in_slot"] = np.where(
        (X_num["shot_distance_calc"] < 25) & (X_num["shot_angle_calc"].abs() < 30),
        1,
        0,
    )

    # behind_net indicator
    X_num["behind_net"] = np.where(
        (df["xCoord"] > 89) | (df["xCoord"] < -89),
        1,
        0,
    )

    # Radial distance & "home plate"
    X_num["radial_distance"] = df["yCoord"].abs()
    home_plate_polygon = [(89, -3.5), (89, 3.5), (69, 22), (52, 0), (69, -22)]
    X_num["home_plate"] = [
        int(point_in_polygon(x, y, home_plate_polygon))
        for x, y in zip(df["xCoord"], df["yCoord"])
    ]

    # Period & time fraction
    X_num["period"] = df.get("period_number", 0).fillna(0).astype(int)

    if "time_in_period" in df.columns:
        df["time_s"] = df["time_in_period"].apply(time_to_seconds)
        X_num["time_fraction"] = (df["time_s"] / 1200).clip(0, 1)
    else:
        X_num["time_fraction"] = 0.0

    # Score diff dummies
    df["homeScore"] = df.get("homeScore", 0)
    df["awayScore"] = df.get("awayScore", 0)
    df["score_diff_cat"] = df.apply(compute_binned_score_diff, axis=1)
    score_diff_dummies = pd.get_dummies(df["score_diff_cat"], prefix="scoreDiff")

    # Shot-type one-hots
    valid_shot_types = ["wrist", "snap", "slap", "backhand"]
    filtered_shotType = (
        df["shotType"].where(df["shotType"].isin(valid_shot_types), np.nan)
        if "shotType" in df.columns
        else pd.Series(dtype=str)
    )
    shot_type_dummies = pd.get_dummies(filtered_shotType, prefix="shotType")

    # Combine everything
    X = pd.concat([X_num, score_diff_dummies, shot_type_dummies], axis=1)
    return X, y
