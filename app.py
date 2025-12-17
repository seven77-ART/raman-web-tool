import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, savgol_filter

st.set_page_config(page_title="Raman Tool", layout="wide")

# -------------------- helpers --------------------
def _read_txt(file) -> pd.DataFrame:
    # auto delimiter: space/tab/comma
    df = pd.read_csv(file, comment="#", header=None, sep=None, engine="python")
    df = df.dropna()
    df = df.iloc[:, :2]
    df.columns = ["x", "y"]
    df["x"] = pd.to_numeric(df["x"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    return df.dropna()

def _read_excel(file, mode_pairs=True) -> list:
    # returns list of (name, df[x,y])
    raw = pd.read_excel(file, sheet_name=0)
    raw = raw.dropna(how="all")
    # force numeric where possible
    for c in raw.columns:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")

    spectra = []
    cols = list(raw.columns)

    if (not mode_pairs) or len(cols) <= 2:
        df = raw.iloc[:, :2].dropna()
        df.columns = ["x", "y"]
        spectra.append(("Sheet1", df))
        return spectra

    # every 2 columns as one spectrum
    for i in range(0, len(cols) - 1, 2):
        c1, c2 = cols[i], cols[i + 1]
        df = raw[[c1, c2]].dropna()
        df.columns = ["x", "y"]
        name = f"{c1}-{c2}"
        spectra.append((name, df))
    return spectra

def crop_range(x, y, x_min, x_max):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = (x >= x_min) & (x <= x_max)
    return x[m], y[m]

def normalize(y, method="maxmin"):
    y = np.asarray(y, float)
    if len(y) == 0:
        return y
    if method == "maxmin":
        ymin, ymax = np.min(y), np.max(y)
        return (y - ymin) / (ymax - ymin) if ymax != ymin else y * 0.0
    if method == "max":
        ymax = np.max(y)
        return y / ymax if ymax != 0 else y * 0.0
    if method == "vector":
        n = np.linalg.norm(y)
        return y / n if n != 0 else y * 0.0
    raise ValueError("Unknown normalization")

def smooth_if_needed(y, enable=True, win=11, poly=3):
    y = np.asarray(y, float)
    if (not enable) or len(y) < max(win, poly + 2):
        return y
    if win % 2 == 0:
        win += 1
    win = min(win, len(y) if len(y) % 2 == 1 else len(y) - 1)
    if win < poly + 2:
        return y
    return savgol_filter(y, win, poly)

def find_peak_near(x, y, x0, tol, prominence=None, height=None, distance=None, do_smooth=True, win=11, poly=3):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = (x >= x0 - tol) & (x <= x0 + tol)
    if np.sum(m) < 5:
        return None

    xx, yy = x[m], y[m]
    yy_s = smooth_if_needed(yy, do_smooth, win, poly)

    peaks, _ = find_peaks(yy_s, prominence=prominence, height=height, distance=distance)
    if len(peaks) == 0:
        return None

    # choose closest to x0
    idx = peaks[np.argmin(np.abs(xx[peaks] - x0))]
    peak_pos = float(xx[idx])
    peak_int = float(yy[idx])  # use original intensity

    # small quadratic refine (3 points)
    if 1 <= idx < len(xx) - 1:
        xfit = xx[idx-1:idx+2]
        yfit = yy_s[idx-1:idx+2]
        a, b, c = np.polyfit(xfit, yfit, 2)
        if a != 0:
            pos2 = -b / (2*a)
            if xfit.min() <= pos2 <= xfit.max():
                peak_pos = float(pos2)

    return peak_pos, peak_int

def to_excel_bytes(df: pd.DataFrame) -> bytes:
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="result")
    return bio.getvalue()

# -------------------- UI --------------------
st.title("Raman Spectra Web Tool (txt / Excel)")

with st.sidebar:
    st.header("Input")
    files = st.file_uploader("Upload txt/xlsx (multiple)", type=["txt", "csv", "dat", "xlsx", "xls"], accept_multiple_files=True)

    st.header("Range & Normalize")
    x_min = st.number_input("x_min (cm⁻¹)", value=200.0)
    x_max = st.number_input("x_max (cm⁻¹)", value=2000.0)

    norm_method = st.selectbox("Normalization", ["maxmin", "max", "vector"], index=0)
    norm_on_range = st.checkbox("Normalize using only selected range", value=True)

    st.header("Peak settings")
    target_peak = st.number_input("Target peak x0 (cm⁻¹)", value=520.0)
    tol = st.number_input("Tolerance ±tol (cm⁻¹)", value=8.0, min_value=0.1)

    do_smooth = st.checkbox("Smoothing (Savitzky-Golay)", value=True)
    win = st.number_input("SG window (odd)", value=11, min_value=3, step=2)
    poly = st.number_input("SG poly", value=3, min_value=2, max_value=6)

    st.caption("find_peaks params (optional)")
    prominence = st.number_input("prominence (0 = off)", value=0.02, min_value=0.0)
    height = st.number_input("height (0 = off)", value=0.0, min_value=0.0)
    distance = st.number_input("distance (points, 0 = off)", value=0, min_value=0)

    st.header("Ratio (optional)")
    use_ratio = st.checkbox("Compute I(p1)/I(p2)", value=False)
    p1 = st.number_input("p1 (cm⁻¹)", value=520.0)
    p2 = st.number_input("p2 (cm⁻¹)", value=1000.0)

    st.header("Excel format")
    excel_pairs = st.checkbox("Excel: every 2 columns = 1 spectrum", value=True)

# -------------------- processing --------------------
if not files:
    st.info("Upload files to start.")
    st.stop()

all_rows = []
plot_data = []

prom_val = None if prominence == 0 else float(prominence)
height_val = None if height == 0 else float(height)
dist_val = None if distance == 0 else int(distance)

for f in files:
    fname = f.name
    try:
        if fname.lower().endswith((".xlsx", ".xls")):
            spectra = _read_excel(f, mode_pairs=excel_pairs)
            for spec_name, df in spectra:
                if len(df) < 5:
                    continue
                x = df["x"].to_numpy(float)
                y = df["y"].to_numpy(float)

                # crop
                xc, yc = crop_range(x, y, x_min, x_max)
                if len(xc) < 5:
                    continue

                # normalize
                if norm_on_range:
                    yn = normalize(yc, norm_method)
                else:
                    yn_full = normalize(y, norm_method)
                    # map back to range
                    m = (x >= x_min) & (x <= x_max)
                    yn = yn_full[m]

                pk = find_peak_near(xc, yn, target_peak, tol, prom_val, height_val, dist_val, do_smooth, int(win), int(poly))
                row = {"file": fname, "spectrum": spec_name, "peak_pos": None, "peak_int": None, "ratio": None}
                if pk is not None:
                    row["peak_pos"], row["peak_int"] = pk

                if use_ratio:
                    r1 = find_peak_near(xc, yn, p1, tol, prom_val, height_val, dist_val, do_smooth, int(win), int(poly))
                    r2 = find_peak_near(xc, yn, p2, tol, prom_val, height_val, dist_val, do_smooth, int(win), int(poly))
                    if (r1 is not None) and (r2 is not None) and (r2[1] != 0):
                        row["ratio"] = r1[1] / r2[1]

                all_rows.append(row)
                plot_data.append((f"{fname} | {spec_name}", xc, yn, pk))

        else:
            df = _read_txt(f)
            x = df["x"].to_numpy(float)
            y = df["y"].to_numpy(float)

            xc, yc = crop_range(x, y, x_min, x_max)
            if len(xc) < 5:
                continue

            yn = normalize(yc if norm_on_range else y, norm_method)
            if not norm_on_range:
                yn = yn[(x >= x_min) & (x <= x_max)]

            pk = find_peak_near(xc, yn, target_peak, tol, prom_val, height_val, dist_val, do_smooth, int(win), int(poly))
            row = {"file": fname, "spectrum": "1", "peak_pos": None, "peak_int": None, "ratio": None}
            if pk is not None:
                row["peak_pos"], row["peak_int"] = pk

            if use_ratio:
                r1 = find_peak_near(xc, yn, p1, tol, prom_val, height_val, dist_val, do_smooth, int(win), int(poly))
                r2 = find_peak_near(xc, yn, p2, tol, prom_val, height_val, dist_val, do_smooth, int(win), int(poly))
                if (r1 is not None) and (r2 is not None) and (r2[1] != 0):
                    row["ratio"] = r1[1] / r2[1]

            all_rows.append(row)
            plot_data.append((fname, xc, yn, pk))

    except Exception as e:
        all_rows.append({"file": fname, "spectrum": "ERROR", "peak_pos": None, "peak_int": None, "ratio": None})
        st.warning(f"Failed to parse {fname}: {e}")

res = pd.DataFrame(all_rows)

# ref compare
if not res.empty:
    # choose first valid peak as reference
    valid = res.dropna(subset=["peak_pos", "peak_int"])
    if len(valid) > 0:
        ref_pos = float(valid.iloc[0]["peak_pos"])
        ref_int = float(valid.iloc[0]["peak_int"])
        res["d_pos_vs_ref"] = res["peak_pos"] - ref_pos
        res["d_int_vs_ref"] = res["peak_int"] - ref_int
    else:
        res["d_pos_vs_ref"] = np.nan
        res["d_int_vs_ref"] = np.nan

# -------------------- output --------------------
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Results table")
    st.dataframe(res, use_container_width=True)

    xlsx_bytes = to_excel_bytes(res)
    st.download_button(
        "Download results.xlsx",
        data=xlsx_bytes,
        file_name="results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

with col2:
    st.subheader("Overlay plot (normalized)")
    fig = plt.figure()
    ax = fig.add_subplot(111)
    for name, x, y, pk in plot_data:
        ax.plot(x, y, label=name)
        if pk is not None:
            ax.scatter([pk[0]], [pk[1]], marker="x")
    ax.set_xlabel("Raman shift (cm⁻¹)")
    ax.set_ylabel("Normalized intensity")
    ax.set_xlim(x_min, x_max)
    ax.legend(fontsize=8)
    st.pyplot(fig, clear_figure=True)
