import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy.signal import find_peaks, savgol_filter

st.set_page_config(page_title="Raman Tool", layout="wide")


# -------------------- helpers --------------------
def _read_txt(file) -> pd.DataFrame:
    """
    更鲁棒的 txt 读取：
    - 自动 utf-8 / gbk 解码
    - 正则分隔符：空格/Tab/逗号/分号都当分隔符
    - 自动丢掉非数值行/表头
    """
    raw = file.getvalue()
    try:
        text = raw.decode("utf-8")
    except Exception:
        text = raw.decode("gbk", errors="ignore")

    df = pd.read_csv(
        io.StringIO(text),
        comment="#",
        header=None,
        sep=r"[\s,;]+",   # ✅ 支持 空格/Tab/逗号/分号
        engine="python",
    )

    df = df.dropna(how="all")
    df = df.iloc[:, :2]  # 只取前两列
    df.columns = ["x", "y"]

    df["x"] = pd.to_numeric(df["x"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna()

    df = df.sort_values("x").reset_index(drop=True)
    return df


def _read_excel_pairs(file) -> list:
    """每两列一条谱：(x,y),(x,y)... -> [(spec_name, df[x,y])]"""
    raw = pd.read_excel(file, sheet_name=0)
    raw = raw.dropna(how="all")
    for c in raw.columns:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")

    cols = list(raw.columns)
    spectra = []
    for i in range(0, len(cols) - 1, 2):
        c1, c2 = cols[i], cols[i + 1]
        df = raw[[c1, c2]].dropna()
        df.columns = ["x", "y"]
        df = df.sort_values("x").reset_index(drop=True)
        spectra.append((f"{c1}-{c2}", df))
    return spectra


def _read_excel_shared_x(file) -> list:
    """第一列是 x，后面每列是 y：x + y1 + y2 + ... -> [(spec_name, df[x,y])]"""
    raw = pd.read_excel(file, sheet_name=0)
    raw = raw.dropna(how="all")
    for c in raw.columns:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")

    cols = list(raw.columns)
    if len(cols) < 2:
        return []

    xcol = cols[0]
    spectra = []
    for ycol in cols[1:]:
        df = raw[[xcol, ycol]].dropna()
        df.columns = ["x", "y"]
        df = df.sort_values("x").reset_index(drop=True)
        spectra.append((str(ycol), df))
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


def find_peak_near(
    x, y, x0, tol,
    prominence=None, height=None, distance=None,
    do_smooth=True, win=11, poly=3
):
    x = np.asarray(x, float)
    y = np.asarray(y, float)

    m = (x >= x0 - tol) & (x <= x0 + tol)
    if np.sum(m) < 5:
        return None

    xx, yy = x[m], y[m]
    yy_s = smooth_if_needed(yy, do_smooth, win, poly)

    peaks, props = find_peaks(yy_s, prominence=prominence, height=height, distance=distance)
    if len(peaks) == 0:
        return None

    idx = peaks[np.argmin(np.abs(xx[peaks] - x0))]
    peak_pos = float(xx[idx])
    peak_int = float(yy[idx])  # 归一化强度

    # 二次拟合微调峰位（3点）
    if 1 <= idx < len(xx) - 1:
        xfit = xx[idx - 1: idx + 2]
        yfit = yy_s[idx - 1: idx + 2]
        a, b, c = np.polyfit(xfit, yfit, 2)
        if a != 0:
            pos2 = -b / (2 * a)
            if xfit.min() <= pos2 <= xfit.max():
                peak_pos = float(pos2)

    return peak_pos, peak_int


def to_excel_bytes(df: pd.DataFrame, sheet_name="sheet") -> bytes:
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name)
    return bio.getvalue()


def suggest_peaks(x, y, do_smooth=True, win=11, poly=3, top_n=8):
    """
    给“第一条谱”推荐峰：按 prominence 从大到小排序。
    y 应该是归一化后的 y。
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ys = smooth_if_needed(y, do_smooth, win, poly)

    peaks, props = find_peaks(ys, prominence=0.01)
    if len(peaks) == 0:
        return pd.DataFrame(columns=["peak_pos", "peak_int", "prominence"])

    prom = props.get("prominences", np.zeros(len(peaks)))
    df = pd.DataFrame({
        "peak_pos": x[peaks],
        "peak_int": y[peaks],
        "prominence": prom
    }).sort_values("prominence", ascending=False).head(int(top_n))

    df["peak_pos"] = df["peak_pos"].astype(float).round(3)
    df["peak_int"] = df["peak_int"].astype(float).round(4)
    df["prominence"] = df["prominence"].astype(float).round(4)
    return df.reset_index(drop=True)


# -------------------- UI --------------------
st.title("Raman Spectra Web Tool (txt / Excel)")

with st.sidebar:
    st.header("Input")
    files = st.file_uploader(
        "Upload txt/xlsx (multiple)",
        type=["txt", "csv", "dat", "xlsx", "xls"],
        accept_multiple_files=True
    )

    # ---------- 文件顺序：上移/下移 ----------
    ordered_files = []
    if files:
        file_ids = [f"{i}::{f.name}" for i, f in enumerate(files)]
        id_to_file = {f"{i}::{f.name}": f for i, f in enumerate(files)}

        if "file_order" not in st.session_state:
            st.session_state.file_order = file_ids.copy()
        else:
            old = [fid for fid in st.session_state.file_order if fid in file_ids]
            new = [fid for fid in file_ids if fid not in old]
            st.session_state.file_order = old + new

        st.header("File order (调整顺序)")
        display_names = [fid.split("::", 1)[1] for fid in st.session_state.file_order]
        selected = st.selectbox(
            "Select a file",
            options=list(range(len(display_names))),
            format_func=lambda i: display_names[i]
        )

        c1, c2, c3, c4 = st.columns(4)
        if c1.button("⬆️ 上移"):
            i = selected
            if i > 0:
                L = st.session_state.file_order
                L[i - 1], L[i] = L[i], L[i - 1]
                st.session_state.file_order = L

        if c2.button("⬇️ 下移"):
            i = selected
            L = st.session_state.file_order
            if i < len(L) - 1:
                L[i + 1], L[i] = L[i], L[i + 1]
                st.session_state.file_order = L

        if c3.button("⏫ 置顶"):
            i = selected
            L = st.session_state.file_order
            if 0 <= i < len(L):
                item = L.pop(i)
                L.insert(0, item)
                st.session_state.file_order = L

        if c4.button("⏬ 置底"):
            i = selected
            L = st.session_state.file_order
            if 0 <= i < len(L):
                item = L.pop(i)
                L.append(item)
                st.session_state.file_order = L

        ordered_files = [id_to_file[fid] for fid in st.session_state.file_order if fid in id_to_file]

    st.header("Range & Normalize")
    x_min = st.number_input("x_min (cm⁻¹)", value=100.0)
    x_max = st.number_input("x_max (cm⁻¹)", value=1000.0)

    norm_method = st.selectbox("Normalization", ["maxmin", "max", "vector"], index=0)
    norm_on_range = st.checkbox("Normalize using only selected range", value=True)

    st.header("Excel format")
    excel_mode = st.selectbox(
        "Excel mode",
        ["Pairs: (x,y)(x,y)...", "Shared X: x + many y columns"],
        index=0
    )

    st.header("Peak settings")
    do_smooth = st.checkbox("Smoothing (Savitzky-Golay)", value=True)
    win = st.number_input("SG window (odd)", value=11, min_value=3, step=2)
    poly = st.number_input("SG poly", value=3, min_value=2, max_value=6)

    st.caption("find_peaks params (optional)")
    prominence = st.number_input("prominence (0 = off)", value=0.02, min_value=0.0)
    height = st.number_input("height (0 = off)", value=0.0, min_value=0.0)
    distance = st.number_input("distance (points, 0 = off)", value=0, min_value=0)

    tol = st.number_input("Tolerance ±tol (cm⁻¹)", value=8.0, min_value=0.1)

    st.header("Peak helper (自动推荐峰)")
    top_n = st.number_input("Suggest top N peaks", value=8, min_value=3, max_value=30)
    use_suggest_target = st.checkbox("Use suggested peak as target_peak", value=False)
    use_suggest_p1p2 = st.checkbox("Use suggested peaks for p1/p2", value=False)

    target_peak = st.number_input("Target peak x0 (cm⁻¹)", value=520.0)
    use_ratio = st.checkbox("Compute I(p1)/I(p2)", value=False)
    p1 = st.number_input("p1 (cm⁻¹)", value=520.0)
    p2 = st.number_input("p2 (cm⁻¹)", value=1000.0)

    st.header("Plot")
    plot_mode = st.selectbox("Plot mode", ["Stacked (堆叠)", "Overlay (叠加)"], index=0)
    stacked_plot = (plot_mode.startswith("Stacked"))
    stack_gap = st.number_input("Stack gap (堆叠间距)", value=1.2, min_value=0.0, step=0.1)

    show_legend = st.checkbox("Show legend", value=False)
    legend_max = st.number_input("Legend max entries", value=12, min_value=1, max_value=60)

    st.subheader("Colors")
    cmap_name = st.selectbox("Colormap", ["Greens", "viridis", "plasma", "Blues", "turbo"], index=0)
    cmap_reverse = st.checkbox("Reverse colormap", value=False)
    cmin, cmax = st.slider("Color range (避免发白)", 0.0, 1.0, (0.25, 0.95), 0.01)

    st.header("Export (Origin wide table)")
    xgrid_mode = st.selectbox("Common X for wide export", ["Use first spectrum X", "Uniform grid"], index=0)
    grid_step = st.number_input("Grid step (cm⁻¹) if Uniform grid", value=1.0, min_value=0.1, step=0.1)


# -------------------- processing --------------------
if not files:
    st.info("Upload files to start.")
    st.stop()

if not ordered_files:
    ordered_files = files

prom_val = None if prominence == 0 else float(prominence)
height_val = None if height == 0 else float(height)
dist_val = None if distance == 0 else int(distance)

# ---- Peak helper：用第一条文件做推荐 ----
suggest_df = None
if ordered_files:
    first = ordered_files[0]
    try:
        if first.name.lower().endswith((".xlsx", ".xls")):
            spectra0 = _read_excel_pairs(first) if excel_mode.startswith("Pairs") else _read_excel_shared_x(first)
            if spectra0:
                _, df0 = spectra0[0]
                x0 = df0["x"].to_numpy(float)
                y0 = df0["y"].to_numpy(float)
            else:
                x0, y0 = None, None
        else:
            df0 = _read_txt(first)
            x0 = df0["x"].to_numpy(float)
            y0 = df0["y"].to_numpy(float)

        if x0 is not None:
            order = np.argsort(x0)
            x0 = x0[order]
            y0 = y0[order]
            xc0, yc0 = crop_range(x0, y0, x_min, x_max)
            if len(xc0) >= 5:
                yn0 = normalize(yc0, norm_method) if norm_on_range else normalize(y0, norm_method)[(x0 >= x_min) & (x0 <= x_max)]
                suggest_df = suggest_peaks(xc0, yn0, do_smooth=do_smooth, win=int(win), poly=int(poly), top_n=int(top_n))
    except Exception:
        suggest_df = None

suggest_choices = []
if suggest_df is not None and len(suggest_df) > 0:
    suggest_choices = [float(v) for v in suggest_df["peak_pos"].tolist()]

if suggest_df is not None and len(suggest_df) > 0:
    st.subheader("Suggested peaks from FIRST spectrum (按 prominence 排序)")
    st.dataframe(suggest_df, use_container_width=True)

    cA, cB, cC = st.columns(3)
    with cA:
        sel_target = st.selectbox("Pick target_peak from suggestions", options=suggest_choices, index=0)
    with cB:
        sel_p1 = st.selectbox("Pick p1 from suggestions", options=suggest_choices, index=0)
    with cC:
        sel_p2 = st.selectbox("Pick p2 from suggestions", options=suggest_choices, index=min(1, len(suggest_choices)-1))

    if use_suggest_target:
        target_peak = float(sel_target)
    if use_suggest_p1p2:
        p1 = float(sel_p1)
        p2 = float(sel_p2)
else:
    st.info("Peak helper: No peaks suggested (maybe range too narrow / data too noisy).")

# ---- 主处理 ----
all_rows = []
plot_data = []

norm_wide_dict = {}
base_x = None

if xgrid_mode == "Uniform grid":
    base_x = np.arange(x_min, x_max + grid_step * 0.5, grid_step, dtype=float)
    norm_wide_dict["x"] = base_x

processed_count = 0
skipped_count = 0


def process_one_spectrum(x, y, fname, spec_id):
    global base_x, norm_wide_dict, processed_count, skipped_count

    x = np.asarray(x, float)
    y = np.asarray(y, float)

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    xc, yc = crop_range(x, y, x_min, x_max)
    if len(xc) < 5:
        skipped_count += 1
        all_rows.append({
            "file": fname,
            "spectrum": spec_id,
            "peak_pos": None,
            "peak_int": None,
            "ratio": None,
            "note": f"SKIPPED: not enough points in range [{x_min},{x_max}]"
        })
        return

    yn = normalize(yc, norm_method) if norm_on_range else normalize(y, norm_method)[(x >= x_min) & (x <= x_max)]

    pk = find_peak_near(
        xc, yn, target_peak, tol,
        prominence=prom_val, height=height_val, distance=dist_val,
        do_smooth=do_smooth, win=int(win), poly=int(poly)
    )

    row = {
        "file": fname,
        "spectrum": spec_id,
        "peak_pos": None,
        "peak_int": None,
        "ratio": None,
        "note": ""
    }
    if pk is not None:
        row["peak_pos"], row["peak_int"] = pk
    else:
        row["note"] = "target_peak not found (try lower prominence or larger tol)"

    if use_ratio:
        r1 = find_peak_near(xc, yn, p1, tol, prom_val, height_val, dist_val, do_smooth, int(win), int(poly))
        r2 = find_peak_near(xc, yn, p2, tol, prom_val, height_val, dist_val, do_smooth, int(win), int(poly))
        if (r1 is not None) and (r2 is not None) and (r2[1] != 0):
            row["ratio"] = r1[1] / r2[1]
        else:
            row["note"] = (row["note"] + " | " if row["note"] else "") + "ratio: p1/p2 peak not found"

    all_rows.append(row)
    processed_count += 1

    label = f"{fname} | {spec_id}"
    plot_data.append((label, xc, yn, pk))

    if xgrid_mode == "Use first spectrum X" and base_x is None:
        base_x = xc.copy()
        norm_wide_dict["x"] = base_x

    if base_x is not None:
        y_interp = np.interp(base_x, xc, yn, left=np.nan, right=np.nan)
        norm_wide_dict[label] = y_interp


for f in ordered_files:
    fname = f.name
    try:
        if fname.lower().endswith((".xlsx", ".xls")):
            spectra = _read_excel_pairs(f) if excel_mode.startswith("Pairs") else _read_excel_shared_x(f)
            if not spectra:
                skipped_count += 1
                all_rows.append({"file": fname, "spectrum": "ERROR", "peak_pos": None, "peak_int": None, "ratio": None,
                                 "note": "ERROR: Excel parsed no spectra (check Excel mode)"})
                continue
            for spec_name, df in spectra:
                if len(df) < 5:
                    skipped_count += 1
                    all_rows.append({"file": fname, "spectrum": spec_name, "peak_pos": None, "peak_int": None, "ratio": None,
                                     "note": "SKIPPED: empty/invalid spectrum in Excel"})
                    continue
                process_one_spectrum(df["x"].to_numpy(float), df["y"].to_numpy(float), fname, spec_name)
        else:
            df = _read_txt(f)
            if len(df) < 5:
                skipped_count += 1
                all_rows.append({"file": fname, "spectrum": "1", "peak_pos": None, "peak_int": None, "ratio": None,
                                 "note": "SKIPPED: txt has too few valid rows"})
                continue
            process_one_spectrum(df["x"].to_numpy(float), df["y"].to_numpy(float), fname, "1")

    except Exception as e:
        skipped_count += 1
        all_rows.append({"file": fname, "spectrum": "ERROR", "peak_pos": None, "peak_int": None, "ratio": None,
                         "note": f"ERROR: {e}"})


res = pd.DataFrame(all_rows)

if not res.empty:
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
    st.subheader("Status")
    st.write(f"Processed spectra: **{processed_count}**  |  Skipped/Errors: **{skipped_count}**")

    st.subheader("Results table")
    cols = [c for c in res.columns if c != "note"] + (["note"] if "note" in res.columns else [])
    st.dataframe(res[cols], use_container_width=True)

    st.download_button(
        "Download results.xlsx",
        data=to_excel_bytes(res[cols], sheet_name="result"),
        file_name="results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.subheader("Normalized data for Origin (Wide format)")
    if base_x is not None and len(norm_wide_dict) > 1:
        norm_wide_df = pd.DataFrame(norm_wide_dict)
        st.write("Preview (top 200 rows):")
        st.dataframe(norm_wide_df.head(200), use_container_width=True)

        st.download_button(
            "Download normalized_wide.csv",
            data=norm_wide_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="normalized_wide.csv",
            mime="text/csv",
        )

        st.download_button(
            "Download normalized_wide.xlsx",
            data=to_excel_bytes(norm_wide_df, sheet_name="normalized_wide"),
            file_name="normalized_wide.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    else:
        st.info("No wide-format data yet (need at least 1 spectrum with data in the selected range).")

with col2:
    st.subheader("Plot (stacked/overlay + gradient)")

    fig = plt.figure(figsize=(9, 5))
    ax = fig.add_subplot(111)

    n = max(len(plot_data), 1)
    cmap_obj = cm.get_cmap(cmap_name)

    vals = np.linspace(float(cmin), float(cmax), n)
    if cmap_reverse:
        vals = vals[::-1]

    for i, (name, x, y, pk) in enumerate(plot_data):
        offset = i * stack_gap if stacked_plot else 0.0
        color = cmap_obj(vals[i])

        ax.plot(x, y + offset, color=color, linewidth=2.2, label=name)

        if pk is not None:
            ax.scatter([pk[0]], [pk[1] + offset], color=color, marker="x")

    ax.set_xlabel("Raman shift (cm⁻¹)")
    ax.set_ylabel("Normalized intensity" + (" + offset" if stacked_plot else ""))
    ax.set_xlim(x_min, x_max)
    ax.grid(False)
    fig.tight_layout()

    if show_legend:
        handles, labels = ax.get_legend_handles_labels()
        if len(handles) > int(legend_max):
            handles = handles[:int(legend_max)]
            labels = labels[:int(legend_max)]
        ax.legend(handles, labels, fontsize=8, loc="best")

    st.pyplot(fig, clear_figure=True)
