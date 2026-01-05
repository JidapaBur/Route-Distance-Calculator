import io
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Route Distance Calculator", layout="wide")
st.title("🧭 Route Distance Calculator (from Distance Matrix)")

st.markdown("""
อัปโหลด 2 ไฟล์:
1) **Distance Matrix** (wide หรือ long)  
2) **Route/Plan File** ที่มีคอลัมน์ **From** และ **To** (อย่างตัวอย่างของคุณ)

ระบบจะเติมคอลัมน์ **Distance_km** และสรุประยะทางให้
""")

# -------------------------
# Helpers
# -------------------------
def clean_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.replace("\n", "")
        .str.upper()
        .str.replace(" ", "_")
    )
    return df

def normalize_code(x):
    """Make store codes comparable (handles numbers like 150.0, strings, spaces)."""
    if pd.isna(x):
        return None
    s = str(x).strip()
    # convert float-like "150.0" to "150"
    if s.endswith(".0"):
        s = s[:-2]
    return s

def matrix_wide_to_long(dm: pd.DataFrame, from_col="FROM") -> pd.DataFrame:
    """Convert wide matrix (index=FROM, columns=TO) to long format safely."""
    dm = dm.copy()
    # Ensure first column could be FROM if it's not index already
    if from_col in dm.columns:
        dm[from_col] = dm[from_col].map(normalize_code)
        dm = dm.set_index(from_col)
    dm.index = dm.index.map(normalize_code)
    dm.columns = [normalize_code(c) for c in dm.columns]

    long_df = pd.DataFrame({
        "FROM": np.repeat(dm.index.to_numpy(), len(dm.columns)),
        "TO": np.tile(np.array(dm.columns), len(dm.index)),
        "DISTANCE_KM": dm.to_numpy().reshape(-1),
    })
    long_df["DISTANCE_KM"] = pd.to_numeric(long_df["DISTANCE_KM"], errors="coerce")
    return long_df.dropna(subset=["FROM", "TO", "DISTANCE_KM"])

def detect_distance_matrix_type(dm: pd.DataFrame) -> str:
    """Return 'long' or 'wide'"""
    cols = set(dm.columns)
    if {"FROM", "TO"}.issubset(cols):
        # if it also has distance column
        if any(c in cols for c in ["DISTANCE_KM", "DIST_KM", "DISTANCE", "KM"]):
            return "long"
    return "wide"

def ensure_long_distance(dm_raw: pd.DataFrame) -> pd.DataFrame:
    dm = clean_cols(dm_raw)

    t = detect_distance_matrix_type(dm)

    if t == "long":
        # pick distance column
        dist_col = None
        for c in ["DISTANCE_KM", "DIST_KM", "DISTANCE", "KM"]:
            if c in dm.columns:
                dist_col = c
                break
        if dist_col is None:
            raise ValueError("Distance matrix is long format but no distance column found (DISTANCE_KM / DIST_KM / DISTANCE / KM).")

        out = dm[["FROM", "TO", dist_col]].copy()
        out["FROM"] = out["FROM"].map(normalize_code)
        out["TO"] = out["TO"].map(normalize_code)
        out = out.rename(columns={dist_col: "DISTANCE_KM"})
        out["DISTANCE_KM"] = pd.to_numeric(out["DISTANCE_KM"], errors="coerce")
        out = out.dropna(subset=["FROM", "TO", "DISTANCE_KM"])
        return out

    # wide format
    # Try common patterns:
    # - first column is FROM (like STORE_CODE), rest are TO columns
    # - or index already represents FROM (rare in CSV)
    first_col = dm.columns[0]
    # If first column looks like ID column (not numeric distances), treat as FROM
    # We'll convert wide->long using that first column as FROM
    return matrix_wide_to_long(dm, from_col=first_col)

# -------------------------
# Uploaders
# -------------------------
c1, c2 = st.columns(2)
with c1:
    dm_file = st.file_uploader("1) Upload Distance Matrix (CSV)", type=["csv"])
with c2:
    route_file = st.file_uploader("2) Upload Route/Plan File (CSV)", type=["csv"])

if not dm_file or not route_file:
    st.info("อัปโหลด Distance Matrix และ Route/Plan File เพื่อเริ่มคำนวณ")
    st.stop()

# Load
dm_raw = pd.read_csv(dm_file)
route_raw = pd.read_csv(route_file)

st.subheader("Preview: Route/Plan (raw)")
st.dataframe(route_raw.head(50), use_container_width=True)

# Clean columns
route = clean_cols(route_raw)

# Validate required columns in route
if "FROM" not in route.columns or "TO" not in route.columns:
    st.error("Route/Plan file ต้องมีคอลัมน์ From และ To (case-insensitive). หลัง clean จะต้องเป็น FROM และ TO")
    st.info(f"Columns detected: {route.columns.tolist()}")
    st.stop()

# Normalize route codes
route["FROM"] = route["FROM"].map(normalize_code)
route["TO"] = route["TO"].map(normalize_code)

# Parse distance matrix to long
try:
    dm_long = ensure_long_distance(dm_raw)
except Exception as e:
    st.error(f"Distance Matrix format error: {e}")
    st.stop()

st.subheader("Preview: Distance Matrix (long format used for lookup)")
st.dataframe(dm_long.head(50), use_container_width=True)

# Build lookup dict (fast)
# If duplicates exist, keep the first; you can also choose min/mean
dm_long = dm_long.dropna(subset=["FROM", "TO", "DISTANCE_KM"]).copy()
dm_long["KEY"] = dm_long["FROM"] + "->" + dm_long["TO"]
lookup = dict(zip(dm_long["KEY"], dm_long["DISTANCE_KM"]))

# Lookup distances
route["KEY"] = route["FROM"] + "->" + route["TO"]
route["DISTANCE_KM"] = route["KEY"].map(lookup)

# If symmetric matrix and missing, try reverse lookup
missing_mask = route["DISTANCE_KM"].isna()
route.loc[missing_mask, "DISTANCE_KM"] = (
    route.loc[missing_mask, "TO"] + "->" + route.loc[missing_mask, "FROM"]
).map(lookup)

# Report missing
missing = route[route["DISTANCE_KM"].isna()].copy()

st.subheader("✅ Result: Route with Distance_km")
st.dataframe(route.drop(columns=["KEY"]).head(300), use_container_width=True)

total_dist = route["DISTANCE_KM"].sum(skipna=True)
st.metric("Total Distance (km)", f"{total_dist:,.2f}")

if len(missing) > 0:
    st.warning(f"⚠️ Found {len(missing)} rows that cannot be matched with distance matrix (Distance_km = NaN). Showing first 50:")
    st.dataframe(missing.drop(columns=["KEY"]).head(50), use_container_width=True)

# -------------------------
# Summary Pivot
# -------------------------
st.subheader("📊 Summary")
group_cols = []
for c in ["TYPE1", "TYPE2", "AREA", "DROP"]:
    if c in route.columns:
        group_cols.append(c)

if group_cols:
    grp = route.groupby(group_cols, dropna=False)["DISTANCE_KM"].sum().reset_index()
    st.dataframe(grp.sort_values("DISTANCE_KM", ascending=False).head(200), use_container_width=True)
else:
    st.info("ไม่พบคอลัมน์ TYPE1/TYPE2/AREA/DROP ในไฟล์ route จึงยังไม่ทำ summary grouping")

# -------------------------
# Download
# -------------------------
st.subheader("⬇️ Download")
out_csv = route.drop(columns=["KEY"]).to_csv(index=False).encode("utf-8")
st.download_button("Download Route with Distance (CSV)", out_csv, "route_with_distance.csv", "text/csv")

output = io.BytesIO()
with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
    route.drop(columns=["KEY"]).to_excel(writer, sheet_name="route_with_distance", index=False)
    dm_long.drop(columns=["KEY"], errors="ignore").to_excel(writer, sheet_name="distance_long_used", index=False)
    if group_cols:
        grp.to_excel(writer, sheet_name="summary", index=False)

st.download_button(
    "Download Excel (route + distance + summary)",
    data=output.getvalue(),
    file_name="route_distance_output.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
