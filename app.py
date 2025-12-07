"""
Streamlit  –  Full-ETL  +  HR-Report  +  Prediction  +  AUTO-MAIL  +  Dashboard

"""

# ---------------------------------------------------------
# 0. Imports
# ---------------------------------------------------------
import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import tempfile
import os
import io
import smtplib
from datetime import datetime
from pathlib import Path
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email.mime.text import MIMEText
from email import encoders

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.utils import get_column_letter

import unicodedata
import re
import warnings
from tqdm import tqdm
import plotly.express as px
import plotly.graph_objects as go

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)

# ---------------------------------------------------------
# 1. CONFIG
# ---------------------------------------------------------
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT   = 587
SENDER_EMAIL = st.secrets.get("SENDER_EMAIL", "harkorladey1@gmail.com")
SENDER_PW    = st.secrets.get("SENDER_PW",    "xyky umbb hjml idqu")
RECIPIENT    = st.secrets.get("RECIPIENT",    "akoladehabeebat7@yahoo.com") 

TODAY        = pd.Timestamp("2025-11-10")
CUTOFF_MONTH = (pd.Timestamp.now() - pd.DateOffset(years=1)).strftime('%Y-%m')

# ---------------------------------------------------------
# 2. ETL PIPELINE
# ---------------------------------------------------------
def etl_pipeline(
    source_path: str,
    is_csv: bool = True,
    table_name: str = None,
    datetime_columns: list = None,
    numeric_columns_for_outliers: list = None,
    numeric_columns_for_standardization: list = None,
    numeric_prep_columns: list = None,
    categorical_columns: list = None,
    output_path: str = 'cleaned_data.csv',
    fill_datetime_na_with: datetime = None,
    type_conversions: dict = None,
    normalize_text: bool = True,
    remove_patterns: list = None,
    auto_create_table: bool = False,
    source_csv_for_create: str = None
):
    datetime_columns = datetime_columns or []
    numeric_columns_for_outliers = numeric_columns_for_outliers or []
    numeric_columns_for_standardization = numeric_columns_for_standardization or []
    numeric_prep_columns = numeric_prep_columns or []
    categorical_columns = categorical_columns or []
    type_conversions = type_conversions or {}
    remove_patterns = remove_patterns or []

    # auto-create DB if requested
    if not is_csv and auto_create_table and source_csv_for_create:
        if Path(source_path).exists() and not auto_create_table:
            pass
        else:
            df_seed = pd.read_csv(source_csv_for_create)
            conn = sqlite3.connect(source_path)
            df_seed.to_sql(table_name, conn, if_exists='replace', index=False)
            conn.close()

    # extraction
    if is_csv:
        df = pd.read_csv(source_path, keep_default_na=False,
                         na_values=['', 'nan', 'NULL', 'NaN', 'NONE', 'None', '🎲', 'NAN'],
                         low_memory=False)
    else:
        if table_name is None:
            raise ValueError("table_name required for SQLite.")
        conn = sqlite3.connect(source_path)
        quoted_name = conn.execute("SELECT quote(?)", (table_name,)).fetchone()[0]
        df = pd.read_sql_query(f"SELECT * FROM {quoted_name}", conn)
        conn.close()

    # transformation
    obj_cols = df.select_dtypes(include=['object']).columns
    if normalize_text:
        df[obj_cols] = df[obj_cols].apply(
            lambda s: s.apply(lambda x: unicodedata.normalize('NFKC', str(x)).strip())
        )
    df[obj_cols] = df[obj_cols].replace('nan', 'Unknown')

    if remove_patterns:
        big_pat = '|'.join(f'(?:{re.escape(p)})' for p in remove_patterns)
        df[obj_cols] = df[obj_cols].apply(
            lambda s: s.str.replace(big_pat, '', regex=True).str.strip()
        )

    for col in numeric_prep_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    for col in datetime_columns:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')

    for col in df.columns:
        if col in numeric_prep_columns:
            df[col] = df[col].fillna(df[col].median())
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].fillna(fill_datetime_na_with or TODAY)
        else:
            if col == 'category':
                df[col] = df[col].replace({'None': 'Unknown', '': 'Unknown', 'nan': 'Unknown',
                                           'NONE': 'Unknown', 'NULL': 'Unknown', 'NAN': 'Unknown',
                                           '🎲': 'Unknown', 'UNKNOWN': 'Unknown'}).fillna('Unknown')
                mode_val = df[col].mode()
                fill_mode = mode_val[0].upper() if not mode_val.empty else 'Unknown'
                df[col] = df[col].replace({'Unknown': fill_mode}).fillna(fill_mode)
            else:
                mode_val = df[col].mode()
                fill = mode_val[0] if not mode_val.empty else 'Unknown'
                df[col] = df[col].fillna(fill)

    for col in numeric_columns_for_outliers:
        if pd.api.types.is_numeric_dtype(df[col]):
            q1, q3 = df[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            mask = ~df[col].between(q1 - 1.5*iqr, q3 + 1.5*iqr)
            n_out = mask.sum()
            if n_out:
                print(f'{col}: clipped {n_out} outliers ({n_out/len(df):.1%})')
                df[col] = np.clip(df[col], q1 - 1.5*iqr, q3 + 1.5*iqr)

    df = df.infer_objects()

    scaler_stats = {}
    for col in numeric_columns_for_standardization:
        if pd.api.types.is_numeric_dtype(df[col]):
            mu, sigma = df[col].mean(), df[col].std()
            if sigma > 0:
                df[col] = (df[col] - mu) / sigma
                scaler_stats[col] = {'mean': mu, 'scale': sigma}

    df = df.drop_duplicates()
    if 'name' in df.columns:
        df['name'] = df['name'].str.title()
    if 'category' in df.columns:
        df['category'] = df['category'].str.upper()

    for col, dtype in (type_conversions or {}).items():
        if col not in df.columns:
            continue
        if dtype == 'int':
            df[col] = df[col].astype('int64')
        elif dtype == 'float':
            df[col] = df[col].astype('float64')
        elif dtype == 'str':
            df[col] = df[col].astype(str)
        elif dtype == 'padded_str':
            df[col] = df[col].astype('int64').astype(str).str.zfill(5)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding='utf-8',
              date_format='%Y-%m-%d %H:%M:%S')
    print(f"\nCleaned data saved to {out_path}")

    loaded_df = pd.read_csv(out_path, encoding='utf-8',
                            parse_dates=datetime_columns)
    return str(out_path), loaded_df

# ---------------------------------------------------------
# 3. SQL-IN-MEMORY
# ---------------------------------------------------------
def df_to_sqlite(df: pd.DataFrame) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    df.to_sql("employees", conn, index=False, if_exists="replace")
    return conn

# ---------------------------------------------------------
# 4. ANALYTICS + MODELS
# ---------------------------------------------------------
def fetch_and_model(conn: sqlite3.Connection):
    df = pd.read_sql_query(
        f"""SELECT *, (julianday('{TODAY.date()}') - julianday(date))/365.25 AS tenure_years
            FROM employees
            WHERE age>0 AND salary>0""", conn)

    overview = categories = hiring = None
    sal_pipe = churn_mod = X_c = None
    mae_sal = r2_sal = 0.
    coefs_churn = pd.DataFrame({'Feature': ['N/A'], 'Log_Odds': [0.]})
    churn_status = "Skipped – only one class"
    risk_prob    = None

    # overview
    overview = pd.DataFrame({
        'Metric': ['Total Employees', 'Avg Salary ($)', 'Avg Age'],
        'Value':  [int(len(df)), int(df.salary.mean()), round(df.age.mean(), 2)]
    })

    # category  --  SAFE COLUMN NAMES
    categories = (df.groupby('category', as_index=False)
                    .agg(count_rec=('salary','size'), avg_salary=('salary','mean')))
    # cast ONLY the numeric aggregates
    categories[['count_rec', 'avg_salary']] = categories[['count_rec', 'avg_salary']].round(0).astype(int)
    categories = categories.sort_values('count_rec', ascending=False)

    # hiring
    hiring = (df.assign(month=pd.to_datetime(df.date).dt.strftime('%Y-%m'))
                .query("month >= @CUTOFF_MONTH")
                .groupby('month').size().reset_index(name='hires'))
    hiring['hires'] = hiring['hires'].astype(int)

    # salary model
    X_s = df[['age','category','tenure_years']]
    y_s = df['salary']
    sal_pipe = Pipeline([
        ('prep', ColumnTransformer([('cat', OneHotEncoder(drop='first'), ['category'])], remainder='passthrough')),
        ('reg',  LinearRegression())
    ])
    X_tr, X_te, y_tr, y_te = train_test_split(X_s, y_s, test_size=.2, random_state=42)
    sal_pipe.fit(X_tr, y_tr)
    mae_sal  = mean_absolute_error(y_te, sal_pipe.predict(X_te))
    r2_sal   = r2_score(y_te, sal_pipe.predict(X_te))

    # churn model
    df['churn_risk'] = (df.tenure_years < 2).astype(int)
    n_high, n_low = df.churn_risk.sum(), len(df) - df.churn_risk.sum()

    if n_high and n_low:
        X_c = pd.get_dummies(df[['age','salary','tenure_years','category']], drop_first=True)
        y_c = df['churn_risk']
        X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(X_c, y_c, test_size=.2,
                                                            random_state=42, stratify=y_c)
        churn_mod = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr_c, y_tr_c)
        roc_auc = roc_auc_score(y_te_c, churn_mod.predict_proba(X_te_c)[:,1])
        coefs_churn = pd.DataFrame({'Feature':X_c.columns, 'Log_Odds':churn_mod.coef_[0]})\
                        .sort_values('Log_Odds', ascending=False)
        churn_status = f"Active – ROC-AUC: {roc_auc:.3f}"

    return (overview, categories, hiring,
            sal_pipe, churn_mod, X_c,
            mae_sal, r2_sal, coefs_churn, churn_status, risk_prob)

# ---------------------------------------------------------
# 5. PDF BUILDER
# ---------------------------------------------------------
def build_pdf(overview, categories, hiring, pred_sal, mae_sal, r2_sal,
              coefs_churn, churn_status, risk_prob):
    pdf_buffer = io.BytesIO()
    doc = SimpleDocTemplate(pdf_buffer, pagesize=letter)
    story = []
    styles = getSampleStyleSheet()

    story.append(Paragraph(f"HR Weekly Report – {datetime.now():%Y-%m-%d}", styles['Title']))
    story.append(Spacer(1, 14))

    story.append(Paragraph("Overview", styles['Heading2']))
    data = [["Metric", "Value"]] + [
        [row.Metric,
         f"{row.Value:,}" if isinstance(row.Value, int) else
         f"${row.Value:,}" if "Salary" in row.Metric else f"{row.Value:.2f}"]
        for _, row in overview.iterrows()
    ]
    tbl = Table(data, colWidths=[2.5*inch, 2*inch])
    tbl.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#2E4057')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
        ('FONTSIZE', (0,1), (-1,-1), 11),
    ]))
    story.append(tbl); story.append(Spacer(1, 16))

    story.append(Paragraph("Category Breakdown", styles['Heading2']))
    cat_data = [["Category", "Count", "Avg Salary ($)"]] + [
        [r.category, f"{int(r.count_rec):,}", f"${int(r.avg_salary):,}"]
        for _, r in categories.iterrows()
    ]
    ctbl = Table(cat_data, colWidths=[1.2*inch, 1.3*inch, 1.8*inch])
    ctbl.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#A9D0F5')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
    ]))
    story.append(ctbl); story.append(Spacer(1, 16))

    story.append(Paragraph("Recent Hiring Trends", styles['Heading2']))
    hdata = [["Month", "Hires"]] + hiring.values.tolist()
    htbl = Table(hdata, colWidths=[1.6*inch, 1.2*inch])
    htbl.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#A8E6A3')),
        ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
    ]))
    story.append(htbl); story.append(Spacer(1, 16))

    story.append(Paragraph("Salary Prediction", styles['Heading2']))
    story.append(Paragraph(
        f"<para><b>Predicted Salary (Age 30, Cat B, 1 yr):</b> ${pred_sal:,}<br/>"
        f"<b>R²:</b> {r2_sal:.3f} | <b>MAE:</b> ${mae_sal:,.0f}</para>",
        styles['Normal']))
    story.append(Spacer(1, 16))

    story.append(Paragraph("Churn Risk Prediction", styles['Heading2']))
    churn_txt = f"<para><b>Status:</b> {churn_status}</para>"
    if risk_prob is not None:
        churn_txt += f"<para><b>Example (25, Cat C, 0.5 yrs):</b> {risk_prob:.1%} risk</para>"
    story.append(Paragraph(churn_txt, styles['Normal']))
    if coefs_churn.iloc[0].Feature != 'N/A':
        top = coefs_churn.head(3)
        cdata = [["Rank", "Factor", "Log Odds"]] + [
            [i+1, row.Feature, f"{row.Log_Odds:.3f}"]
            for i, row in top.iterrows()
        ]
        ctbl2 = Table(cdata, colWidths=[0.8*inch, 2.5*inch, 1.2*inch])
        ctbl2.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#FFB6C1')),
            ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ]))
        story.append(ctbl2)

    doc.build(story)
    pdf_buffer.seek(0)
    return pdf_buffer

# ---------------------------------------------------------
# 6. EXCEL BUILDER
# ---------------------------------------------------------
def build_excel(overview, categories, hiring):
    wb = Workbook()
    ws = wb.active
    ws.title = "HR Report"

    ws["A1"] = "HR Weekly Report"
    ws["B1"] = datetime.now().strftime('%Y-%m-%d')
    for c in ("A1", "B1"):
        ws[c].font = Font(bold=True, size=12)

    ws.append([]); ws.append(["Overview"])
    ws["A3"].font = Font(bold=True, underline="single")
    for _, row in overview.iterrows():
        ws.append([row.Metric, row.Value])

    ws.append([]); ws.append(["Category Breakdown"])
    ws["A{}".format(ws.max_row)].font = Font(bold=True, underline="single")
    hdr = ["Category", "Count", "Avg Salary ($)"]
    ws.append(hdr)
    for h in hdr:
        ws.cell(row=ws.max_row, column=hdr.index(h)+1).font = Font(bold=True)
    for _, r in categories.iterrows():
        ws.append([r.category, int(r.count_rec), int(r.avg_salary)])

    ws.append([]); ws.append(["Recent Hiring Trends"])
    ws["A{}".format(ws.max_row)].font = Font(bold=True, underline="single")
    hhdr = ["Month", "Hires"]
    ws.append(hhdr)
    for h in hhdr:
        ws.cell(row=ws.max_row, column=hhdr.index(h)+1).font = Font(bold=True)
    start_row = ws.max_row + 1
    for _, r in hiring.iterrows():
        ws.append([r.month, int(r.hires)])
    end_row = ws.max_row

    if start_row <= end_row:
        ws.conditional_formatting.add(
            f"B{start_row}:B{end_row}",
            ColorScaleRule(start_type='min', start_color='FEF3CD',
                           mid_type='percentile', mid_value=50, mid_color='FFE699',
                           end_type='max', end_color='D9534F')
        )

    for col in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col)
        max_len = max(len(str(ws.cell(row=row, column=col).value or ""))
                      for row in range(1, ws.max_row + 1))
        ws.column_dimensions[col_letter].width = min(max_len + 2, 50)

    byte = io.BytesIO()
    wb.save(byte)
    byte.seek(0)
    return byte

# ---------------------------------------------------------
# 7. AUTO-MAIL
# ---------------------------------------------------------
def send_mail(pdf_bytes, excel_bytes, pred_sal, churn_st):
    try:
        msg = MIMEMultipart()
        msg['From'] = SENDER_EMAIL
        msg['To']   = RECIPIENT
        msg['Subject']= f"HR Weekly Report – {datetime.now():%d %B %Y}"

        body = f"""
        <p>Good morning,</p>
        <p>Please find attached the <strong>HR Weekly Report</strong> with:</p>
        <ul>
          <li><strong>Predicted Salary</strong> (Age 30, Cat B): ${pred_sal:,}</li>
          <li><strong>Churn Risk</strong>: {churn_st.split(' – ')[1] if ' – ' in churn_st else churn_st}</li>
        </ul>
        <p>Generated on {datetime.now():%Y-%m-%d %H:%M} GMT.</p>
        <p>Best,<br><em>HR Analytics Bot</em></p>
        """
        msg.attach(MIMEText(body, 'html'))

        for filename, byte_data in (("hr_report.pdf", pdf_bytes), ("hr_report.xlsx", excel_bytes)):
            part = MIMEBase('application', 'octet-stream')
            part.set_payload(byte_data.read())
            encoders.encode_base64(part)
            part.add_header('Content-Disposition', f'attachment; filename={filename}')
            msg.attach(part)

        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as srv:
            srv.starttls()
            srv.login(SENDER_EMAIL, SENDER_PW)
            srv.send_message(msg)
        return True
    except Exception as e:
        st.error(f"E-mail failed: {e}")
        return False

# ---------------------------------------------------------
# 8. REPORT GENERATION (re-usable)
# ---------------------------------------------------------
def run_full_report(clean_df):
    """Execute ETL, analytics, PDF, Excel, mail."""
    with st.spinner("Analysing …"):
        conn = df_to_sqlite(clean_df)
        (overview, categories, hiring,
         sal_pipe, churn_mod, X_c,
         mae_sal, r2_sal, coefs_churn, churn_status, risk_prob) = fetch_and_model(conn)
        conn.close()

    # store everything in session_state
    st.session_state.overview      = overview
    st.session_state.categories    = categories
    st.session_state.hiring        = hiring
    st.session_state.sal_pipe      = sal_pipe
    st.session_state.churn_mod     = churn_mod
    st.session_state.X_c           = X_c
    st.session_state.mae_sal       = mae_sal
    st.session_state.r2_sal        = r2_sal
    st.session_state.coefs_churn   = coefs_churn
    st.session_state.churn_status  = churn_status
    st.session_state.risk_prob     = risk_prob
    st.session_state.pred_sal      = int(
        sal_pipe.predict(pd.DataFrame({'age':[30],'category':['B'],'tenure_years':[1.0]}))[0]
    )

    # PDF & Excel buffers
    st.session_state.pdf_bytes   = build_pdf(
        overview, categories, hiring,
        st.session_state.pred_sal, mae_sal, r2_sal,
        coefs_churn, churn_status, risk_prob)
    st.session_state.excel_bytes = build_excel(overview, categories, hiring)

    # mark report as generated
    st.session_state.report_generated = True

# ---------------------------------------------------------
# 9. STREAMLIT UI
# ---------------------------------------------------------
st.set_page_config(page_title="HR Report Generator", layout="wide")
st.title("📊 Full-ETL + HR Weekly Report + Prediction-Tab + AUTO-MAIL + Dashboard")
st.markdown("Upload **CSV**, **Excel** or **SQLite** (`.db`) – get cleaned data + PDF + Excel + **AUTO-e-mail** + **interactive Dashboard**")

uploaded = st.sidebar.file_uploader("Choose file", type=['csv','xlsx','xls','db'])
if uploaded is None:
    st.info("Awaiting file …"); st.stop()

# ---- load -------------------------------------------------
try:
    if uploaded.name.endswith('.csv'):
        raw_df = pd.read_csv(uploaded)
    elif uploaded.name.endswith(('.xlsx','.xls')):
        raw_df = pd.read_excel(uploaded)
    elif uploaded.name.endswith('.db'):
        with tempfile.NamedTemporaryFile(delete=False, suffix='.db') as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name
        raw_df = pd.read_sql_query("SELECT * FROM employees", sqlite3.connect(tmp_path))
        os.unlink(tmp_path)
    else:
        st.error("Unsupported"); st.stop()
except Exception as e:
    st.error(f"Load error: {e}"); st.stop()

st.success(f"Loaded {raw_df.shape[0]} rows × {raw_df.shape[1]} cols")
st.dataframe(raw_df.head())

# ---- clean -------------------------------------------------
with st.spinner("Running full ETL pipeline …"):
    _, clean_df = etl_pipeline(
        source_path=uploaded.name,
        is_csv=uploaded.name.endswith('.csv'),
        table_name='employees' if not uploaded.name.endswith('.csv') else None,
        datetime_columns=['date'],
        numeric_prep_columns=['id','age','salary'],
        numeric_columns_for_outliers=['salary'],
        type_conversions={'id':'padded_str','age':'int','salary':'float'},
        normalize_text=True,
        remove_patterns=[r'🎲',r'Михайлов'],
        output_path='cleaned_data.csv'
    )

st.success(f"Cleaned – {clean_df.shape[0]} rows retained")
st.dataframe(clean_df.head())

csv_buff = io.StringIO()
clean_df.to_csv(csv_buff, index=False)
st.download_button("⬇️ Cleaned CSV", csv_buff.getvalue(), "cleaned_data.csv", mime="text/csv")

# ---- main report generation -------------------------------
if st.button("🚀 Generate HR Report"):
    run_full_report(clean_df)

# ---- show metrics & downloads if report ready -------------
if st.session_state.get("report_generated", False):
    ov = st.session_state.overview
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Employees", f"{ov.iloc[0,1]:,}")
    c2.metric("Average Salary",  f"${ov.iloc[1,1]:,}")
    c3.metric("Average Age",     f"{ov.iloc[2,1]:.2f}")
    pred_sal = st.session_state.pred_sal
    st.metric("Predicted Salary (Age 30, Category B)", f"${pred_sal:,}")
    st.write(f"Salary model – R²: {st.session_state.r2_sal:.3f} | MAE: ${st.session_state.mae_sal:,.0f}")
    st.write(f"Churn risk – {st.session_state.churn_status}")

    # downloads
    pdf_bytes  = st.session_state.pdf_bytes
    excel_bytes= st.session_state.excel_bytes
    st.download_button("⬇️ PDF report",  pdf_bytes,
                       f"hr_weekly_report_{datetime.now():%Y-%m-%d}.pdf", mime="application/pdf")
    st.download_button("⬇️ Excel report", excel_bytes,
                       f"hr_weekly_report_{datetime.now():%Y-%m-%d}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    # ---- sidebar predictor ----------------------------------
    with st.sidebar:
        st.markdown(" 🔮 Predict Salary / Churn")
        age_in    = st.number_input("Age", min_value=18, max_value=70, value=30)
        cat_in    = st.selectbox("Category", sorted(clean_df.category.unique()))
        tenure_in = st.number_input("Tenure (years)", min_value=0., max_value=40., value=1., step=.5)

        if st.button("Predict"):
            # salary
            pred_df = pd.DataFrame({'age':[age_in], 'category':[cat_in], 'tenure_years':[tenure_in]})
            sal_pred = int(st.session_state.sal_pipe.predict(pred_df)[0])
            st.write(f"**Predicted Salary:** ${sal_pred:,}")

            # churn
            if st.session_state.churn_mod is not None:
                churn_df = pd.DataFrame({'age':[age_in], 'salary':[clean_df.salary.median()],
                                         'tenure_years':[tenure_in], f'category_{cat_in}':[1]})
                churn_df = churn_df.reindex(columns=st.session_state.X_c.columns, fill_value=0)
                risk = st.session_state.churn_mod.predict_proba(churn_df)[0,1]
                st.write(f"**Churn Risk:** {risk:.1%}")

    # ---- AUTO-MAIL ------------------------------------------
    if st.button("📧 Mail report"):
        pdf_bytes.seek(0); excel_bytes.seek(0)
        ok = send_mail(pdf_bytes, excel_bytes, pred_sal, st.session_state.churn_status)
        if ok:
            st.success("✅ Report automatically mailed to HR")
        else:
            st.error("❌ Auto-mail failed – download files manually")

# ------------------------------------------------------------------
#  DASHBOARD TAB 
# ------------------------------------------------------------------
if st.session_state.get("report_generated", False):
    dash_tab = st.tabs(["📊 Dashboard"])[0]
    with dash_tab:
        st.header("📊 Interactive HR Dashboard")

        # ---- row selector -----------------------
        max_rows = len(clean_df)
        use_n = st.slider("size of data to work with", 500, max_rows,
                          min(500, max_rows), step=100)
        df_viz = clean_df.head(use_n).copy()

        # ---- sidebar filters --------------------
        st.sidebar.subheader("🔍 Dashboard Filters")
        cats = ['All'] + sorted(df_viz.category.unique())
        sel_cat = st.sidebar.selectbox("Category", cats, key="dash_cat")

                # ---- HARD-WIRED RANGE SLIDERS ----
        age_lo, age_hi = st.sidebar.slider(
            "Age range",
            min_value=18,
            max_value=70,
            value=(18, 70),
            step=1,
            key="dash_age"
        )

        sal_lo, sal_hi = st.sidebar.slider(
            "Salary range ($)",
            min_value=20_000,
            max_value=150_000,
            value=(20_000, 150_000),
            step=1_000,
            key="dash_sal"
        )

        # apply filters
        filt = df_viz.query("age >= @age_lo & age <= @age_hi & salary >= @sal_lo & salary <= @sal_hi")
        if sel_cat != 'All':
            filt = filt[filt.category == sel_cat]

        if filt.empty:
            st.info("Current filter returns no rows – adjust sliders.")
            st.stop()

        # ---- KPI row ----------------------------
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Employees", len(filt))
        col2.metric("Average Salary",  f"${filt.salary.mean():,.0f}")
        col3.metric("Average Age",     f"{filt.age.mean():.1f}")
        col4.metric("Categories",      filt.category.nunique())

        # ---- 1. scatter -------------------------
        df_plot = filt.query('salary >= 20000 and salary <= 150000 and age >= 18 and age <= 70').copy()
        df_subset = df_plot.head(100) if len(df_plot) > 100 else df_plot
        fig_reg = px.scatter(
            df_subset,
            x='age',
            y='salary',
            color='category',
            color_discrete_map={'A': 'blue', 'B': 'red', 'C': 'green'},
            title='Salary vs. Age, with Linear Trendline by Category',
            labels={'age': 'Age (Years)', 'salary': 'Salary ($)'},
            height=600,
            trendline='ols'
        )
        st.plotly_chart(fig_reg, use_container_width=True, key="scatter_age_salary")


        # ---- 2. bar + pie -----------------------
        category_counts = filt['category'].value_counts().reset_index()
        category_counts.columns = ['Category', 'Count']
        col_bar, col_pie = st.columns(2)
        with col_bar:
            fig_count = px.bar(
                category_counts,
                x='Category',
                y='Count',
                color='Category',
                title='Record Count per Category',
                height=500,
                color_discrete_map={'A': 'blue', 'B': 'red', 'C': 'green'}
            )
            st.plotly_chart(fig_count, use_container_width=True, key="bar_category")
        with col_pie:
            fig_pie = px.pie(
                category_counts,
                values='Count',
                names='Category',
                title='Employee Distribution by Category',
                height=500
            )
            st.plotly_chart(fig_pie, use_container_width=True, key="pie_category")

        # ---- 3. box-plots -----------------------
        col_box_sal, col_box_age = st.columns(2)
        with col_box_sal:
            fig_box_sal = px.box(
                df_plot,
                x='category',
                y='salary',
                color='category',
                title='Salary Distribution by Employment Category',
                labels={'category': 'Employment Category', 'salary': 'Salary ($)'},
                height=500,
                color_discrete_map={'A': 'blue', 'B': 'red', 'C': 'green'}
            )
            fig_box_sal.update_traces(boxmean=True)
            st.plotly_chart(fig_box_sal, use_container_width=True, key="box_salary")
        with col_box_age:
            fig_box_age = px.box(
                df_plot,
                x='category',
                y='age',
                color='category',
                title='Age Distribution by Employment Category',
                labels={'category': 'Employment Category', 'age': 'Age (Years)'},
                height=500,
                color_discrete_map={'A': 'blue', 'B': 'red', 'C': 'green'}
            )
            fig_box_age.update_traces(boxmean=True)
            st.plotly_chart(fig_box_age, use_container_width=True, key="box_age")

        # ---- 4. dual-axis bar+line --------------
        filt['year'] = pd.to_datetime(filt.date).dt.year
        q2_pandas = filt.groupby('year').agg(
            avg_salary=('salary', 'mean'),
            employee_count=('id', 'count')
        ).reset_index()
        q2_pandas['avg_salary'] = q2_pandas['avg_salary'].round(2)

        fig_dual = go.Figure()
        fig_dual.add_trace(go.Bar(
            x=q2_pandas['year'],
            y=q2_pandas['employee_count'],
            name='Employee Count',
            marker_color='orange'
        ))
        fig_dual.add_trace(go.Scatter(
            x=q2_pandas['year'],
            y=q2_pandas['avg_salary'],
            name='Average Salary',
            line=dict(color='red'),
            yaxis='y2'
        ))
        fig_dual.update_layout(
            title='Average Salary and Employee Count by Year',
            xaxis_title='Year',
            yaxis=dict(title='Employee Count'),
            yaxis2=dict(title='Average Salary ($)', overlaying='y', side='right'),
            height=500
        )
        st.plotly_chart(fig_dual, use_container_width=True, key="dual_year")

        # ---- 5. monthly hiring trend ------------
        filt['year_month'] = pd.to_datetime(filt.date).dt.to_period('M').astype(str)
        monthly = filt.groupby('year_month').size().reset_index(name='hires')
        if len(monthly) > 1:
            fig_line = px.line(
                monthly,
                x='year_month',
                y='hires',
                markers=True,
                title='Monthly Hiring Trends'
            )
            fig_line.update_layout(xaxis_title='Month', yaxis_title='Hires')
            st.plotly_chart(fig_line, use_container_width=True, key="line_monthly")
            
            # ---- 5a. Employee Distribution by Salary & Age Range ----
        st.subheader("Employee Distribution by Salary and Age Range")
        # build ranges
        df_viz['age_range'] = pd.cut(df_viz.age,
                                     bins=[18, 20, 40, 60, float('inf')],
                                     labels=['18–20', '21–40', '41–60', '61+'])
        df_viz['salary_range'] = pd.cut(df_viz.salary,
                                        bins=[20000, 50000, 86000, 120000, float('inf')],
                                        labels=['20k-50k', '51k–85k', '86k–119k', '120k+'])
        grouped = (df_viz.groupby(['salary_range', 'age_range'])
                         .size()
                         .reset_index(name='employee_count'))

        fig_range = px.bar(
            grouped,
            x='salary_range',
            y='employee_count',
            color='age_range',
            barmode='group',
            title='Employee Distribution by Salary and Age Range',
            labels={
                'salary_range': 'Salary Range',
                'employee_count': 'Employee Count',
                'age_range': 'Age Range'
            },
            height=500,
            color_discrete_map={
                '18–20': 'blue',
                '21–40': 'red',
                '41–60': 'green',
                '61+': 'orange'
            }
        )
        st.plotly_chart(fig_range, use_container_width=True, key="bar_range_age_sal")

        # ---- 5b. Dual bar chart (avg salary + employee count by category) ----
        st.subheader("Average Salary and Employee Count by Category")
        q2_cat = (filt.groupby('category')
                      .agg(avg_salary=('salary', 'mean'),
                           employee_count=('id', 'count'))
                      .reset_index())

        fig_dual_cat = go.Figure()
        fig_dual_cat.add_trace(go.Bar(
            x=q2_cat['category'],
            y=q2_cat['avg_salary'],
            name='Average Salary',
            marker_color='steelblue'
        ))
        fig_dual_cat.add_trace(go.Bar(
            x=q2_cat['category'],
            y=q2_cat['employee_count'],
            name='Employee Count',
            marker_color='orange'
        ))
        fig_dual_cat.update_layout(
            title='Average Salary and Employee Count by Category',
            xaxis_title='Category',
            yaxis_title='Value',
            barmode='group',
            height=500
        )
        st.plotly_chart(fig_dual_cat, use_container_width=True, key="bar_dual_cat")

        # ---- 6. histograms ----------------------
        hist_age, hist_sal = st.columns(2)
        with hist_age:
            fig_hist_age = px.histogram(filt, x='age', nbins=20, title='Age Distribution')
            st.plotly_chart(fig_hist_age, use_container_width=True, key="hist_age")
        with hist_sal:
            fig_hist_sal = px.histogram(filt, x='salary', nbins=20, title='Salary Distribution')
            st.plotly_chart(fig_hist_sal, use_container_width=True, key="hist_salary")

        # ---- export filtered slice --------------
        csv_filt = filt.to_csv(index=False)
        st.download_button("⬇️ Download filtered data", csv_filt,
                           f"filtered_{sel_cat.lower()}.csv", mime="text/csv")