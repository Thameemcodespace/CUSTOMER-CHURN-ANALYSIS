
import os
import uuid
import re
from io import BytesIO

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import (
    Flask, render_template, request,
    send_file, send_from_directory, url_for
)
from werkzeug.utils import secure_filename
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet


app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
CLEANED_FOLDER = "cleaned"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(CLEANED_FOLDER, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

ALLOWED_EXTENSIONS = {".csv", ".xlsx"}
REPORTS = {}

CHURN_CANDIDATES = [
    "churn", "exited", "cancelled", "canceled",
    "is_churned", "customer_churn", "churned"
]

ID_CANDIDATES = ["customerid", "customer_id", "userid", "user_id"]

ACTIVITY_WORDS = [
    "activity", "active", "login", "session",
    "usage", "engagement", "lastlogin", "last_login"
]


def normalize_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_column(columns, candidates):
    normalized = {normalize_name(c): c for c in columns}

    for candidate in candidates:
        if normalize_name(candidate) in normalized:
            return normalized[normalize_name(candidate)]

    for col in columns:
        name = normalize_name(col)
        for candidate in candidates:
            if normalize_name(candidate) in name:
                return col

    return None


def to_churn(value):
    if pd.isna(value):
        return np.nan

    if isinstance(value, (bool, np.bool_)):
        return int(value)

    if isinstance(value, (int, float, np.number)):
        if value in (0, 1):
            return int(value)

    value = str(value).strip().lower()

    if value in {"yes", "true", "1", "churned", "cancelled",
                 "canceled", "left", "exited"}:
        return 1

    if value in {"no", "false", "0", "active",
                 "retained", "stayed", "not churned"}:
        return 0

    return np.nan


def safe_number(series):
    return pd.to_numeric(series, errors="coerce")


def make_chart(labels, values, title, filename, kind="bar"):
    path = os.path.join("static", filename)

    plt.figure(figsize=(7, 4))

    if kind == "pie":
        plt.pie(
            values,
            labels=labels,
            autopct="%1.1f%%",
            startangle=90
        )
    else:
        bars = plt.bar(labels, values)
        plt.title(title)
        plt.ylabel("Customers")
        plt.xticks(rotation=20, ha="right")

        for bar, value in zip(bars, values):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                str(int(value)),
                ha="center",
                va="bottom"
            )

    if kind == "pie":
        plt.title(title)

    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()

    return "/" + path.replace("\\", "/")


def analyse(df):
    if df.empty:
        raise ValueError("The uploaded dataset contains no customer records.")

    churn_col = find_column(df.columns, CHURN_CANDIDATES)

    if churn_col is None:
        raise ValueError(
            "Churn column not found. Add a column named Churn, "
            "Exited, Cancelled or Is_Churned."
        )

    original_rows = len(df)
    data = df.copy()

    data["_churn_status"] = data[churn_col].apply(to_churn)
    invalid_churn = int(data["_churn_status"].isna().sum())
    data = data.dropna(subset=["_churn_status"]).copy()

    if data.empty:
        raise ValueError("No valid churn values were found.")

    data["_churn_status"] = data["_churn_status"].astype(int)

    if data["_churn_status"].nunique() < 2:
        raise ValueError(
            "The dataset must contain both churned and retained customers."
        )

    total = len(data)
    churned = int((data["_churn_status"] == 1).sum())
    retained = total - churned
    churn_rate = round(churned / total * 100, 2)

    # Identify useful customer columns
    id_col = find_column(data.columns, ID_CANDIDATES)

    activity_cols = [
        c for c in data.columns
        if any(word in normalize_name(c) for word in ACTIVITY_WORDS)
        and c != churn_col
    ]

    numeric_cols = [
        c for c in data.select_dtypes(include=np.number).columns
        if c not in ["_churn_status"]
    ]

    # Segment analysis
    segments = []

    categorical_cols = [
        c for c in data.select_dtypes(include=["object", "category"]).columns
        if c != churn_col
        and c != id_col
        and data[c].nunique(dropna=True) <= 12
    ]

    for col in categorical_cols[:5]:
        grouped = data.groupby(
            col, dropna=False
        )["_churn_status"].agg(["count", "mean"])

        for category, row in grouped.iterrows():
            segments.append({
                "column": str(col),
                "category": str(category),
                "customers": int(row["count"]),
                "churn_rate": round(float(row["mean"]) * 100, 2)
            })

    segments.sort(
        key=lambda x: x["churn_rate"],
        reverse=True
    )

    # Numerical behaviour comparison
    behaviour = []

    for col in numeric_cols[:10]:
        churn_avg = safe_number(
            data.loc[data["_churn_status"] == 1, col]
        ).mean()

        retained_avg = safe_number(
            data.loc[data["_churn_status"] == 0, col]
        ).mean()

        if pd.notna(churn_avg) and pd.notna(retained_avg):
            behaviour.append({
                "column": str(col),
                "churned_average": round(float(churn_avg), 2),
                "retained_average": round(float(retained_avg), 2)
            })

    # Activity and engagement
    engagement = []

    for col in activity_cols[:5]:
        churn_avg = safe_number(
            data.loc[data["_churn_status"] == 1, col]
        ).mean()

        retained_avg = safe_number(
            data.loc[data["_churn_status"] == 0, col]
        ).mean()

        if pd.notna(churn_avg) and pd.notna(retained_avg):
            engagement.append({
                "column": str(col),
                "churned_average": round(float(churn_avg), 2),
                "retained_average": round(float(retained_avg), 2)
            })

    # Rule-based risk score for individual customers
    risk_scores = []

    for index, row in data.iterrows():
        score = 0
        reasons = []

        for item in engagement:
            col = item["column"]
            value = pd.to_numeric(
                pd.Series([row[col]]), errors="coerce"
            ).iloc[0]

            churn_avg = item["churned_average"]
            retained_avg = item["retained_average"]

            if pd.notna(value) and churn_avg < retained_avg:
                if value < retained_avg:
                    score += 25
                    reasons.append("Lower engagement")

        for item in behaviour:
            col = item["column"]
            name = normalize_name(col)
            value = pd.to_numeric(
                pd.Series([row[col]]), errors="coerce"
            ).iloc[0]

            if pd.isna(value):
                continue

            if any(word in name for word in [
                "tenure", "contract", "support"
            ]) and value < item["retained_average"]:
                score += 15
                reasons.append("Low " + str(col))

        score = min(score, 100)

        if score >= 50:
            level = "High"
        elif score >= 25:
            level = "Medium"
        else:
            level = "Low"

        customer_id = (
            str(row[id_col])
            if id_col and pd.notna(row[id_col])
            else str(index + 1)
        )

        risk_scores.append({
            "customer": customer_id,
            "risk_score": score,
            "risk_level": level,
            "reasons": ", ".join(dict.fromkeys(reasons))
            if reasons else "No major risk indicators detected"
        })

    risk_scores.sort(
        key=lambda x: x["risk_score"],
        reverse=True
    )

    high_risk = sum(
        1 for x in risk_scores if x["risk_level"] == "High"
    )

    medium_risk = sum(
        1 for x in risk_scores if x["risk_level"] == "Medium"
    )

    low_risk = total - high_risk - medium_risk

    # Recommendations
    recommendations = []

    if churn_rate >= 30:
        recommendations.append(
            "Churn rate is high. Investigate cancellation reasons "
            "and introduce targeted retention campaigns."
        )
    else:
        recommendations.append(
            "Continue monitoring churn and strengthen customer loyalty."
        )

    if engagement:
        recommendations.append(
            "Improve customer engagement through personalised "
            "messages, onboarding and regular product updates."
        )

    if segments:
        worst = segments[0]
        recommendations.append(
            f"The {worst['column']} segment '{worst['category']}' "
            f"has a churn rate of {worst['churn_rate']}%. "
            "Investigate this segment."
        )

    recommendations.append(
        "Contact high-risk customers with personalised support "
        "and relevant retention offers."
    )

    recommendations.append(
        "Collect feedback from customers who cancel subscriptions "
        "to understand their reasons."
    )

    # Charts
    chart1 = make_chart(
        ["Churned", "Retained"],
        [churned, retained],
        "Customer Churn Distribution",
        "churn_distribution.png",
        "pie"
    )

    chart2 = make_chart(
        ["High", "Medium", "Low"],
        [high_risk, medium_risk, low_risk],
        "Customer Risk Distribution",
        "risk_distribution.png"
    )

    return {
        "total": total,
        "original_rows": original_rows,
        "invalid_churn": invalid_churn,
        "churned": churned,
        "retained": retained,
        "churn_rate": churn_rate,
        "high_risk": high_risk,
        "medium_risk": medium_risk,
        "low_risk": low_risk,
        "segments": segments[:15],
        "behaviour": behaviour,
        "engagement": engagement,
        "risk_scores": risk_scores[:50],
        "recommendations": recommendations,
        "chart1": chart1,
        "chart2": chart2,
        "churn_column": str(churn_col)
    }


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyse", methods=["POST"])
def upload():
    file = request.files.get("dataset")

    if not file or not file.filename:
        return "Please select a CSV or Excel file.", 400

    filename = secure_filename(file.filename)
    extension = os.path.splitext(filename)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        return "Only CSV and XLSX files are supported.", 400

    file_id = uuid.uuid4().hex
    path = os.path.join(UPLOAD_FOLDER, file_id + extension)

    try:
        file.save(path)

        if extension == ".csv":
            df = pd.read_csv(path)
        else:
            df = pd.read_excel(path)

        result = analyse(df)

        cleaned_filename = "churn_analysis_" + file_id + ".csv"

        output = df.copy()
        output["Churn_Analysis_Status"] = (
            output[find_column(output.columns, CHURN_CANDIDATES)]
            .apply(to_churn)
            .map({1: "Churned", 0: "Retained"})
        )

        output.to_csv(
            os.path.join(CLEANED_FOLDER, cleaned_filename),
            index=False
        )

        report_id = uuid.uuid4().hex

        REPORTS[report_id] = {
            "filename": filename,
            "result": result
        }

        return render_template(
            "results.html",
            result=result,
            cleaned_filename=cleaned_filename,
            report_id=report_id,
            filename=filename
        )

    except Exception as error:
        app.logger.exception("Customer churn analysis failed")
        return f"Analysis failed: {error}", 400


@app.route("/download/<filename>")
def download(filename):
    if not filename.startswith("churn_analysis_"):
        return "Invalid file.", 400

    return send_from_directory(
        CLEANED_FOLDER,
        filename,
        as_attachment=True
    )


@app.route("/report/<report_id>")
def report(report_id):
    data = REPORTS.get(report_id)

    if not data:
        return "Report not found. Analyse the dataset again.", 404

    result = data["result"]
    buffer = BytesIO()

    pdf = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=35,
        leftMargin=35
    )

    styles = getSampleStyleSheet()
    story = [
        Paragraph("CUSTOMER CHURN ANALYSIS", styles["Title"]),
        Spacer(1, 15),
        Paragraph(
            "Customer Retention Intelligence Report",
            styles["Heading2"]
        ),
        Spacer(1, 15)
    ]

    rows = [
        ["Metric", "Value"],
        ["Dataset", data["filename"]],
        ["Total customers analysed", str(result["total"])],
        ["Churned customers", str(result["churned"])],
        ["Retained customers", str(result["retained"])],
        ["Churn rate", str(result["churn_rate"]) + "%"],
        ["High-risk customers", str(result["high_risk"])],
        ["Medium-risk customers", str(result["medium_risk"])],
        ["Low-risk customers", str(result["low_risk"])]
    ]

    table = Table(rows, colWidths=[250, 230])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243b75")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7)
    ]))

    story.append(table)
    story.append(Spacer(1, 20))
    story.append(Paragraph(
        "Retention Recommendations", styles["Heading2"]
    ))

    for item in result["recommendations"]:
        story.append(Paragraph("• " + item, styles["BodyText"]))
        story.append(Spacer(1, 7))

    pdf.build(story)
    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name="Customer_Churn_Report.pdf",
        mimetype="application/pdf"
    )


@app.errorhandler(413)
def too_large(error):
    return "File too large. Maximum upload size is 20 MB.", 413


if __name__ == "__main__":
    app.run(debug=True)
