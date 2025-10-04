# app.py
import os
import io
import re
import math
import pandas as pd
from flask import Flask, request, render_template, send_file, redirect, url_for
from ortools.sat.python import cp_model
from reportlab.lib.pagesizes import landscape, A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

app = Flask(__name__)

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

# Storage
STORE = {
    "teachers": {},
    "classes": {},
    "timetable": {},
    "teacher_schedule": {},
    "periods": 6
}

# ------------- CSV Parsing -------------
def split_multi(cell):
    if pd.isna(cell):
        return []
    s = str(cell).strip()
    for sep in [',', ';', '|']:
        if sep in s:
            return [x.strip() for x in s.split(sep) if x.strip()]
    return [s] if s else []

def parse_teachers_csv(file):
    df = pd.read_csv(file)
    df.columns = [c.lower().strip() for c in df.columns]
    teachers = {}
    for _, row in df.iterrows():
        name = str(row.get("teacher") or row.get("name") or "").strip()
        if not name:
            continue
        subjects = split_multi(row.get("subject", ""))
        classes = split_multi(row.get("class", ""))
        teachers[name] = {"subjects": subjects, "classes": classes}
    return teachers

def parse_classes_csv(file):
    df = pd.read_csv(file)
    df.columns = [c.lower().strip() for c in df.columns]
    classes = {}
    for _, row in df.iterrows():
        cls = str(row.get("class") or row.get("grade") or "").strip()
        subject = str(row.get("subject") or "").strip()
        periods = int(row.get("periods", 0)) if not pd.isna(row.get("periods", 0)) else 0
        if not cls or not subject:
            continue
        if cls not in classes:
            classes[cls] = {}
        classes[cls][subject] = periods
    return classes

# ------------- Timetable Generator -------------
def generate_timetable(periods_per_day):
    teachers = STORE["teachers"]
    classes = STORE["classes"]
    days = len(DAYS)
    periods = periods_per_day

    model = cp_model.CpModel()

    # Create variables: (class, subject, day, period)
    X = {}
    for cls, subs in classes.items():
        for sub in subs:
            for d in range(days):
                for p in range(periods):
                    X[(cls, sub, d, p)] = model.NewBoolVar(f"{cls}_{sub}_{d}_{p}")

    # Each class-period gets exactly one subject
    for cls in classes:
        for d in range(days):
            for p in range(periods):
                model.Add(sum(X[(cls, s, d, p)] for s in classes[cls]) <= 1)

    # Each subject has total number of periods required
    for cls, subs in classes.items():
        for sub, count in subs.items():
            model.Add(sum(X[(cls, sub, d, p)] for d in range(days) for p in range(periods)) == count)

    # Constraint: no more than 2 same-subject periods per day
    for cls, subs in classes.items():
        for sub in subs:
            for d in range(days):
                model.Add(sum(X[(cls, sub, d, p)] for p in range(periods)) <= 2)

    # Create teacher assignment
    T = {}
    for teacher, info in teachers.items():
        for d in range(days):
            for p in range(periods):
                T[(teacher, d, p)] = model.NewBoolVar(f"T_{teacher}_{d}_{p}")

    # Teacher load: A teacher can teach at most one class per period
    for teacher in teachers:
        for d in range(days):
            for p in range(periods):
                model.Add(sum(X[(cls, sub, d, p)]
                              for cls in classes
                              for sub in classes[cls]
                              if sub in teachers[teacher]["subjects"]) >= T[(teacher, d, p)])

    # Teacher consecutive limit
    for teacher in teachers:
        for d in range(days):
            for p in range(periods - 2):
                model.Add(T[(teacher, d, p)] + T[(teacher, d, p + 1)] + T[(teacher, d, p + 2)] <= 2)

    # Objective: balance teacher loads
    model.Minimize(sum(T.values()))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 10
    solver.Solve(model)

    # Build timetables
    timetable = {cls: {day: [None]*periods for day in DAYS} for cls in classes}
    teacher_schedule = {t: {day: [None]*periods for day in DAYS} for t in teachers}

    for cls, subs in classes.items():
        for sub in subs:
            teacher = None
            for t, info in teachers.items():
                if sub in info["subjects"]:
                    teacher = t
                    break
            for d in range(days):
                for p in range(periods):
                    if solver.BooleanValue(X[(cls, sub, d, p)]):
                        timetable[cls][DAYS[d]][p] = (sub, teacher)
                        teacher_schedule[teacher][DAYS[d]][p] = (cls, sub)

    STORE["timetable"] = timetable
    STORE["teacher_schedule"] = teacher_schedule

# ------------- Routes -------------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        t_file = request.files.get("teachers_csv")
        c_file = request.files.get("classes_csv")
        periods = int(request.form.get("periods", 6))
        if not t_file or not c_file:
            return render_template("index.html", message="Please upload both CSV files.")
        STORE["teachers"] = parse_teachers_csv(t_file)
        STORE["classes"] = parse_classes_csv(c_file)
        STORE["periods"] = periods
        generate_timetable(periods)
        return redirect(url_for("timetable"))
    return render_template("index.html")

@app.route("/timetable")
def timetable():
    return render_template(
        "timetable.html",
        days=DAYS,
        periods=range(STORE["periods"]),
        classes=sorted(STORE["timetable"].keys()),
        teachers=sorted(STORE["teacher_schedule"].keys()),
        timetable=STORE["timetable"],
        teacher_schedule=STORE["teacher_schedule"],
    )

if __name__ == "__main__":
    app.run(debug=True)
