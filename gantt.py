"""Project plan for the appendix: planned against actual, dependencies and buffer."""
import pandas as pd, matplotlib.pyplot as plt, matplotlib.dates as mdates
from datetime import date
D = lambda s: pd.Timestamp(s)
TODAY = D("2026-12-18")
# id, task, phase, planned start, planned end, actual start, actual end, depends on
rows = [
 ("P1", "Proposal, introduction and literature review", "Done", "2026-09-21", "2026-11-02", "2026-09-21", "2026-11-01", ""),
 ("P2", "Download snapshots, ingestion and cleaning", "Done", "2026-11-02", "2026-11-09", "2026-10-30", "2026-11-05", "P1"),
 ("P3", "Language check and VADER scoring", "Done", "2026-11-05", "2026-11-16", "2026-11-03", "2026-11-06", "P2"),
 ("P4", "Draft design chapter", "Done", "2026-11-09", "2026-11-16", "2026-11-08", "2026-11-16", "P2"),
 ("P5", "Modelling, tests, SHAP, robustness, artefact", "Done", "2026-11-16", "2026-12-14", "2026-11-06", "2026-11-20", "P3"),
 ("P6", "Draft implementation and results", "Done", "2026-11-23", "2026-12-14", "2026-11-14", "2026-11-20", "P5"),
 ("F1", "Proposal feedback, temporal and sample checks", "Feedback", "2026-11-28", "2026-11-30", "2026-11-28", "2026-11-28", "P5"),
 ("F2", "Draft feedback, fallback model, report revision", "Feedback", "2026-12-01", "2026-12-03", "2026-12-01", "2026-12-03", "F1"),
 ("F3", "Label 200 reviews by hand (VADER check)", "Feedback", "2026-12-04", "2026-12-05", "2026-12-04", "2026-12-05", "P3"),
 ("F4", "Rerun code and 15 tests on own laptop", "Feedback", "2026-12-05", "2026-12-05", "2026-12-05", "2026-12-05", "F2"),
 ("F5", "Read and check all chapters", "Feedback", "2026-12-05", "2026-12-06", "2026-12-06", "2026-12-06", "F2"),
 ("F6", "Run notebook 03b, add VADER results", "Feedback", "2026-12-06", "2026-12-08", "2026-12-05", "2026-12-05", "F3"),
 ("F7", "Tutor back, confirm open questions", "Feedback", "2026-12-09", "2026-12-09", "2026-12-09", "2026-12-09", "F5,F6"),
 ("F8", "Search counts, GitHub release, code freeze", "Feedback", "2026-12-10", "2026-12-12", "2026-12-05", "2026-12-06", "F4,F7"),
 ("F9", "Final proofread and submit draft", "Feedback", "2026-12-12", "2026-12-13", "2026-12-12", "2026-12-13", "F8"),
 ("B1", "Buffer before draft deadline", "Buffer", "2026-12-13", "2026-12-14", None, None, "F9"),
 ("G1", "Act on draft feedback", "Final", "2027-01-04", "2027-01-07", "2026-12-18", "2026-12-18", "B1"),
 ("G2", "Proofread, final checks, package code", "Final", "2027-01-07", "2027-01-09", None, None, "G1"),
 ("B2", "Buffer before final deadline", "Buffer", "2027-01-09", "2027-01-11", None, None, "G2"),
]
df = pd.DataFrame(rows, columns=["id", "task", "phase", "ps", "pe", "as_", "ae", "deps"])
for c in ["ps", "pe", "as_", "ae"]:
    df[c] = pd.to_datetime(df[c])
df.to_csv("gantt_plan.csv", index=False)
milestones = [("Tutor back 9 Dec", "2026-12-09"), ("Draft and code 14 Dec", "2026-12-14"), ("Final 11 Jan", "2027-01-11")]
BLUE, ORANGE, GREY, INK = "#3B6EA8", "#C07A2C", "#8A8F98", "#333333"
fig, ax = plt.subplots(figsize=(12, 7.2))
n = len(df)
y = {r.id: n - 1 - i for i, r in enumerate(df.itertuples())}
one = pd.Timedelta(days=1)
for r in df.itertuples():
    yy = y[r.id]
    if r.phase == "Buffer":
        ax.barh(yy, (r.pe - r.ps).days, left=r.ps, height=0.5, color="white", edgecolor=GREY, hatch="///", lw=1)
        continue
    if pd.isna(r.as_) or r.phase != "Done":
        col = BLUE if pd.notna(r.as_) else ORANGE
        a, b = (r.as_, r.ae) if pd.notna(r.as_) else (r.ps, r.pe)
        ax.barh(yy, (b - a).days + 1, left=a, height=0.42, color=col, edgecolor="white", lw=0.5)
        continue
    ax.barh(yy + 0.17, (r.pe - r.ps).days + 1, left=r.ps, height=0.3, color="white", edgecolor=GREY, lw=1.2)
    if pd.notna(r.as_):
        ax.barh(yy - 0.17, (r.ae - r.as_).days + 1, left=r.as_, height=0.3, color=BLUE, edgecolor="white", lw=0.5)
    else:
        ax.barh(yy - 0.17, (r.pe - r.ps).days + 1, left=r.ps, height=0.3, color=ORANGE, edgecolor="white", lw=0.5)
# dependencies: arrow from end of predecessor (actual if done) to start of task
def end_of(i):
    r = df.set_index("id").loc[i]
    return (r.ae if pd.notna(r.ae) else r.pe) + one
def start_of(i):
    r = df.set_index("id").loc[i]
    return r.as_ if pd.notna(r.as_) else r.ps
for r in df.itertuples():
    for d in filter(None, r.deps.split(",")):
        ax.annotate("", xy=(start_of(r.id), y[r.id]), xytext=(end_of(d), y[d]),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6, alpha=0.45, connectionstyle="arc3,rad=0.0", shrinkA=0, shrinkB=2))
for (lab, d), ha, ty in zip(milestones, ["right", "left", "right"], [n + 0.15, n + 0.75, n + 0.15]):
    ax.axvline(D(d), color=INK, lw=0.9, ls="--")
    ax.plot(D(d), n - 0.3, marker="D", color=INK, ms=7, clip_on=False)
    off = pd.Timedelta(days=-1.5 if ha == "right" else 1.5)
    ax.text(D(d) + off, ty, lab, ha=ha, va="bottom", fontsize=8.5, color=INK)
ax.axvspan(D("2026-12-18"), D("2027-01-04"), color=GREY, alpha=0.18, lw=0)
ax.text(D("2026-12-26"), 9.0, "university\nclosed\n18 Dec to\n4 Jan", ha="center", va="center", fontsize=8, color=INK)
ax.axvspan(D("2026-12-03"), D("2026-12-09"), ymin=0, ymax=0.02, color=ORANGE, alpha=0)
ax.axvline(TODAY, color=ORANGE, lw=1.2)
ax.text(TODAY + pd.Timedelta(days=1.2), n - 1.9, "today 18 Dec,\ndraft feedback", ha="left", va="bottom", fontsize=8.5, color=INK)
ax.set_yticks([y[i] for i in df.id], [f"{i}  {t}" for i, t in zip(df.id, df.task)], fontsize=8.5)
ax.set_ylim(-0.8, n + 1.4)
ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=1))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
ax.set_xlim(D("2026-09-15"), D("2027-01-14"))
ax.grid(axis="x", alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor="white", edgecolor=GREY, label="planned in proposal"),
                   Patch(facecolor=BLUE, label="actual"), Patch(facecolor=ORANGE, label="still to do"),
                   Patch(facecolor="white", edgecolor=GREY, hatch="///", label="buffer")],
          loc="lower left", fontsize=8.5, frameon=False, ncol=4, bbox_to_anchor=(0, -0.2))
ax.set_title("Project plan, planned against actual, with dependencies and buffer", fontsize=11, fontweight="bold", loc="left")
fig.tight_layout(); fig.savefig("gantt_chart.png", dpi=200, facecolor="white", bbox_inches="tight")
