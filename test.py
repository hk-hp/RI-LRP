"""
合并图：双面板并排，AAAI 风格。
  (a) 超参选择 — 子集大小 d vs G.AUAC（均值 + 阴影方差）
  (b) 全量 sweep — top-k vs Generate AU-AC（log 尺度）

纯变量数据，无需读取原始文件。
"""
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# 预计算数据
# ============================================================

# ---- 面板 (a): 超参选择曲线 (pic_hypara) ----
HYPERPARA = {
    "Wiki": {
        "ds":    [1,   5,   10,   20,   50,   100,  150,  200],
        "means": [0.584713, 0.584995, 0.584499, 0.587893, 0.586412, 0.588497, 0.589715, 0.588772],
        "stds":  [0.007554, 0.008851, 0.007139, 0.006553, 0.006558, 0.004477, 0.005028, 0.004042],
    },
    "Code": {
        "ds":    [1,   5,   10,   20,   50,   100,  150,  200],
        "means": [0.470518, 0.486657, 0.472197, 0.480908, 0.494731, 0.487513, 0.496181, 0.49925],
        "stds":  [0.039433, 0.033124, 0.031079, 0.022437, 0.024938, 0.012148, 0.014044, 0.004911],
    },
    "Math": {
        "ds":    [1,   5,   10,   20,   50,   100,  150,  200],
        "means": [0.565790, 0.593164, 0.588980, 0.579170, 0.590494, 0.597068, 0.600765, 0.597749],
        "stds":  [0.002826, 0.019480, 0.019447, 0.014203, 0.016389, 0.016933, 0.006376, 0.000000],
    },
}

# ---- 面板 (b): 全量 top-k sweep (pic_line) ----
FULL_SWEEP = {
    "Wiki": {
        "x": [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 20, 24, 27, 30, 31, 35, 38, 39, 45, 49, 66, 67, 74, 81, 96, 152, 160, 177, 213, 258, 332, 338, 423, 453, 467, 479, 591, 620, 736, 1061, 1132, 1142, 1176, 1268, 1334, 1527, 1805, 2422, 3126, 4080, 4138, 4398, 5294, 5331, 5483, 7693, 8672, 8703, 8804, 9108, 10250, 12522, 13469, 14636, 17110, 17872, 25632, 26576, 34037, 37226, 44144, 51168, 62955, 70304, 71832, 85609, 89683, 90027, 109924],
        "y": [0.578543, 0.594158, 0.589851, 0.588971, 0.584252, 0.579514, 0.577573, 0.577118, 0.574319, 0.574875, 0.578756, 0.578547, 0.581360, 0.583923, 0.584787, 0.589727, 0.589576, 0.590272, 0.588779, 0.590056, 0.593857, 0.593199, 0.594046, 0.593828, 0.594262, 0.595686, 0.595608, 0.594511, 0.594520, 0.595621, 0.596262, 0.596868, 0.596516, 0.595757, 0.595232, 0.595861, 0.594803, 0.593712, 0.593091, 0.591828, 0.591303, 0.591318, 0.591157, 0.590925, 0.590877, 0.590231, 0.589805, 0.588847, 0.589076, 0.588191, 0.587725, 0.587922, 0.587960, 0.587686, 0.588043, 0.586575, 0.586375, 0.586085, 0.586290, 0.586396, 0.586067, 0.585592, 0.585283, 0.584997, 0.584600, 0.584638, 0.582883, 0.582861, 0.582261, 0.582270, 0.581618, 0.581385, 0.581154, 0.580729, 0.580371, 0.579815, 0.579647, 0.579578, 0.578880],
    },
    "Code": {
        "x": [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 20, 24, 27, 30, 31, 35, 38, 39, 45, 49, 66, 67, 74, 81, 96, 152, 160, 177, 213, 258, 332, 338, 423, 453, 467, 479, 591, 620, 736, 1061, 1132, 1142, 1176, 1268, 1334, 1527, 1805, 2422, 3126, 4080, 4138, 4398, 5294, 5331, 5483, 7693, 8672, 8703, 8804, 9108, 10250, 12522, 13469, 14636, 17110, 17872, 25632, 26576, 34037, 37226, 44144, 51168, 62955, 70304, 71832, 85609, 89683, 90027, 109924],
        "y": [0.391133, 0.438100, 0.464967, 0.485075, 0.502171, 0.500829, 0.499360, 0.495338, 0.494548, 0.494548, 0.493717, 0.488542, 0.488318, 0.483175, 0.483034, 0.486215, 0.488174, 0.487417, 0.485538, 0.482483, 0.477112, 0.477563, 0.473927, 0.473369, 0.471000, 0.463296, 0.462539, 0.461506, 0.457027, 0.454410, 0.451369, 0.450517, 0.448705, 0.448532, 0.448469, 0.449189, 0.445747, 0.444574, 0.441440, 0.436964, 0.437751, 0.437086, 0.438150, 0.436919, 0.436527, 0.435145, 0.433964, 0.427566, 0.422927, 0.419304, 0.418590, 0.417706, 0.415176, 0.414889, 0.414488, 0.410082, 0.409189, 0.409223, 0.408884, 0.408882, 0.407998, 0.406760, 0.405643, 0.404943, 0.404947, 0.403330, 0.402593, 0.402349, 0.400829, 0.400651, 0.399384, 0.399802, 0.399255, 0.397840, 0.397377, 0.397228, 0.396558, 0.396665, 0.395409],
    },
    "Math": {
        "x": [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 20, 24, 27, 30, 31, 35, 38, 39, 45, 49, 66, 67, 74, 81, 96, 152, 160, 177, 213, 258, 332, 338, 423, 453, 467, 479, 591, 620, 736, 1061, 1132, 1142, 1176, 1268, 1334, 1527, 1805, 2422, 3126, 4080, 4138, 4398, 5294, 5331, 5483, 7693, 8672, 8703, 8804, 9108, 10250, 12522, 13469, 14636, 17110, 17872, 25632, 26576, 34037, 37226, 44144, 51168, 62955, 70304, 71832, 85609, 89683, 90027, 109924],
        "y": [0.567749, 0.592017, 0.57081, 0.5739, 0.567746, 0.563838, 0.563347, 0.563775, 0.559402, 0.563709, 0.557821, 0.562815, 0.563981, 0.567853, 0.568956, 0.56992, 0.570026, 0.569815, 0.57449, 0.575182, 0.57547, 0.575766, 0.576094, 0.576155, 0.57635, 0.58935, 0.588868, 0.590944, 0.589686, 0.59217, 0.594759, 0.594657, 0.596109, 0.59657, 0.597045, 0.597194, 0.596125, 0.597297, 0.598306, 0.59941, 0.597143, 0.596861, 0.597109, 0.596153, 0.595046, 0.595267, 0.597074, 0.595277, 0.593761, 0.592344, 0.591102, 0.591355, 0.58963, 0.589014, 0.587211, 0.586757, 0.586668, 0.585979, 0.585829, 0.584363, 0.582541, 0.58273, 0.582845, 0.580454, 0.580651, 0.578743, 0.578671, 0.577046, 0.576513, 0.576017, 0.575474, 0.57394, 0.573349, 0.572365, 0.57251, 0.57089, 0.569714, 0.568714, 0.567975],
    },
}

# ============================================================
# AAAI 风格全局设置
# ============================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 22,
    "axes.labelsize": 24,
    "axes.titlesize": 24,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "legend.fontsize": 18,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "lines.linewidth": 3.0,
    "lines.markersize": 12,
    "axes.linewidth": 1.6,
    "xtick.major.width": 1.6,
    "ytick.major.width": 1.6,
})

COLORS = {
    "Wiki": "#4A90D9",
    "Code": "#D95F5F",
    "Math": "#5CB85C",
}
MARKERS = {"Wiki": "o", "Code": "s", "Math": "^"}
DATASETS = ["Wiki", "Code", "Math"]
DISPLAY_NAMES = {"Wiki": "Wikipedia", "Code": "CodeJudge-Eval", "Math": "MATH-500"}

# ============================================================
# 创建 1×2 画布
# ============================================================
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(18, 7.5))

# ---- (a) 超参选择：子集大小 d vs G.AUAC（均值 + 阴影方差） ----
for name in DATASETS:
    d = HYPERPARA[name]
    ds, means, stds = d["ds"], d["means"], d["stds"]
    x_arr = np.arange(len(ds))
    color = COLORS[name]
    m_arr = np.array(means)
    s_arr = np.array(stds)

    # 阴影方差
    ax_a.fill_between(x_arr, m_arr - s_arr, m_arr + s_arr,
                      color=color, alpha=0.18)
    # 均值折线
    ax_a.plot(x_arr, means,
              marker=MARKERS[name], linestyle="-", lw=3.5, markersize=14,
              color=color, markerfacecolor=color, markeredgecolor="white",
              markeredgewidth=2.0)

ax_a.set_xticks(np.arange(len(HYPERPARA["Wiki"]["ds"])))
ax_a.set_xticklabels([str(d) for d in HYPERPARA["Wiki"]["ds"]])
ax_a.set_xlabel("Subset Size")
ax_a.set_ylabel("G.AUAC")
ax_a.grid(axis="both", linestyle="--", alpha=0.25, linewidth=0.5)
ax_a.set_axisbelow(True)
ax_a.text(-0.14, 1.02, "(a)", transform=ax_a.transAxes, fontsize=26,
          fontweight="bold", va="bottom", ha="left")

# ---- 统一 Y 轴范围 ----
y_all = []
for name in DATASETS:
    d = HYPERPARA[name]
    y_all.extend([m - s for m, s in zip(d["means"], d["stds"])])
    y_all.extend([m + s for m, s in zip(d["means"], d["stds"])])
    y_all.extend(FULL_SWEEP[name]["y"])
y_min = min(y_all) - 0.01
y_max = max(y_all) + 0.01

# ---- (b) 全量 sweep：top-k vs Generate AU-AC（log 尺度） ----
for name in DATASETS:
    s = FULL_SWEEP[name]
    color = COLORS[name]
    y_vals = s["y"]
    ax_b.plot(s["x"], y_vals,
              marker=MARKERS[name], linestyle="-", lw=3.0, markersize=10,
              color=color, markerfacecolor=color, markeredgecolor="white",
              markeredgewidth=1.5, alpha=0.85,
              markevery=slice(0, len(s["x"]), 3))

ax_b.set_xscale("log")
ax_b.set_xlabel("Top $k$ (log scale)")
ax_b.set_ylabel("G.AUAC")
ax_b.grid(axis="both", linestyle="--", alpha=0.25, linewidth=0.5)
ax_b.set_axisbelow(True)
ax_b.text(-0.14, 1.02, "(b)", transform=ax_b.transAxes, fontsize=26,
          fontweight="bold", va="bottom", ha="left")

# ---- 应用统一 Y 轴范围 ----
ax_a.set_ylim(y_min, y_max)
ax_b.set_ylim(y_min, y_max)

# ---- 全局美化 ----
for ax in [ax_a, ax_b]:
    for spine in ax.spines.values():
        spine.set_linewidth(1.6)
        spine.set_color("#333333")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_facecolor("#FCFCFC")
    ax.tick_params(axis="both", which="major", length=8, width=1.6,
                   colors="#333333", direction="out")
    ax.tick_params(axis="both", which="minor", length=5, width=1.0,
                   colors="#666666", direction="out")

# ---- 共享图例（顶部居中，水平排列） ----
from matplotlib.lines import Line2D
legend_handles = [
    Line2D([0], [0], color=COLORS[n], marker=MARKERS[n], linestyle="-",
           lw=4, markersize=14, markerfacecolor=COLORS[n],
           markeredgecolor="white", markeredgewidth=2, label=DISPLAY_NAMES[n])
    for n in DATASETS
]
fig.legend(handles=legend_handles, loc="upper center", ncol=3,
           frameon=True, fancybox=False, edgecolor="#CCCCCC",
           framealpha=0.95, fontsize=18, bbox_to_anchor=(0.5, 0.99))

fig.patch.set_facecolor("white")
fig.tight_layout(pad=1.5, w_pad=2.5, rect=(0, 0, 1, 0.95))

fig.savefig("hypara_summary_aaai.pdf", dpi=300, bbox_inches="tight",
            format="pdf", facecolor="white", edgecolor="none")
print("图片已保存: hypara_summary_aaai.pdf / hypara_summary_aaai.png")
plt.show()
