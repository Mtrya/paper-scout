"""Self-drawn 'Route operator bridge' diagram (the figure the paper lacks).

Shows how the Reader's routing R becomes the Writer's write routing, with the
delta-rule (Gated DeltaNet) correspondence annotated. Output:
  runs/2026-12-05-recurloop-wtm/assets/wtm-route-bridge.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc")
plt.rcParams["font.family"] = "Noto Sans CJK SC"
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(14, 7.6), dpi=150)
ax.set_xlim(0, 140)
ax.set_ylim(0, 76)
ax.axis("off")

C_RD, C_RT, C_CT, C_AD, C_ME = "#c8d8f0", "#f0d8c8", "#d8ecd8", "#e8d8ec", "#f5f0d8"
E = "#333333"

def box(x, y, w, h, text, fc, fs=10, ec=E, lw=1.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.55)

def arrow(x1, y1, x2, y2, lw=1.8):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16,
                                 color=E, lw=lw))

# ---- title
ax.text(70, 72.5, "WTM 读写共享路由：Reader 的路由矩阵经 Route 算子成为 Writer 的写路由",
        ha="center", fontsize=13.5, weight="bold")

# ---- Reader (left)
box(2, 32, 30, 24, "Reader\n（Memory Cross-Attention）\n\n$\\hat{Y}=R\\,C$　读出只用 Content\n$R\\in\\mathbb{R}^{N\\times L}$　对槽位 softmax\n（$N$=patch 数，$L$=槽位数）", C_RD, fs=9.5)

# ---- Route bridge (center)
box(40, 35, 32, 18, "Route 算子（桥）\n$\\mathrm{Route}_t(E)=\\mathrm{diag}(r_t+\\epsilon)^{-1}R_t^{\\top}E$\n$r_t=R_t^{\\top}\\mathbf{1}_N$（每槽读质量）\n同一 $R$：读用它，写也用它", C_RT, fs=9.5)
arrow(32, 44, 40, 44)
ax.text(36, 46.6, "$R^{\\top}$", ha="center", fontsize=11, style="italic")

# ---- Content branch (top right)
box(82, 46, 36, 24, "Content 写入（视觉残差）\n$E^C=Y_t-\\hat{Y}_t^{-}$　（= delta 项）\n$Z_C=\\mathrm{Route}_t(E^C)$\n$\\Delta C=\\mathrm{clip}(0.03\\,r_t)\\odot g\\odot f_{\\mathrm{dir}}(Z_C)$\n$g=\\sigma(\\mathrm{MLP}([C,Z_C]))$，步长 $\\propto$ 读质量", C_CT, fs=9.5)
arrow(72, 50, 82, 56)

# ---- Address branch (bottom right)
box(82, 11, 36, 23, "Address 写入（几何证据）\n$E^A=\\psi(Q_t^A,\\,\\xi_t,\\,B_t)$（位姿+深度）\n$Z_A=\\mathrm{Route}_t(E^A)$，$\\Delta A=f_A(Z_A)$\n切空间投影 $+$ 球面插值（固定半径）\n步长同样 $\\propto$ 读质量", C_AD, fs=9.5)
arrow(72, 38, 82, 26)

# ---- Memory (far right)
box(124, 32, 14, 24, "记忆\n$M_{t+1}$\n$=(A_{t+1},$ $C_{t+1})$\n\n$M_t\\to M_{t+1}$", C_ME, fs=9.5)
arrow(118, 56, 124, 48)
arrow(118, 24, 124, 38)

# ---- delta-rule annotation strip (bottom, manually wrapped)
box(2, 0, 136, 11,
    "与 delta-rule（Gated DeltaNet：$S \\leftarrow S+\\beta\\,k\\,(v-S^{\\top}k)^{\\top}$）逐项对应：\n"
    "残差 $Y-\\hat{Y}^{-} \\leftrightarrow v-S^{\\top}k$；写键 = 归一化读分布 $k_l=R_{:,l}/(r_l+\\epsilon)$（读键=写键）；步长 $\\mathrm{clip}(0.03\\,r_t) \\leftrightarrow \\beta_t$。\n"
    "两处分歧：Content 更新无 erase/衰减项（干扰靠路由专化与有限容量吸收）；Address 是可持续演化的几何键态（delta-rule 的键由当前输入派生）。",
    "#fbfbfb", fs=9.2, ec="#888888", lw=1.0)

plt.savefig("runs/2026-12-05-recurloop-wtm/assets/wtm-route-bridge.png",
            bbox_inches="tight", facecolor="white")
print("saved wtm-route-bridge.png")
