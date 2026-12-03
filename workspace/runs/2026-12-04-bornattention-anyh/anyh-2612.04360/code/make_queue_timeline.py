import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(11, 4.2), dpi=200)

# Set axis limits and hide ticks
ax.set_xlim(-1, 26)
ax.set_ylim(-1.5, 4.5)
ax.axis("off")

# Timeline 1: Time axis
ax.annotate("", xy=(24.5, 0), xytext=(-0.5, 0),
            arrowprops=dict(arrowstyle="->", lw=2, color="#374151"))
ax.text(24.8, 0, "时间 t", va="center", ha="left", fontsize=11, fontweight="bold", color="#1f2937")

# Cycle 1:
# Suppose at t=0, queue has remaining actions.
# At t=4, queue remaining reaches L=3 steps. Policy requests Chunk 1.
# Chunk 1 arrives at t=4+L = 7.
# Between t=4 and t=7, robot executes the remaining 3 stale actions from previous queue.
# At t=7, Chunk 1 arrives with horizon h=8. The first L=3 actions are stale (already executed), so skipped.
# Remaining fresh actions: h - L = 5 actions (from t=7 to t=12).
# Next request triggered when remaining actions <= L=3, which is at t = 12 - 3 = 9.
# Next chunk arrives at t = 9 + L = 12. Queue unbroken!

# Draw blocks
# Phase 0: Old queue executing
rect0 = patches.Rectangle((0, 0.4), 4, 1.2, facecolor="#e5e7eb", edgecolor="#9ca3af", lw=1.5, hatch="//")
ax.add_patch(rect0)
ax.text(2, 1.0, "旧队列执行中", ha="center", va="center", fontsize=9.5, color="#4b5563")

# Waiting / execution of last L steps
rect_wait = patches.Rectangle((4, 0.4), 3, 1.2, facecolor="#fef3c7", edgecolor="#f59e0b", lw=1.5)
ax.add_patch(rect_wait)
ax.text(5.5, 1.0, "执行旧队列最后 L 步\n(等待推理完成)", ha="center", va="center", fontsize=9, color="#b45309", fontweight="bold")

# Request point 1
ax.plot([4, 4], [-0.4, 2.2], color="#dc2626", linestyle="--", lw=1.5)
ax.plot(4, 0, "o", color="#dc2626", ms=7)
ax.annotate("发新块请求\n(队列剩 ≤ L 步)", xy=(4, 2.2), xytext=(4, 2.8),
            ha="center", fontsize=9.5, fontweight="bold", color="#dc2626",
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2))

# Arrival point 1
ax.plot([7, 7], [-0.4, 2.2], color="#2563eb", linestyle="--", lw=1.5)
ax.plot(7, 0, "s", color="#2563eb", ms=7)
ax.annotate("新块到达 (延迟 L 步)\n跳过前 L 步陈旧动作", xy=(7, 2.2), xytext=(7, 2.8),
            ha="center", fontsize=9.5, fontweight="bold", color="#2563eb",
            arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.2))

# Chunk 1 Fresh Execution
rect_fresh1 = patches.Rectangle((7, 0.4), 5, 1.2, facecolor="#dbeafe", edgecolor="#3b82f6", lw=1.5)
ax.add_patch(rect_fresh1)
ax.text(9.5, 1.0, "执行新鲜动作 (h - L 步)", ha="center", va="center", fontsize=9.5, color="#1e40af", fontweight="bold")

# Next request point at t=9
ax.plot([9, 9], [-0.4, 2.2], color="#dc2626", linestyle="--", lw=1.5)
ax.plot(9, 0, "o", color="#dc2626", ms=7)
ax.annotate("下一次请求\n(提前 L 步发起)", xy=(9, 2.2), xytext=(9, 3.4),
            ha="center", fontsize=9.5, fontweight="bold", color="#dc2626",
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2))

# Next arrival at t=12
ax.plot([12, 12], [-0.4, 2.2], color="#2563eb", linestyle="--", lw=1.5)
ax.plot(12, 0, "s", color="#2563eb", ms=7)

# Chunk 2 Fresh Execution
rect_fresh2 = patches.Rectangle((12, 0.4), 5, 1.2, facecolor="#d1fae5", edgecolor="#10b981", lw=1.5)
ax.add_patch(rect_fresh2)
ax.text(14.5, 1.0, "下一块新鲜动作衔接", ha="center", va="center", fontsize=9.5, color="#065f46", fontweight="bold")

# Timing brackets below timeline
# Bracket for L (inference wait)
ax.annotate("", xy=(7, -0.6), xytext=(4, -0.6),
            arrowprops=dict(arrowstyle="<->", color="#b45309", lw=1.5))
ax.text(5.5, -0.9, "推理时延 L", ha="center", va="top", fontsize=9.5, color="#b45309", fontweight="bold")

# Bracket for fresh actions h - L
ax.annotate("", xy=(12, -0.6), xytext=(7, -0.6),
            arrowprops=dict(arrowstyle="<->", color="#1e40af", lw=1.5))
ax.text(9.5, -0.9, "新鲜可用步数: h - L", ha="center", va="top", fontsize=9.5, color="#1e40af", fontweight="bold")

# Inequality condition highlight box
text_box = (
    "防停摆核心不等式：h - L >= L  ==>  h >= 2L\n"
    "加上离散安全裕量 m = 2 并向上取整，即得代数下限：\n"
    "h_min(L) = ceil(2L + 2)"
)
props = dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.5)
ax.text(18.5, 2.5, text_box, ha="center", va="center", fontsize=10, color="#1e293b",
        bbox=props, multialignment="left")

plt.tight_layout()
plt.savefig("runs/2026-12-04-bornattention-anyh/assets/anyh-queue-timeline.png", bbox_inches="tight")
print("Saved anyh-queue-timeline.png successfully.")
