"""Figure 1: the method, for readers outside ML. No data.

Top: an ordinary transformer (a stack of blocks, each with its own weights)
next to a looped / weight-tied model (one block applied again and again).
Bottom: what each of the four experiments compares between two middle
blocks i and j of the ordinary stack.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch, FancyBboxPatch

from style import COL_W, INK, INK2, save

BLUE_FILL, BLUE_EDGE = "#cce3fd", "#2370cd"
GREYS = ["#f2f2f2", "#e3e3e3", "#d4d4d4", "#c5c5c5", "#b6b6b6", "#a7a7a7"]
EDGE = "#8a8a8a"

fig = plt.figure(figsize=(COL_W, COL_W * 1.3))
ax = fig.add_axes([0, 0, 1, 1])
W, H = 100, 130
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x, y, w, h, text="", fc=GREYS[1], ec=EDGE, fs=6, tc=INK, lw=0.7, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
                fontweight="bold" if bold else "normal")


def arrow(x0, y0, x1, y1, color=INK2, lw=0.8, style="-|>", ms=6, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


# ---------------- Top: the two kinds of network ----------------
TOP0, BH, GAP = 76, 5.2, 1.6
stack_y = [TOP0 + k * (BH + GAP) for k in range(6)]


def stack(x, w, labels, fills, edges, title, sub):
    ax.text(x - 2, 128, title, fontsize=7.5, fontweight="bold", va="top")
    ax.text(x - 2, 123.8, sub, fontsize=6, color=INK2, va="top")
    ax.text(x + w / 2, TOP0 - 3.6, "prompt in", fontsize=6, color=INK2, ha="center", va="center")
    arrow(x + w / 2, TOP0 - 2, x + w / 2, TOP0 - 0.2)
    for k, y in enumerate(stack_y):
        box(x, y, w, BH, labels[k], fc=fills[k], ec=edges[k])
        if k < 5:
            arrow(x + w / 2, y + BH, x + w / 2, y + BH + GAP)
    top = stack_y[-1] + BH
    arrow(x + w / 2, top, x + w / 2, top + 2.2)
    ax.text(x + w / 2, top + 4, "next word out", fontsize=6, color=INK2, ha="center", va="center")


stack(5, 27, [f"block {k}" for k in range(6)], GREYS, [EDGE] * 6,
      "A  Ordinary language model", "every block has its own weights")
stack(67, 27, ["block A"] * 6, [BLUE_FILL] * 6, [BLUE_EDGE] * 6,
      "B  Looped model", "one block applied again and again")

# Bracket on the ordinary stack's middle blocks (blocks 2 and 3 play i and j)
yb0, yb1 = stack_y[2] - 0.4, stack_y[3] + BH + 0.4
ax.plot([33.5, 35, 35, 33.5], [yb0, yb0, yb1, yb1], color=INK, lw=0.7)
ax.text(37, (yb0 + yb1) / 2, "two middle blocks,\ni and j, compared\nin Experiments 1\u20134\n(below)", fontsize=5.8,
        va="center", color=INK, linespacing=1.15)
ax.text(29.5, stack_y[2] + BH / 2, "i", fontsize=6, fontweight="bold", ha="center", va="center", color=INK)
ax.text(29.5, stack_y[3] + BH / 2, "j", fontsize=6, fontweight="bold", ha="center", va="center", color=INK)
# The looped model's answer: always "the same"
ax.text(77, stack_y[0] - 7.5, "", fontsize=6)
ax.plot([0, 100], [69.5, 69.5], color="#e7e7e7", lw=0.6)

# ---------------- Bottom: the four tests ----------------
PW, PH = 47, 31
panels = {1: (2, 35), 2: (51, 35), 3: (2, 1.5), 4: (51, 1.5)}
titles = {1: "1  Same input", 2: "2  Repeat, skip, swap", 3: "3  Response to nudges", 4: "4  Ignoring direction"}
questions = {
    1: "Given the same input,\ndo i and j make the same change?",
    2: "Can i stand in for j?\n(compare the output each time)",
    3: "Do i and j react the same way\nto small changes of their input?",
    4: "Is j doing i's step, just\npointed in other directions?",
}
for k, (x, y) in panels.items():
    ax.add_patch(FancyBboxPatch((x, y), PW, PH, boxstyle="round,pad=0,rounding_size=1.5", fc="white", ec="#c2c2c2",
                                lw=0.6))
    ax.text(x + 2, y + PH - 2, titles[k], fontsize=6.8, fontweight="bold", va="top")
    ax.text(x + 2, y + 2, questions[k], fontsize=5.6, color=INK2, va="bottom", linespacing=1.15)
I_FILL, J_FILL = GREYS[2], GREYS[3]

# 1: same input -> two blocks -> compare updates
x, y = panels[1]
box(x + 3, y + 14, 8, 6, "input", fc="white", ec=EDGE, fs=5.5)
arrow(x + 11, y + 18.5, x + 17, y + 21.5)
arrow(x + 11, y + 15.5, x + 17, y + 12.5)
box(x + 17, y + 19.5, 9, 5, "i", fc=I_FILL, fs=6)
box(x + 17, y + 10.5, 9, 5, "j", fc=J_FILL, fs=6)
arrow(x + 26, y + 22, x + 33, y + 22, color=INK, lw=1.1)
arrow(x + 26, y + 13, x + 33, y + 13, color=INK, lw=1.1)
ax.text(x + 38, y + 17.5, "same?", fontsize=6, ha="center", va="center", color=INK)

# 2: four mini stacks
x, y = panels[2]
mini = [("normal", ["i", "j"]), ("repeat", ["i", "i"]), ("skip", ["i"]), ("swap", ["j", "i"])]
for c, (name, blocks) in enumerate(mini):
    cx = x + 4 + c * 10.5
    for r, bl in enumerate(blocks):
        box(cx, y + 11 + r * 6, 8, 5, bl, fc=I_FILL if bl == "i" else J_FILL, fs=6)
    ax.text(cx + 4, y + 9, name, fontsize=5.5, ha="center", va="center", color=INK)

# 3: a nudged input fed to both blocks; each reacts with its own pattern
x, y = panels[3]
cx0, cy0 = x + 6.5, y + 17
ax.plot(cx0, cy0, "o", ms=3, color=INK)
for dx, dy in ((3, 0), (2.1, 2.1), (0, 3), (-2.1, 2.1)):
    arrow(cx0, cy0, cx0 + dx, cy0 + dy, color=INK2, lw=0.6, ms=4)
ax.text(cx0, y + 12.5, "nudged\ninput", fontsize=5.5, ha="center", va="center", color=INK2, linespacing=1.1)
arrow(x + 11, y + 18.5, x + 16, y + 21.5)
arrow(x + 11, y + 15.5, x + 16, y + 12.5)
box(x + 16, y + 19.5, 8, 5, "i", fc=I_FILL, fs=6)
box(x + 16, y + 10.5, 8, 5, "j", fc=J_FILL, fs=6)
import numpy as np
for by, rot, scale in ((22, 0, 1.0), (13, 50, 0.7)):
    ox, oy = x + 29, y + by
    for ang, ln in ((0, 4.5), (45, 3.0), (90, 2.0)):
        t = np.deg2rad(ang + rot)
        arrow(ox, oy, ox + ln * scale * np.cos(t), oy + ln * scale * np.sin(t), color=INK, lw=0.7, ms=4)
ax.text(x + 41, y + 17.5, "same\nreaction?", fontsize=6, ha="center", va="center", color=INK)

# 4: the same pattern of changes, rotated
x, y = panels[4]
pts = [(4.5, 0.5), (2.5, 3.5), (-1, 4)]
for (cx, cy, ang, lab, fc) in ((x + 10, y + 15, 0, "i", I_FILL), (x + 30, y + 15, 70, "j", J_FILL)):
    t = np.deg2rad(ang)
    for px, py in pts:
        rx, ry = px * np.cos(t) - py * np.sin(t), px * np.sin(t) + py * np.cos(t)
        arrow(cx, cy, cx + rx, cy + ry, color=INK, lw=0.8, ms=4.5)
    box(cx - 3.5, cy - 7.5, 7, 4.5, lab, fc=fc, fs=6)
ax.add_patch(Arc((x + 20, y + 17), 9, 7, theta1=20, theta2=160, color=INK2, lw=0.7))
arrow(x + 16.2, y + 18.5, x + 15.6, y + 18.0, color=INK2, lw=0.7, ms=4)
ax.text(x + 20, y + 22.5, "rotate", fontsize=5.5, ha="center", color=INK2)

save(fig, "fig1_method")
