import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(13, 7.0)); ax.set_xlim(0, 13); ax.set_ylim(0, 7.0); ax.axis("off")
BLUE, GREY, KF = "#dbe9f6", "#eeeeee", "#f6c36b"

def box(x, y, w, h, text, fc=GREY, ec="#444", fs=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")

def arrow(x1, y1, x2, y2, c="#333", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, color=c, lw=1.4, linestyle=ls))

# main pipeline (one window)
y = 4.4
box(0.2, y, 1.7, 1.0, "Window\n9 ch x 128", BLUE)
box(3.3, y, 2.6, 1.0, "CNN trunk\n(5 conv, 2 max-pool)\nfeature map 128 x 32", BLUE)
box(7.3, y, 1.8, 1.0, "Global avg pool\nvector 128", BLUE)
box(10.3, y, 1.2, 1.0, "Linear\nhead", BLUE)
box(11.9, y, 1.0, 1.0, "Activity\n(6 classes)", BLUE)
arrow(1.9, y+.5, 3.3, y+.5); arrow(5.9, y+.5, 7.3, y+.5); arrow(9.1, y+.5, 10.3, y+.5); arrow(11.5, y+.5, 11.9, y+.5)

# Kalman stages
box(1.9, y+1.25, 1.4, 0.7, "V1  Kalman\non raw signal", KF, fs=9, bold=True)
ax.text(2.6, y+2.05, "along time, per channel", ha="center", fontsize=8, style="italic")
arrow(1.05, y+1.0, 2.0, y+1.25, c="#b36b00", ls="--"); arrow(3.2, y+1.25, 3.9, y+1.0, c="#b36b00", ls="--")
box(5.9, y+1.25, 1.4, 0.7, "V2  Kalman\npre-pool", KF, fs=9, bold=True)
ax.text(6.6, y+2.05, "along the 32 time steps", ha="center", fontsize=8, style="italic")
arrow(5.4, y+1.0, 6.0, y+1.25, c="#b36b00", ls="--"); arrow(7.2, y+1.25, 7.9, y+1.0, c="#b36b00", ls="--")

# post-pool: across windows
ax.text(0.2, 3.5, "V3  Kalman post-pool: the pooled vectors of consecutive windows of one wearer (time order) are filtered across windows",
        fontsize=10, fontweight="bold")
xs = [1.0, 4.0, 7.0, 10.0]
for i, x in enumerate(xs):
    box(x, 1.55, 1.7, 0.8, f"pooled vector\nwindow t{'' if i==0 else ('+'+str(i)) if i>0 else ''}".replace("window tt","window t"), BLUE, fs=9)
    box(x, 0.35, 1.7, 0.8, "Kalman\nstate", KF, fs=9, bold=True)
    arrow(x+.85, 1.55, x+.85, 1.15)
    box(x+.25, 2.75, 1.2, 0.5, "head", BLUE, fs=9); 
    arrow(x+.85, 1.15, x+.85, 1.15)
for a, b in zip(xs[:-1], xs[1:]):
    arrow(a+1.7, 0.75, b, 0.75, c="#b36b00")
    ax.text((a+1.7+b)/2, 0.9, "carry\n(state, P)", ha="center", fontsize=7.5)
ax.text(11.9, 0.75, "reset only at\nwearer boundary,\nnever on labels", fontsize=8, va="center")
for x in xs:
    arrow(x+1.1, 1.15, x+1.1, 2.75, c="#b36b00")
ax.text(0.2, 0.08, "Fixed mode: R = 1.  Adaptive mode: R from the window's own roughness (blind).  Q learned per channel.  Plug-in = added to a trained CNN; trained = learned jointly with the CNN.",
        fontsize=8.2)
plt.tight_layout()
fig.savefig("assets/fig_kalman_placements.png", dpi=200); fig.savefig("assets/fig_kalman_placements.pdf")
