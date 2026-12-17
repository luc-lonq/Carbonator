"""Colours and matplotlib settings shared by the notebooks."""
import matplotlib.pyplot as plt

BLUE, LIGHT_BLUE, ORANGE, INK, GREY = "#257de0", "#b6d5f8", "#f47230", "#191919", "#666666"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc",
                     "axes.titlelocation": "left", "axes.labelcolor": GREY, "xtick.color": GREY,
                     "ytick.color": GREY, "text.color": INK, "figure.dpi": 110})
