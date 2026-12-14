from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image

# ============================================================
# SETTINGS
# ============================================================

FIG_DIR = Path(__file__).resolve().parent / "Statisic" / "plots_observed_vs_predicted_mean"

OUT_PNG = FIG_DIR / "MAIN_Figure_Observed_vs_Predicted_19_variables_clean.png"
#OUT_PDF = FIG_DIR / "MAIN_Figure_Observed_vs_Predicted_19_variables_clean.pdf"

PANELS = [
    ("Gait speed (m/s)", "irregular_GaitSpeed_ObsVsPred.png"),
    ("Stride length (m)", "irregular_StrideLength_ObsVsPred.png"),
    ("Walk ratio (cm·min·step⁻¹)", "irregular_WalkRatio_ObsVsPred.png"),

    ("Cadence (steps·min⁻¹)", "irregular_Cadence_ObsVsPred.png"),
    ("Double support time (% gait cycle)", "irregular_DoubleSupportTime_ObsVsPred.png"),
    ("Stance time (s)", "irregular_StanceTime_ObsVsPred.png"),
    ("Swing time (s)", "irregular_SwingTime_ObsVsPred.png"),
    ("Step time (s)", "irregular_StepTime_ObsVsPred.png"),
    ("Stride time (s)", "irregular_StrideTime_ObsVsPred.png"),
    ("SPARC (unitless)", "irregular_SPARC_ObsVsPred.png"),

    ("Step width (cm)", "irregular_StepWidth_ObsVsPred.png"),
    ("MoS AP (mm)", "irregular_MoS_AP_ObsVsPred.png"),
    ("MoS ML (mm)", "irregular_MoS_ML_ObsVsPred.png"),

    ("GVI (unitless)", "irregular_GVI_ObsVsPred.png"),
    ("CV gait speed (%)", "irregular_CV_GaitSpeed_ObsVsPred.png"),
    ("CV step width (%)", "irregular_CV_StepWidth_ObsVsPred.png"),

    ("SI double support time (%)", "irregular_SI_DoubleSupportTime_ObsVsPred.png"),
    ("SI stride length (%)", "irregular_SI_StrideLength_ObsVsPred.png"),
    ("SI step width (%)", "irregular_SI_StepWidth_ObsVsPred.png"),
]

# Crop settings to remove original labels/titles from each PNG
# Adjust slightly if needed depending on your source images
CROP_LEFT = 70
CROP_TOP = 65
CROP_RIGHT = 20
CROP_BOTTOM = 65

N_COLS = 4
N_ROWS = 5

# ============================================================
# CHECK FILES
# ============================================================

missing = []
for _, filename in PANELS:
    if not (FIG_DIR / filename).exists():
        missing.append(filename)

if missing:
    raise FileNotFoundError(
        "The following figure files were not found:\n" + "\n".join(missing)
    )

# ============================================================
# BUILD FIGURE
# ============================================================

fig, axes = plt.subplots(N_ROWS, N_COLS, figsize=(16, 18))
axes = axes.flatten()

for i, (title, filename) in enumerate(PANELS):
    path = FIG_DIR / filename

    img = Image.open(path)
    w, h = img.size

    # Crop image to remove original labels
    cropped = img.crop((
        CROP_LEFT,
        CROP_TOP,
        w - CROP_RIGHT,
        h - CROP_BOTTOM
    ))

    ax = axes[i]
    ax.imshow(cropped)

    # Remove ticks
    ax.set_xticks([])
    ax.set_yticks([])

    # Remove frame/spines
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Centered title
    ax.set_title(title, fontsize=12, fontweight="bold", pad=6, loc="center")

    row = i // N_COLS
    col = i % N_COLS

    # Y-axis label only for left column
    if col == 0:
        ax.set_ylabel("Predicted", fontsize=12, fontweight="bold", labelpad=18)

    # X-axis label only for bottom row
    if row == N_ROWS - 1:
        ax.set_xlabel("Observed", fontsize=12, fontweight="bold", labelpad=12)

# Hide unused subplot(s)
for j in range(len(PANELS), len(axes)):
    axes[j].axis("off")
    for spine in axes[j].spines.values():
        spine.set_visible(False)

# Global figure title
fig.suptitle(
    "Observed versus predicted irregular-surface gait outcomes",
    fontsize=18,
    fontweight="bold",
    y=0.995
)

plt.tight_layout(rect=[0, 0, 1, 0.985])

# Save outputs
fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight")
#fig.savefig(OUT_PDF, bbox_inches="tight")
plt.close(fig)

print("Saved:")
print(OUT_PNG)
#print(OUT_PDF)