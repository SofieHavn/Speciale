import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parents[1])
)
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from src.dataset_creation.config import COLOR_PALETTE

# Flatten the nested dictionary into a list of (name, hex_code) tuples
flat_colors = []
for category, shades in COLOR_PALETTE.items():
    if isinstance(shades, dict):
        for name, hex_code in shades.items():
            # Create a clean display name combining category and shade if helpful, or just use name
            flat_colors.append((f"{category}: {name}", str(hex_code).lstrip('#')))

n = len(flat_colors)
cols = 3
rows = (n + cols - 1) // cols

fig, ax = plt.subplots(figsize=(12, rows * 1.5))
ax.set_xlim(0, cols)
ax.set_ylim(0, rows)
ax.axis('off')

for i, (name, hex_code) in enumerate(flat_colors):
    r = rows - 1 - (i // cols)
    c = i % cols
    
    rect = patches.Rectangle((c + 0.1, r + 0.1), 0.8, 0.7, facecolor='#' + hex_code, edgecolor='none')
    ax.add_patch(rect)
    
    rgb = tuple(int(hex_code[j:j+2], 16) for j in (0, 2, 4))
    brightness = (rgb[0] * 299 + rgb[1] * 587 + rgb[2] * 114) / 1000
    text_color = 'white' if brightness < 128 else 'black'
    
    label_text = f"{name}\n#{hex_code}"
    ax.text(c + 0.5, r + 0.45, label_text, color=text_color, fontsize=10, fontweight='bold', 
            ha='center', va='center')

plt.title('Color Palette with Names', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('color_palette_named.png', dpi=300, bbox_inches='tight')
print("Saved successfully.")
plt.show()