import matplotlib.pyplot as plt
import numpy as np

cluster_sizes = {0: 187, 1: 32, 2: 75, 3: 30, 4: 130}
subgenre_counts = {
    'SWING': 360,
    'LATIN': 27,
    'BALLAD': 10,
    'FUNK': 19,
    'TWOBEAT': 32
}
subgenre_cluster_counts = {
    'SWING': {0: 155, 1: 20, 2: 59, 3: 17, 4: 109},
    'LATIN': {0: 13, 2: 4, 3: 1, 4: 9},
    'BALLAD': {0: 6, 1: 3, 4: 1},
    'FUNK': {0: 8, 2: 1, 3: 2, 4: 8},
    'TWOBEAT': {0: 1, 1: 9, 2: 11, 3: 10, 4: 1}
}

clusters = sorted(cluster_sizes.keys())
subgenres = list(subgenre_counts.keys())

colors = {
    'SWING': '#bcbd22',
    'LATIN': '#8c564b',
    'BALLAD': '#ff7f0e',
    'FUNK': '#2ca02c',
    'TWOBEAT': '#17becf'
}

fig, ax = plt.subplots(figsize=(14, 7))
x = np.arange(len(clusters)) * 2
width = 0.15
offsets = np.linspace(-width * (len(subgenres)-1)/2, width * (len(subgenres)-1)/2, len(subgenres))

for i, sub in enumerate(subgenres):
    percentages = [
        100 * subgenre_cluster_counts[sub].get(c, 0) / subgenre_counts[sub]
        for c in clusters
    ]
    ax.bar(x + offsets[i], percentages, width=width, label=sub, color=colors[sub])

ax.set_xticks(x)
ax.set_xticklabels([f"Cluster {c}" for c in clusters], fontsize=14)
ax.set_ylabel("% of subgenre in cluster", fontsize=16)
ax.set_xlabel("Clusters", fontsize=16)
ax.set_ylim(0, 100)
ax.tick_params(axis='y', labelsize=14)
ax.legend(title="Subgenre", fontsize=13, title_fontsize=14, bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.show()