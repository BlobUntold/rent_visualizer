import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# Utility functions
# ----------------------------

def normalize(values):
    min_val = min(values)
    max_val = max(values)
    if max_val == min_val:
        return [1 for _ in values]  # all equal → neutral
    return [(max_val - v) / (max_val - min_val) for v in values]

def normalize_positive(values):
    min_val = min(values)
    max_val = max(values)
    if max_val == min_val:
        return [1 for _ in values]
    return [(v - min_val) / (max_val - min_val) for v in values]

# ----------------------------
# Main scoring function
# ----------------------------

def score_rentals(rentals, point_weights):
    df = pd.DataFrame(rentals)

    # Fill missing values with the minimum for each column (for normalization)
    for col in ["monthly_rent", "bathroom", "housemates", "accessibility", "size", "amenities", "aesthetic"]:
        if col not in df:
            df[col] = np.nan
        df[col] = df[col].fillna(df[col].min() if not df[col].isnull().all() else 0)

    # Use ranking for all criteria
    n = len(df)
    # For negative-valued criteria (lower is better), lowest value gets score 1
    df["rent_norm"] = (n - df["monthly_rent"].rank(method="min", ascending=True) + 1) / n
    df["housemates_norm"] = (n - df["housemates"].rank(method="min", ascending=True) + 1) / n

    # For positive-valued criteria (higher is better), highest value gets score 1
    df["accessibility_norm"] = df["accessibility"].rank(method="min", ascending=True) / n
    df["size_norm"] = df["size"].rank(method="min", ascending=True) / n
    df["amenities_norm"] = df["amenities"].rank(method="min", ascending=True) / n
    df["aesthetic_norm"] = df["aesthetic"].rank(method="min", ascending=True) / n

    # Bathroom: 1 = private, 0 = shared (already assumed, but clarify)
    df["bathroom_norm"] = df["bathroom"].apply(lambda x: 1 if x == 1 else 0)

    # Convert point allocations into normalized weights
    total_points = sum(point_weights.values())
    weights = {k: v / total_points for k, v in point_weights.items()}

    # Weighted score
    df["score"] = (
        df["rent_norm"] * weights["rent"] +
        df["bathroom_norm"] * weights["bathroom"] +
        df["accessibility_norm"] * weights["accessibility"] +
        df["size_norm"] * weights["size"] +
        df["housemates_norm"] * weights["housemates"] +
        df["amenities_norm"] * weights["amenities"] +
        df["aesthetic_norm"] * weights["aesthetic"]
    )

    return df.sort_values(by="score", ascending=False)

# ----------------------------
# Visualization Functions
# ----------------------------

def plot_scores(df):
    # Stacked bar chart for score breakdown
    plt.figure(figsize=(10, 6))
    categories = [
        "rent_norm", "bathroom_norm", "accessibility_norm",
        "size_norm", "housemates_norm", "amenities_norm", "aesthetic_norm"
    ]
    labels = [
        "Rent", "Bathroom", "Accessibility",
        "Size", "Housemates", "Amenities", "Aesthetic"
    ]
    # Get the weights from the score_rentals function
    # (Assumes the same weights as in score_rentals)
    # You may want to pass point_weights to this function for robustness
    point_weights = {
        "rent": 25,
        "bathroom": 20,
        "accessibility": 20,
        "size": 15,
        "housemates": 25,
        "amenities": 10,
        "aesthetic": 5
    }
    total_points = sum(point_weights.values())
    weights = [point_weights[k.replace('_norm','')] / total_points for k in categories]
    # Calculate the true contribution for each criterion
    contribs = []
    for _, row in df.iterrows():
        contrib = []
        for cat, w in zip(categories, weights):
            contrib.append(row[cat] * w)
        contribs.append(contrib)
    contribs = np.array(contribs)
    # Stack the bars
    bar_bottom = np.zeros(len(df))
    colors = plt.get_cmap('tab10').colors
    for i, (cat, label) in enumerate(zip(categories, labels)):
        contrib = contribs[:, i]
        plt.bar(df["name"], contrib, bottom=bar_bottom, color=colors[i % len(colors)], label=label)
        bar_bottom += contrib
    # Add value labels on top of each bar
    for idx, (name, score) in enumerate(zip(df["name"], df["score"])):
        plt.text(idx, score + 0.01, f"{score:.2f}", ha='center', va='bottom', fontsize=10, fontweight='bold')
    plt.title("Rental Option Score Breakdown")
    plt.xlabel("Option")
    plt.ylabel("Score")
    plt.legend(title="Criteria", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.show()

def radar_chart(df, option_names):
    categories = [
        "rent_norm", "bathroom_norm", "accessibility_norm",
        "size_norm", "housemates_norm", "amenities_norm", "aesthetic_norm"
    ]

    labels = [
        "Rent", "Bathroom", "Accessibility",
        "Size", "Housemates", "Amenities", "Aesthetic"
    ]

    num_vars = len(categories)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()

    fig, ax = plt.subplots(figsize=(6,6), subplot_kw=dict(polar=True))

    # Use a color palette for distinction
    import matplotlib
    color_map = matplotlib.colormaps.get_cmap('tab10')
    # Prepare a matrix of all values for all options
    all_values = []
    for name in option_names:
        row = df[df["name"] == name].iloc[0]
        all_values.append([row[c] for c in categories])
    all_values = np.array(all_values)

    # Jitter: for each axis, if values are identical, add a small offset per option
    jittered_values = []
    jitter_amount = 0.025
    for i, values in enumerate(all_values):
        jittered = values.copy()
        for j in range(len(categories)):
            # Find all options with the same value at this axis
            same = np.where(np.isclose(all_values[:, j], values[j], atol=1e-6))[0]
            if len(same) > 1:
                # Assign a unique offset based on the index among identicals
                idx_in_same = list(same).index(i)
                jittered[j] += (idx_in_same - (len(same)-1)/2) * jitter_amount
                jittered[j] = min(max(jittered[j], 0), 1)  # keep in [0,1]
        jittered_values.append(jittered)

    for idx, name in enumerate(option_names):
        row = df[df["name"] == name].iloc[0]
        values = [row[c] for c in categories]
        jittered = list(jittered_values[idx])
        jittered += jittered[:1]  # close loop for plotting
        color = color_map(idx % color_map.N)
        # Plot the line with thicker width
        ax.plot(angles + angles[:1], jittered, label=name, color=color, linewidth=2.5, zorder=2)
        # Add larger data point markers
        ax.scatter(angles + angles[:1], jittered, s=120, color=color, edgecolors='black', zorder=3)
        # Fill area with more visible alpha
        ax.fill(angles + angles[:1], jittered, color=color, alpha=0.18, zorder=1)
        # Annotate true values for clarity
        for angle, v, label in zip(angles, values, labels):
            ax.text(angle, v + 0.05, f"{v:.2f}", ha='center', va='center', fontsize=8, color=color, zorder=4)

    ax.set_xticks(angles)
    ax.set_xticklabels(labels)
    ax.set_title("Radar Comparison Chart")
    ax.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1))
    plt.show()

# ----------------------------
# Example Usage
# ----------------------------

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider, Button

    rentals = [
        {"name": "lily Kunstle", "monthly_rent": 1300, "bathroom": 1, "housemates": 0,
         "accessibility": 9, "size": 8, "amenities": 8, "aesthetic": 5},
        {"name": "Roisin Pinches", "monthly_rent": 1015, "bathroom": 1, "housemates": 1.5,
         "accessibility": 7, "size": 7, "amenities": 7, "aesthetic": 8},
        {"name": "Option C", "monthly_rent": 1300, "bathroom": 0, "housemates": 3,
         "accessibility": 7, "size": 6, "amenities": 7, "aesthetic": 6},
        {"name": "lily Kunstle2", "monthly_rent": 650, "bathroom": 1, "housemates": 1,
         "accessibility": 9, "size": 7, "amenities": 8, "aesthetic": 5}
    ]

    # Initial weights
    init_weights = {
        "rent": 30,
        "bathroom": 20,
        "accessibility": 20,
        "size": 15,
        "housemates": 25,
        "amenities": 10,
        "aesthetic": 5
    }

    # Slider setup
    slider_labels = ["rent", "bathroom", "accessibility", "size", "housemates", "amenities", "aesthetic"]
    slider_titles = ["Rent", "Bathroom", "Accessibility", "Size", "Housemates", "Amenities", "Aesthetic"]
    slider_min = 0
    slider_max = 50

    # Create a figure for sliders and plots
    fig = plt.figure(constrained_layout=True, figsize=(12, 10))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.18])
    ax_bar = fig.add_subplot(gs[0, 0])
    ax_radar = fig.add_subplot(gs[0, 1], polar=True)

    # Create sliders at the bottom, stacked in two columns
    sliders = []
    slider_width = 0.23
    slider_height = 0.045
    slider_spacing_x = 0.10
    slider_spacing_y = 0.08
    n_cols = 2
    n_rows = (len(slider_labels) + 1) // n_cols
    for i, (label, title) in enumerate(zip(slider_labels, slider_titles)):
        col = i % n_cols
        row = i // n_cols
        left = 0.08 + col * (slider_width + slider_spacing_x)
        bottom = 0.01 + (n_rows - 1 - row) * (slider_height + slider_spacing_y)
        ax = fig.add_axes([left, bottom, slider_width, slider_height])
        slider = Slider(ax, title, slider_min, slider_max, valinit=init_weights[label], valstep=1)
        sliders.append(slider)

    def update(val=None):
        # Get weights from sliders
        point_weights = {label: slider.val for label, slider in zip(slider_labels, sliders)}
        result = score_rentals(rentals, point_weights)
        # Print all columns for debugging
        with pd.option_context('display.max_columns', None):
            print(result)
        # Clear axes
        ax_bar.clear()
        ax_radar.clear()
        # Redraw bar chart
        # (Copy of plot_scores, but on ax_bar)
        categories = [
            "rent_norm", "bathroom_norm", "accessibility_norm",
            "size_norm", "housemates_norm", "amenities_norm", "aesthetic_norm"
        ]
        labels = [
            "Rent", "Bathroom", "Accessibility",
            "Size", "Housemates", "Amenities", "Aesthetic"
        ]
        total_points = sum(point_weights.values())
        weights = [point_weights[k.replace('_norm','')] / total_points for k in categories]
        contribs = []
        for _, row in result.iterrows():
            contrib = []
            for cat, w in zip(categories, weights):
                contrib.append(row[cat] * w)
            contribs.append(contrib)
        contribs = np.array(contribs)
        bar_bottom = np.zeros(len(result))
        colors = plt.get_cmap('tab10').colors
        for i, (cat, label) in enumerate(zip(categories, labels)):
            contrib = contribs[:, i]
            ax_bar.bar(result["name"], contrib, bottom=bar_bottom, color=colors[i % len(colors)], label=label)
            bar_bottom += contrib
        for idx, (name, score) in enumerate(zip(result["name"], result["score"])):
            ax_bar.text(idx, score + 0.01, f"{score:.2f}", ha='center', va='bottom', fontsize=10, fontweight='bold')
        ax_bar.set_title("Rental Option Score Breakdown")
        ax_bar.set_xlabel("Option")
        ax_bar.set_ylabel("Score")
        ax_bar.legend(title="Criteria", bbox_to_anchor=(1.05, 1), loc='upper left')
        ax_bar.grid(axis='y', linestyle='--', alpha=0.6)

        # Redraw radar chart
        option_names = list(result["name"])
        num_vars = len(categories)
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        # Prepare a matrix of all values for all options
        all_values = []
        for name in option_names:
            row = result[result["name"] == name].iloc[0]
            all_values.append([row[c] for c in categories])
        all_values = np.array(all_values)
        # Jitter: for each axis, if values are identical, add a small offset per option
        jittered_values = []
        jitter_amount = 0.025
        for i, values in enumerate(all_values):
            jittered = values.copy()
            for j in range(len(categories)):
                same = np.where(np.isclose(all_values[:, j], values[j], atol=1e-6))[0]
                if len(same) > 1:
                    idx_in_same = list(same).index(i)
                    jittered[j] += (idx_in_same - (len(same)-1)/2) * jitter_amount
                    jittered[j] = min(max(jittered[j], 0), 1)
            jittered_values.append(jittered)
        color_map = plt.get_cmap('tab10')
        for idx, name in enumerate(option_names):
            row = result[result["name"] == name].iloc[0]
            values = [row[c] for c in categories]
            jittered = list(jittered_values[idx])
            jittered += jittered[:1]
            color = color_map(idx % color_map.N)
            ax_radar.plot(angles + angles[:1], jittered, label=name, color=color, linewidth=2.5, zorder=2)
            ax_radar.scatter(angles + angles[:1], jittered, s=120, color=color, edgecolors='black', zorder=3)
            ax_radar.fill(angles + angles[:1], jittered, color=color, alpha=0.18, zorder=1)
            for angle, v, label in zip(angles, values, labels):
                ax_radar.text(angle, v + 0.05, f"{v:.2f}", ha='center', va='center', fontsize=8, color=color, zorder=4)
        ax_radar.set_xticks(angles)
        ax_radar.set_xticklabels(labels)
        ax_radar.set_title("Radar Comparison Chart")
        ax_radar.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1))

        fig.canvas.draw_idle()

    # Attach update to sliders
    for slider in sliders:
        slider.on_changed(update)

    update()  # Initial draw
    plt.show()
