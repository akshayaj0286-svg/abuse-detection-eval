"""Draw reports/recall_by_length.png from reports/slices.csv."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .train import REPORTS


def main() -> None:
    df = pd.read_csv(REPORTS / "slices.csv")
    overall = df.loc[df.slice == "overall", "recall"].item()
    df = df[df.slice == "length"].set_index("value").loc[
        ["short (<50)", "medium (50-99)", "long (100+)"]
    ]
    df["recall"] = df.caught / df.hate_posts
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bars = ax.barh(df.index, df.recall, color="#2a78d6", height=0.55)
    ax.bar_label(
        bars, [f"{r:.0%} ({c} of {n})" for r, c, n in zip(df.recall, df.caught, df.hate_posts)],
        padding=4,
    )
    ax.axvline(overall, color="#555", ls="--", lw=1)
    ax.text(overall + 0.006, 2.05, f"overall {overall:.0%}", color="#555", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.55)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("Share of hate-speech posts caught (recall)")
    ax.set_ylabel("Post length, characters")
    ax.set_title("The model misses most long hate-speech posts", loc="left", pad=16)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS / "recall_by_length.png", dpi=150)


if __name__ == "__main__":
    main()
