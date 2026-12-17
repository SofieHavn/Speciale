import argparse
import csv
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def load_species(taxonomy_path):
    lines = taxonomy_path.read_text(encoding="utf-8").splitlines()
    try:
        start = lines.index("species") + 1
    except ValueError as exc:
        raise ValueError(f"No species section in {taxonomy_path}") from exc
    species = []
    for line in lines[start:]:
        fields = line.split()
        if not fields or fields[0] == "class_name":
            continue
        if len(fields) < 4 or not all(value.isdigit() for value in fields[-2:]):
            raise ValueError(f"Invalid species row in {taxonomy_path}: {line}")
        species.append(" ".join(fields[:-2]))
    if not species or len(species) != len(set(species)):
        raise ValueError(f"Empty or duplicate species in {taxonomy_path}")
    return set(species)


def load_hierarchy(hierarchy_path):
    mappings = {}
    with hierarchy_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        ranks = ("order", "family", "genus", "species")
        missing_columns = set(ranks) - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(f"Hierarchy missing columns: {', '.join(sorted(missing_columns))}")
        for row in reader:
            name = (row["species"] or "").strip()
            if not name:
                continue
            lineage = tuple((row[rank] or "").strip() for rank in ranks[:-1])
            if not all(lineage):
                raise ValueError(f"Incomplete taxonomy for {name}: {lineage}")
            if name in mappings and mappings[name] != lineage:
                raise ValueError(f"Conflicting taxonomy for {name}: {mappings[name]} and {lineage}")
            mappings[name] = lineage
    if not mappings:
        raise ValueError(f"No valid species rows in {hierarchy_path}")
    return mappings


def load_taxonomy(taxonomy_path, hierarchy_path):
    species = load_species(taxonomy_path)
    hierarchy = load_hierarchy(hierarchy_path)
    missing = species - hierarchy.keys()
    if missing:
        raise ValueError(f"Species missing from hierarchy: {', '.join(sorted(missing))}")
    return {name: hierarchy[name] for name in species}


def weighted_sample_without_replacement(rng, items, weights, k):
    pool = list(zip(items, weights))
    selected = []
    for _ in range(k):
        choice = rng.choices(pool, weights=[w for _, w in pool], k=1)[0]
        selected.append(choice[0])
        pool.remove(choice)
    return selected


def sample_species(mappings, seed, n=10):
    by_order = defaultdict(list)
    for species, lineage in mappings.items():
        by_order[lineage[0]].append((species, lineage))

    orders = sorted(by_order)
    extra_count = n - len(orders)
    if extra_count < 0 or n > len(mappings):
        raise ValueError(
            f"Cannot select {n} species: need at least {len(orders)} (one per order) "
            f"and at most {len(mappings)}"
        )

    rng = random.Random(seed)
    counts = {order: 1 for order in orders}
    remaining = extra_count
    while remaining:
        eligible = [o for o in orders if counts[o] < len(by_order[o])]
        weights = [len({lineage[1] for _, lineage in by_order[o]}) for o in eligible]
        picked = weighted_sample_without_replacement(
            rng, eligible, weights, min(remaining, len(eligible))
        )
        for order in picked:
            counts[order] += 1
        remaining -= len(picked)

    result = []
    for order in orders:
        candidates = sorted(by_order[order])
        chosen = []
        for _ in range(counts[order]):
            available = [
                item for item in candidates
                if item[0] not in {name for name, _ in chosen}
            ]
            unused_families = [
                item for item in available
                if item[1][1] not in {lineage[1] for _, lineage in chosen}
            ]
            if unused_families:
                available = unused_families
            else:
                unused_genera = [
                    item for item in available
                    if item[1][2] not in {lineage[2] for _, lineage in chosen}
                ]
                if unused_genera:
                    available = unused_genera

            families = sorted({lineage[1] for _, lineage in available})
            family_weights = [
                len({lineage[2] for _, lineage in available if lineage[1] == fam})
                for fam in families
            ]
            family = rng.choices(families, weights=family_weights, k=1)[0]

            family_items = [item for item in available if item[1][1] == family]
            genera = sorted({lineage[2] for _, lineage in family_items})
            genus_weights = [
                sum(1 for _, lineage in family_items if lineage[2] == gen)
                for gen in genera
            ]
            genus = rng.choices(genera, weights=genus_weights, k=1)[0]

            genus_items = [item for item in family_items if item[1][2] == genus]
            chosen.append(rng.choice(genus_items))
        result.extend(name for name, _ in chosen)
    return result


def family_summary(mappings):
    species_per_genus = Counter(mappings.values())
    family_genera = defaultdict(list)
    for (order, family, _), count in species_per_genus.items():
        family_genera[(order, family)].append(count)
    return {
        key: (len(counts), sum(counts), statistics.median(counts))
        for key, counts in family_genera.items()
    }


DOMAIN_COLORS = {
    "insects": ("#FFD085", "#FFE6C2"),
    "plants": ("#CAD593", "#E4EAC9"),
}
DOMAIN_ROOTS = {"insects": "Insecta", "plants": "Plantae"}


def plot_taxonomy(mappings, output_path, domain="insects"):
    order_color, family_color = DOMAIN_COLORS[domain]
    summary = family_summary(mappings)
    family_genera = defaultdict(lambda: defaultdict(list))
    for species, (order, family, genus) in mappings.items():
        family_genera[(order, family)][genus].append(species)

    families = sorted(summary)
    family_positions = {}
    genus_positions = {}
    summary_positions = {}
    next_position = 0
    for family in families:
        genera = sorted(family_genera[family])
        genus_count, species_count, _ = summary[family]
        if len(genera) < 4:
            positions = []
            if species_count > genus_count:
                summary_positions[family] = float(next_position)
                positions.append(next_position)
                next_position += 1
            for genus in genera:
                genus_positions[(family, genus)] = float(next_position)
                positions.append(next_position)
                next_position += 1
            family_positions[family] = statistics.mean(positions)
        else:
            family_positions[family] = float(next_position)
            summary_positions[family] = float(next_position)
            next_position += 1

    order_positions = {
        order: statistics.mean(
            position for (parent, _), position in family_positions.items() if parent == order
        )
        for order, _ in families
    }
    root_position = statistics.mean(order_positions.values())
    fig, ax = plt.subplots(figsize=(9.2, max(1.8, next_position * 0.34 + 0.6)))
    for position in order_positions.values():
        ax.plot(
            [0, 0.5, 0.5, 1],
            [root_position, root_position, position, position],
            color="#999999",
            linewidth=1,
            zorder=1,
        )
    for (family, _), position in genus_positions.items():
        ax.plot(
            [2, 2.55, 2.55, 3.2, 4.9],
            [family_positions[family], family_positions[family], position, position, position],
            color="#999999",
            linewidth=1,
            zorder=1,
        )
    for family, position in summary_positions.items():
        ax.plot(
            [2, 2.55, 2.55, 3.2, 4.9],
            [family_positions[family], family_positions[family], position, position, position],
            color="#999999",
            linewidth=1,
            zorder=1,
        )
    for (order, family), position in family_positions.items():
        ax.plot(
            [1, 1.5, 1.5, 2],
            [order_positions[order], order_positions[order], position, position],
            color="#999999",
            linewidth=1,
            zorder=1,
        )

    def label(x, y, text, color):
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=11,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": color, "edgecolor": "none"},
            zorder=2,
        )

    label(0, root_position, DOMAIN_ROOTS[domain], order_color)
    for order, position in order_positions.items():
        label(1, position, order, order_color)
    for family, position in family_positions.items():
        label(2, position, family[1], family_color)
    for family, position in summary_positions.items():
        genera, species, _ = summary[family]
        label(3.2, position, f"{genera} {'genus' if genera == 1 else 'genera'}", "white")
        label(4.9, position, f"{species} species ({species / genera:.2f} avg. species per genus)", "white")
    for (family, genus), position in genus_positions.items():
        label(3.2, position, genus, family_color)
        species = family_genera[family][genus]
        species_label = species[0] if len(species) < 2 else f"{len(species)} species"
        label(4.9, position, species_label, family_color if len(species) < 2 else "white")

    for x, heading in ((0, "Root"), (1, "Order"), (2, "Family"), (3.2, "Genus"), (4.9, "Species")):
        ax.text(x, -0.8, heading, ha="center", va="center", fontsize=12, fontweight="bold")
    ax.set_xlim(-0.5, 6.5)
    ax.set_ylim(next_position - 0.5, -1.3)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Sample insects or plot their full taxonomy.")
    parser.add_argument("task", choices=("select", "plot"))
    parser.add_argument("--domain", choices=tuple(DOMAIN_COLORS), default="insects")
    parser.add_argument("--taxonomy", type=Path)
    parser.add_argument("--hierarchy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=10, help="Number of species to select")
    args = parser.parse_args()

    if args.task == "select":
        if not args.taxonomy:
            parser.error("--taxonomy is required for the 'select' task")
        mappings = load_taxonomy(args.taxonomy, args.hierarchy)
        selected = sample_species(mappings, args.seed, args.n)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("\n".join(selected) + "\n", encoding="utf-8")
        print(f"Saved {len(selected)} species to {args.output} (seed {args.seed})")
    else:
        mappings = load_hierarchy(args.hierarchy)
        plot_taxonomy(mappings, args.output, args.domain)
        print(f"Saved {args.output} ({len(mappings)} species, {len(family_summary(mappings))} families)")


if __name__ == "__main__":
    main()