"""Script to generate and optimise CG models."""

import argparse
import logging
import os
import pathlib
import time
import warnings
from collections import defaultdict

# A fix for something with threads.
os.environ["OMP_NUM_THREADS"] = "6"
import atomlite
import cgexplore as cgx
import matplotlib as mpl
import matplotlib.pyplot as plt
import polars as pl
import stk
import stko
from openmm import OpenMMException
from rdkit import RDLogger

from model_enumeration.mgen_utilities import (
    construct_cage,
    custom_optimise_cage,
)
from model_enumeration.utilities import eb_str, isomer_energy, multi_cmap
from model_enumeration.validation_utilities import (
    abead_d,
    binder_bead,
    cbead_d,
    get_validation_forcefield,
    tetra_bead,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)
RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

attempts = (
    # (None, None, None), # noqa: ERA001
    ("set", "kamada", 10),
    ("set", "spring", 10),
    # ("set", "spectral", 10), # noqa: ERA001
    # ("regraphed", "spring", 10),  # noqa: ERA001
    ("regraphed", "kamada", 10),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run",
        action="store_true",
        help="set to iterate through structure functions",
    )
    return parser.parse_args()


def make_opt_plot(
    database_path: pathlib.Path,
    figure_dir: pathlib.Path,
    filename: str,
) -> dict:
    """Visualise stage of the optimisation produces the low-E conformer."""
    fig, ax = plt.subplots(figsize=(8, 5))

    stages = ("opt1", "smd", "shifted")
    sources = {i: 0 for i in stages}
    # Produces low energy structures.
    lowe_sources = {i: 0 for i in stages}
    for entry in cgx.utilities.AtomliteDatabase(database_path).get_entries():
        sources[entry.properties["source"]] += 1
        energy = entry.properties["energy_per_bb"]
        if energy < 1.0:
            lowe_sources[entry.properties["source"]] += 1

    ax.bar(
        stages,
        [lowe_sources[i] for i in stages],
        color="tab:blue",
        edgecolor="none",
        lw=2,
        label=f"{eb_str()} < 1.0",
        zorder=-2,
    )
    ax.bar(
        stages,
        [sources[i] for i in stages],
        color="none",
        edgecolor="k",
        lw=2,
        label="all",
    )

    ax.tick_params(axis="both", which="major", labelsize=16)
    ax.set_ylabel("count", fontsize=16)  # , color=color)

    ax.legend(fontsize=16)
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels(stages, rotation=45)
    ax.set_xlabel("stage", fontsize=16)
    ax.set_yscale("log")

    fig.tight_layout()
    fig.savefig(figure_dir / filename, dpi=360, bbox_inches="tight")
    fig.savefig(
        figure_dir / filename.replace(".png", ".pdf"),
        dpi=360,
        bbox_inches="tight",
    )
    plt.close()


def make_plot(  # noqa: C901, PLR0915
    figure_dir: pathlib.Path,
    database_path: pathlib.Path,
    filename: str,
) -> None:
    """Plot energies."""
    energies = defaultdict(list)
    bacs = defaultdict(list)
    for entry in cgx.utilities.AtomliteDatabase(database_path).get_entries():
        multi = entry.properties["multiplier"]
        energy = entry.properties["energy_per_bb"]
        bac_angle = entry.properties["forcefield_dict"]["v_dict"]["b_a_c"]

        if entry.properties["num_components"] > 1:
            continue

        energies[multi].append((bac_angle, energy, entry.key))
        bacs[bac_angle].append((multi, energy, entry.key))

    fig, (axx, ax) = plt.subplots(
        nrows=2,
        figsize=(8, 6),
        height_ratios=[1, 4],
        sharex=True,
    )

    countsx = {}
    for i, multi in enumerate(sorted([int(i) for i in energies])):
        instable = False
        idx = str(multi)
        min_energy_tuple = min(energies[idx], key=lambda p: p[1])

        bac_line = []
        for bac_angle in sorted(bacs):
            rel_energies = [i[1] for i in energies[idx] if i[0] == bac_angle]
            if len(rel_energies) == 0:
                continue
            min_energy = min(rel_energies)
            bac_line.append((bac_angle, min_energy))

            found_names_minus_mash = set()
            stable = []
            for entry_data in energies[idx]:
                if (
                    entry_data[0] == bac_angle
                    and entry_data[1] < isomer_energy()
                ):
                    names_minus_mash = "_".join(entry_data[-1].split("_")[:-1])

                    if names_minus_mash in found_names_minus_mash:
                        continue
                    found_names_minus_mash.add(names_minus_mash)
                    stable.append(entry_data)

            if len(stable) > 0:
                logging.info("stable cages: %s", stable)
                instable = True
            if bac_angle not in countsx:
                countsx[bac_angle] = 0
            countsx[bac_angle] += len(stable)

        ax.plot(
            [i[0] for i in bac_line],
            [i[1] for i in bac_line],
            c=multi_cmap[str(multi)],
            ls="-",
            marker="o",
            markersize=10,
            markeredgecolor="k",
            alpha=1.0,
            zorder=2,
            label=(
                f"M{idx}: {min_energy_tuple[0]}, {min_energy_tuple[2]}"
                if instable
                else f"M{idx}"
            ),
        )

    ax.tick_params(axis="both", which="major", labelsize=16)
    ax.set_yscale("log")
    ax.axhspan(ymin=0, ymax=isomer_energy(), facecolor="k", alpha=0.05)
    ax.set_ylabel(eb_str(), fontsize=16)

    axx.plot(
        list(countsx),
        [countsx[i] for i in countsx],
        c="k",
        marker="o",
        mec="k",
        zorder=2,
        markersize=6.0,
    )
    axx.tick_params(axis="both", which="major", labelsize=16)
    axx.set_ylabel("stable", fontsize=16)
    axx.set_ylim(0, None)

    leg = ax.legend(ncols=1, fontsize=12)
    for lh in leg.legend_handles:
        lh.set_alpha(1)

    ax.set_xlabel("target $bac$ angle [$^\\circ$]", fontsize=16)

    fig.tight_layout()
    fig.savefig(figure_dir / filename, dpi=360, bbox_inches="tight")
    fig.savefig(
        figure_dir / filename.replace(".png", ".pdf"),
        dpi=360,
        bbox_inches="tight",
    )
    plt.close()


def make_timings_plot(
    figure_dir: pathlib.Path,
    timing_file: pathlib.Path,
    filename: str,
) -> None:
    """Plot energies."""
    timings = pl.read_csv(
        timing_file,
        has_header=False,
        new_columns=[
            "lig",
            "multi",
            "num_vertices",
            "idx",
            "mash_idx",
            "opt-time/s",
            "ana-time/s",
        ],
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(
        timings["num_vertices"],
        timings["opt-time/s"],
        c="tab:blue",
        s=100,
        alpha=1,
        label="optimisation time",
        ec="k",
        rasterized=True,
    )
    ax.scatter(
        timings["num_vertices"],
        timings["ana-time/s"],
        c="tab:orange",
        s=100,
        alpha=1,
        label="analysis time",
        ec="k",
        rasterized=True,
    )

    ax.tick_params(axis="both", which="major", labelsize=16)
    ax.set_xlabel("num. vertices", fontsize=16)
    ax.set_ylabel("time [s]", fontsize=16)
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 50)
    ax.legend(fontsize=16)

    fig.tight_layout()
    fig.savefig(figure_dir / filename, dpi=360, bbox_inches="tight")
    fig.savefig(
        figure_dir / filename.replace(".png", ".pdf"),
        dpi=360,
        bbox_inches="tight",
    )
    plt.close()


def make_summary_plot(
    database_path: pathlib.Path,
    structure_dir: pathlib.Path,
    figure_dir: pathlib.Path,
    filename: str,
) -> dict:
    """Visualise energies."""
    fig, ax = plt.subplots(figsize=(8, 5))
    energies = defaultdict(list)

    tops = figure_dir / "ivalidation_tops.txt"
    if tops.exists():
        tops.unlink()

    to_save = []
    for entry in cgx.utilities.AtomliteDatabase(database_path).get_entries():
        multi = entry.properties["multiplier"]
        energy = entry.properties["energy_per_bb"]
        bac_angle = entry.properties["forcefield_dict"]["v_dict"]["b_a_c"]
        bite_angle = (bac_angle - 90) * 2

        vstr = entry.key.split("_")[2]

        if entry.properties["num_components"] > 1:
            continue
        energies[(multi, bite_angle)].append(
            (round(energy, 4), vstr, entry.key)
        )
        if energy < isomer_energy():
            to_save.append(entry.key)
            rdkit_molecule = atomlite.json_to_rdkit(entry.molecule)
            stk.BuildingBlock.init_from_rdkit_mol(rdkit_molecule).write(
                structure_dir / f"{entry.key}_optc.mol"
            )

        if multi == "4":
            rdkit_molecule = atomlite.json_to_rdkit(entry.molecule)
            stk.BuildingBlock.init_from_rdkit_mol(rdkit_molecule).write(
                structure_dir / f"{entry.key}_optc.mol"
            )

    with tops.open("w") as f:
        for ts in sorted(to_save):
            file_ = structure_dir / f"{ts}_optc.mol"
            if file_.exists():
                f.write(f"{file_} ")

    vmin = 0
    vmax = 1
    for multi, bite_angle in energies:
        sorted_energies = sorted(
            energies[(multi, bite_angle)], key=lambda p: p[0]
        )
        min_energy = sorted_energies[0]

        cgx.utilities.AtomliteDatabase(database_path).get_molecule(
            min_energy[2]
        ).with_centroid((0, 0, 0)).write(
            structure_dir / f"{min_energy[2]}_optc.mol"
        )

        x = int(bite_angle)
        y = int(multi)

        ax.scatter(
            x,
            y,
            c=min_energy[0],
            vmin=vmin,
            vmax=vmax,
            alpha=1.0,
            edgecolor="k",
            s=200,
            marker="s",
            cmap="Blues_r",
        )
        ax.text(
            x=x,
            y=y,
            s=min_energy[1],
            horizontalalignment="center",
            verticalalignment="center_baseline",
            color="w" if min_energy[0] < 0.5 else "k",  # noqa: PLR2004
            fontsize=6,
        )

    ax.tick_params(axis="both", which="major", labelsize=16)
    ax.set_xlabel("target bite angle [deg]", fontsize=16)
    ax.set_ylabel("multiplier", fontsize=16)

    cbar_ax = fig.add_axes([1.01, 0.2, 0.02, 0.7])
    cmap = mpl.cm.Blues_r
    norm = mpl.colors.Normalize(vmin=0, vmax=vmax)
    cbar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cbar_ax,
        orientation="vertical",
    )
    cbar.ax.tick_params(labelsize=16)
    cbar.set_label(eb_str(), fontsize=16)

    fig.tight_layout()
    fig.savefig(
        figure_dir / filename,
        dpi=360,
        bbox_inches="tight",
    )
    fig.savefig(
        figure_dir / filename.replace(".png", ".pdf"),
        dpi=360,
        bbox_inches="tight",
    )
    plt.close()


def plot_skew_energy(
    database_path: pathlib.Path,
    figure_dir: pathlib.Path,
    filename: str,
) -> None:
    """Visualise energies."""
    fig, ax = plt.subplots(figsize=(8, 5))

    xys = []
    for entry in cgx.utilities.AtomliteDatabase(database_path).get_entries():
        # Only do base entries.
        if "lowest_e_of_mash" not in entry.properties:
            continue

        skewness = float(entry.properties["skewness"])
        energy = float(entry.properties["energy_per_bb"])
        xys.append((skewness, energy))

    ax.scatter(
        [i[0] for i in xys],
        [i[1] for i in xys],
        c="tab:blue",
        s=50,
        alpha=1,
        ec="w",
        rasterized=True,
    )

    ax.tick_params(axis="both", which="major", labelsize=16)
    ax.set_xlabel("skewness", fontsize=16)
    ax.set_ylabel(eb_str(), fontsize=16)
    ax.set_yscale("log")
    ax.legend(ncols=3, fontsize=16)

    fig.tight_layout()
    fig.savefig(
        figure_dir / filename,
        dpi=360,
        bbox_inches="tight",
    )
    fig.savefig(
        figure_dir / filename.replace(".png", ".pdf"),
        dpi=360,
        bbox_inches="tight",
    )
    plt.close()


def main() -> None:  # noqa: C901, PLR0912, PLR0915
    """Run script."""
    args = _parse_args()

    wd = pathlib.Path("/home/tarziaa/workingspace/skewed_production/")
    (wd / "figures").mkdir(exist_ok=True)
    run_prefix = "mnl2n_i"
    figure_dir = wd / "figures" / run_prefix

    calculation_dir = wd / f"{run_prefix}_calculations"
    structure_dir = wd / f"{run_prefix}_structures"
    ligand_dir = wd / f"{run_prefix}_ligands"
    data_dir = wd / f"{run_prefix}_data"
    database_path = data_dir / f"{run_prefix}_run.db"

    calculation_dir.mkdir(exist_ok=True)
    structure_dir.mkdir(exist_ok=True)
    ligand_dir.mkdir(exist_ok=True)
    data_dir.mkdir(exist_ok=True)
    figure_dir.mkdir(exist_ok=True)

    ditopic_prec = cgx.molecular.TwoC1Arm(bead=cbead_d, abead1=abead_d)
    tetrato_prec = cgx.molecular.FourC1Arm(bead=tetra_bead, abead1=binder_bead)
    stoichimetry_l_m = (2, 1)
    studies = (
        {"bac": 90, "multi": (2, 3, 4)},
        {"bac": 95, "multi": (2, 3, 4)},
        {"bac": 100, "multi": (2, 3, 4)},
        {"bac": 105, "multi": (2, 3, 4)},
        {"bac": 110, "multi": (2, 3, 4)},
        {"bac": 115, "multi": (2, 3, 4)},
        {"bac": 120, "multi": (2, 3, 4, 6, 8)},
        {"bac": 125, "multi": (2, 3, 4, 6, 8)},
        {"bac": 130, "multi": (2, 3, 4, 6, 8)},
        {"bac": 135, "multi": (2, 3, 4, 6, 8)},
        {"bac": 140, "multi": (2, 3, 4, 6, 8)},
        {"bac": 145, "multi": (2, 3, 4, 6, 8, 12)},
        {"bac": 150, "multi": (2, 3, 4, 6, 8, 12)},
        {"bac": 155, "multi": (2, 3, 4, 6, 8, 12, 24)},
        {"bac": 160, "multi": (2, 3, 4, 6, 8, 12, 24)},
        {"bac": 165, "multi": (2, 3, 4, 6, 8, 12, 24)},
    )
    ligands = {
        str(i["bac"]): {
            "forcefield": get_validation_forcefield(
                bac_angle=i["bac"],
                identifier=str(i["bac"]),
            ),
            "ditopic": ditopic_prec,
            "tetra": tetrato_prec,
            "multipliers": i["multi"],
        }
        for i in studies
    }

    max_num = 1000

    if args.run:
        for lig in ligands:
            forcefield = ligands[lig]["forcefield"]
            ditopic = ligands[lig]["ditopic"]
            tetra = ligands[lig]["tetra"]

            ditopic_name = (
                f"{ditopic.get_name()}_f{forcefield.get_identifier()}"
            )
            ditopic_bb = cgx.utilities.optimise_ligand(
                molecule=ditopic.get_building_block(),
                name=ditopic_name,
                output_dir=calculation_dir,
                forcefield=forcefield,
                platform=None,
            )
            ditopic_bb.write(str(ligand_dir / f"{ditopic_name}_optl.mol"))
            ditopic_bb = ditopic_bb.clone()

            tetra_name = f"{tetra.get_name()}_f{forcefield.get_identifier()}"
            tetra_bb = cgx.utilities.optimise_ligand(
                molecule=tetra.get_building_block(),
                name=tetra_name,
                output_dir=calculation_dir,
                forcefield=forcefield,
                platform=None,
            )
            tetra_bb.write(str(ligand_dir / f"{tetra_name}_optl.mol"))
            tetra_bb = tetra_bb.clone()

            for multiplier in ligands[lig]["multipliers"]:
                iterator = cgx.scram.SkewedTopologyIterator(
                    building_block_counts={
                        tetra_bb: stoichimetry_l_m[1] * multiplier,
                        ditopic_bb: stoichimetry_l_m[0] * multiplier,
                    },
                )

                logging.info(
                    "doing: ligand %s, multi %s with %s graphs",
                    lig,
                    multiplier,
                    iterator.count_graphs(),
                )

                count = 0
                for topology_code in iterator.yield_graphs():
                    if max_num is not None and count > max_num:
                        logger.info("stopping iteration")
                        break

                    if topology_code.contains_doubles():
                        count += 1

                    s = time.time()
                    config_name = f"{lig}_{multiplier}_{topology_code.idx}"

                    if cgx.utilities.AtomliteDatabase(
                        database_path
                    ).has_molecule(key=config_name):
                        continue

                    conformer_db_path = calculation_dir / f"{config_name}.db"
                    for midx, (method, layout_type, scale) in enumerate(
                        attempts
                    ):
                        name = f"{config_name}_{midx}"

                        try:
                            constructed_molecule = construct_cage(
                                method=method,
                                layout_type=layout_type,  # type:ignore[arg-type]
                                scale=scale,  # type:ignore[arg-type]
                                topology_code=topology_code,
                                iterator=iterator,
                                configuration=None,
                                vertex_positions=None,
                            )
                        except ValueError:
                            continue

                        # Optimise and save.
                        logger.info("building %s", name)

                        try:
                            conformer = custom_optimise_cage(
                                molecule=constructed_molecule,
                                name=name,
                                output_dir=calculation_dir,
                                forcefield=forcefield,
                                platform=None,
                                database_path=conformer_db_path,
                                potential_names=[],
                            )

                            if (
                                conformer is not None
                                and conformer.energy_decomposition[
                                    "total energy"
                                ][0]
                                is not None
                            ):
                                num_components = len(
                                    stko.Network.init_from_molecule(
                                        conformer.molecule
                                    ).get_connected_components()
                                )

                                energy_per_bb = (
                                    cgx.utilities.get_energy_per_bb(
                                        energy_decomposition=(
                                            conformer.energy_decomposition
                                        ),
                                        number_building_blocks=(
                                            iterator.get_num_building_blocks()
                                        ),
                                    )
                                )

                                properties = {
                                    "forcefield_dict": (
                                        forcefield.get_forcefield_dictionary()
                                    ),
                                    "energy_per_bb": energy_per_bb,
                                    "num_components": num_components,
                                    "mash_idx": midx,
                                    "config_name": config_name,
                                    "num_bbs": (
                                        iterator.get_num_building_blocks()
                                    ),
                                    "multiplier": str(multiplier),
                                    "topology_code_vmap": tuple(
                                        (int(i[0]), int(i[1]))
                                        for i in topology_code.vertex_map
                                    ),
                                    "skewness": (
                                        topology_code.get_skewness_upper_bound()
                                    ),
                                }
                                cgx.utilities.AtomliteDatabase(
                                    conformer_db_path
                                ).add_properties(
                                    key=name,
                                    property_dict=properties,  # type:ignore[arg-type]
                                )

                        except (OpenMMException, ValueError):
                            logger.info("failed optimisation of %s", name)

                    conformer_db = cgx.utilities.AtomliteDatabase(
                        conformer_db_path
                    )
                    min_energy_structure = None
                    min_energy = float("inf")
                    min_energy_key = None
                    for entry in conformer_db.get_entries():
                        # Handle failed opt.
                        if "energy_per_bb" not in entry.properties:
                            continue

                        if (
                            float(entry.properties["energy_per_bb"])  # type:ignore[arg-type]
                            < min_energy
                        ):
                            min_energy = float(
                                entry.properties["energy_per_bb"]  # type:ignore[arg-type]
                            )
                            min_energy_structure = conformer_db.get_molecule(
                                key=entry.key
                            )
                            min_energy_key = entry.key

                    if min_energy_structure is None:
                        return min_energy

                    # To file.
                    min_energy_structure.write(  # type:ignore[union-attr]
                        str(structure_dir / f"{config_name}_optc.mol")
                    )
                    logger.info(
                        "Time taken for full opt: %s",
                        round(time.time() - s, 2),
                    )

                    # To database.
                    cgx.utilities.AtomliteDatabase(database_path).add_molecule(
                        molecule=min_energy_structure,  # type:ignore[arg-type]
                        key=config_name,
                    )
                    initial_properties = (
                        cgx.utilities.AtomliteDatabase(conformer_db_path)
                        .get_entry(min_energy_key)
                        .properties
                    )
                    cgx.utilities.AtomliteDatabase(
                        database_path
                    ).add_properties(
                        key=config_name,
                        property_dict=initial_properties,
                    )

                    properties = {
                        "lowest_e_of_mash": True,
                    }
                    cgx.utilities.AtomliteDatabase(
                        database_path
                    ).add_properties(key=config_name, property_dict=properties)

                make_plot(
                    database_path=database_path,
                    figure_dir=figure_dir,
                    filename=f"{run_prefix}_1.png",
                )

    make_summary_plot(
        database_path=database_path,
        structure_dir=structure_dir,
        figure_dir=figure_dir,
        filename=f"{run_prefix}_2.png",
    )
    make_plot(
        database_path=database_path,
        figure_dir=figure_dir,
        filename=f"{run_prefix}_1.png",
    )
    make_opt_plot(
        database_path=database_path,
        figure_dir=figure_dir,
        filename=f"{run_prefix}_5.png",
    )
    plot_skew_energy(
        database_path=database_path,
        figure_dir=figure_dir,
        filename=f"{run_prefix}_6.png",
    )
    return None


if __name__ == "__main__":
    main()
