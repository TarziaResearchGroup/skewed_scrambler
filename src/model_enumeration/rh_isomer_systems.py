"""Script to generate and optimise CG models."""

import argparse
import itertools as it
import logging
import os
import pathlib
import warnings
from collections import defaultdict

# A fix for something with threads.
os.environ["OMP_NUM_THREADS"] = "6"

from typing import TYPE_CHECKING

import agx
import cgexplore as cgx
import matplotlib as mpl
import matplotlib.pyplot as plt
import stko
from openmm import OpenMMException
from rdkit import RDLogger

from model_enumeration.mgen_utilities import (
    construct_cage,
    custom_optimise_cage,
)
from model_enumeration.utilities import (
    eb_str,
    isomer_energy,
    multi_cmap,
)

if TYPE_CHECKING:
    import stk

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


def make_summary_plot(
    database_path: pathlib.Path,
    figure_dir: pathlib.Path,
    filename: str,
    width_height: tuple[float, float] = (7, 10),
) -> dict:
    """Visualise energies."""
    fig, ax = plt.subplots(figsize=width_height)
    energies = {}

    xs = []

    base_names = set()
    for entry in cgx.utilities.AtomliteDatabase(database_path).get_entries():
        if "lowest_e_of_mash" not in entry.properties:
            continue
        multi = str(entry.properties["multiplier"])
        if multi not in xs:
            xs.append(multi)

        base_name = "_".join(entry.properties["config_name"].split("_")[:2])
        base_names.add(base_name)
        tidx = entry.properties["topology_idx"]
        bidx = entry.properties["bb_config_idx"]
        midx = entry.properties["mash_idx"]
        energy = entry.properties["energy_per_bb"]

        if (base_name, multi) not in energies:
            energies[(base_name, multi)] = []

        if entry.properties["num_components"] > 1:
            continue
        energies[(base_name, multi)].append(
            (round(energy, 4), tidx, bidx, midx)
        )

    base_names = sorted(base_names)

    # create the new map
    cmap = plt.cm.Blues_r  # define the colormap
    # extract all colors from the .jet map
    cmaplist = [cmap(i) for i in range(cmap.N)]
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "Custom cmap", cmaplist, cmap.N
    )

    # define the bins and normalize
    bounds = [0, 0.3, 1.0, 5.0, 10.0]
    norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
    for (base_name, multi), evalues in energies.items():
        sorted_energies = sorted(evalues, key=lambda p: p[0])
        min_energy = sorted_energies[0]

        x = xs.index(multi)
        y = base_names.index(base_name)

        ax.scatter(
            x,
            y,
            c=min_energy[0],
            alpha=1.0,
            edgecolor="k",
            s=200,
            marker="s",
            cmap=cmap,
            norm=norm,
        )
        ax.text(
            x=x + 0.5,
            y=y,
            s=f"t:{min_energy[1]},b:{min_energy[2]}",
            horizontalalignment="center",
            verticalalignment="center_baseline",
            color="k",
            fontsize=10,
        )

    ax.tick_params(axis="both", which="major", labelsize=16)
    ax.set_xlabel("multiplier", fontsize=16)
    ax.set_xticks(list(range(len(xs))))
    ax.set_xticklabels(xs)
    ax.set_yticks(list(range(len(base_names))))
    ax.set_yticklabels(base_names)

    for i in list(range(len(xs))):
        ax.axvline(int(i) + 0.8, c="k", alpha=0.5)

    cbar_ax = fig.add_axes([1.01, 0.2, 0.02, 0.7])
    cbar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cbar_ax,
        orientation="vertical",
    )
    cbar.ax.tick_params(labelsize=16)
    cbar.set_label(f"1:1:1 {eb_str()}", fontsize=16)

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


def study_4_plot(
    database_path: pathlib.Path,
    figure_dir: pathlib.Path,
    filename: str,
) -> None:
    """Visualise energies."""
    fig, ax = plt.subplots(ncols=1, figsize=(8, 5))

    cmap = {
        "cs3l1_cs3l1p": "tab:blue",
        "cs3l1_cs3l6p": "tab:orange",
    }

    xs = {}
    for entry in cgx.utilities.AtomliteDatabase(database_path).get_entries():
        if "lowest_e_of_mash" not in entry.properties:
            continue

        ey = entry.properties["energy_per_bb"]
        base_name = "_".join(entry.properties["config_name"].split("_")[:2])
        string = entry.key

        if ey < isomer_energy():
            xs[string] = len(xs)

            p = ax.bar(
                xs[string],
                ey,
                fc=cmap[base_name],
                alpha=1.0,
                ec="k",
            )
            ax.bar_label(
                p,
                labels=[round(ey, 2)],
                rotation=90,
                label_type="edge",
                padding=8,
                fontsize=12,
            )

    ax.tick_params(axis="both", which="major", labelsize=16)
    ax.set_ylabel(eb_str(), fontsize=16)
    ax.set_ylim(0, None)

    ax.set_xticks([xs[i] for i in xs])
    ax.set_xticklabels(list(xs), fontsize=16, rotation=90)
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


def study_4_plot_5(
    database_path: pathlib.Path,
    figure_dir: pathlib.Path,
    filename: str,
) -> dict:
    """Visualise energies."""
    fig, ax = plt.subplots(ncols=1, figsize=(8, 5))

    cmap = {
        "cs3l1_cs3l1p": "tab:blue",
        "cs3l1_cs3l6p": "tab:orange",
    }
    xmap = {
        "cs3l1_cs3l1p": -0.1,
        "cs3l1_cs3l6p": 0.1,
    }

    xs = {"isomer A": 0, "isomer B": 1}
    for entry in cgx.utilities.AtomliteDatabase(database_path).get_entries():
        if "lowest_e_of_mash" not in entry.properties:
            continue

        ey = entry.properties["energy_per_bb"]

        tidx = entry.properties["topology_idx"]
        bidx = entry.properties["bb_config_idx"]
        base_name = "_".join(entry.properties["config_name"].split("_")[:2])
        if (tidx, bidx) == (0, 89):
            x = xs["isomer A"] + xmap[base_name]
        elif (tidx, bidx) == (0, 112):
            x = xs["isomer B"] + xmap[base_name]
        else:
            continue
        string = base_name.split("_")
        string = string[0].split("cs3")[1] + "-" + string[1].split("cs3")[1]

        p = ax.bar(
            x,
            ey,
            width=0.1,
            fc=cmap[base_name],
            alpha=1.0,
            ec="k",
        )
        ax.bar_label(
            p,
            labels=[f"{string}: {round(ey, 2)}"],
            rotation=90,
            label_type="edge",
            padding=8,
            fontsize=12,
        )

    ax.tick_params(axis="both", which="major", labelsize=16)
    ax.set_ylabel(eb_str(), fontsize=16)
    ax.set_ylim(0, 1.2)

    ax.set_xticks([xs[i] for i in xs])
    ax.set_xticklabels(list(xs), fontsize=16, rotation=0)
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


def study_4_plot_2(
    database_path: pathlib.Path,
    figure_dir: pathlib.Path,
    filename: str,
) -> dict:
    """Visualise energies."""
    fig, (ax, ax2) = plt.subplots(ncols=2, figsize=(16, 5))

    counts = {}
    counts_low = {}
    for entry in cgx.utilities.AtomliteDatabase(database_path).get_entries():
        if "lowest_e_of_mash" not in entry.properties:
            continue

        ey = entry.properties["energy_per_bb"]
        m = int(entry.properties["multiplier"])
        base_name = "_".join(entry.properties["config_name"].split("_")[:2])
        if base_name not in counts:
            counts[base_name] = 0
            counts_low[base_name] = 0

        if m == 6:  # noqa: PLR2004
            if ey < 1:
                counts[base_name] += 1
            if ey < isomer_energy():
                counts_low[base_name] += 1

        if base_name != "cs3l1_cs3l1p":
            continue

        ax.scatter(
            m,
            ey,
            c="tab:blue",
            s=120,
            ec="k",
        )

    ax.tick_params(axis="both", which="major", labelsize=16)
    ax.set_ylabel(eb_str(), fontsize=16)
    ax.set_xlabel("multiplier", fontsize=16)
    ax.set_xticks([2, 3, 4, 5, 6])

    bar = ax2.bar(
        range(len(counts_low)),
        list(counts_low.values()),
        align="center",
        fc="tab:orange",
        label=f"{eb_str(no_unit=True)}<0.3",
    )
    ax2.bar_label(bar, fmt="%.f", fontsize=16)
    ax2.bar(
        range(len(counts)),
        list(counts.values()),
        align="center",
        fc="none",
        ec="k",
        label=f"{eb_str(no_unit=True)}<1.0",
    )

    ax2.tick_params(axis="both", which="major", labelsize=16)
    ax2.set_ylabel("count", fontsize=16)
    ax2.set_xticks(range(len(counts)), list(counts.keys()))
    ax2.legend(fontsize=16)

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


def make_summary_plot2(
    database_path: pathlib.Path,
    figure_dir: pathlib.Path,
    filename: str,
) -> None:
    """Visualise energies."""
    fig, (axx, ax) = plt.subplots(
        nrows=2,
        figsize=(16, 6),
        height_ratios=[1, 3],
        sharex=True,
    )

    x_multi_mins = {i: defaultdict(float) for i in multi_cmap}
    x_count = {i: defaultdict(int) for i in multi_cmap}
    min_at_all_xs = defaultdict(int)
    basenames = {}
    for entry in cgx.utilities.AtomliteDatabase(database_path).get_entries():
        if "lowest_e_of_mash" not in entry.properties:
            continue
        multi = str(entry.properties["multiplier"])

        base_name = "_".join(entry.properties["config_name"].split("_")[:2])

        if base_name not in basenames:
            basenames[base_name] = len(basenames)
        x = basenames[base_name]
        x_count[multi][x] += 1
        energy = entry.properties["energy_per_bb"]

        if entry.properties["num_components"] > 1:
            continue

        if x not in x_multi_mins[multi]:
            x_multi_mins[multi][x] = energy
        else:
            x_multi_mins[multi][x] = min((x_multi_mins[multi][x], energy))

        if x not in min_at_all_xs:
            min_at_all_xs[x] = energy
        else:
            min_at_all_xs[x] = min((min_at_all_xs[x], energy))

    for i in range(len(basenames) - 1):
        ax.axvline(x=i + 0.5, c="k", alpha=0.2)
        axx.axvline(x=i + 0.5, c="k", alpha=0.2)

    for multi in multi_cmap:
        if len(x_multi_mins[multi]) == 0:
            continue
        edict = x_multi_mins[multi]

        ax.plot(
            sorted(edict),
            [edict[i] for i in sorted(edict)],
            c="none",
            markerfacecolor=multi_cmap[multi],
            mec="k",
            marker="o",
            alpha=1,
            markersize=12,
            label=f"$m=${multi}",
        )
        axx.plot(
            list(x_count[multi]),
            [x_count[multi][i] for i in x_count[multi]],
            c="none",
            markerfacecolor=multi_cmap[multi],
            mec="k",
            marker="o",
            zorder=2,
            markersize=12,
        )

    ax.plot(
        sorted(min_at_all_xs),
        [min_at_all_xs[i] for i in sorted(min_at_all_xs)],
        c="k",
        alpha=1,
        zorder=-1,
    )

    ax.tick_params(axis="both", which="major", labelsize=16)
    ax.set_xticks(list(range(len(basenames))))
    ax.set_xticklabels(basenames, rotation=0)
    ax.set_ylabel(eb_str(), fontsize=16)
    ax.set_yscale("log")
    ax.set_xlim(-0.5, len(basenames) - 0.5)
    ax.axhspan(ymin=0, ymax=isomer_energy(), facecolor="k", alpha=0.05)
    ax.legend(fontsize=16)

    axx.tick_params(axis="both", which="major", labelsize=16)
    axx.set_ylabel("calcs", fontsize=16)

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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run",
        action="store_true",
        help="set to iterate through structure functions",
    )
    return parser.parse_args()


def main() -> None:  # noqa: C901, PLR0912, PLR0915
    """Run script."""
    args = _parse_args()

    wd = pathlib.Path("/home/tarziaa/workingspace/skewed_production/")
    run_prefix = "rh_isomer"
    calculation_dir = wd / f"{run_prefix}_calculations"
    calculation_dir.mkdir(exist_ok=True)
    structure_dir = wd / f"{run_prefix}_structures"
    structure_dir.mkdir(exist_ok=True)
    ligand_dir = wd / f"{run_prefix}_ligands"
    ligand_dir.mkdir(exist_ok=True)
    data_dir = wd / f"{run_prefix}_data"
    data_dir.mkdir(exist_ok=True)
    (wd / "figures").mkdir(exist_ok=True)
    figure_dir = wd / "figures" / f"{run_prefix}"
    figure_dir.mkdir(exist_ok=True)
    database_path = data_dir / f"{run_prefix}.db"

    # Define a definer dictionary.
    # These are constants, while different systems can override these
    # parameters.
    cg_scale = 2
    constant_definer_dict = {
        # Bonds.
        "mb": ("bond", 1.0, 1e5),
        # Angles.
        "bmb": ("pyramid", 90, 1e2),
        "mba": ("angle", 180, 1e2),
        "mbe": ("angle", 180, 1e2),
        "aca": ("angle", 180, 1e2),
        "ede": ("angle", 180, 1e2),
        # Torsions.
        "bacab": ("tors", "0134", 180, 50, 1),
        # Nonbondeds.
        "m": ("nb", 10.0, 1.0),
        "d": ("nb", 10.0, 1.0),
        "e": ("nb", 10.0, 1.0),
        "a": ("nb", 10.0, 1.0),
        "b": ("nb", 10.0, 1.0),
        "c": ("nb", 10.0, 1.0),
    }

    # Define beads.
    bead_library = cgx.molecular.BeadLibrary.from_bead_types(
        # Type and coordination.
        {"m": 4, "a": 2, "b": 2, "c": 2, "d": 2, "e": 2}
    )

    # Define your forcefield alterations as building blocks.
    building_block_library = {
        "cs3l1": {
            "precursor": cgx.molecular.TwoC1Arm(
                bead=bead_library.get_from_type("d"),
                abead1=bead_library.get_from_type("e"),
            ),
            "mod_definer_dict": {
                "be": ("bond", 1.5 / cg_scale, 1e5),
                "ed": ("bond", 7.9 / 2 / cg_scale, 1e5),
                "bed": ("angle", 120, 1e2),
            },
        },
        "cs3l1p": {
            "precursor": cgx.molecular.TwoC1Arm(
                bead=bead_library.get_from_type("c"),
                abead1=bead_library.get_from_type("a"),
            ),
            "mod_definer_dict": {
                "ba": ("bond", 1.5 / cg_scale, 1e5),
                "ac": ("bond", 2.4 / 2 / cg_scale, 1e5),
                "bac": ("angle", 150, 1e2),
            },
        },
        "cs3l6p": {
            "precursor": cgx.molecular.TwoC1Arm(
                bead=bead_library.get_from_type("c"),
                abead1=bead_library.get_from_type("a"),
            ),
            "mod_definer_dict": {
                "ba": ("bond", 1.5 / cg_scale, 1e5),
                "ac": ("bond", 4.8 / 2 / cg_scale, 1e5),
                "bac": ("angle", 150, 1e2),
            },
        },
        "tetra": {
            "precursor": cgx.molecular.FourC1Arm(
                bead=bead_library.get_from_type("m"),
                abead1=bead_library.get_from_type("b"),
            ),
            "mod_definer_dict": {},
        },
    }

    systems = {
        "cs3l1_cs3l1p": {
            "stoichiometry_map": {"tetra": 1, "cs3l1": 1, "cs3l1p": 1},
            "multipliers": (1, 2, 3, 4, 5, 6),
            "vdw_cutoff": 2,
        },
        "cs3l1_cs3l6p": {
            "stoichiometry_map": {"tetra": 1, "cs3l1": 1, "cs3l6p": 1},
            "multipliers": (1, 2, 3, 4, 5, 6),
            "vdw_cutoff": 2,
        },
    }

    if args.run:
        for system_name, syst_d in systems.items():
            logger.info("doing system: %s", system_name)
            # Merge constant dict with modifications from different systems.
            merged_definer_dicts = (
                cgx.systems_optimisation.merge_definer_dicts(
                    original_definer_dict=constant_definer_dict,
                    new_definer_dicts=[
                        building_block_library[i]["mod_definer_dict"]  # type:ignore[misc]
                        for i in syst_d["stoichiometry_map"]  # type:ignore[attr-defined]
                    ],
                )
            )

            forcefield = cgx.systems_optimisation.get_forcefield_from_dict(
                identifier=f"{system_name}ff",
                prefix=f"{system_name}ff",
                vdw_bond_cutoff=int(syst_d["vdw_cutoff"]),  # type:ignore[call-overload]
                present_beads=bead_library.get_present_beads(),
                definer_dict=merged_definer_dicts,
            )

            # Build all the building blocks and pre optimise their structures.
            bb_map = {}
            for prec_name in syst_d["stoichiometry_map"]:  # type:ignore[attr-defined]
                prec: cgx.molecular.Precursor = building_block_library[  # type:ignore[assignment]
                    prec_name
                ]["precursor"]
                bb: stk.BuildingBlock = cgx.utilities.optimise_ligand(  # type:ignore[assignment]
                    molecule=prec.get_building_block(),
                    name=f"{system_name}_{prec.get_name()}",
                    output_dir=calculation_dir,
                    forcefield=forcefield,
                    platform=None,
                ).clone()
                bb.write(
                    str(
                        ligand_dir
                        / f"{system_name}_{prec.get_name()}_optl.mol"
                    )
                )
                bb_map[str(prec_name)] = bb

            for multiplier in syst_d["multipliers"]:  # type:ignore[attr-defined]
                logger.info(
                    "doing system: %s, multi: %s", system_name, multiplier
                )

                # Define a connectivity based on a multiplier.
                iterator = cgx.scram.SkewedTopologyIterator(
                    building_block_counts={
                        bb_map[name]: stoich * multiplier  # type:ignore[misc]
                        for name, stoich in syst_d["stoichiometry_map"].items()  # type:ignore[attr-defined]
                    },
                )
                logger.info(
                    "graph iteration has %s graphs", iterator.count_graphs()
                )

                possible_bbdicts = iterator.get_configurations()
                logging.info(
                    "building block iteration has %s options",
                    len(possible_bbdicts),
                )

                run_topology_codes: list[agx.ConfiguredCode] = []
                for bb_config, topology_code in it.product(
                    possible_bbdicts,
                    iterator.yield_graphs(),
                ):
                    # Filter graphs for 1-loops.
                    if topology_code.contains_parallels():
                        continue

                    configured = agx.ConfiguredCode(topology_code, bb_config)
                    if not agx.utilities.is_configured_code_isomorphic(
                        test_code=configured,
                        run_topology_codes=run_topology_codes,
                    ):
                        continue

                    run_topology_codes.append(configured)

                    # Here we apply a multi-initial state, multi-step geometry
                    # optimisation algorithm.
                    config_name = (
                        f"{system_name}_{multiplier}_"
                        f"{topology_code.idx}_b{bb_config.idx}"
                    )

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
                                configuration=bb_config,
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
                                    "topology_idx": topology_code.idx,
                                    "config_name": config_name,
                                    "num_bbs": (
                                        iterator.get_num_building_blocks()
                                    ),
                                    "multiplier": str(multiplier),
                                    "topology_code_vmap": tuple(
                                        (int(i[0]), int(i[1]))
                                        for i in topology_code.vertex_map
                                    ),
                                    "bb_config_idx": bb_config.idx,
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

    make_summary_plot(
        database_path=database_path,
        figure_dir=figure_dir,
        filename=f"{run_prefix}_3.png",
    )
    study_4_plot_5(
        database_path=database_path,
        figure_dir=figure_dir,
        filename=f"{run_prefix}_1.png",
    )
    study_4_plot_2(
        database_path=database_path,
        figure_dir=figure_dir,
        filename=f"{run_prefix}_2.png",
    )
    make_summary_plot2(
        database_path=database_path,
        figure_dir=figure_dir,
        filename=f"{run_prefix}_4.png",
    )
    study_4_plot(
        database_path=database_path,
        figure_dir=figure_dir,
        filename=f"{run_prefix}_5.png",
    )
    return None


if __name__ == "__main__":
    main()
