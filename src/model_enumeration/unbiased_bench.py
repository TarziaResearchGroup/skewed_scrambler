"""Script to generate and optimise CG models."""

import argparse
import logging
import os
import pathlib
import warnings

# A fix for something with threads.
os.environ["OMP_NUM_THREADS"] = "6"
import cgexplore as cgx
import matplotlib.pyplot as plt
import stk
import stko
from openmm import OpenMMException
from rdkit import RDLogger

from model_enumeration.mgen_utilities import (
    construct_cage,
    surff_optimise_cage,
)
from model_enumeration.utilities import eb_str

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


def make_summary_plot(
    database_path: pathlib.Path,
    figure_dir: pathlib.Path,
    run_prefix: str,
    studies: dict[int, dict],
) -> None:
    """Visualise energies."""
    for study in studies:
        fig, (ax, ax2) = plt.subplots(
            nrows=2,
            height_ratios=(1, 2),
            figsize=(8, 6),
        )
        xys = []
        min_energy = 1e24
        min_energy_key = None
        min_x = {}
        for entry in cgx.utilities.AtomliteDatabase(
            database_path
        ).get_entries():
            if study not in entry.key:
                continue

            multi = int(entry.properties["multiplier"])
            energy = entry.properties["energy_per_bb"]

            if multi not in min_x:
                min_x[multi] = energy
            else:
                min_x[multi] = min((energy, min_x[multi]))

            xys.append((multi, float(energy), entry.key))
            if energy < min_energy:
                min_energy_key = entry.key
                min_energy = energy

        xys = [(i[0], (i[1] - min_energy) * 2625.5, i[2]) for i in xys]
        min_x = {i: (j - min_energy) * 2625.5 for i, j in min_x.items()}

        sorted_data = sorted(xys, key=lambda x: x[1], reverse=False)
        top_5 = sorted_data[:5]
        logger.info("top 5 for study %s:\n%s", study, top_5)

        ax.scatter(
            [i[0] for i in xys],
            [i[1] for i in xys],
            # c=sc,
            alpha=1.0,
            edgecolor="k",
            s=60,
            marker="o",
            label=f"{study}:{min_energy_key}",
        )
        ax2.scatter(
            [i[0] for i in xys],
            [i[1] for i in xys],
            # c=sc,
            alpha=1.0,
            edgecolor="k",
            s=60,
            marker="o",
            label=f"{study}:{min_energy_key}",
        )

        ax2.plot(
            sorted(min_x.keys()),
            [min_x[i] for i in sorted(min_x.keys())],
            c="k",
            zorder=-2,
        )

        ax.tick_params(axis="both", which="major", labelsize=16)

        ax2.legend(fontsize=16, ncols=3)
        ax2.tick_params(axis="both", which="major", labelsize=16)
        ax2.set_xlabel("multiplier", fontsize=16)
        ax2.set_ylabel(f"rel. {eb_str()}", fontsize=16)
        ax2.set_ylim(0, 10)

        fig.tight_layout()
        fig.savefig(
            figure_dir / f"{run_prefix}_{study}.png",
            dpi=360,
            bbox_inches="tight",
        )
        fig.savefig(
            figure_dir / f"{run_prefix}_{study}.pdf",
            dpi=360,
            bbox_inches="tight",
        )
        plt.close()


def main() -> None:  # noqa: C901, PLR0912, PLR0915
    """Run script."""
    args = _parse_args()

    wd = pathlib.Path("/home/tarziaa/workingspace/skewed_production/")
    (wd / "figures").mkdir(exist_ok=True)
    run_prefix = "atom_m12l24"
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

    # Produce a Fe+2 atom with 6 functional groups.
    iron_atom = stk.BuildingBlock(
        smiles="[Fe+2]",
        functional_groups=(
            stk.SingleAtom(stk.Fe(0, charge=2)) for i in range(6)
        ),
        position_matrix=[[0, 0, 0]],
    )

    # Define coordinating ligand with dummy bromine groups and
    # metal coordinating functional groups.
    bb2 = stk.BuildingBlock(
        smiles="C1=NC(C=NBr)=CC=C1",
        functional_groups=[
            stk.SmartsFunctionalGroupFactory(
                smarts="[#6]~[#7X2]~[#35]",
                bonders=(1,),
                deleters=(),
            ),
            stk.SmartsFunctionalGroupFactory(
                smarts="[#6]~[#7X2]~[#6]",
                bonders=(1,),
                deleters=(),
            ),
        ],
    )

    # Build iron complex with delta stereochemistry.
    iron_oct_delta = stk.ConstructedMolecule(
        topology_graph=stk.metal_complex.OctahedralDelta(
            metals=iron_atom, ligands=bb2, optimizer=stk.MCHammer()
        ),
    )

    paddlewheel = stk.ConstructedMolecule(
        topology_graph=stk.metal_complex.Paddlewheel(
            metals=stk.BuildingBlock(
                smiles="[Cu+2]",
                functional_groups=(
                    stk.SingleAtom(stk.Cu(0, charge=2)) for i in range(4)
                ),
                position_matrix=([0, 0, 0],),
            ),
            ligands=stk.BuildingBlock(
                smiles="OC(Br)=O",
                functional_groups=[
                    stk.SmartsFunctionalGroupFactory(
                        smarts="[#6]~[#8]~[#1]",
                        bonders=(1,),
                        deleters=(2,),
                    ),
                    stk.SmartsFunctionalGroupFactory(
                        smarts="[#6]~[#8X1]",
                        bonders=(1,),
                        deleters=(),
                    ),
                ],
            ),
            reaction_factory=stk.DativeReactionFactory(
                stk.GenericReactionFactory(
                    bond_orders={
                        frozenset(
                            {
                                stk.GenericFunctionalGroup,
                                stk.SingleAtom,
                            }
                        ): 9,
                    },
                ),
            ),
        ),
    )

    building_block_library = {
        "m12_former": stk.BuildingBlock(
            smiles="c1cc(cc(c1)c2ccncc2)c3ccncc3",
            functional_groups=[
                stk.SmartsFunctionalGroupFactory(
                    smarts="[#6]~[#7X2]~[#6]",
                    bonders=(1,),
                    deleters=(),
                ),
            ],
        ),
        "m6_former": stk.BuildingBlock(
            smiles="Cn1c2ccc(cc2c3cc(ccc13)c4ccncc4)c5ccncc5",
            functional_groups=[
                stk.SmartsFunctionalGroupFactory(
                    smarts="[#6]~[#7X2]~[#6]",
                    bonders=(1,),
                    deleters=(),
                ),
            ],
        ),
        "m4_former": stk.BuildingBlock(
            smiles="c1cncc(c1)c2ccc(cc2)c3cccnc3",
            functional_groups=[
                stk.SmartsFunctionalGroupFactory(
                    smarts="[#6]~[#7X2]~[#6]",
                    bonders=(1,),
                    deleters=(),
                ),
            ],
        ),
        "pd": stk.BuildingBlock(
            smiles="[Pd+2]",
            functional_groups=(
                stk.SingleAtom(stk.Pd(0, charge=2)) for i in range(4)
            ),
            position_matrix=[[0.0, 0.0, 0.0]],
        ),
        "cc20_amine": stk.BuildingBlock(
            smiles="C1CC(CC(C1)N)N",
            functional_groups=[stk.PrimaryAminoFactory()],
        ),
        "cc20_aldehyde": stk.BuildingBlock(
            smiles="C1=C(C=C(C=C1C=O)C=O)C=O",
            functional_groups=[stk.AldehydeFactory()],
        ),
        "cc3_amine": stk.BuildingBlock(
            smiles="NC1CCCCC1N",
            functional_groups=[stk.PrimaryAminoFactory()],
        ),
        "diphen": stk.BuildingBlock(
            smiles="C1=CC(C2=CC=C(Br)C=C2)=CC=C1Br",
            functional_groups=[stk.BromoFactory()],
        ),
        "iron_oct_delta": stk.BuildingBlock.init_from_molecule(
            molecule=iron_oct_delta,
            functional_groups=[stk.BromoFactory()],
        ),
        "cu_pw": stk.BuildingBlock.init_from_molecule(
            molecule=paddlewheel,
            functional_groups=[stk.BromoFactory()],
        ),
        "cu_pw_org": stk.BuildingBlock(
            smiles="C(Br)1=CC(Br)=CC=C1",
            functional_groups=[stk.BromoFactory()],
        ),
    }

    studies = {
        "s1": {
            "multi": (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12),
            "bb_lib": {
                building_block_library["pd"]: 1,
                building_block_library["m12_former"]: 2,
            },
            "charge_per_mult": 0,
            "num_unpaired_e_per_mult": 0,
        },
        "s2": {
            "multi": (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12),
            "bb_lib": {
                building_block_library["pd"]: 1,
                building_block_library["m6_former"]: 2,
            },
            "charge_per_mult": 0,
            "num_unpaired_e_per_mult": 0,
        },
        "s3": {
            "multi": (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12),
            "bb_lib": {
                building_block_library["pd"]: 1,
                building_block_library["m4_former"]: 2,
            },
            "charge_per_mult": 0,
            "num_unpaired_e_per_mult": 0,
        },
        "s4": {
            "multi": (1, 2, 3, 4),
            "bb_lib": {
                building_block_library["cc20_aldehyde"]: 2,
                building_block_library["cc20_amine"]: 3,
            },
            "charge_per_mult": 0,
            "num_unpaired_e_per_mult": 0,
        },
        "s5": {
            "multi": (1, 2, 3, 4),
            "bb_lib": {
                building_block_library["cc20_aldehyde"]: 2,
                building_block_library["cc3_amine"]: 3,
            },
            "charge_per_mult": 0,
            "num_unpaired_e_per_mult": 0,
        },
        "s6": {
            "multi": (1, 2, 3),
            "bb_lib": {
                building_block_library["iron_oct_delta"]: 2,
                building_block_library["diphen"]: 3,
            },
            "charge_per_mult": 0,
            "num_unpaired_e_per_mult": 0,
        },
        "s7": {
            "multi": (12,),  # 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12),
            "bb_lib": {
                building_block_library["cu_pw"]: 1,
                building_block_library["cu_pw_org"]: 2,
            },
            "charge_per_mult": 0,
            "num_unpaired_e_per_mult": 0,
        },
    }

    max_num = 100
    if args.run:
        for study in studies:
            for multiplier in studies[study]["multi"]:
                iterator = cgx.scram.SkewedTopologyIterator(
                    building_block_counts={
                        i: j * multiplier
                        for i, j in studies[study]["bb_lib"].items()
                    },
                )

                logging.info(
                    "doing: ligand %s, multi %s with %s graphs",
                    study,
                    multiplier,
                    iterator.count_graphs(),
                )

                count = 0
                for topology_code in iterator.yield_graphs():
                    # Only goes beyond max num for those not containing
                    # doubles.
                    if max_num is not None and count > max_num:  # noqa: SIM102
                        if topology_code.contains_doubles():
                            continue

                    if topology_code.contains_doubles():
                        count += 1

                    config_name = f"{study}_{multiplier}_{topology_code.idx}"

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
                        constructed_molecule.write(  # type:ignore[union-attr]
                            str(structure_dir / f"{name}_unopt.mol")
                        )

                        try:
                            conformer = surff_optimise_cage(
                                molecule=constructed_molecule,
                                name=name,
                                output_dir=calculation_dir,
                                database_path=conformer_db_path,
                                charge=studies[study]["charge_per_mult"]
                                * int(multiplier),
                                num_unpaired_e=studies[study][
                                    "num_unpaired_e_per_mult"
                                ]
                                * int(multiplier),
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
                                    conformer.energy_decomposition[
                                        "total energy"
                                    ][0]
                                    / iterator.get_num_building_blocks()
                                )
                                energy_per_mult = (
                                    conformer.energy_decomposition[
                                        "total energy"
                                    ][0]
                                    / int(multiplier)
                                )

                                properties = {
                                    "energy": conformer.energy_decomposition[
                                        "total energy"
                                    ][0],
                                    "energy_per_bb": energy_per_bb,
                                    "energy_per_mult": energy_per_mult,
                                    "charge": studies[study]["charge_per_mult"]
                                    * int(multiplier),
                                    "num_unpaired_e": studies[study][
                                        "num_unpaired_e_per_mult"
                                    ],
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
        run_prefix=run_prefix,
        studies=studies,
    )

    return None


if __name__ == "__main__":
    main()
