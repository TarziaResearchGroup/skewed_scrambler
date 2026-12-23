"""Script to generate and optimise CG models."""

import argparse
import logging
import os
import pathlib
import warnings

import numpy as np

# A fix for something with threads.
os.environ["OMP_NUM_THREADS"] = "6"
import cgexplore as cgx
import matplotlib.pyplot as plt
import stk
import stko
from openmm import OpenMMException
from rdkit import RDLogger

from model_enumeration.mgen_utilities import (
    OrcaCalculation,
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
    filename: str,
) -> None:
    """Visualise energies."""
    fig, ax = plt.subplots(figsize=(8, 5))

    studies = {"s1": "tab:blue", "s2": "tab:orange", "s3": "tab:green"}

    for study, sc in studies.items():
        xys = []
        min_energy = 1e24
        for entry in cgx.utilities.AtomliteDatabase(
            database_path
        ).get_entries():
            if study not in entry.key:
                continue

            multi = entry.properties["multiplier"]
            print(
                entry.key,
                entry.properties["energy"],
                entry.properties["energy_per_bb"],
                entry.properties["energy_per_mult"],
            )
            energy = entry.properties["energy_per_bb"]

            xys.append((int(multi), float(energy)))
            min_energy = min((min_energy, energy))

        xys = [(i[0], (i[1] - min_energy) * 2625.5) for i in xys]

        ax.scatter(
            [i[0] for i in xys],
            [i[1] for i in xys],
            c=sc,
            alpha=1.0,
            edgecolor="k",
            s=60,
            marker="o",
            label=study,
        )

    ax.tick_params(axis="both", which="major", labelsize=16)
    ax.set_xlabel("multiplier", fontsize=16)
    ax.set_ylabel(eb_str(), fontsize=16)
    ax.legend(fontsize=16)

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


class Cycle(stk.cage.Cage):
    _vertex_prototypes = [  # noqa: RUF012
        stk.cage.AngledVertex(
            id=0,
            position=np.array([0.34944601634828665, -1, -0.03344724223902875]),
            use_neighbor_placement=True,
            aligner_edge=1,
        ),
        stk.cage.AngledVertex(
            id=1,
            position=np.array(
                [0.020681430373961543, -0.521649458904881, -0.9086731879416765]
            ),
            use_neighbor_placement=True,
            aligner_edge=0,
        ),
        stk.cage.AngledVertex(
            id=2,
            position=np.array(
                [-0.3267583588048363, 0.47194280742453404, -0.8767248220522095]
            ),
            use_neighbor_placement=True,
            aligner_edge=0,
        ),
        stk.cage.AngledVertex(
            id=3,
            position=np.array(
                [
                    -0.34991588566528586,
                    0.9998422497466598,
                    0.030546739992717547,
                ]
            ),
            use_neighbor_placement=True,
            aligner_edge=0,
        ),
        stk.cage.AngledVertex(
            id=4,
            position=np.array(
                [0.3267100757998586, -0.4710891852026395, 0.8781321322965184]
            ),
            use_neighbor_placement=True,
            aligner_edge=0,
        ),
        stk.cage.AngledVertex(
            id=5,
            position=np.array(
                [-0.02016327805198459, 0.5209535869363271, 0.9101663799436788]
            ),
            use_neighbor_placement=True,
            aligner_edge=0,
        ),
    ]

    _edge_prototypes = [  # noqa: RUF012
        stk.Edge(
            id=0,
            vertex1=_vertex_prototypes[0],
            vertex2=_vertex_prototypes[1],
        ),
        stk.Edge(
            id=1,
            vertex1=_vertex_prototypes[0],
            vertex2=_vertex_prototypes[4],
        ),
        stk.Edge(
            id=2,
            vertex1=_vertex_prototypes[1],
            vertex2=_vertex_prototypes[2],
        ),
        stk.Edge(
            id=3,
            vertex1=_vertex_prototypes[2],
            vertex2=_vertex_prototypes[3],
        ),
        stk.Edge(
            id=4,
            vertex1=_vertex_prototypes[3],
            vertex2=_vertex_prototypes[5],
        ),
        stk.Edge(
            id=5,
            vertex1=_vertex_prototypes[4],
            vertex2=_vertex_prototypes[5],
        ),
    ]


def main() -> None:  # noqa: C901, PLR0912, PLR0915
    """Run script."""
    args = _parse_args()

    wd = pathlib.Path("/home/tarziaa/workingspace/skewed_production/")
    (wd / "figures").mkdir(exist_ok=True)
    run_prefix = "atom_multi"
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

    bb1 = stk.BuildingBlock(
        smiles="C1C(OC)=C(OC)C=C(C#CBr)C=1C#CBr",
        functional_groups=[stk.BromoFactory()],
    )
    bb2 = stk.BuildingBlock(
        smiles="BrC1C(C(C)C)=NN([H])C=1C(C)C",
        functional_groups=[
            stk.SmartsFunctionalGroupFactory(
                smarts="[#6]~[#7X2]~[#7X3H1]",
                bonders=(1,),
                deleters=(),
            ),
            stk.SmartsFunctionalGroupFactory(
                smarts="[#6]~[#7X3H1](~[#1])~[#7X2]",
                bonders=(1,),
                deleters=(2,),
            ),
        ],
    )
    au = stk.BuildingBlock(
        smiles="[Au]",
        functional_groups=(stk.SingleAtom(stk.Au(0)) for i in range(2)),
        position_matrix=[[0.0, 0.0, 0.0]],
    )

    name = "au_macro"
    macrocycle = stk.ConstructedMolecule(
        topology_graph=Cycle(
            building_blocks={au: (0, 2, 5), bb2: (1, 3, 4)},
        ),
    )
    macrocycle.write(ligand_dir / f"{name}_unopt.mol")

    orca_path = pathlib.Path(
        "/home/tarziaa/software/orca_7_0_0_linux_x86-64_shared_openmpi418/orca"
    )
    ntasks = 4
    prefix = "surff1"
    charge = 0
    multiplicity = 1
    save_dir = calculation_dir / f"{name}_{prefix}"
    string = (
        "! SURFF L-Opt\n\n"
        "%pal\n"
        f"  nprocs {ntasks}\n"
        "end\n"
        "%maxcore 1400\n\n"
        f"* MolFile {charge} {multiplicity} input.mol\n"
    )
    logger.info("running orca calculation in: %s", save_dir)
    calculator = OrcaCalculation(
        output_dir=save_dir,
        orca_path=orca_path,
        input_file_string=string,
        prefix=prefix,
        ntasks=ntasks,
    )
    macrocycle = calculator.optimize(macrocycle)
    macrocycle.write(ligand_dir / f"{name}_optl.mol")

    tri_bb = stk.BuildingBlock.init_from_molecule(
        macrocycle,
        functional_groups=(stk.BromoFactory(),),
    )
    stoichimetry_3_2 = (2, 3)
    studies = {
        "s1": {
            "multi": (1, 2, 3),
            "tri": tri_bb,
            "ditopic": bb1,
        },
    }
    max_num = 100

    if args.run:
        for study in studies:
            ditopic = studies[study]["ditopic"]
            tri = studies[study]["tri"]

            for multiplier in studies[study]["multi"]:
                iterator = cgx.scram.SkewedTopologyIterator(
                    building_block_counts={
                        tri: stoichimetry_3_2[0] * multiplier,
                        ditopic: stoichimetry_3_2[1] * multiplier,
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
                                charge=int(multiplier) * 2,
                                multiplicity=int(multiplier) * 0,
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
        filename=f"{run_prefix}_2.png",
    )
    return None


if __name__ == "__main__":
    main()
