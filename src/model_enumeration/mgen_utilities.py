"""Utilities module."""

import logging
import os
import pathlib
from copy import deepcopy

# A fix for something with threads.
os.environ["OMP_NUM_THREADS"] = "6"
import os
import shutil
import subprocess as sp
import time

import cgexplore as cgx
import numpy as np
import openmm
import stk

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


class OrcaCalculation:
    """Run orca calculations."""

    def __init__(
        self,
        orca_path: pathlib.Path,
        output_dir: pathlib.Path,
        input_file_string: str,
        prefix: str,
        ntasks: int,
    ) -> None:
        """Initialise calculator."""
        self._orca_path = orca_path
        self._output_dir = output_dir
        self._input_file_string = input_file_string
        self._prefix = prefix
        self._ntasks = ntasks

    def write_slurm_script(self) -> str:
        """Write slurm submit script."""
        return (
            "#!/bin/sh\n"
            "#SBATCH --time=02:00:00\n"
            f"#SBATCH --ntasks={self._ntasks}\n"
            "#SBATCH --nodes=1\n"
            "#SBATCH --qos=bbdefault\n"
            "#SBATCH --account=tarziaa-pythonteach\n"
            f"#SBATCH --job-name={self._prefix}\n"
            "#SBATCH --mem-per-cpu=4G\n\n\n"
            "set -e\n"
            "\n"
            "module purge\n"
            "module load bear-apps/2023a\n"
            "module load ORCA/6.1.0-gompi-2023a\n"
            "\n"
            "${EBROOTORCA}/bin/orca "
            f"{self._prefix}.inp\n"
            "\n"
            "exit\n"
        )

    def write_files(self, molecule: stk.Molecule) -> None:
        """Optimize a molecule with ORCA."""
        output_dir = self._output_dir.resolve()

        if output_dir.exists():
            return

        output_dir.mkdir(parents=True)
        init_dir = pathlib.Path.cwd()
        os.chdir(output_dir)

        try:
            # Save molecule to file.
            molecule.write("input.mol")

            # Write the .inp.
            inp_file = pathlib.Path(f"{self._prefix}.inp")
            with inp_file.open("w") as f:
                f.write(self._input_file_string)

            # Write the slurm script.
            submit_script = pathlib.Path(f"{self._prefix}.bash")
            with submit_script.open("w") as f:
                f.write(self.write_slurm_script())

        finally:
            os.chdir(init_dir)

        return

    def run_spe(self, molecule: stk.Molecule) -> None:
        """Optimize a molecule with ORCA."""
        output_dir = self._output_dir.resolve()

        if output_dir.exists():
            shutil.rmtree(output_dir)

        output_dir.mkdir(parents=True)
        init_dir = pathlib.Path.cwd()
        os.chdir(output_dir)

        try:
            # Save molecule to file.
            molecule.write("input.mol")

            # Write the .inp.
            inp_file = pathlib.Path(f"{self._prefix}.inp")
            with inp_file.open("w") as f:
                f.write(self._input_file_string)

            # Write the slurm script.
            submit_script = pathlib.Path(f"{self._prefix}.bash")
            with submit_script.open("w") as f:
                f.write(self.write_slurm_script())

            # Run.
            output_file = pathlib.Path(f"{self._prefix}.out")
            err_file = pathlib.Path(f"{self._prefix}.err")
            cmd = [self._orca_path, inp_file]
            with output_file.open("w") as f_out, err_file.open("w") as f_err:
                _ = sp.run(  # noqa: S603
                    cmd,
                    check=False,
                    input=None,
                    stdout=f_out,
                    stderr=f_err,
                    text=True,
                )

        finally:
            os.chdir(init_dir)

    def optimize(self, molecule: stk.Molecule) -> stk.Molecule:
        """Optimize a molecule with ORCA."""
        output_dir = self._output_dir.resolve()

        if output_dir.exists():
            shutil.rmtree(output_dir)

        output_dir.mkdir(parents=True)
        init_dir = pathlib.Path.cwd()
        os.chdir(output_dir)

        try:
            # Save molecule to file.
            molecule.write("input.mol")

            # Write the .inp.
            inp_file = pathlib.Path(f"{self._prefix}.inp")
            with inp_file.open("w") as f:
                f.write(self._input_file_string)

            # Write the slurm script.
            submit_script = pathlib.Path(f"{self._prefix}.bash")
            with submit_script.open("w") as f:
                f.write(self.write_slurm_script())

            # Run.
            output_file = pathlib.Path(f"{self._prefix}.out")
            err_file = pathlib.Path(f"{self._prefix}.err")
            cmd = [self._orca_path, inp_file]
            with output_file.open("w") as f_out, err_file.open("w") as f_err:
                _ = sp.run(  # noqa: S603
                    cmd,
                    check=False,
                    input=None,
                    stdout=f_out,
                    stderr=f_err,
                    text=True,
                )

        finally:
            os.chdir(init_dir)

        return self.update_structure(molecule)

    def is_complete(self) -> bool:
        """Check is ORCA calculation is complete."""
        output_dir = self._output_dir.resolve()

        out_files = list(output_dir.glob("*.out"))
        output_file = out_files[0] if out_files else None
        if output_file is None:
            return False

        with output_file.open("r") as f:
            content = f.read()

        return "****ORCA TERMINATED NORMALLY****" in content

    def update_structure(self, molecule: stk.Molecule) -> stk.Molecule:
        """Optimize a molecule with ORCA."""
        output_dir = self._output_dir.resolve()

        opt_xyz_file = output_dir / f"{self._prefix}.xyz"
        if not opt_xyz_file.exists():
            raise RuntimeError

        return molecule.with_structure_from_file(opt_xyz_file)

    def read_orca_energy(self) -> float:
        """Read final total energy from ORCA output."""
        with (self._output_dir / f"{self._prefix}.out").open("r") as f:
            energies = [
                float(line.strip().split()[-1])
                for line in f.readlines()
                if "FINAL SINGLE POINT ENERGY" in line
            ]

        if len(energies) > 0:
            return energies[-1]

        return None

    def clean_up(self) -> float:
        """Remove output dir."""
        shutil.rmtree(self._output_dir)


def surff_optimise_cage(  # noqa: PLR0913, PLR0915
    molecule: stk.Molecule,
    name: str,
    output_dir: pathlib.Path,
    database_path: pathlib.Path,
    charge: int,
    num_unpaired_e: int,
) -> cgx.molecular.Conformer:
    """Optimise an atomistic model cage."""
    fina_mol_file = output_dir / f"{name}_final.mol"

    spin = num_unpaired_e / 2
    multiplicity = int(2 * spin + 1)

    database = cgx.utilities.AtomliteDatabase(database_path)
    # Do not rerun if database entry exists.
    if database.has_molecule(key=name):
        final_molecule = database.get_molecule(key=name)
        final_molecule.write(fina_mol_file)
        return cgx.molecular.Conformer(
            molecule=final_molecule,
            energy_decomposition=database.get_property(  # type:ignore[arg-type]
                key=name,
                property_key="energy_decomposition",
                property_type=dict,
            ),
        )

    # Do not rerun if final mol exists.
    if fina_mol_file.exists():
        ensemble = cgx.molecular.Ensemble(
            base_molecule=molecule,
            base_mol_path=output_dir / f"{name}_base.mol",
            conformer_xyz=output_dir / f"{name}_ensemble.xyz",
            data_json=output_dir / f"{name}_ensemble.json",
            overwrite=False,
        )
        conformer = ensemble.get_lowest_e_conformer()
        database.add_molecule(molecule=conformer.molecule, key=name)
        database.add_properties(
            key=name,
            property_dict={
                "energy_decomposition": conformer.energy_decomposition,  # type:ignore[dict-item]
                "source": conformer.source,
                "optimised": True,
            },
        )
        return ensemble.get_lowest_e_conformer()

    ensemble = cgx.molecular.Ensemble(
        base_molecule=molecule,
        base_mol_path=output_dir / f"{name}_base.mol",
        conformer_xyz=output_dir / f"{name}_ensemble.xyz",
        data_json=output_dir / f"{name}_ensemble.json",
        overwrite=True,
    )
    orca_path = pathlib.Path(
        "/home/tarziaa/software/orca_7_0_0_linux_x86-64_shared_openmpi418/orca"
    )
    ntasks = 4

    s = time.time()
    prefix = "surff1"
    save_dir = output_dir / f"{name}_{prefix}"
    save_file = output_dir / f"{name}_{prefix}.mol"
    string = (
        "! SURFF L-Opt\n\n"
        "%pal\n"
        f"  nprocs {ntasks}\n"
        "end\n"
        "%maxcore 1400\n\n"
        f"* MolFile {charge} {multiplicity} input.mol\n"
    )
    calculator = OrcaCalculation(
        output_dir=save_dir,
        orca_path=orca_path,
        input_file_string=string,
        prefix=prefix,
        ntasks=ntasks,
    )
    if not save_file.exists():
        logger.info("running orca calculation in: %s", save_dir)
        molecule = calculator.optimize(molecule)
        calculator.clean_up()
        molecule.write(save_file)
    else:
        molecule = molecule.with_structure_from_file(save_file)

    # conformer = cgx.molecular.Conformer(
    #     molecule=structure,
    #     conformer_id=0,
    #     energy_decomposition={"total energy": (energy, "Ha")},
    # )
    # ensemble.add_conformer(conformer=conformer, source=prefix)
    logger.info("%a: %s", prefix, round(time.time() - s, 2))

    # Run again, incase the first structure is too far, messing with the
    # topology.
    s = time.time()
    prefix = "surff2"
    save_dir = output_dir / f"{name}_{prefix}"
    save_file = output_dir / f"{name}_{prefix}.mol"
    string = (
        "! SURFF L-Opt\n\n"
        "%pal\n"
        f"  nprocs {ntasks}\n"
        "end\n"
        "%maxcore 1400\n\n"
        f"* MolFile {charge} {multiplicity} input.mol\n"
    )
    calculator = OrcaCalculation(
        output_dir=save_dir,
        orca_path=orca_path,
        input_file_string=string,
        prefix=prefix,
        ntasks=ntasks,
    )
    if not save_file.exists():
        logger.info("running orca calculation in: %s", save_dir)
        molecule = calculator.optimize(molecule)
        calculator.clean_up()
        molecule.write(save_file)
    else:
        molecule = molecule.with_structure_from_file(save_file)

    # conformer = cgx.molecular.Conformer(
    #     molecule=structure,
    #     conformer_id=1,
    #     energy_decomposition={"total energy": (energy, "Ha")},
    # )
    # ensemble.add_conformer(conformer=conformer, source=prefix)
    logger.info("%a: %s", prefix, round(time.time() - s, 2))

    # Add solvent.
    s = time.time()
    prefix = "surff3"
    save_dir = output_dir / f"{name}_{prefix}"
    save_file = output_dir / f"{name}_{prefix}.mol"
    string = (
        "! SURFF L-Opt ALPB(DMSO)\n\n"
        "%pal\n"
        f"  nprocs {ntasks}\n"
        "end\n"
        "%maxcore 1400\n\n"
        f"* MolFile {charge} {multiplicity} input.mol\n"
    )
    calculator = OrcaCalculation(
        output_dir=save_dir,
        orca_path=orca_path,
        input_file_string=string,
        prefix=prefix,
        ntasks=ntasks,
    )
    if not save_file.exists():
        logger.info("running orca calculation in: %s", save_dir)
        molecule = calculator.optimize(molecule)
        calculator.clean_up()
        molecule.write(save_file)
    else:
        molecule = molecule.with_structure_from_file(save_file)

    #     conformer = cgx.molecular.Conformer(
    #         molecule=structure,
    #         conformer_id=0,
    #         energy_decomposition={"total energy": (energy, "Ha")},
    #     )
    #
    #     ensemble.add_conformer(conformer=conformer, source=prefix)
    logger.info("%a: %s", prefix, round(time.time() - s, 2))

    # Run SPE with GFN2-xTB, considering that SURFF happily has 90 deg
    # angles in Pd(II), which can favour non-square planar structures.
    s = time.time()
    prefix = "xtb1"
    save_dir = output_dir / f"{name}_{prefix}"
    save_file = output_dir / f"{name}_{prefix}.ey"
    string = (
        "! XTB2 SP ALPB(DMSO)\n\n"
        "%pal\n"
        f"  nprocs {ntasks}\n"
        "end\n"
        "%maxcore 1400\n\n"
        f"* MolFile {charge} {multiplicity} input.mol\n"
    )
    calculator = OrcaCalculation(
        output_dir=save_dir,
        orca_path=orca_path,
        input_file_string=string,
        prefix=prefix,
        ntasks=ntasks,
    )
    if not save_file.exists():
        logger.info("running orca calculation in: %s", save_dir)
        calculator.run_spe(molecule)
        energy = calculator.read_orca_energy()
        calculator.clean_up()
        with save_file.open("w") as f:
            f.write(f"{energy}\n")

    else:
        with save_file.open("r") as f:
            energy = float(f.readline().strip())

    conformer = cgx.molecular.Conformer(
        molecule=molecule,
        conformer_id=0,
        energy_decomposition={"total energy": (energy, "Ha")},
    )

    ensemble.add_conformer(conformer=conformer, source=prefix)
    logger.info("%a: %s", prefix, round(time.time() - s, 2))

    ensemble.write_conformers_to_file()

    min_energy_conformer = ensemble.get_lowest_e_conformer()
    min_energy_conformerid = min_energy_conformer.conformer_id
    min_energy: float = min_energy_conformer.energy_decomposition[
        "total energy"
    ][0]
    logger.info(
        "%s from %s with energy: %s Ha",
        min_energy_conformerid,
        min_energy_conformer.source,
        round(min_energy, 2),
    )

    # Add to atomlite database.
    database.add_molecule(molecule=min_energy_conformer.molecule, key=name)
    database.add_properties(
        key=name,
        property_dict={
            "energy_decomposition": min_energy_conformer.energy_decomposition,  # type:ignore[dict-item]
            "source": min_energy_conformer.source,
            "optimised": True,
        },
    )
    min_energy_conformer.molecule.write(fina_mol_file)
    return min_energy_conformer


def custom_optimise_cage(  # noqa: C901, PLR0913, PLR0915
    molecule: stk.Molecule,
    name: str,
    output_dir: pathlib.Path,
    potential_names: list[str],
    forcefield: cgx.forcefields.ForceField,
    platform: str | None,
    database_path: pathlib.Path,
    potential_file_suffix: str = "final",
) -> cgx.molecular.Conformer:
    """Optimise a toy model cage."""
    fina_mol_file = output_dir / f"{name}_final.mol"

    database = cgx.utilities.AtomliteDatabase(database_path)
    # Do not rerun if database entry exists.
    if database.has_molecule(key=name):
        final_molecule = database.get_molecule(key=name)
        final_molecule.write(fina_mol_file)
        return cgx.molecular.Conformer(
            molecule=final_molecule,
            energy_decomposition=database.get_property(  # type:ignore[arg-type]
                key=name,
                property_key="energy_decomposition",
                property_type=dict,
            ),
        )

    # Do not rerun if final mol exists.
    if fina_mol_file.exists():
        ensemble = cgx.molecular.Ensemble(
            base_molecule=molecule,
            base_mol_path=output_dir / f"{name}_base.mol",
            conformer_xyz=output_dir / f"{name}_ensemble.xyz",
            data_json=output_dir / f"{name}_ensemble.json",
            overwrite=False,
        )
        conformer = ensemble.get_lowest_e_conformer()
        database.add_molecule(molecule=conformer.molecule, key=name)
        database.add_properties(
            key=name,
            property_dict={
                "energy_decomposition": conformer.energy_decomposition,  # type:ignore[dict-item]
                "source": conformer.source,
                "optimised": True,
            },
        )
        return ensemble.get_lowest_e_conformer()

    assigned_system = forcefield.assign_terms(molecule, name, output_dir)

    ensemble = cgx.molecular.Ensemble(
        base_molecule=molecule,
        base_mol_path=output_dir / f"{name}_base.mol",
        conformer_xyz=output_dir / f"{name}_ensemble.xyz",
        data_json=output_dir / f"{name}_ensemble.json",
        overwrite=True,
    )
    s = time.time()
    temp_molecule = cgx.utilities.run_constrained_optimisation(
        assigned_system=assigned_system,
        name=name,
        output_dir=output_dir,
        bond_ff_scale=10,
        angle_ff_scale=10,
        max_iterations=20,
        platform=platform,
    )
    logger.info("1: %s", round(time.time() - s, 2))

    s = time.time()
    conformer = cgx.utilities.run_optimisation(
        assigned_system=cgx.forcefields.AssignedSystem(
            molecule=temp_molecule,
            forcefield_terms=assigned_system.forcefield_terms,
            system_xml=assigned_system.system_xml,
            topology_xml=assigned_system.topology_xml,
            bead_set=assigned_system.bead_set,
            vdw_bond_cutoff=assigned_system.vdw_bond_cutoff,
        ),
        name=name,
        file_suffix="opt1",
        output_dir=output_dir,
        platform=platform,
    )
    ensemble.add_conformer(conformer=conformer, source="opt1")
    logger.info("2: %s", round(time.time() - s, 2))

    # Run optimisations of series of conformers with shifted out
    # building blocks.
    s = time.time()
    for test_molecule in cgx.utilities.yield_shifted_models(
        temp_molecule,
        forcefield,
        kicks=(2,),
    ):
        conformer = cgx.utilities.run_optimisation(
            assigned_system=cgx.forcefields.AssignedSystem(
                molecule=test_molecule,
                forcefield_terms=assigned_system.forcefield_terms,
                system_xml=assigned_system.system_xml,
                topology_xml=assigned_system.topology_xml,
                bead_set=assigned_system.bead_set,
                vdw_bond_cutoff=assigned_system.vdw_bond_cutoff,
            ),
            name=name,
            file_suffix="sopt",
            output_dir=output_dir,
            platform=platform,
        )

        ensemble.add_conformer(conformer=conformer, source="shifted")
    logger.info("3: %s", round(time.time() - s, 2))

    s = time.time()
    # Scan potential name files.
    for potential_name in potential_names:
        potential_file = (
            output_dir / f"{potential_name}_{potential_file_suffix}.mol"
        )

        if not potential_file.exists():
            continue

        test_molecule = stk.BuildingBlock.init_from_file(potential_file)

        conformer = cgx.utilities.run_optimisation(
            # Move to avoid reassignment - if the bonding changes, this should
            # not work.
            assigned_system=cgx.forcefields.AssignedSystem(
                molecule=test_molecule,
                forcefield_terms=assigned_system.forcefield_terms,
                system_xml=assigned_system.system_xml,
                topology_xml=assigned_system.topology_xml,
                bead_set=assigned_system.bead_set,
                vdw_bond_cutoff=assigned_system.vdw_bond_cutoff,
            ),
            name=name,
            file_suffix="ns",
            output_dir=output_dir,
            platform=platform,
        )

        ensemble.add_conformer(conformer=conformer, source="ns")
    logger.info("4: %s", round(time.time() - s, 2))

    s = time.time()
    num_steps = 1000
    traj_freq = 100
    soft_md_trajectory = cgx.utilities.run_soft_md_cycle(
        name=name,
        assigned_system=cgx.forcefields.AssignedSystem(
            molecule=ensemble.get_lowest_e_conformer().molecule,
            forcefield_terms=assigned_system.forcefield_terms,
            system_xml=assigned_system.system_xml,
            topology_xml=assigned_system.topology_xml,
            bead_set=assigned_system.bead_set,
            vdw_bond_cutoff=assigned_system.vdw_bond_cutoff,
        ),
        output_dir=output_dir,
        suffix="smd",
        bond_ff_scale=10,
        angle_ff_scale=10,
        temperature=300 * openmm.unit.kelvin,
        num_steps=num_steps,
        time_step=0.5 * openmm.unit.femtoseconds,
        friction=1.0 / openmm.unit.picosecond,
        reporting_freq=traj_freq,
        traj_freq=traj_freq,
        platform=platform,
    )
    logger.info("5: %s", round(time.time() - s, 2))

    failed_md = False
    if soft_md_trajectory is None:
        failed_md = True

    s = time.time()
    if not failed_md:
        soft_md_data = soft_md_trajectory.get_data()  # type:ignore[union-attr]
        # Check that the trajectory is as long as it should be.
        if len(soft_md_data) != num_steps / traj_freq:
            failed_md = True

        # Go through each conformer from soft MD.
        # Optimise them all.
        for md_conformer in soft_md_trajectory.yield_conformers():  # type:ignore[union-attr]
            if failed_md:
                continue
            conformer = cgx.utilities.run_optimisation(
                assigned_system=cgx.forcefields.AssignedSystem(
                    molecule=md_conformer.molecule,
                    forcefield_terms=assigned_system.forcefield_terms,
                    system_xml=assigned_system.system_xml,
                    topology_xml=assigned_system.topology_xml,
                    bead_set=assigned_system.bead_set,
                    vdw_bond_cutoff=assigned_system.vdw_bond_cutoff,
                ),
                name=name,
                file_suffix="smd_mdc",
                output_dir=output_dir,
                platform=platform,
            )
            ensemble.add_conformer(conformer=conformer, source="smd")
    logger.info("6: %s", round(time.time() - s, 2))

    ensemble.write_conformers_to_file()

    min_energy_conformer = ensemble.get_lowest_e_conformer()
    min_energy_conformerid = min_energy_conformer.conformer_id
    min_energy: float = min_energy_conformer.energy_decomposition[
        "total energy"
    ][0]
    logger.info(
        "%s from %s with energy: %s kJ.mol-1",
        min_energy_conformerid,
        min_energy_conformer.source,
        round(min_energy, 2),
    )

    # Add to atomlite database.
    database.add_molecule(molecule=min_energy_conformer.molecule, key=name)
    database.add_properties(
        key=name,
        property_dict={
            "energy_decomposition": min_energy_conformer.energy_decomposition,  # type:ignore[dict-item]
            "source": min_energy_conformer.source,
            "optimised": True,
        },
    )
    min_energy_conformer.molecule.write(fina_mol_file)
    return min_energy_conformer


def construct_cage(  # noqa: PLR0913
    method: str,
    layout_type: str,
    scale: float,
    topology_code: cgx.scram.TopologyCode,
    iterator: cgx.scram.TopologyIterator | cgx.scram.SkewedTopologyIterator,
    configuration: cgx.scram.Configuration | None = None,
    vertex_positions: None = None,
) -> stk.ConstructedMolecule:
    """Run the construction options."""
    if method == "regraphed":
        constructed_molecule = cgx.scram.get_regraphed_molecule(
            layout_type=layout_type,  # type:ignore[arg-type]
            scale=scale,  # type:ignore[arg-type]
            topology_code=topology_code,
            iterator=iterator,
            configuration=configuration,
        )

    elif method == "set":
        constructed_molecule = cgx.scram.get_vertexset_molecule(
            layout_type=layout_type,  # type:ignore[arg-type]
            scale=scale,  # type:ignore[arg-type]
            topology_code=topology_code,
            iterator=iterator,
            configuration=configuration,
        )

    else:
        constructed_molecule = cgx.scram.try_except_construction(
            iterator=iterator,
            topology_code=topology_code,
            configuration=configuration,
            vertex_positions=vertex_positions,
        ).with_centroid(np.array((0.0, 0.0, 0.0)))
    return constructed_molecule


# Small ligands.
cbead_d = cgx.molecular.CgBead(
    element_string="Ag",
    bead_class="c",
    bead_type="c",
    coordination=2,
)
abead_d = cgx.molecular.CgBead(
    element_string="Ba",
    bead_class="a",
    bead_type="a",
    coordination=2,
)

# Sixbead small ligands.
c2bead_d = cgx.molecular.CgBead(
    element_string="Zn",
    bead_class="z",
    bead_type="z",
    coordination=2,
)
a2bead_d = cgx.molecular.CgBead(
    element_string="Rh",
    bead_class="r",
    bead_type="r",
    coordination=2,
)
e2bead_d = cgx.molecular.CgBead(
    element_string="Mn",
    bead_class="f",
    bead_type="f",
    coordination=2,
)

# Large ligands.
cbead_c = cgx.molecular.CgBead(
    element_string="Ni",
    bead_class="d",
    bead_type="d",
    coordination=2,
)
abead_c = cgx.molecular.CgBead(
    element_string="Fe",
    bead_class="e",
    bead_type="e",
    coordination=2,
)
ebead_c = cgx.molecular.CgBead(
    element_string="Ga",
    bead_class="g",
    bead_type="g",
    coordination=2,
)

# Constant.
binder_bead = cgx.molecular.CgBead(
    element_string="Pb",
    bead_class="b",
    bead_type="b",
    coordination=2,
)
tetra_bead = cgx.molecular.CgBead(
    element_string="Pd",
    bead_class="m",
    bead_type="m",
    coordination=4,
)
steric_bead = cgx.molecular.CgBead(
    element_string="S",
    bead_class="s",
    bead_type="s",
    coordination=1,
)
trigonal_bead = cgx.molecular.CgBead(
    element_string="C",
    bead_class="n",
    bead_type="n",
    coordination=3,
)

constant_definer_dict = {
    # Bonds.
    "mb": ("bond", 1.0, 1e5),
    "cs": ("bond", 1.0, 1e5),
    # Angles.
    "bmb": ("pyramid", 90, 1e2),
    "mba": ("angle", 180, 1e2),
    "mbg": ("angle", 180, 1e2),
    "mbf": ("angle", 180, 1e2),
    "aca": ("angle", 180, 1e2),
    "acs": ("angle", 90, 1e2),
    # Torsions.
    "bacs": ("tors", "0123", 180, 50, 1),
    "bacab": ("tors", "0134", 180, 50, 1),
    "edde": ("tors", "0123", 180.0, 50.0, 1),  # type: ignore[assignment]
    "mbge": ("tors", "0123", 180.0, 50.0, 1),  # type: ignore[assignment]
    "rzzr": ("tors", "0123", 180.0, 50.0, 1),  # type: ignore[assignment]
    "mbfr": ("tors", "0123", 180.0, 50.0, 1),  # type: ignore[assignment]
    # Nonbondeds.
    "m": ("nb", 10.0, 1.0),
    "d": ("nb", 10.0, 1.0),
    "e": ("nb", 10.0, 1.0),
    "a": ("nb", 10.0, 1.0),
    "b": ("nb", 10.0, 1.0),
    "c": ("nb", 10.0, 1.0),
    "g": ("nb", 10.0, 1.0),
    "s": ("nb", 10.0, 1.0),
    "z": ("nb", 10.0, 1.0),
    "f": ("nb", 10.0, 1.0),
    "r": ("nb", 10.0, 1.0),
}


def precursors_to_forcefield(  # noqa: PLR0913
    pair: str,
    large: cgx.molecular.Precursor,
    small: cgx.molecular.Precursor,
    large_meas: dict[str, float],
    small_meas: dict[str, float],
    constant_definer_dict: dict[str, tuple],
    vdw_bond_cutoff: int | None = None,
) -> cgx.forcefields.ForceField:
    """Get a forcefield from precursor definitions."""
    # Define bead libraries.
    present_beads = (
        cbead_d,
        abead_d,
        cbead_c,
        abead_c,
        ebead_c,
        c2bead_d,
        a2bead_d,
        e2bead_d,
        binder_bead,
        tetra_bead,
        steric_bead,
    )
    cgx.molecular.BeadLibrary(present_beads)

    definer_dict = deepcopy(constant_definer_dict)

    cg_scale = 2

    if isinstance(large, cgx.molecular.SixBead):
        beads = large.get_bead_set()
        if "d" not in beads or "e" not in beads or "g" not in beads:
            raise RuntimeError
        definer_dict["dd"] = ("bond", large_meas["dd"] / cg_scale, 1e5)
        definer_dict["de"] = ("bond", large_meas["de"] / cg_scale, 1e5)
        definer_dict["eg"] = ("bond", large_meas["eg"] / cg_scale, 1e5)
        definer_dict["gb"] = ("bond", large_meas["gb"] / cg_scale, 1e5)
        definer_dict["dde"] = ("angle", large_meas["dde"], 1e2)
        definer_dict["egb"] = ("angle", large_meas["egb"], 1e2)
        definer_dict["deg"] = ("angle", large_meas["deg"], 1e2)
    elif isinstance(large, cgx.molecular.TwoC1Arm):
        beads = large.get_bead_set()
        if "e" not in beads or "d" not in beads:
            raise RuntimeError
        definer_dict["be"] = ("bond", large_meas["ba"] / cg_scale, 1e5)
        ac = large_meas["aa"] / 2
        definer_dict["ed"] = ("bond", ac / cg_scale, 1e5)
        definer_dict["bed"] = ("angle", large_meas["bac"], 1e2)
    else:
        raise NotImplementedError

    if isinstance(small, cgx.molecular.TwoC1Arm):
        beads = small.get_bead_set()
        if "a" not in beads or "c" not in beads:
            raise RuntimeError
        definer_dict["ba"] = ("bond", small_meas["ba"] / cg_scale, 1e5)
        ac = small_meas["aa"] / 2
        definer_dict["ac"] = ("bond", ac / cg_scale, 1e5)
        definer_dict["bac"] = ("angle", small_meas["bac"], 1e2)

    elif isinstance(small, cgx.molecular.SixBead):
        beads = small.get_bead_set()
        if "z" not in beads or "r" not in beads or "f" not in beads:
            raise RuntimeError
        definer_dict["zz"] = ("bond", small_meas["dd"] / cg_scale, 1e5)
        definer_dict["zr"] = ("bond", small_meas["de"] / cg_scale, 1e5)
        definer_dict["rf"] = ("bond", small_meas["eg"] / cg_scale, 1e5)
        definer_dict["fb"] = ("bond", small_meas["gb"] / cg_scale, 1e5)
        definer_dict["zzr"] = ("angle", small_meas["dde"], 1e2)
        definer_dict["rfb"] = ("angle", small_meas["egb"], 1e2)
        definer_dict["zrf"] = ("angle", small_meas["deg"], 1e2)

    else:
        raise NotImplementedError

    return cgx.systems_optimisation.get_forcefield_from_dict(
        identifier=f"{pair}ff",
        prefix=f"{pair}ff",
        vdw_bond_cutoff=vdw_bond_cutoff,
        present_beads=present_beads,
        definer_dict=precursors_to_definer_dict(
            large=large,
            small=small,
            large_meas=large_meas,
            small_meas=small_meas,
            constant_definer_dict=constant_definer_dict,
        ),
    )


def precursors_to_definer_dict(
    large: cgx.molecular.Precursor,
    small: cgx.molecular.Precursor,
    large_meas: dict[str, float],
    small_meas: dict[str, float],
    constant_definer_dict: dict[str, tuple],
) -> dict[str, tuple]:
    """Get a forcefield from precursor definitions."""
    # Define bead libraries.
    present_beads = (
        cbead_d,
        abead_d,
        cbead_c,
        abead_c,
        ebead_c,
        c2bead_d,
        a2bead_d,
        e2bead_d,
        binder_bead,
        tetra_bead,
        steric_bead,
    )
    cgx.molecular.BeadLibrary(present_beads)

    definer_dict = deepcopy(constant_definer_dict)

    cg_scale = 2

    if isinstance(large, cgx.molecular.SixBead):
        beads = large.get_bead_set()
        if "d" not in beads or "e" not in beads or "g" not in beads:
            raise RuntimeError
        definer_dict["dd"] = ("bond", large_meas["dd"] / cg_scale, 1e5)
        definer_dict["de"] = ("bond", large_meas["de"] / cg_scale, 1e5)
        definer_dict["eg"] = ("bond", large_meas["eg"] / cg_scale, 1e5)
        definer_dict["gb"] = ("bond", large_meas["gb"] / cg_scale, 1e5)
        definer_dict["dde"] = ("angle", large_meas["dde"], 1e2)
        definer_dict["egb"] = ("angle", large_meas["egb"], 1e2)
        definer_dict["deg"] = ("angle", large_meas["deg"], 1e2)
    elif isinstance(large, cgx.molecular.TwoC1Arm):
        beads = large.get_bead_set()
        if "e" not in beads or "d" not in beads:
            raise RuntimeError
        definer_dict["be"] = ("bond", large_meas["ba"] / cg_scale, 1e5)
        ac = large_meas["aa"] / 2
        definer_dict["ed"] = ("bond", ac / cg_scale, 1e5)
        definer_dict["bed"] = ("angle", large_meas["bac"], 1e2)
    else:
        raise NotImplementedError

    if isinstance(small, cgx.molecular.TwoC1Arm):
        beads = small.get_bead_set()
        if "a" not in beads or "c" not in beads:
            raise RuntimeError
        definer_dict["ba"] = ("bond", small_meas["ba"] / cg_scale, 1e5)
        ac = small_meas["aa"] / 2
        definer_dict["ac"] = ("bond", ac / cg_scale, 1e5)
        definer_dict["bac"] = ("angle", small_meas["bac"], 1e2)

    elif isinstance(small, cgx.molecular.SixBead):
        beads = small.get_bead_set()
        if "z" not in beads or "r" not in beads or "f" not in beads:
            raise RuntimeError
        definer_dict["zz"] = ("bond", small_meas["dd"] / cg_scale, 1e5)
        definer_dict["zr"] = ("bond", small_meas["de"] / cg_scale, 1e5)
        definer_dict["rf"] = ("bond", small_meas["eg"] / cg_scale, 1e5)
        definer_dict["fb"] = ("bond", small_meas["gb"] / cg_scale, 1e5)
        definer_dict["zzr"] = ("angle", small_meas["dde"], 1e2)
        definer_dict["rfb"] = ("angle", small_meas["egb"], 1e2)
        definer_dict["zrf"] = ("angle", small_meas["deg"], 1e2)

    else:
        raise NotImplementedError

    return definer_dict
