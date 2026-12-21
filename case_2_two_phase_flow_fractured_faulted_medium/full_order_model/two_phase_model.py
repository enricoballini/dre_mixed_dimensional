import numpy as np

import porepy as pp
import porepy.models.two_phase_hu as two_phase_hu

import fault_geometry

TIMESTEP = 1e-3
REFERENCE_PERMEABILITY = 1e2
PARAMETRIC_SUBDOMAINS = [6, 7, 8, 10, 19]
INTERSECTION_SUBDOMAINS = [22, 23, 24, 25]
PARAMETRIC_INTERFACES = [5, 6, 7, 9, 18]
INTERSECTION_INTERFACES = [24, 25, 26, 27, 28, 29, 30, 31, 33, 34, 36, 38, 39, 40]


class InitialCondition:
    def initial_condition(self):
        zeros = np.zeros(self.equation_system.num_dofs())
        for time_step_index in self.time_step_indices:
            self.equation_system.set_variable_values(zeros, time_step_index=time_step_index)
        for iterate_index in self.iterate_indices:
            self.equation_system.set_variable_values(zeros, iterate_index=iterate_index)

        for i, sd in enumerate(self.mdg.subdomains()):
            saturation = np.zeros(sd.num_cells)
            saturation[self.top_cells[i]] = 1.0
            pressure = 2 - 1 * sd.cell_centers[1] / fault_geometry.Y_MAX
            phase = self.mixture.mixture_for_subdomain(sd).get_phase(self.ell)
            for variable, values in (
                (phase.saturation_operator([sd]), saturation),
                (self.pressure([sd]), pressure),
            ):
                self.equation_system.set_variable_values(
                    values, variables=[variable], time_step_index=0, iterate_index=0
                )

        for sd, data in self.mdg.subdomains(return_data=True):
            fluxes = {f"darcy_flux_phase_{k}": np.zeros(sd.num_faces) for k in (0, 1)}
            pp.initialize_data(sd, data, self.ppu_keyword, fluxes)
        for intf, data in self.mdg.interfaces(return_data=True):
            for k in (0, 1):
                name = f"interface_mortar_flux_phase_{k}"
                keyword = self.ppu_keyword + "_" + name
                pp.initialize_data(intf, data, keyword, {name: np.zeros(intf.num_cells)})


class MaterialLaws(pp.constitutive_laws.DimensionReduction):
    def intrinsic_permeability(self, subdomains):
        (sd,) = subdomains
        if sd.id == 0:
            values = np.zeros(sd.num_cells)
            values[self.top_cells[0]] = 2e2 / REFERENCE_PERMEABILITY
            above = np.zeros(sd.num_cells, dtype=bool)
            above[self.top_cells[0]] = True
            values[~above] = 2e1 / REFERENCE_PERMEABILITY
        else:
            if sd.id in PARAMETRIC_SUBDOMAINS:
                value = np.exp(self.mu_param[0])
            elif sd.id in INTERSECTION_SUBDOMAINS:
                value = 1e-2
            else:
                value = 1e2
            values = value / REFERENCE_PERMEABILITY * np.ones(sd.num_cells)
        permeability = pp.ad.DenseArray(values)
        permeability.set_name("intrinsic_permeability")
        return permeability

    def intrinsic_permeability_tensor(self, sd):
        permeability_ad = self.specific_volume([sd]) * self.intrinsic_permeability([sd])
        try:
            permeability = permeability_ad.evaluate(self.equation_system)
        except KeyError:
            volume = self.specific_volume([sd]).evaluate(self.equation_system)
            permeability = self.solid.permeability() * np.ones(sd.num_cells) * volume
        if isinstance(permeability, pp.ad.AdArray):
            permeability = permeability.val
        return pp.SecondOrderTensor(permeability)

    def normal_perm(self, interfaces):
        values = []
        for intf in interfaces:
            if intf.id in PARAMETRIC_INTERFACES:
                value = np.exp(self.mu_param[0])
            elif intf.id in INTERSECTION_INTERFACES:
                value = 2 / (1 / 1e-2 + 1 / 1e2)
            else:
                value = 1e2
            values.append(value / REFERENCE_PERMEABILITY * np.ones(intf.num_cells))
        return pp.ad.DenseArray(np.concatenate(values))

    def porosity(self, subdomains):
        return pp.ad.DenseArray(0.25 * np.ones(sum(sd.num_cells for sd in subdomains)))

    def grid_aperture(self, sd):
        return [1e-2, 1e-2, 1.0][sd.dim] * np.ones(sd.num_cells)

    def aperture(self, subdomains):
        if len(subdomains) == 0:
            return pp.wrap_as_ad_array(0, size=0)
        projection = pp.ad.SubdomainProjections(subdomains, dim=1)
        for i, sd in enumerate(subdomains):
            local = pp.wrap_as_ad_array(self.grid_aperture(sd))
            value = projection.cell_prolongation([sd]) @ local
            apertures = value if i == 0 else apertures + value
        apertures.set_name("aperture")
        return apertures


class TwoPhaseModel(
    two_phase_hu.PrimaryVariables,
    two_phase_hu.Equations,
    MaterialLaws,
    two_phase_hu.BoundaryConditionsPressureMass,
    InitialCondition,
    two_phase_hu.SolutionStrategyPressureMass,
    pp.ModelGeometry,
):

    def __init__(self, mu_param):
        time_manager = pp.TimeManager(
            schedule=np.array([0, 2.0]),
            dt_init=TIMESTEP,
            dt_min_max=np.array([1e-8, TIMESTEP]),
            constant_dt=False,
            iter_max=10,
        )
        solid = {"porosity": None, "intrinsic_permeability": None,
                 "normal_permeability": None, "residual_aperture": None}
        params = {
            "material_constants": {"fluid": pp.FluidConstants({}), "solid": pp.SolidConstants(solid)},
            "max_iterations": 10,
            "nl_convergence_tol": 1e-4,
            "nl_divergence_tol": 1e3,
            "time_manager": time_manager,
        }
        super().__init__(params)
        self.mu_param = mu_param

        self.mixture = pp.Mixture()
        self.mixture.add([
            pp.composite.phase.Phase(rho0=1, p0=1, beta=1e-10),
            pp.composite.phase.Phase(rho0=0.5, p0=1, beta=1e-10),
        ])
        self.ell = 0
        self.gravity_value = 1.0
        self.dynamic_viscosity = 1.0
        self.relative_permeability = pp.tobedefined.relative_permeability.rel_perm_quadratic
        self.mobility = pp.tobedefined.mobility.mobility(self.relative_permeability)
        self.mobility_operator = pp.tobedefined.mobility.mobility_operator(self.mobility)
        self.number_upwind_dirs = 3
        self.variable_names = [
            self.pressure_variable,
            self.saturation_variable,
            self.interface_mortar_flux_phase_0_variable,
            self.interface_mortar_flux_phase_1_variable,
        ]

    def set_geometry(self):
        self._domain, mdg = fault_geometry.create_grid()
        self.nd = mdg.dim_max()
        self.top_cells = [np.where(sd.cell_centers[1] >= fault_geometry.Y_HORIZON)[0]
                          for sd in mdg.subdomains()]
        self.mdg = fault_geometry.apply_fault_throw(mdg, self.mu_param[1])

    def prepare_simulation(self):
        self.set_geometry()
        self.set_materials()
        self.set_equation_system_manager()
        self.add_equation_system_to_phases()
        self.mixture.apply_constraint(self.ell)
        self.create_variables()
        self.initial_condition()
        self.set_equations()
        self.set_discretization_parameters()
        self.discretize()
        self._initialize_linear_solver()
        self.set_nonlinear_discretizations()
        self.computations_for_hu()

    def state(self):
        subdomains = self.mdg.subdomains()
        saturation = self.mixture.get_phase(0).saturation_operator(subdomains)
        return np.concatenate((
            self.pressure(subdomains).evaluate(self.equation_system).val,
            saturation.evaluate(self.equation_system).val,
        ))

    def run(self, num_snapshots, stride):
        self.prepare_simulation()
        solver = pp.NewtonSolver(self.params)
        time = 0.0
        for step in range(1, num_snapshots * stride + 1):
            self.time_manager.increase_time()
            self.time_manager.increase_time_index()
            if not solver.solve(self)[1]:
                raise RuntimeError(f"Newton did not converge at time {self.time_manager.time}")
            if step % stride == 0:
                yield time, self.state()
                time = self.time_manager.time
