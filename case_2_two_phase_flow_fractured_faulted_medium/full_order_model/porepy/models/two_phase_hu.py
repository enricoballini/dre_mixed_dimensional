import scipy as sp
import numpy as np
import scipy as sp

import porepy as pp

from typing import Callable, Optional, Union
from porepy.numerics.ad.forward_mode import AdArray




class VariableDt(pp.ad.operator_functions.AbstractFunction):
    def __init__(
        self,
        equation_system: pp.EquationSystem,
        subdomains: list[pp.Grid],
        time_manager: pp.TimeManager,
        name: str,
        array_compatible: bool = True,
    ):
        super().__init__(None, name, array_compatible)
        self._operation = pp.ad.operators.Operator.Operations.evaluate
        self.ad_compatible = False
        self.equation_system = equation_system
        self.subdomains = subdomains
        self.time_manager = time_manager
        self.result_list = []

    def get_values(self, *args_not_used: AdArray) -> np.ndarray:
        dt = self.time_manager.dt
        dt_list = []

        for sd in self.subdomains:
            dt_list.append(dt * np.ones(sd.num_cells))
        return np.concatenate(dt_list)

    def get_jacobian(self, *args_not_used: AdArray) -> np.ndarray:
        jac_list = []

        for sd in self.subdomains:
            jac_list.append(
                sp.sparse.csr_matrix((sd.num_cells, self.equation_system.num_dofs()))
            )

        return sp.sparse.vstack(jac_list)


class FunctionTotalFlux(pp.ad.operator_functions.AbstractFunction):
    def __init__(
        self,
        func: Callable,
        mixture: pp.Mixture,
        mdg: pp.MixedDimensionalGrid,
        name: str,
        array_compatible: bool = True,
    ):
        super().__init__(func, name, array_compatible)
        self._operation = pp.ad.operators.Operator.Operations.evaluate
        self.ad_compatible = False
        self.mixture = mixture
        self.mdg = mdg

        self.result_list = []

    def get_args_from_sd_data_dictionary(self, data):
        pressure = data["for_hu"]["pressure_AdArray"]
        gravity_value = data["for_hu"]["gravity_value"]

        left_restriction = data["for_hu"]["left_restriction"]
        right_restriction = data["for_hu"]["right_restriction"]
        expansion_matrix = data["for_hu"]["expansion_matrix"]
        transmissibility_internal_tpfa = data["for_hu"][
            "transmissibility_internal_tpfa"
        ]
        ad = True
        dynamic_viscosity = data["for_hu"]["dynamic_viscosity"]
        dim_max = data["for_hu"]["dim_max"]
        mobility = data["for_hu"]["mobility"]
        relative_permeability = data["for_hu"]["relative_permeability"]

        return [
            pressure,
            gravity_value,
            left_restriction,
            right_restriction,
            expansion_matrix,
            transmissibility_internal_tpfa,
            ad,
            dynamic_viscosity,
            dim_max,
            mobility,
            relative_permeability,
        ]

    def get_values(self, *args_not_used: AdArray) -> np.ndarray:
        self.result_list = []

        known_term_list = (
            []
        )

        for subdomain, data in self.mdg.subdomains(return_data=True):
            args = [subdomain]

            args.append(self.mixture.mixture_for_subdomain(subdomain))

            args_from_dict = self.get_args_from_sd_data_dictionary(data)
            args = args + list(args_from_dict)

            result = self.func(*args)
            self.result_list.append(result)

            known_term_list.append(
                result.val
            )

        return np.concatenate(
            known_term_list
        )

    def get_jacobian(self, *args_not_used: AdArray) -> np.ndarray:
        jac_list = []

        for result in self.result_list:
            jac_list.append(result.jac)

        return sp.sparse.vstack(jac_list)


class FunctionRhoV(pp.ad.operator_functions.AbstractFunction):
    def __init__(
        self,
        func: Callable,
        mixture,
        mdg,
        name: str,
        array_compatible: bool = True,
    ):
        super().__init__(func, name, array_compatible)
        self._operation = pp.ad.operators.Operator.Operations.evaluate
        self.ad_compatible = False

        self.mixture = mixture
        self.mdg = mdg

        self.result_list = []

    def get_args_from_sd_data_dictionary(self, data):
        ell = data["for_hu"]["ell"]
        pressure = data["for_hu"]["pressure_AdArray"]
        total_flux_internal = data["for_hu"]["total_flux_internal"]
        left_restriction = data["for_hu"]["left_restriction"]
        right_restriction = data["for_hu"]["right_restriction"]
        ad = True
        dynamic_viscosity = data["for_hu"]["dynamic_viscosity"]
        mobility = data["for_hu"]["mobility"]

        return [
            ell,
            pressure,
            total_flux_internal,
            left_restriction,
            right_restriction,
            ad,
            dynamic_viscosity,
            mobility,
        ]

    def get_values(self, *args_not_used: AdArray) -> np.ndarray:
        self.result_list = []

        known_term_list = []
        for subdomain, data in self.mdg.subdomains(return_data=True):
            args = [subdomain]
            args.append(self.mixture.mixture_for_subdomain(subdomain))
            args_from_dict = self.get_args_from_sd_data_dictionary(data)
            args = args + list(args_from_dict)

            results = self.func(*args)
            self.result_list.append(results)
            known_term_list.append(results.val)

        return np.concatenate(known_term_list)

    def get_jacobian(self, *args_not_used: AdArray) -> np.ndarray:
        jac_list = []

        for result in self.result_list:
            jac_list.append(result.jac)

        return sp.sparse.vstack(jac_list)


class FunctionRhoG(pp.ad.operator_functions.AbstractFunction):
    def __init__(
        self,
        func: Callable,
        mixture,
        mdg,
        name: str,
        array_compatible: bool = True,
    ):
        super().__init__(func, name, array_compatible)
        self._operation = pp.ad.operators.Operator.Operations.evaluate
        self.ad_compatible = False

        self.mixture = mixture
        self.mdg = mdg

        self.result_list = []

    def get_args_from_sd_data_dictionary(self, data):
        ell = data["for_hu"]["ell"]
        pressure = data["for_hu"]["pressure_AdArray"]
        gravity_value = data["for_hu"]["gravity_value"]
        left_restriction = data["for_hu"]["left_restriction"]
        right_restriction = data["for_hu"]["right_restriction"]
        transmissibility_internal_tpfa = data["for_hu"][
            "transmissibility_internal_tpfa"
        ]
        ad = True
        dynamic_viscosity = data["for_hu"]["dynamic_viscosity"]
        dim_max = data["for_hu"]["dim_max"]
        mobility = data["for_hu"]["mobility"]

        return [
            ell,
            pressure,
            gravity_value,
            left_restriction,
            right_restriction,
            transmissibility_internal_tpfa,
            ad,
            dynamic_viscosity,
            dim_max,
            mobility,
        ]

    def get_values(self, *args_not_used: AdArray) -> np.ndarray:
        self.result_list = []

        known_term_list = []
        for subdomain, data in self.mdg.subdomains(return_data=True):
            args = [subdomain]
            args.append(self.mixture.mixture_for_subdomain(subdomain))
            args_from_dict = self.get_args_from_sd_data_dictionary(data)
            args = args + list(args_from_dict)

            result = self.func(*args)
            self.result_list.append(result)

            known_term_list.append(result.val)

        return np.concatenate(known_term_list)

    def get_jacobian(self, *args_not_used: AdArray) -> np.ndarray:
        jac_list = []

        for result in self.result_list:
            jac_list.append(result.jac)

        return sp.sparse.vstack(jac_list)


class PrimaryVariables(pp.VariableMixin):
    def create_variables(self) -> None:
        self.equation_system.create_variables(
            self.pressure_variable,
            subdomains=self.mdg.subdomains(),
            tags={"si_units": "Pa"},
        )

        self.equation_system.create_variables(
            self.saturation_variable,
            subdomains=self.mdg.subdomains(),
            tags={"si_units": ""},
        )

        self.equation_system.create_variables(
            self.interface_mortar_flux_phase_0_variable,
            interfaces=self.mdg.interfaces(codim=1),
            tags={"si_units": f"m^{self.nd} * Pa"},
        )

        self.equation_system.create_variables(
            self.interface_mortar_flux_phase_1_variable,
            interfaces=self.mdg.interfaces(codim=1),
            tags={"si_units": f"m^{self.nd} * Pa"},
        )

    def pressure(self, subdomains: list[pp.Grid]) -> pp.ad.MixedDimensionalVariable:
        p = self.equation_system.md_variable(self.pressure_variable, subdomains)
        return p


    def interface_mortar_flux_phase_0(
        self, interfaces: list[pp.MortarGrid]
    ) -> pp.ad.MixedDimensionalVariable:
        mortar_flux = self.equation_system.md_variable(
            self.interface_mortar_flux_phase_0_variable, interfaces
        )
        return mortar_flux

    def interface_mortar_flux_phase_1(
        self, interfaces: list[pp.MortarGrid]
    ) -> pp.ad.MixedDimensionalVariable:
        mortar_flux = self.equation_system.md_variable(
            self.interface_mortar_flux_phase_1_variable, interfaces
        )
        return mortar_flux


class Equations(pp.BalanceEquation):
    def set_equations(self) -> None:
        subdomains = self.mdg.subdomains()
        subdomain_p_eq = self.pressure_equation(subdomains)
        self.equation_system.set_equation(subdomain_p_eq, subdomains, {"cells": 1})

        subdomains = self.mdg.subdomains()
        subdomain_mass_bal = self.mass_balance_equation(subdomains)
        self.equation_system.set_equation(subdomain_mass_bal, subdomains, {"cells": 1})

        if (
            self.mdg.num_subdomains() > 1
        ):
            codim_1_interfaces = self.mdg.interfaces(codim=1)
            interface_mortar_eq_phase_0 = self.interface_mortar_flux_equation_phase_0(
                codim_1_interfaces
            )
            self.equation_system.set_equation(
                interface_mortar_eq_phase_0, codim_1_interfaces, {"cells": 1}
            )

            interface_mortar_eq_phase_1 = self.interface_mortar_flux_equation_phase_1(
                codim_1_interfaces
            )
            self.equation_system.set_equation(
                interface_mortar_eq_phase_1, codim_1_interfaces, {"cells": 1}
            )

    def balance_equation_variable_dt(
        self,
        subdomains: list[pp.Grid],
        accumulation: pp.ad.Operator,
        surface_term: pp.ad.Operator,
        source: pp.ad.Operator,
        dim: int,
    ) -> pp.ad.Operator:

        variable_dt = VariableDt(
            self.equation_system, subdomains, self.time_manager, name="variable_dt"
        )
        fake_input = self.pressure(subdomains)

        derivative_accumulation = (
            accumulation - accumulation.previous_timestep()
        ) / variable_dt(fake_input)

        div = pp.ad.Divergence(subdomains, dim=dim)

        return derivative_accumulation + div @ surface_term - source


    def eq_fcn_pressure(self, subdomains: list[pp.Grid]) -> tuple[pp.ad.Operator]:
        mass_density_phase_0 = self.mixture.get_phase(0).mass_density_operator(
            subdomains, self.pressure
        ) * self.mixture.get_phase(0).saturation_operator(subdomains)

        mass_density_phase_1 = self.mixture.get_phase(1).mass_density_operator(
            subdomains, self.pressure
        ) * self.mixture.get_phase(1).saturation_operator(subdomains)

        mass_density = self.porosity(subdomains) * (
            mass_density_phase_0 + mass_density_phase_1
        )

        fake_input = self.pressure(subdomains)

        accumulation = self.volume_integral(mass_density, subdomains, dim=1)
        accumulation.set_name("accumulation_p_eq")

        rho_total_flux_operator = FunctionTotalFlux(
            pp.rho_total_flux,
            self.mixture,
            self.mdg,
            name="rho qt",
        )

        flux_tot = rho_total_flux_operator(fake_input)

        interfaces = self.subdomains_to_interfaces(subdomains, [1])
        mortar_projection = pp.ad.MortarProjections(
            self.mdg, subdomains, interfaces, dim=1
        )

        discr = self.ppu_discretization(
            subdomains, "darcy_flux_phase_0"
        )
        neu_boundary_matrix = discr.bound_transport_neu

        flux_intf_phase_0 = (
            neu_boundary_matrix
            @ mortar_projection.mortar_to_primary_int
            @ self.interface_fluid_mass_flux_phase_0(
                self.interface_mortar_flux_phase_0(interfaces),
                interfaces,
                self.mixture.get_phase(0),
                "interface_mortar_flux_phase_0",
            )
        )

        flux_intf_phase_1 = (
            neu_boundary_matrix
            @ mortar_projection.mortar_to_primary_int
            @ self.interface_fluid_mass_flux_phase_1(
                self.interface_mortar_flux_phase_1(interfaces),
                interfaces,
                self.mixture.get_phase(1),
                "interface_mortar_flux_phase_1",
            )
        )

        flux = (
            flux_tot
            - flux_intf_phase_0
            - flux_intf_phase_1
            - neu_boundary_matrix @ self.bc_neu_phase_0(subdomains)
            - neu_boundary_matrix @ self.bc_neu_phase_1(subdomains)
        )

        projection = pp.ad.MortarProjections(self.mdg, subdomains, interfaces)
        source_phase_0 = (
            projection.mortar_to_secondary_int
            @ self.interface_fluid_mass_flux_phase_0(
                self.interface_mortar_flux_phase_0(interfaces),
                interfaces,
                self.mixture.get_phase(0),
                "interface_mortar_flux_phase_0",
            )
        )
        source_phase_0.set_name("interface_fluid_mass_flux_source_phase_0")

        projection = pp.ad.MortarProjections(self.mdg, subdomains, interfaces)
        source_phase_1 = (
            projection.mortar_to_secondary_int
            @ self.interface_fluid_mass_flux_phase_1(
                self.interface_mortar_flux_phase_1(interfaces),
                interfaces,
                self.mixture.get_phase(1),
                "interface_mortar_flux_phase_1",
            )
        )
        source_phase_1.set_name("interface_fluid_mass_flux_source_phase_1")

        source = source_phase_0 + source_phase_1

        eq = self.balance_equation_variable_dt(
            subdomains, accumulation, flux, source, dim=1
        )
        eq.set_name("pressure_equation")

        return (
            eq,
            accumulation,
            flux_tot,
            flux_intf_phase_0,
            flux_intf_phase_1,
            flux,
            source_phase_0,
            source_phase_1,
            source,
        )

    def pressure_equation(self, subdomains: list[pp.Grid]) -> pp.ad.Operator:
        eq, _, _, _, _, _, _, _, _ = self.eq_fcn_pressure(subdomains)
        return eq


    def eq_fcn_mass(self, subdomains: list[pp.Grid]) -> tuple[pp.ad.Operator]:
        mass_density = (
            self.porosity(subdomains)
            * self.mixture.get_phase(self.ell).mass_density_operator(
                subdomains, self.pressure
            )
            * self.mixture.get_phase(self.ell).saturation_operator(subdomains)
        )

        fake_input = self.pressure(subdomains)

        accumulation = self.volume_integral(mass_density, subdomains, dim=1)
        accumulation.set_name("accumulation_mass_eq")

        rho_V_operator = FunctionRhoV(
            pp.rho_flux_V,
            self.mixture,
            self.mdg,
            name="rho V",
        )
        rho_G_operator = FunctionRhoG(
            pp.rho_flux_G,
            self.mixture,
            self.mdg,
            name="rho G",
        )

        flux_V_G = rho_V_operator(fake_input) + rho_G_operator(fake_input)

        interfaces = self.subdomains_to_interfaces(subdomains, [1])
        mortar_projection = pp.ad.MortarProjections(
            self.mdg, subdomains, interfaces, dim=1
        )

        discr = self.ppu_discretization(
            subdomains, "darcy_flux_phase_0"
        )
        neu_boundary_matrix = discr.bound_transport_neu
        flux_intf_phase_0 = (
            neu_boundary_matrix
            @ mortar_projection.mortar_to_primary_int
            @ self.interface_fluid_mass_flux_phase_0(
                self.interface_mortar_flux_phase_0(interfaces),
                interfaces,
                self.mixture.get_phase(0),
                "interface_mortar_flux_phase_0",
            )
        )

        flux_intf_phase_1 = (
            neu_boundary_matrix
            @ mortar_projection.mortar_to_primary_int
            @ self.interface_fluid_mass_flux_phase_1(
                self.interface_mortar_flux_phase_1(interfaces),
                interfaces,
                self.mixture.get_phase(1),
                "interface_mortar_flux_phase_1",
            )
        )

        if self.ell == 0:
            flux = (
                flux_V_G
                - flux_intf_phase_0
                - neu_boundary_matrix @ self.bc_neu_phase_0(subdomains)
            )

        else:
            flux = (
                flux_V_G
                - flux_intf_phase_1
                - neu_boundary_matrix @ self.bc_neu_phase_1(subdomains)
            )

        projection = pp.ad.MortarProjections(self.mdg, subdomains, interfaces)
        source_phase_0 = (
            projection.mortar_to_secondary_int
            @ self.interface_fluid_mass_flux_phase_0(
                self.interface_mortar_flux_phase_0(interfaces),
                interfaces,
                self.mixture.get_phase(0),
                "interface_mortar_flux_phase_0",
            )
        )

        projection = pp.ad.MortarProjections(self.mdg, subdomains, interfaces)
        source_phase_1 = (
            projection.mortar_to_secondary_int
            @ self.interface_fluid_mass_flux_phase_1(
                self.interface_mortar_flux_phase_1(interfaces),
                interfaces,
                self.mixture.get_phase(1),
                "interface_mortar_flux_phase_1",
            )
        )

        if self.ell == 0:
            source = source_phase_0
            source.set_name("interface_fluid_mass_flux_source_phase_0")

        else:
            source = source_phase_1
            source.set_name("interface_fluid_mass_flux_source_phase_1")

        eq = self.balance_equation_variable_dt(
            subdomains, accumulation, flux, source, dim=1
        )
        eq.set_name("mass_balance_equation")

        return (
            eq,
            accumulation,
            rho_V_operator(fake_input),
            rho_G_operator(fake_input),
            flux_V_G,
            flux_intf_phase_0,
            flux_intf_phase_1,
            source_phase_0,
            source_phase_1,
        )

    def mass_balance_equation(self, subdomains: list[pp.Grid]) -> pp.ad.Operator:
        eq, _, _, _, _, _, _, _, _ = self.eq_fcn_mass(subdomains)

        return eq


    def eq_fcn_mortar_phase_0(
        self, interfaces: list[pp.MortarGrid]
    ) -> tuple[pp.ad.Operator]:
        subdomains = self.interfaces_to_subdomains(interfaces)

        projection = pp.ad.MortarProjections(self.mdg, subdomains, interfaces, dim=1)

        cell_volumes = self.wrap_grid_attribute(
            interfaces, "cell_volumes", dim=1
        )

        trace = pp.ad.Trace(subdomains, dim=1)

        normal_gradient = pp.ad.Scalar(2) * (
            projection.secondary_to_mortar_avg
            @ self.aperture(subdomains) ** pp.ad.Scalar(-1)
        )
        normal_gradient.set_name("normal_gradient")

        pressure_l = projection.secondary_to_mortar_avg @ self.pressure(subdomains)
        pressure_h = projection.primary_to_mortar_avg @ self.pressure_trace(subdomains)
        specific_volume_intf = (
            projection.primary_to_mortar_avg
            @ trace.trace
            @ self.specific_volume(subdomains)
        )
        specific_volume_intf.set_name("specific_volume_at_interfaces")

        discr = self.interface_ppu_discretization(
            interfaces, "interface_mortar_flux_phase_0"
        )

        density_upwinded = self.var_upwinded_interfaces(
            interfaces,
            self.mixture.get_phase(0).mass_density_operator(subdomains, self.pressure),
            discr,
        )

        kn = self.normal_perm(interfaces) * normal_gradient

        delta_p = pressure_h - pressure_l
        g_term = self.interface_vector_source(interfaces)

        eq = self.interface_mortar_flux_phase_0(interfaces) - (
            cell_volumes
            * (
                kn
                * specific_volume_intf
                * (delta_p - density_upwinded / normal_gradient * g_term)
            )
        )

        eq.set_name("interface_darcy_flux_equation_phase_0")
        return (eq, kn, pressure_h, pressure_l, density_upwinded, g_term)

    def interface_mortar_flux_equation_phase_0(
        self, interfaces: list[pp.MortarGrid]
    ) -> tuple[pp.ad.Operator]:
        eq, _, _, _, _, _ = self.eq_fcn_mortar_phase_0(interfaces)
        return eq

    def interface_mortar_flux_equation_phase_1(
        self, interfaces: list[pp.MortarGrid]
    ) -> pp.ad.Operator:
        subdomains = self.interfaces_to_subdomains(interfaces)

        projection = pp.ad.MortarProjections(self.mdg, subdomains, interfaces, dim=1)

        cell_volumes = self.wrap_grid_attribute(interfaces, "cell_volumes", dim=1)
        trace = pp.ad.Trace(subdomains, dim=1)

        normal_gradient = pp.ad.Scalar(2) * (
            projection.secondary_to_mortar_avg
            @ self.aperture(subdomains) ** pp.ad.Scalar(-1)
        )
        normal_gradient.set_name("normal_gradient")

        pressure_l = projection.secondary_to_mortar_avg @ self.pressure(subdomains)
        pressure_h = projection.primary_to_mortar_avg @ self.pressure_trace(subdomains)
        specific_volume_intf = (
            projection.primary_to_mortar_avg
            @ trace.trace
            @ self.specific_volume(subdomains)
        )
        specific_volume_intf.set_name("specific_volume_at_interfaces")

        discr = self.interface_ppu_discretization(
            interfaces, "interface_mortar_flux_phase_1"
        )

        density_upwinded = self.var_upwinded_interfaces(
            interfaces,
            self.mixture.get_phase(1).mass_density_operator(subdomains, self.pressure),
            discr,
        )

        kn = self.normal_perm(interfaces) * normal_gradient

        eq = self.interface_mortar_flux_phase_1(interfaces) - (
            cell_volumes
            * (
                kn
                * specific_volume_intf
                * (
                    pressure_h
                    - pressure_l
                    - density_upwinded
                    / normal_gradient
                    * self.interface_vector_source(interfaces)
                )
            )
        )

        eq.set_name("interface_mortar_flux_equation_phase_1")
        return eq


    def interface_fluid_mass_flux_phase_0(
        self,
        mortar: pp.ad.Operator,
        interfaces: list[pp.MortarGrid],
        phase: pp.Phase,
        flux_array_key: str,
    ) -> pp.ad.Operator:
        subdomains = self.interfaces_to_subdomains(interfaces)
        discr = self.interface_ppu_discretization(interfaces, flux_array_key)
        rho_mob = phase.mass_density_operator(
            subdomains, self.pressure
        ) * self.mobility_operator(
            subdomains, phase.saturation_operator, self.dynamic_viscosity
        )

        rho_mob_upwinded = self.var_upwinded_interfaces(
            interfaces,
            rho_mob,
            discr,
        )

        flux = mortar * rho_mob_upwinded

        flux.set_name("interface_fluid_mass_flux_phase_0")
        return flux

    def interface_fluid_mass_flux_phase_1(
        self, mortar, interfaces: list[pp.MortarGrid], phase, flux_array_key
    ) -> pp.ad.Operator:
        subdomains = self.interfaces_to_subdomains(interfaces)
        discr = self.interface_ppu_discretization(interfaces, flux_array_key)
        rho_mob = phase.mass_density_operator(
            subdomains, self.pressure
        ) * self.mobility_operator(
            subdomains, phase.saturation_operator, self.dynamic_viscosity
        )

        rho_mob_upwinded = self.var_upwinded_interfaces(
            interfaces,
            rho_mob,
            discr,
        )
        flux = mortar * rho_mob_upwinded

        flux.set_name("interface_fluid_mass_flux_phase_1")
        return flux

    def ppu_discretization(
        self, subdomains: list[pp.Grid], flux_array_key: str
    ) -> pp.ad.UpwindAd:
        return pp.ad.UpwindAd(self.ppu_keyword, subdomains, flux_array_key)

    def interface_ppu_discretization(
        self, interfaces: list[pp.MortarGrid], flux_array_key: str
    ) -> pp.ad.UpwindCouplingAd:
        return pp.ad.UpwindCouplingAd(
            self.ppu_keyword + "_" + flux_array_key, interfaces, flux_array_key
        )

    def var_upwinded_interfaces(
        self,
        interfaces: list[pp.MortarGrid],
        advected_entity: pp.ad.Operator,
        discr: pp.ad.UpwindCouplingAd,
    ) -> pp.ad.Operator:
        subdomains = self.interfaces_to_subdomains(interfaces)
        mortar_projection = pp.ad.MortarProjections(
            self.mdg, subdomains, interfaces, dim=1
        )

        trace = pp.ad.Trace(subdomains)

        var_upwinded: pp.ad.Operator = (
            discr.upwind_primary
            @ mortar_projection.primary_to_mortar_avg
            @ trace.trace
            @ advected_entity
            + discr.upwind_secondary
            @ mortar_projection.secondary_to_mortar_avg
            @ advected_entity
        )

        return var_upwinded

    def eq_fcn_pressure_trace(self, subdomains: list[pp.Grid]):
        interfaces: list[pp.MortarGrid] = self.subdomains_to_interfaces(subdomains, [1])
        projection = pp.ad.MortarProjections(self.mdg, subdomains, interfaces, dim=1)
        discr: Union[pp.ad.TpfaAd, pp.ad.MpfaAd] = self.darcy_flux_discretization(
            subdomains
        )

        pressure_cell = discr.bound_pressure_cell @ self.pressure(subdomains)

        mass_density_phase_0 = self.mixture.get_phase(0).mass_density_operator(
            subdomains, self.pressure
        )
        mass_density_phase_1 = self.mixture.get_phase(1).mass_density_operator(
            subdomains, self.pressure
        )

        rho_mob_phase_0 = mass_density_phase_0 * self.mobility_operator(
            subdomains,
            self.mixture.get_phase(0).saturation_operator,
            self.dynamic_viscosity,
        )
        rho_mob_rho_phase_0 = (
            mass_density_phase_0
            * self.mobility_operator(
                subdomains,
                self.mixture.get_phase(0).saturation_operator,
                self.dynamic_viscosity,
            )
            * mass_density_phase_0
        )
        rho_mob_phase_1 = mass_density_phase_1 * self.mobility_operator(
            subdomains,
            self.mixture.get_phase(1).saturation_operator,
            self.dynamic_viscosity,
        )
        rho_mob_rho_phase_1 = (
            mass_density_phase_1
            * self.mobility_operator(
                subdomains,
                self.mixture.get_phase(1).saturation_operator,
                self.dynamic_viscosity,
            )
            * mass_density_phase_1
        )

        discr_up_0 = self.interface_ppu_discretization(
            interfaces, "interface_mortar_flux_phase_0"
        )
        rho_mob_upwinded_phase_0 = self.var_upwinded_interfaces(
            interfaces, rho_mob_phase_0, discr_up_0
        )
        rho_mob_rho_upwinded_phase_0 = self.var_upwinded_interfaces(
            interfaces, rho_mob_rho_phase_0, discr_up_0
        )

        discr_up_1 = self.interface_ppu_discretization(
            interfaces, "interface_mortar_flux_phase_1"
        )
        rho_mob_upwinded_phase_1 = self.var_upwinded_interfaces(
            interfaces, rho_mob_phase_1, discr_up_1
        )
        rho_mob_rho_upwinded_phase_1 = self.var_upwinded_interfaces(
            interfaces, rho_mob_rho_phase_1, discr_up_1
        )

        f_0 = self.interface_fluid_mass_flux_phase_0(
            self.interface_mortar_flux_phase_0(interfaces),
            interfaces,
            self.mixture.get_phase(0),
            "interface_mortar_flux_phase_0",
        )

        f_1 = self.interface_fluid_mass_flux_phase_1(
            self.interface_mortar_flux_phase_1(interfaces),
            interfaces,
            self.mixture.get_phase(1),
            "interface_mortar_flux_phase_1",
        )

        correction = (
            discr.bound_pressure_face
            @ (
                projection.mortar_to_primary_avg
                @ ((f_0 + f_1) / (rho_mob_upwinded_phase_0 + rho_mob_upwinded_phase_1))
            )
            - discr.bound_pressure_face
            @ (
                projection.mortar_to_primary_avg
                @ (
                    (
                        (rho_mob_rho_upwinded_phase_0 + rho_mob_rho_upwinded_phase_1)
                        / (rho_mob_upwinded_phase_0 + rho_mob_upwinded_phase_1)
                    )
                )
                * (discr.vector_source @ self.vector_source(subdomains))
            )
        )

        pressure_trace = pressure_cell + correction
        return pressure_trace, pressure_cell, correction

    def pressure_trace(self, subdomains: list[pp.Grid]) -> pp.ad.Operator:
        pressure_trace, _, _ = self.eq_fcn_pressure_trace(subdomains)
        return pressure_trace

    def darcy_flux_phase_0(self, subdomains: list[pp.Grid]) -> pp.ad.Operator:
        num_faces_tot = 0
        for sd in subdomains:
            num_faces_tot += sd.num_faces

        flux = pp.ad.DenseArray(np.nan * np.ones(num_faces_tot))
        flux.set_name("darcy_flux_phase_0")

        return flux

    def darcy_flux_phase_1(self, subdomains: list[pp.Grid]) -> pp.ad.Operator:
        num_faces_tot = 0
        for sd in subdomains:
            num_faces_tot += sd.num_faces

        flux = pp.ad.DenseArray(np.nan * np.ones(num_faces_tot))
        flux.set_name("darcy_flux_phase_1")

        return flux

    def darcy_flux_discretization(self, subdomains: list[pp.Grid]) -> pp.ad.MpfaAd:
        return pp.ad.MpfaAd(self.darcy_keyword, subdomains)

    def vector_source(
        self, subdomains: Union[list[pp.Grid], list[pp.MortarGrid]]
    ) -> pp.ad.Operator:

        source = []

        source_cell = np.zeros(self.nd)
        source_cell[self.nd - 1] = self.gravity_value

        num_cells_tot = 0
        for sd in subdomains:
            num_cells_tot += sd.num_cells

        source = [source_cell] * num_cells_tot

        try:
            source = pp.ad.DenseArray(np.concatenate(source))
        except:
            source = pp.ad.DenseArray(
                np.array(source)
            )
        source.set_name("vector source (gravity)")
        return source

    def interface_vector_source(
        self, interfaces: list[pp.MortarGrid]
    ) -> pp.ad.Operator:
        normals = self.outwards_internal_boundary_normals(
            interfaces, unitary=True
        )
        subdomain_neighbors = self.interfaces_to_subdomains(interfaces)
        projection = pp.ad.MortarProjections(
            self.mdg, subdomain_neighbors, interfaces, dim=self.nd
        )

        vector_source_all = self.vector_source(subdomain_neighbors)
        vector_source = projection.secondary_to_mortar_avg @ vector_source_all
        normals_times_source = normals * vector_source
        nd_to_scalar_sum = pp.ad.sum_operator_list(
            [e.T for e in self.basis(interfaces, dim=self.nd)]
        )
        dot_product = nd_to_scalar_sum @ normals_times_source
        dot_product.set_name("Interface vector source term")
        return dot_product



class BoundaryConditionsPressureMass:
    def bc_neu_phase_0(self, subdomains: list[pp.Grid]) -> pp.ad.DenseArray:
        num_faces = sum([sd.num_faces for sd in subdomains])
        return pp.wrap_as_ad_array(0, num_faces, "bc_values_flux")

    def bc_neu_phase_1(self, subdomains: list[pp.Grid]) -> pp.ad.DenseArray:
        num_faces = sum([sd.num_faces for sd in subdomains])
        return pp.wrap_as_ad_array(0, num_faces, "bc_values_flux")

    def bc_type_darcy(self, sd: pp.Grid) -> pp.BoundaryCondition:
        boundary_faces = self.domain_boundary_sides(sd).all_bf

        return pp.BoundaryCondition(sd, boundary_faces, "neu")

    def bc_values_darcy(self, subdomains: list[pp.Grid]) -> pp.ad.DenseArray:
        num_faces = sum([sd.num_faces for sd in subdomains])
        return pp.wrap_as_ad_array(0, num_faces, "bc_values_darcy")


class SolutionStrategyPressureMass(pp.SolutionStrategy):
    def __init__(self, params: Optional[dict] = None) -> None:
        super().__init__(params)

        self.pressure_variable: str = "pressure"
        self.saturation_variable = "saturation"
        self.interface_mortar_flux_phase_0_variable: str = (
            "interface_mortar_flux_phase_0"
        )
        self.interface_mortar_flux_phase_1_variable: str = (
            "interface_mortar_flux_phase_1"
        )
        self.darcy_keyword: str = "flow"
        self.ppu_keyword: str = "ppu"

        self._nonlinear_discretizations = []


    def set_equation_system_manager(self) -> None:
        if not hasattr(self, "equation_system"):
            self.equation_system = pp.ad.EquationSystem(self.mdg)

    def add_equation_system_to_phases(self) -> None:
        for phase in self.mixture.phases:
            phase.equation_system = self.equation_system

    def set_materials(self):
        constants = {}

        constants.update(self.params.get("material_constants", {}))

        for name, const in constants.items():
            assert isinstance(const, pp.models.material_constants.MaterialConstants)
            const.set_units(self.units)
            setattr(self, name, const)


    def set_discretization_parameters(self) -> None:
        for sd, data in self.mdg.subdomains(return_data=True):
            pp.initialize_data(
                sd,
                data,
                self.darcy_keyword,
                {
                    "bc": self.bc_type_darcy(sd),
                    "second_order_tensor": self.intrinsic_permeability_tensor(sd),
                    "ambient_dimension": self.nd,
                },
            )

            pp.initialize_data(
                sd,
                data,
                self.ppu_keyword,
                {
                    "bc": self.bc_type_darcy(sd),
                },
            )

        for intf, intf_data in self.mdg.interfaces(return_data=True, codim=1):
            pp.initialize_data(
                intf,
                intf_data,
                self.darcy_keyword,
                {
                    "ambient_dimension": self.nd,
                },
            )

    def discretize(self) -> None:
        self.equation_system.discretize()

    def rediscretize(self) -> None:
        unique_discr = pp.ad._ad_utils.uniquify_discretization_list(
            self.nonlinear_discretizations
        )
        pp.ad._ad_utils.discretize_from_list(unique_discr, self.mdg)


    @property
    def nonlinear_discretizations(self) -> list[pp.ad._ad_utils.MergedOperator]:
        return self._nonlinear_discretizations

    def add_nonlinear_discretization(
        self, discretization_list: list[pp.ad._ad_utils.MergedOperator]
    ) -> None:
        for discretization in discretization_list:
            if discretization not in self._nonlinear_discretizations:
                self._nonlinear_discretizations.append(discretization)

    def set_nonlinear_discretizations(self) -> None:
        interfaces = self.mdg.interfaces()

        self.add_nonlinear_discretization(
            [
                self.interface_ppu_discretization(
                    interfaces, "interface_mortar_flux_phase_0"
                ).mortar_discr,
                self.interface_ppu_discretization(
                    interfaces, "interface_mortar_flux_phase_0"
                ).flux,
                self.interface_ppu_discretization(
                    interfaces, "interface_mortar_flux_phase_0"
                ).upwind_primary,
                self.interface_ppu_discretization(
                    interfaces, "interface_mortar_flux_phase_0"
                ).upwind_secondary,
            ]
        )

        self.add_nonlinear_discretization(
            [
                self.interface_ppu_discretization(
                    interfaces, "interface_mortar_flux_phase_1"
                ).mortar_discr,
                self.interface_ppu_discretization(
                    interfaces, "interface_mortar_flux_phase_1"
                ).flux,
                self.interface_ppu_discretization(
                    interfaces, "interface_mortar_flux_phase_1"
                ).upwind_primary,
                self.interface_ppu_discretization(
                    interfaces, "interface_mortar_flux_phase_1"
                ).upwind_secondary,
            ]
        )

    def _initialize_linear_solver(self) -> None:
        solver = self.params["linear_solver"]
        self.linear_solver = solver

        if solver not in ["scipy_sparse", "pypardiso", "umfpack"]:
            raise ValueError(f"Unknown linear solver {solver}")

    def computations_for_hu(self) -> None:
        for sd, data in self.mdg.subdomains(return_data=True):
            data["for_hu"] = (
                {}
            )

            data["for_hu"]["gravity_value"] = self.gravity_value
            data["for_hu"]["ell"] = self.ell
            data["for_hu"]["dynamic_viscosity"] = self.dynamic_viscosity

            if sd.dim == 0:
                data["for_hu"]["left_restriction"] = None
                data["for_hu"]["right_restriction"] = None
                data["for_hu"]["expansion_matrix"] = None
                data["for_hu"]["transmissibility_internal_tpfa"] = None
                data["for_hu"]["dim_max"] = None
                data["for_hu"]["mobility"] = None
                data["for_hu"]["relative_permeability"] = None

            else:
                (
                    left_restriction,
                    right_restriction,
                ) = pp.numerics.fv.hybrid_upwind_utils.restriction_matrices_left_right(
                    sd
                )
                data["for_hu"]["left_restriction"] = left_restriction
                data["for_hu"]["right_restriction"] = right_restriction
                data["for_hu"]["expansion_matrix"] = (
                    pp.numerics.fv.hybrid_upwind_utils.expansion_matrix(sd)
                )

                pp.numerics.fv.hybrid_upwind_utils.compute_transmissibility_tpfa(
                    sd, data, keyword="flow"
                )

                (
                    _,
                    transmissibility_internal,
                ) = pp.numerics.fv.hybrid_upwind_utils.get_transmissibility_tpfa(
                    sd, data, keyword="flow"
                )
                data["for_hu"][
                    "transmissibility_internal_tpfa"
                ] = transmissibility_internal
                data["for_hu"]["dim_max"] = self.mdg.dim_max()
                data["for_hu"]["mobility"] = self.mobility
                data["for_hu"]["relative_permeability"] = self.relative_permeability

    def before_nonlinear_iteration(self) -> None:
        for sd, data in self.mdg.subdomains(return_data=True):

            total_flux_internal = (
                pp.numerics.fv.hybrid_weighted_average.total_flux_internal(
                    sd,
                    self.mixture.mixture_for_subdomain(sd),
                    self.pressure([sd]).evaluate(self.equation_system),
                    self.gravity_value,
                    data["for_hu"]["left_restriction"],
                    data["for_hu"]["right_restriction"],
                    data["for_hu"]["transmissibility_internal_tpfa"],
                    True,
                    data["for_hu"]["dynamic_viscosity"],
                    data["for_hu"]["dim_max"],
                    self.mobility,
                    self.relative_permeability,
                )
            )

            data["for_hu"]["total_flux_internal"] = (
                total_flux_internal[0] + total_flux_internal[1]
            )

            data["for_hu"]["pressure_AdArray"] = self.pressure([sd]).evaluate(
                self.equation_system
            )

        for intf, data in self.mdg.interfaces(return_data=True, codim=1):
            vals = (
                self.interface_mortar_flux_phase_0([intf])
                .evaluate(self.equation_system)
                .val
            )
            data[pp.PARAMETERS][
                self.ppu_keyword + "_" + "interface_mortar_flux_phase_0"
            ].update({"interface_mortar_flux_phase_0": vals})

            vals = (
                self.interface_mortar_flux_phase_1([intf])
                .evaluate(self.equation_system)
                .val
            )
            data[pp.PARAMETERS][
                self.ppu_keyword + "_" + "interface_mortar_flux_phase_1"
            ].update({"interface_mortar_flux_phase_1": vals})

        self.set_discretization_parameters()
        self.rediscretize()

    def after_nonlinear_iteration(self, solution_vector: np.ndarray) -> None:
        self._nonlinear_iteration += 1
        self.equation_system.shift_iterate_values()
        self.equation_system.set_variable_values(
            values=solution_vector, additive=True, iterate_index=0
        )
        self.clip_saturation()

    def clip_saturation(self) -> None:
        clipped_saturation = np.clip(
            self.equation_system.get_variable_values(
                [self.saturation_variable], iterate_index=0
            ),
            0,
            1,
        )
        self.equation_system.set_variable_values(
            clipped_saturation,
            [self.saturation_variable],
            iterate_index=0,
            additive=False,
        )

    def after_nonlinear_convergence(
        self, solution: np.ndarray, errors: float, iteration_counter: int
    ) -> None:
        solution = self.equation_system.get_variable_values(
            iterate_index=0
        )

        self.equation_system.shift_time_step_values()
        self.equation_system.set_variable_values(
            values=solution, time_step_index=0, additive=False
        )
        self.convergence_status = True

    def after_nonlinear_failure(
        self, solution: np.ndarray, errors: float, iteration_counter: int
    ) -> None:

        if self._is_nonlinear_problem():

            prev_sol = self.equation_system.get_variable_values(time_step_index=0)

            self.equation_system.set_variable_values(
                values=prev_sol, additive=False, iterate_index=0
            )

        else:
            raise ValueError("Tried solving singular matrix for the linear problem.")
