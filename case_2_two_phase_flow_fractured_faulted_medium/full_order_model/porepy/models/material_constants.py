from __future__ import annotations

from typing import Optional, Union, overload

import numpy as np

import porepy as pp

number = pp.number


class MaterialConstants:
    def __init__(self, constants: dict) -> None:
        self._units: pp.Units

        self._constants = constants

    @property
    def units(self) -> pp.Units:
        return self._units

    def set_units(self, units: pp.Units) -> None:
        self._units = units

    @property
    def constants(self) -> dict:
        return self._constants

    @overload
    def convert_units(
        self, value: number, units: str, to_si: Optional[bool] = False
    ) -> number:
        ...

    @overload
    def convert_units(
        self,
        value: np.ndarray,
        units: str,
        to_si: Optional[bool] = False,
    ) -> np.ndarray:
        ...

    def convert_units(
        self,
        value: Union[number, np.ndarray],
        units: str,
        to_si: Optional[bool] = False,
    ) -> Union[number, np.ndarray]:
        value = value.copy() if hasattr(value, "copy") else value
        units = units.replace(" ", "")
        if units in ["", "1", "-"]:
            return value
        for sub_unit in units.split("*"):
            if "^" in sub_unit:
                sub_unit, power = sub_unit.split("^")
                factor = getattr(self._units, sub_unit) ** float(power)
            else:
                factor = getattr(self._units, sub_unit)
            if to_si:
                value *= factor
            else:
                value /= factor
        return value


class FluidConstants(MaterialConstants):
    def __init__(self, constants: Optional[dict[str, number]] = None):
        default_constants: dict[str, number] = {
            "compressibility": 0,
            "density": 1,
            "normal_thermal_conductivity": 1,
            "pressure": 0,
            "specific_heat_capacity": 1,
            "temperature": 0,
            "thermal_conductivity": 1,
            "thermal_expansion": 0,
            "viscosity": 1,
        }
        if constants is not None:
            default_constants.update(constants)
        super().__init__(default_constants)

    def compressibility(self) -> number:
        return self.convert_units(self.constants["compressibility"], "Pa^-1")

    def density(self) -> number:
        return self.convert_units(self.constants["density"], "kg * m^-3")

    def normal_thermal_conductivity(self) -> number:
        return self.convert_units(
            self.constants["normal_thermal_conductivity"], "W * m^-1 * K^-1"
        )

    def pressure(self) -> number:
        return self.convert_units(self.constants["pressure"], "Pa")

    def specific_heat_capacity(self) -> number:
        return self.convert_units(
            self.constants["specific_heat_capacity"], "J * kg^-1 * K^-1"
        )

    def temperature(self) -> number:
        return self.convert_units(self.constants["temperature"], "K")

    def thermal_conductivity(self) -> number:
        return self.convert_units(
            self.constants["thermal_conductivity"], "W * m^-1 * K^-1"
        )

    def thermal_expansion(self) -> number:
        return self.convert_units(self.constants["thermal_expansion"], "K^-1")

    def viscosity(self) -> number:
        return self.convert_units(self.constants["viscosity"], "Pa*s")


class SolidConstants(MaterialConstants):
    def __init__(self, constants: Optional[dict] = None):
        default_constants = {
            "biot_coefficient": 1,
            "density": 1,
            "dilation_angle": 0,
            "fracture_gap": 0,
            "fracture_normal_stiffness": 1,
            "friction_coefficient": 1,
            "lame_lambda": 1,
            "maximum_fracture_closure": 0,
            "normal_permeability": 1,
            "permeability": 1,
            "porosity": 0.1,
            "residual_aperture": 0.1,
            "shear_modulus": 1,
            "skin_factor": 0,
            "specific_heat_capacity": 1,
            "specific_storage": 1,
            "temperature": 0,
            "thermal_conductivity": 1,
            "thermal_expansion": 0,
            "well_radius": 0.1,
        }

        if constants is not None:
            default_constants.update(constants)
        super().__init__(default_constants)

    def biot_coefficient(self) -> number:
        return self.constants["biot_coefficient"]

    def density(self) -> number:
        return self.convert_units(self.constants["density"], "kg * m^-3")

    def thermal_expansion(self) -> number:
        return self.convert_units(self.constants["thermal_expansion"], "K^-1")

    def specific_heat_capacity(self) -> number:
        return self.convert_units(
            self.constants["specific_heat_capacity"], "J * kg^-1 * K^-1"
        )

    def normal_permeability(self) -> number:
        return self.convert_units(self.constants["normal_permeability"], "m^2")

    def thermal_conductivity(self) -> number:
        return self.convert_units(
            self.constants["thermal_conductivity"], "W * m^-1 * K^-1"
        )

    def porosity(self) -> number:
        return self.convert_units(self.constants["porosity"], "-")

    def permeability(self) -> number:
        return self.convert_units(self.constants["permeability"], "m^2")

    def residual_aperture(self) -> number:
        return self.convert_units(self.constants["residual_aperture"], "m")

    def shear_modulus(self) -> number:
        return self.convert_units(self.constants["shear_modulus"], "Pa")

    def specific_storage(self) -> number:
        return self.convert_units(self.constants["specific_storage"], "Pa^-1")

    def lame_lambda(self) -> number:
        return self.convert_units(self.constants["lame_lambda"], "Pa")

    def fracture_gap(self) -> number:
        return self.convert_units(self.constants["fracture_gap"], "m")

    def friction_coefficient(self) -> number:
        return self.constants["friction_coefficient"]

    def dilation_angle(self) -> number:
        return self.convert_units(self.constants["dilation_angle"], "rad")

    def skin_factor(self) -> number:
        return self.constants["skin_factor"]

    def temperature(self) -> number:
        return self.convert_units(self.constants["temperature"], "K")

    def well_radius(self) -> number:
        return self.convert_units(self.constants["well_radius"], "m")

    def fracture_normal_stiffness(self) -> number:
        return self.convert_units(
            self.constants["fracture_normal_stiffness"], "Pa*m^-1"
        )

    def maximum_fracture_closure(self) -> number:
        return self.convert_units(self.constants["maximum_fracture_closure"], "m")
