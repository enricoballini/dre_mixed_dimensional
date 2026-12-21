from __future__ import annotations

from typing import Dict, Optional, Union


import porepy as pp


class Parameters(Dict):
    def __init__(
        self,
        grid: Optional[Union[pp.Grid, pp.MortarGrid]] = None,
        keywords: Optional[list[str]] = None,
        dictionaries: Optional[list[dict]] = None,
    ):
        if not keywords:
            keywords = []
        if not dictionaries:
            dictionaries = []
        self.update_dictionaries(keywords, dictionaries)
        self.grid = grid

    def __repr__(self):
        s = "Data object for physical processes "
        s += ", ".join(str(k) for k in self.keys())
        for k in self.keys():
            s += '\nThe keyword "{}" has the following parameters specified: '.format(k)
            s += ", ".join(str(p) for p in self[k].keys())
        return s

    def update_dictionaries(
        self, keywords: list[str], dictionaries: Optional[list[dict]] = None
    ) -> None:
        if isinstance(keywords, str):
            keywords = [keywords]
        if isinstance(dictionaries, dict):
            dictionaries = [dictionaries]
        if dictionaries is None:
            dictionaries = [{} for _ in range(len(keywords))]

        for i, key in enumerate(keywords):
            if key in self:
                self[key].update(dictionaries[i])
            else:
                self[key] = dictionaries[i]






def initialize_data(
    grid: Union[pp.Grid, pp.MortarGrid],
    data: dict,
    keyword: str,
    specified_parameters: Optional[dict] = None,
) -> dict:
    if not specified_parameters:
        specified_parameters = {}
    add_discretization_matrix_keyword(data, keyword)
    if pp.PARAMETERS in data:
        data[pp.PARAMETERS].update_dictionaries([keyword], [specified_parameters])
    else:
        data[pp.PARAMETERS] = pp.Parameters(grid, [keyword], [specified_parameters])
    return data




def add_nonpresent_dictionary(dictionary: dict, key: str) -> None:
    if key not in dictionary:
        dictionary[key] = {}


def add_discretization_matrix_keyword(dictionary: dict, keyword: str) -> dict:
    add_nonpresent_dictionary(dictionary, pp.DISCRETIZATION_MATRICES)
    add_nonpresent_dictionary(dictionary[pp.DISCRETIZATION_MATRICES], keyword)
    return dictionary[pp.DISCRETIZATION_MATRICES][keyword]
