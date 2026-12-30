# -*- coding: utf-8 -*-
"""
Created on Wed Sep 21 11:08:06 2022

@author: Martín Carlos Araya <martinaraya@gmail.com>
"""

__version__ = '0.2.0'
__release__ = 20261229
__all__ = ['write_schedule']

import os
import re
from collections import OrderedDict

import numpy as np
import pandas as pd

from ..common.lazy_unyts import convert_for_SimPandas as _converter
from ..common.unit_operations import compatible as _compatible, is_unitless as _is_unitless
from ..errors import OverwrittingError

_MONTHS = ('JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC')

# units of each kind of quantity in the simulator units systems
_SYSTEMS = {
    'FIELD': {'liquid': 'stb/day', 'gas': 'Mscf/day', 'reservoir': 'rb/day', 'pressure': 'psia', 'time': 'days'},
    'METRIC': {'liquid': 'sm3/day', 'gas': 'sm3/day', 'reservoir': 'rm3/day', 'pressure': 'barsa', 'time': 'days'},
    'LAB': {'liquid': 'scc/hr', 'gas': 'scc/hr', 'reservoir': 'rcc/hr', 'pressure': 'atma', 'time': 'hours'},
    'PVT-M': {'liquid': 'sm3/day', 'gas': 'sm3/day', 'reservoir': 'rm3/day', 'pressure': 'atma', 'time': 'days'},
}

# gas-oil ratio over which a producer is controlled by gas rate: 10 Mscf/stb
_GOR_CRITERIA = {'FIELD': 10.0, 'METRIC': 1781.0, 'LAB': 1781.0, 'PVT-M': 1781.0}

_KINDS = {'WOPR': 'liquid', 'WWPR': 'liquid', 'WLPR': 'liquid', 'WNPR': 'liquid', 'WNLPR': 'liquid',
          'WGPR': 'gas', 'WWGPR': 'gas', 'WVPR': 'reservoir',
          'WOIR': 'liquid', 'WWIR': 'liquid', 'WGIR': 'gas',
          'WBHP': 'pressure', 'WTHP': 'pressure', 'WVFP': None, 'WALQ': None}

# position of each vector in the record of the keyword, item 1 is the name of the well
_PRODUCTION = {
    'WCONHIST': {'WOPR': 4, 'WWPR': 5, 'WGPR': 6, 'WVFP': 7, 'WALQ': 8, 'WTHP': 9, 'WBHP': 10, 'WWGPR': 11,
                 'WNPR': 12, 'WNLPR': 12},
    'WCONPROD': {'WOPR': 4, 'WWPR': 5, 'WGPR': 6, 'WLPR': 7, 'WVPR': 8, 'WBHP': 9, 'WTHP': 10, 'WVFP': 11,
                 'WALQ': 12, 'WWGPR': 13, 'WNPR': 20, 'WNLPR': 20},
}
_INJECTION = {
    'WCONINJH': {'rate': 4, 'WBHP': 5, 'WTHP': 6, 'WVFP': 7},
    'WCONINJE': {'rate': 5, 'WBHP': 7, 'WTHP': 8, 'WVFP': 9},
}
_INJECTED = {'WWIR': 'WATER', 'WGIR': 'GAS', 'WOIR': 'OIL'}
_PRODUCED = ('WOPR', 'WWPR', 'WGPR', 'WLPR', 'WVPR', 'WWGPR', 'WNPR', 'WNLPR')
_PRODUCER_MODES = ('ORAT', 'WRAT', 'GRAT', 'LRAT', 'RESV', 'BHP', 'THP', 'GRUP', 'CRAT', 'WGRA', 'NGL', 'NONE')
_HISTORY_MODES = ('ORAT', 'WRAT', 'GRAT', 'LRAT', 'CRAT', 'RESV', 'BHP', 'WGRA', 'NGL')  # item 3 of WCONHIST
_INJECTOR_MODES = ('RATE', 'RESV', 'BHP', 'THP', 'GRUP')


def _gor_criterion(units):
    """Return the gas-oil ratio of 10 Mscf/stb in the units {vector: unit} written for a well."""
    def factor(vector, field_unit):
        unit = units.get(vector, units.get(vector + 'H'))
        if _is_unitless(unit) or not _compatible(field_unit, unit):
            return 1.0
        return float(_converter(1.0, field_unit, unit, print_conversion_path=False))
    return _GOR_CRITERIA['FIELD'] * factor('WGPR', 'Mscf/day') / factor('WOPR', 'stb/day')


def _well_vectors(sdf, units, by_system):
    """
    Return a dictionary {well: {vector: values}} with the values converted to
    the units of the simulator, and another one {well: {vector: unit}}. The
    history vectors keep their final H.
    """
    separator = getattr(sdf, 'name_separator', None) or ':'
    data = sdf.as_pandas()
    units_list = sdf._units_list()
    wells, wells_units = OrderedDict(), {}
    for i, column in enumerate(data.columns):
        vector, found, well = str(column).partition(separator)
        base = vector[:-1] if vector.endswith('H') else vector
        if not found or not well or base not in _KINDS and vector != 'WCTRL':
            continue
        values = data.iloc[:, i]
        if vector != 'WCTRL':
            values = values.astype(float)
            unit = units_list[i]
            target = units.get(_KINDS[base]) if by_system else \
                units.get(column, units.get(vector, units.get(base)))
            if target is not None and not _is_unitless(unit) and unit != target:
                if not _compatible(unit, target):
                    raise ValueError(f"The units of '{column}', {unit}, can't be converted to {target}.")
                values = _converter(values, unit, target, print_conversion_path=False)
            wells_units.setdefault(well, {})[vector] = unit if target is None else target
        wells.setdefault(well, OrderedDict())[vector] = np.asarray(values)
    return wells, wells_units


def _is_nonzero(value):
    return value is not None and not pd.isna(value) and value != 0


def _format(value):
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    if isinstance(value, str):
        return value
    return f'{float(value):.10g}'


def _record(well, items):
    """Write the items, a dictionary {position: value}, replacing the missing ones by defaults."""
    name = well if re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', well) else f"'{well}'"
    fields, pending = [name], 0
    for position in range(2, max(items) + 1):
        value = _format(items.get(position))
        if value is None:
            pending += 1
            continue
        if pending:
            fields.append(f'{pending}*')
            pending = 0
        fields.append(value)
    if pending:
        fields.append(f'{pending}*')
    return ' ' + ' '.join(fields) + ' /'


def _producer_mode(row, gor_criteria, history=False):
    """
    Select the rate to control the well: the main fluid, or the pressure if there are no rates.
    The wells with history can't be controlled by THP.
    """
    oil, gas, water = (row.get(name) for name in ('WOPR', 'WGPR', 'WWPR'))
    if _is_nonzero(oil) and not (_is_nonzero(gas) and gas >= oil * gor_criteria):
        return 'ORAT'
    if _is_nonzero(gas):
        return 'GRAT'
    if _is_nonzero(water):
        return 'WRAT'
    for name, mode in (('WLPR', 'LRAT'), ('WVPR', 'RESV')):
        if _is_nonzero(row.get(name)):
            return mode
    # there are no rates, or all of them are zero
    for name, mode in (('WOPR', 'ORAT'), ('WGPR', 'GRAT'), ('WWPR', 'WRAT'), ('WLPR', 'LRAT'), ('WVPR', 'RESV'),
                       ('WBHP', 'BHP'), ('WTHP', 'THP')):
        if name in row and not pd.isna(row[name]) and not (history and mode == 'THP'):
            return mode
    return 'ORAT'


def _check_history(well, vectors):
    """WCONHIST has only oil, water and gas rates, and pressures: don't lose other rates without a message."""
    def has_values(*names):
        return any(name + 'H' in vectors and not pd.isna(vectors[name + 'H']).all() for name in names)

    lost = [name + 'H' for name in ('WLPR', 'WVPR') if has_values(name)]
    if has_values('WOPR', 'WWPR', 'WGPR') or has_values(*_INJECTED):
        return
    if lost:
        raise ValueError(f"The history of the well '{well}' has only {' and '.join(lost)}, that can't be written to "
                         "WCONHIST: provide WOPRH, WWPRH or WGPRH, or remove the final H to write WCONPROD.")
    if has_values('WTHP') and not has_values('WBHP') and not any(name in vectors for name in ('WBHP', 'WCTRL')):
        raise ValueError(f"The history of the well '{well}' has only WTHPH, and WCONHIST can't be controlled by THP: "
                         "provide a rate or WBHPH, or remove the final H to write WCONPROD.")


def write_schedule(self, path, units='FIELD', ControlMode=None, ShutStop=None, dates_first=True):
    """
    Export the well vectors of a SimDataFrame as an Eclipse style schedule file.

    The producers are written to WCONHIST and the injectors to WCONINJH if
    the well has history vectors (WOPRH, WWIRH, ...), otherwise to
    WCONPROD and WCONINJE. The columns must be named as summary vectors,
    like `WOPR:WELL`. Any other column is ignored.

    Parameters
    ----------
    path : str
        The file to write. It must not exist.
    units : str or dict, optional
        a string 'FIELD', 'METRIC', 'LAB' or 'PVT-M' will convert the data to the corresponding eclipse simulator units system.
        a dictionary should contain the desired units for the columns to be converted: {column or vector: units}.
        Columns without units are written as they are. The default is 'FIELD'.
    ControlMode : str or dict, optional
        a string defining the control mode for the simulation:'ORAT','WRAT','GRAT'
        a dictionary with pairs of item:ControlModel for each item (well).
        By default producers are controlled by the main produced fluid and injectors by rate.
    ShutStop : str, optional
        a string 'OPEN, 'SHUT' or 'STOP' indicating what to do with the wells when their rate is zero. The default is 'STOP'.
    dates_first : bool, optional
        If True, the values of each row are applied from the date of the row
        onwards: DATES is written before the wells keywords, this is how
        `read_schedule` understands the file.
        If False, the values of each row are applied until the date of the
        row: the wells keywords are written before DATES. Use it when the
        rates are the averages of the period ending at each date.
        The default is True.

    Returns
    -------
    None.
    """
    path = str(path)
    if os.path.isfile(path):
        raise OverwrittingError("The output file already exists:\n  '" + path + "'")

    system = 'FIELD'
    if isinstance(units, str):
        if units.upper() not in _SYSTEMS:
            raise ValueError("`units` must be a dictionary or one of: " + ', '.join(_SYSTEMS))
        system = units.upper()
        units = _SYSTEMS[system]
        by_system = True
    else:
        units = {} if units is None else dict(units)
        by_system = False
    ShutStop = 'STOP' if ShutStop is None else str(ShutStop).upper()
    if ShutStop not in ('OPEN', 'SHUT', 'STOP'):
        raise ValueError("`ShutStop` must be 'OPEN', 'SHUT' or 'STOP'.")

    sdf = self if hasattr(self, '_units_list') else self.to_simdataframe()
    index = sdf.as_pandas().index
    if len(index) == 0 or index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("The index must contain dates or times, sorted and without repetitions.")
    is_date = isinstance(index, pd.DatetimeIndex)
    if not is_date:
        if index.dtype.kind not in 'iuf':
            raise TypeError("The index must be of dates or numbers.")
        times = index.to_numpy(dtype=float)
        time_units = _SYSTEMS[system]['time']
        if not _is_unitless(sdf.index_units) and _compatible(sdf.index_units, time_units):
            times = np.asarray(_converter(times, sdf.index_units, time_units, print_conversion_path=False))

    wells, wells_units = _well_vectors(sdf, units, by_system)
    if len(wells) == 0:
        raise ValueError("There are no well vectors, like 'WOPR:WELL', to write.")

    def rows_of(vectors, history):
        """Select the history or the simulated vectors of a well, and remove the H from the names."""
        return {(name[:-1] if name.endswith('H') else name): values for name, values in vectors.items()
                if name == 'WCTRL' or name.endswith('H') == history}

    def has_history(vectors):
        """True if the well has any history rate, or if it does not have simulated vectors."""
        rates = _PRODUCED + tuple(_INJECTED)
        return any(name.endswith('H') and name[:-1] in rates and not pd.isna(values).all()
                   for name, values in vectors.items()) or \
            all(name.endswith('H') or name == 'WCTRL' for name in vectors)

    history_wells = {well: has_history(vectors) for well, vectors in wells.items()}
    for well, vectors in wells.items():
        if history_wells[well]:
            _check_history(well, vectors)
    # the units may be different for each well only if they are not the ones of a system
    gor_criteria = {well: _GOR_CRITERIA[system] if by_system else _gor_criterion(wells_units.get(well, {}))
                    for well in wells}
    last = {}  # the last keyword and fluid used for each well, for the rows where all the rates are zero

    def well_record(well, vectors, i):
        history = history_wells[well]
        row = {name: values[i] for name, values in rows_of(vectors, history).items()}
        if all(name == 'WCTRL' or pd.isna(value) for name, value in row.items()):
            return None
        if history:  # the simulated pressures are used only if there are no history ones
            for name in ('WBHP', 'WTHP'):
                if name not in row and name in vectors:
                    row[name] = vectors[name][i]
        mode = row.pop('WCTRL', None)
        if mode is None or pd.isna(mode):
            mode = ControlMode.get(well) if isinstance(ControlMode, dict) else ControlMode
        mode = mode if mode is None else str(mode).upper()

        injected = {name: row[name] for name in _INJECTED if name in row and not pd.isna(row[name])}
        produced = any(_is_nonzero(row.get(name)) for name in _PRODUCED)
        flowing = {name: value for name, value in injected.items() if _is_nonzero(value)}
        if produced and flowing:
            raise ValueError(f"The well '{well}' is producing and injecting at {index[i]}.")
        if len(flowing) > 1:
            raise ValueError(f"The well '{well}' is injecting more than one fluid at {index[i]}.")
        if produced or flowing:
            fluid = None if produced else list(flowing)[0]
        elif well in last:
            fluid = last[well]
        else:  # not started yet, look for the first rate
            fluid = next((name for k in range(i + 1, len(index)) for name in _INJECTED
                          if _is_nonzero(rows_of(vectors, history).get(name, [None] * len(index))[k])), None)
            if fluid is None and injected and not any(name in row for name in _PRODUCED):
                fluid = list(injected)[0]
        last[well] = fluid

        if fluid is None:
            if history and mode not in _HISTORY_MODES and not any(
                    name in row and not pd.isna(row[name]) for name in _PRODUCED + ('WBHP',)):
                return None  # there is nothing to control the well: the previous record remains
            keyword = 'WCONHIST' if history else 'WCONPROD'
            items = {}
            for name, position in _PRODUCTION[keyword].items():
                if name in row and not pd.isna(row[name]):
                    items[position] = row[name]
            has_rates = any(name in row and not pd.isna(row[name]) for name in _PRODUCED)
            items[2] = 'OPEN' if produced or not has_rates else ShutStop
            valid_modes = _HISTORY_MODES if history else _PRODUCER_MODES
            items[3] = mode if mode in valid_modes else _producer_mode(row, gor_criteria[well], history)
        else:
            keyword = 'WCONINJH' if history else 'WCONINJE'
            positions = _INJECTION[keyword]
            items = {positions[name]: row[name] for name in ('WBHP', 'WTHP', 'WVFP')
                     if name in row and not pd.isna(row[name])}
            items[positions['rate']] = row.get(fluid)
            items[2] = _INJECTED[fluid]
            items[3] = 'OPEN' if flowing else ShutStop
            if keyword == 'WCONINJE':
                items[4] = mode if mode in _INJECTOR_MODES else 'RATE'
            elif mode in _INJECTOR_MODES:
                items[12] = mode
        vfp = (_PRODUCTION if fluid is None else _INJECTION)[keyword]['WVFP']
        if vfp in items:  # table numbers are integers
            items[vfp] = str(int(items[vfp]))
        return keyword, _record(well, items)

    lines = []
    previous_time = 0.0
    for i in range(len(index)):
        if is_date:
            date = index[i]
            text = f"{date.day} '{_MONTHS[date.month - 1]}' {date.year}"
            if date != date.normalize():
                text += date.strftime(' %H:%M:%S')
            step = ['DATES', ' ' + text + ' /', '/', '']
        else:
            step = ['TSTEP', f' {times[i] - previous_time:.10g} /', ''] if times[i] > previous_time else []
            previous_time = times[i]

        keywords = OrderedDict()
        for well, vectors in wells.items():
            record = well_record(well, vectors, i)
            if record is not None:
                keywords.setdefault(record[0], []).append(record[1])
        controls = [line for keyword, records in keywords.items() for line in [keyword] + records + ['/', '']]

        lines += step + controls if dates_first else controls + step

    with open(path, 'x', encoding='utf-8') as file:
        file.write('\n'.join(lines).rstrip('\n') + '\n')
