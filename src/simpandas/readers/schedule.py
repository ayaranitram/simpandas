# -*- coding: utf-8 -*-
"""
Schedule reader for Eclipse DATA files.
"""

__version__ = '0.1.3'
__release__ = 20260902
__all__ = ['read_schedule']

from simpandas.frame import SimDataFrame


# names of the items of each keyword
_KEYWORDS = {
    'WCONHIST': ('date', 'well', 'status', 'control mode', 'OIL rate', 'WATER rate', 'GAS rate', 'VFP', 'ALQ',
                 'THP limit', 'BHP limit', 'wet gas rate', 'NGL rate'),
    'WCONINJH': ('date', 'well', 'injector type', 'status', 'injection rate', 'BHP', 'THP', 'VFP',
                 'vap oil concentration', 'OIL proportion', 'WATER proportion', 'GAS proportion', 'control model'),
    'WCONPROD': ('date', 'well', 'status', 'control mode', 'OIL rate', 'WATER rate', 'GAS rate', 'LIQUID rate',
                 'RESERVOIR fluid rate', 'BHP limit', 'THP limit', 'VFP', 'ALQ', 'wet gas rate', 'total molar rate',
                 'steam rate', 'pressure offset', 'temperature offset', 'calorific target rate',
                 'linearly combined rate', 'NGL rate'),
    'WCONINJE': ('date', 'well', 'injector type', 'status', 'control mode', 'SURFACE fluid rate',
                 'RESERVOIR fluid rate', 'BHP limit', 'THP limit', 'VFP', 'vap oil concentration',
                 'thermal ratio of gas to steam', 'OIL proportion', 'WATER proportion', 'GAS proportion',
                 'ratio of oil oil to steam'),
}

# default values of the items that are not provided
_DEFAULTS = {
    'WCONHIST': {'status': 'OPEN', 'OIL rate': 0, 'WATER rate': 0, 'GAS rate': 0, 'THP limit': 0, 'BHP limit': 0,
                 'wet gas rate': 0, 'NGL rate': 0},
    'WCONINJH': {'status': 'OPEN', 'injection rate': 0, 'BHP': 0, 'THP': 0, 'vap oil concentration': 0,
                 'OIL proportion': 0, 'WATER proportion': 0, 'GAS proportion': 0, 'control model': 'RATE'},
    'WCONPROD': {'status': 'OPEN', 'control mode': '', 'ALQ': 0},
    'WCONINJE': {'status': 'OPEN', 'vap oil concentration': 0, 'thermal ratio of gas to steam': 0,
                 'OIL proportion': 0, 'WATER proportion': 0, 'GAS proportion': 0, 'ratio of oil oil to steam': 0},
}


def _extract_table(table, keyword):
    """
    Complete the table returned by ``schedule_reader.extract_keyword``.

    The shortcuts of ``schedule_reader`` for these keywords (up to 0.7.15)
    fail when filling the default values with the current versions of pandas.
    """
    import pandas as pd

    if table is None or len(table) == 0:
        return None
    table = table.astype(object)
    table = table.where(~table.isin(['1*', "'1*'"]) & table.notna(), None)
    table['well'] = pd.Categorical([str(well).strip("'") for well in table['well']])
    for col, value in _DEFAULTS[keyword].items():
        table[col] = [value if pd.isna(each) else each for each in table[col]]
    if keyword in ('WCONHIST', 'WCONINJH'):  # by default, the last VFP table of the well
        table['VFP'] = table.groupby('well', observed=True)['VFP'].ffill()
    # items provided as text or numbers
    for col in table.columns.difference(['date', 'well', 'status', 'control mode', 'control model', 'injector type']):
        try:
            table[col] = pd.to_numeric(table[col])
        except (ValueError, TypeError):
            pass
    return table


def _read_runspec_units(filepath: str, encoding: str = 'cp1252') -> str:
    """Return the unit system declared in the RUNSPEC section, if any."""
    def _clean(line: str) -> str:
        stripped = line.split('--', 1)[0]
        return stripped.strip()

    with open(filepath, 'r', encoding=encoding) as f:
        lines = [ _clean(line) for line in f ]

    start = None
    end = None
    for idx, line in enumerate(lines):
        if line.upper().startswith('RUNSPEC'):
            start = idx + 1
            break
    if start is None:
        return None

    for idx in range(start, len(lines)):
        if lines[idx].upper().startswith('GRID'):
            end = idx
            break
    if end is None:
        end = len(lines)

    section = lines[start:end]
    tokens = []
    for line in section:
        if not line:
            continue
        tokens.extend([tok.strip("'\"/ ") for tok in line.replace('/', ' ').split()])

    tokens = [tok.upper() for tok in tokens if tok]
    if 'FIELD' in tokens:
        return 'FIELD'
    if 'METRIC' in tokens:
        return 'METRIC'
    return None


def _keyword_units(system: str) -> dict:
    system = system.upper() if system is not None else None
    if system == 'METRIC':
        rate_unit = 'SM3/DAY'
        pressure_unit = 'BARSA'
    else:
        rate_unit = 'STB/DAY'
        pressure_unit = 'PSIA'

    return {
        'OIL rate': rate_unit,
        'WATER rate': rate_unit,
        'GAS rate': 'MSCF/DAY' if system != 'METRIC' else 'SM3/DAY',
        'LIQUID rate': rate_unit,
        'RESERVOIR fluid rate': rate_unit,
        'SURFACE fluid rate': rate_unit,
        'injection rate': rate_unit,
        'wet gas rate': 'MSCF/DAY' if system != 'METRIC' else 'SM3/DAY',
        'NGL rate': rate_unit,
        'BHP': pressure_unit,
        'BHP limit': pressure_unit,
        'THP': pressure_unit,
        'THP limit': pressure_unit,
    }


def _populate_units(data, system):
    if system is None:
        return None

    units_map = _keyword_units(system)
    units = {}
    for col in data.columns:
        if col in units_map:
            units[col] = units_map[col]
        else:
            lower = col.lower()
            if 'rate' in lower or 'fluid' in lower:
                if 'gas' in lower:
                    units[col] = 'MSCF/DAY' if system != 'METRIC' else 'SM3/DAY'
                else:
                    units[col] = 'SM3/DAY' if system == 'METRIC' else 'STB/DAY'
            elif 'bhp' in lower or 'thp' in lower:
                units[col] = 'BARSA' if system == 'METRIC' else 'PSIA'
    return units


def _keyword_dates(schedule_dict, keyword):
    """Return the active date for each occurrence of a schedule keyword."""
    current_date = None
    dates = []
    for event in schedule_dict.values():
        if 'DATES' in event:
            current_date = event['DATES']
        elif keyword in event and event[keyword] is not None:
            dates.append(current_date)
    return dates


def _parse_record_dates(record_dates):
    """Parse `DD MMM YYYY [HH:MM:SS.SSSS]` strings (Eclipse DATES format) and ISO strings (from TIME/TSTEP)."""
    import re
    import pandas as pd
    eclipse = re.compile(
        r"^\s*'?(\d{1,2})'?\s+'?([A-Za-z]{3})'?\s+(\d{4})(?:\s+(\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?))?\s*/?\s*$")
    parsed = []
    for each in record_dates:
        match = eclipse.match(each) if isinstance(each, str) else None
        if match:
            day, month, year, clock = match.groups()
            month = {'JLY': 'JUL'}.get(month.upper(), month.upper())
            text = f"{int(day):02d} {month} {year}" + (f" {clock}" if clock else "")
            fmt = '%d %b %Y' + (' %H:%M:%S.%f' if clock and '.' in clock else
                                ' %H:%M:%S' if clock and clock.count(':') == 2 else
                                ' %H:%M' if clock else '')
            parsed.append(pd.to_datetime(text, format=fmt))
        else:
            parsed.append(pd.to_datetime(each, format='ISO8601'))
    return pd.DatetimeIndex(parsed).to_numpy()


def read_schedule(filepath,
                  encoding: str = 'cp1252',
                  units: str = None,
                  verbose: bool = False,
                  *args, **kwargs):
    """Read schedule history keywords WCONHIST and WCONINJH from an Eclipse .DATA file into a SimDataFrame.
    For other keywords, use the `schedule_reader` package directly."""
    import pandas as pd
    try:
        from schedule_reader.data_reader import read_data
        from schedule_reader.schedule_keywords import extract_keyword
    except ImportError as exc:
        raise ImportError(
            'schedule_reader is required to use read_schedule(). '
            'Install it with `pip install schedule_reader`.') from exc

    # schedule_reader expects a str path (it calls str methods on it internally)
    filepath = str(filepath)

    system = None
    if units is not None:
        units = str(units).upper()
        if units not in {'FIELD', 'METRIC'}:
            raise ValueError("units must be 'FIELD', 'METRIC', or None")
        system = units
    else:
        try:
            system = _read_runspec_units(filepath, encoding=encoding)
        except FileNotFoundError:
            raise

    schedule_dict = read_data(filepath, encoding=encoding, verbose=verbose, *args, **kwargs)

    tables = []
    for keyword in _KEYWORDS:
        table = _extract_table(extract_keyword(schedule_dict, keyword, list(_KEYWORDS[keyword])), keyword)
        if table is not None and len(table) > 0:
            record_dates = _keyword_dates(schedule_dict, keyword)
            if len(record_dates) != len(table):
                raise ValueError(
                    f"Could not match {len(record_dates)} {keyword} schedule records "
                    f"to {len(table)} extracted rows."
                )
            table['date'] = _parse_record_dates(record_dates)
            table['keyword'] = keyword
            tables.append(table)

    if tables:
        data = pd.concat(tables, ignore_index=True, sort=False)
    else:
        data = pd.DataFrame()

    if system is not None and not data.empty:
        units_dict = _populate_units(data, system)
    else:
        units_dict = None

    sim_kwargs = {}
    if units_dict is not None:
        sim_kwargs['units'] = units_dict
    sim_kwargs['verbose'] = verbose

    if 'nameSeparator' in kwargs:
        sim_kwargs['name_separator'] = kwargs.pop('nameSeparator')
    if 'intersectionCharacter' in kwargs:
        sim_kwargs['intersection_character'] = kwargs.pop('intersectionCharacter')
    if 'autoAppend' in kwargs:
        sim_kwargs['auto_append'] = kwargs.pop('autoAppend')
    if 'operatePerName' in kwargs:
        sim_kwargs['operate_per_name'] = kwargs.pop('operatePerName')

    return SimDataFrame(data=data, **sim_kwargs).sort_values(by='date', kind='stable').reset_index(drop=True)
