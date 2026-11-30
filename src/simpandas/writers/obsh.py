"""Writer for Eclipse observation history files (.OBSH)."""

import pandas as pd

__version__ = '0.94.0'
__release__ = 20261130

__all__ = ['write_obsh']


def _plain_frame(sdf):
    if hasattr(sdf, 'as_dataframe'):
        return sdf.as_dataframe()
    return pd.DataFrame(sdf)


def _format_date(value, date_order):
    formats = {
        'DMY': '%d %b %Y',
        'MDY': '%b %d %Y',
        'YMD': '%Y %b %d',
    }
    return value.strftime(formats.get(date_order.upper(), formats['DMY'])).upper()


def _format_value(value):
    if pd.isna(value):
        return '*'
    if isinstance(value, (int, float)):
        return '{:.15g}'.format(value)
    return str(value)


def write_obsh(sdf,
               path,
               well_name=None,
               unit_system=None,
               date_order=None,
               nameSeparator=None):
    """Write a DATE-indexed SimDataFrame as an Eclipse OBSH history file."""
    df = _plain_frame(sdf)
    if pd.api.types.is_numeric_dtype(df.index.dtype):
        raise ValueError("OBSH output requires a date index, not numeric time values.")
    dates = pd.to_datetime(df.index, errors='coerce')
    if dates.isna().any():
        raise ValueError("OBSH output requires a valid date index.")

    meta = getattr(sdf, 'meta', None) or {}
    obsh_meta = meta.get('obsh', {}) if isinstance(meta, dict) else {}
    separator = nameSeparator or getattr(sdf, 'name_separator', ':') or ':'
    well_name = well_name or obsh_meta.get('well_name')
    unit_system = unit_system or obsh_meta.get('unit_system') or 'ECLIPSE_FIELD'
    date_order = (date_order or obsh_meta.get('date_order') or 'DMY').upper()
    file_header = obsh_meta.get('header') or '# SimPandas OBSH'

    column_parts = []
    wells = set()
    for column in df.columns:
        variable, found, well = str(column).rpartition(separator)
        if not found or not well:
            if not well_name:
                raise ValueError(
                    "OBSH columns must be named VARIABLE:WELL or well_name must be supplied."
                )
            variable, well = str(column), well_name
        column_parts.append((variable, well, column))
        wells.add(well)

    pairs = [(variable, well) for variable, well, _ in column_parts]
    if len(set(pairs)) != len(pairs):
        raise ValueError("OBSH output contains duplicate variable/well columns.")

    variables = list(dict.fromkeys(variable for variable, _, _ in column_parts))
    lookup = {(variable, well): column for variable, well, column in column_parts}
    with open(path, 'w', encoding='utf-8', newline='') as stream:
        stream.write(str(file_header).rstrip() + '\n')
        stream.write(str(unit_system).rstrip() + '\n')
        stream.write(date_order + '\n')
        stream.write('WELL DATE ' + ' '.join(variables) + '\n')
        for row_index, date in enumerate(dates):
            for well in sorted(wells):
                values = [well, _format_date(date, date_order)]
                for variable in variables:
                    column = lookup.get((variable, well))
                    values.append(
                        _format_value(df.iloc[row_index][column]) if column is not None else '*'
                    )
                stream.write(' '.join(values) + '\n')
