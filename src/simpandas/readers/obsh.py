"""Reader for Eclipse observation history files (.OBSH)."""

import pandas as pd

from simpandas.frame import SimDataFrame

__version__ = '0.94.0'
__release__ = 20261130

__all__ = ['read_obsh']


def _parse_obsh_date(parts, date_order):
    values = dict(zip(date_order, parts))
    if set(values) != set('DMY'):
        values = dict(zip('DMY', parts))
    date_text = '{} {} {}'.format(values['D'], values['M'], values['Y'])
    return pd.to_datetime(date_text, dayfirst=True, errors='coerce')


def _parse_number(value, line_number, variable):
    normalized = str(value).strip()
    if normalized.upper() in ('', '-', 'NA', 'N/A', 'NAN') or (
            normalized and set(normalized) == {'*'}):
        return float('nan')
    try:
        return float(normalized.replace('D', 'E').replace('d', 'e'))
    except ValueError as exc:
        raise ValueError(
            "Invalid OBSH value for {} at line {}: {!r}."
            .format(variable, line_number, value)
        ) from exc


def read_obsh(path,
              nameSeparator=':',
              intersectionCharacter=None,
              autoAppend=False,
              operatePerName=False,
              verbose=False):
    """Read a whitespace-delimited Eclipse OBSH history file.

    OBSH records contain one row per well and date; the result is pivoted to
    SimPandas' ``VARIABLE:WELL`` column convention.
    """
    path = str(path)
    separator = nameSeparator or ':'
    with open(path, 'r', encoding='utf-8-sig', errors='replace') as stream:
        file_header = stream.readline().strip()
        unit_system = stream.readline().strip()
        date_order = stream.readline().strip().upper()
        header_line = stream.readline()
        headers = header_line.split()
        if len(headers) < 3 or headers[0].upper() != 'WELL' or headers[1].upper() != 'DATE':
            raise ValueError("Invalid OBSH header in '{}'.".format(path))
        variables = headers[2:]
        records = []
        expected = len(variables) + 4
        for line_number, line in enumerate(stream, start=5):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != expected:
                raise ValueError(
                    "Invalid OBSH row at line {}: expected {} fields, got {}."
                    .format(line_number, expected, len(fields))
                )
            date = _parse_obsh_date(fields[1:4], date_order)
            if pd.isna(date):
                raise ValueError("Invalid OBSH date at line {}.".format(line_number))
            well = fields[0]
            for variable, value in zip(variables, fields[4:]):
                number = _parse_number(value, line_number, variable)
                records.append((date, '{}{}{}'.format(variable, separator, well), number))

    if not records:
        raise ValueError("OBSH file '{}' has no data rows.".format(path))

    long_frame = pd.DataFrame(records, columns=['DATE', 'COLUMN', 'VALUE'])
    if long_frame.duplicated(['DATE', 'COLUMN']).any():
        raise ValueError("OBSH file contains duplicate well/date records.")
    result = long_frame.pivot(index='DATE', columns='COLUMN', values='VALUE')
    result.columns.name = None
    result = result.sort_index()

    return SimDataFrame(
        data=result,
        index_units='datetime',
        name_separator=separator,
        intersection_character=intersectionCharacter,
        auto_append=autoAppend,
        operate_per_name=operatePerName,
        verbose=verbose,
        source_path=path,
        meta={'obsh': {
            'header': file_header,
            'unit_system': unit_system,
            'date_order': date_order,
        }},
    )
