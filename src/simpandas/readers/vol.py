"""Reader for tab-delimited Eclipse volume files (.VOL)."""

import csv

import pandas as pd

from simpandas.frame import SimDataFrame

__version__ = '0.94.0'
__release__ = 20261130

__all__ = ['read_vol']


def _parse_number(value):
    normalized = str(value).strip()
    if normalized.upper() in ('', '-', 'NA', 'N/A', 'NAN') or (
            normalized and set(normalized) == {'*'}):
        return float('nan')
    try:
        return float(normalized.replace('D', 'E').replace('d', 'e'))
    except ValueError as exc:
        raise ValueError("Invalid numeric value in VOL data: {!r}.".format(value)) from exc


def read_vol(path,
             nameSeparator=':',
             intersectionCharacter=None,
             autoAppend=False,
             operatePerName=False,
             verbose=False):
    """Read a tab-delimited ``.VOL`` file into a date-indexed ``SimDataFrame``."""
    path = str(path)
    separator = nameSeparator or ':'
    directives = []
    names = []
    well_name = ''
    records = []

    with open(path, 'r', encoding='utf-8-sig', errors='replace', newline='') as stream:
        for row in csv.reader(stream, delimiter='\t'):
            if not row or not any(cell.strip() for cell in row):
                continue
            first = row[0].strip()
            if first.startswith('*'):
                directive = [cell.strip() for cell in row if cell.strip()]
                if first.upper() == '*NAME' and len(directive) > 1:
                    well_name = directive[1]
                elif first.upper() == '*DATE':
                    names = [cell.strip().lstrip('*') for cell in row]
                else:
                    directives.append('\t'.join(directive))
                continue
            if not names:
                continue
            values = [cell.strip() for cell in row]
            if len(values) < len(names):
                values.extend([''] * (len(names) - len(values)))
            if len(values) > len(names):
                raise ValueError("Unexpected extra fields in VOL data row.")
            records.append(values)

    if not names or not records:
        raise ValueError("VOL file '{}' has no DATE header or data rows.".format(path))
    if len(set(names)) != len(names):
        raise ValueError("VOL file '{}' has duplicate column names.".format(path))

    frame = pd.DataFrame(records, columns=names)
    dates = pd.to_datetime(frame.pop(names[0]), dayfirst=True, errors='coerce')
    if dates.isna().any():
        raise ValueError("Invalid date value in VOL file '{}'.".format(path))

    frame.columns = [
        '{}{}{}'.format(column, separator, well_name) if well_name else column
        for column in frame.columns
    ]
    for column in frame.columns:
        frame[column] = [_parse_number(value) for value in frame[column]]
    frame.index = pd.DatetimeIndex(dates, name='DATE')
    units = {}

    return SimDataFrame(
        data=frame,
        units=units,
        index_units='datetime',
        name_separator=separator,
        intersection_character=intersectionCharacter,
        auto_append=autoAppend,
        operate_per_name=operatePerName,
        verbose=verbose,
        source_path=path,
        meta={'vol': {'name': well_name, 'directives': directives}},
    )
