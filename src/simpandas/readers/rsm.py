"""Reader for Eclipse-style report summary files (.RSM)."""

from array import array
import re
from datetime import datetime

import numpy as np
import pandas as pd

from simpandas.frame import SimDataFrame

__version__ = '0.94.0'
__release__ = 20261130

__all__ = ['read_rsm']

_CELL_RE = re.compile(r'\S+')
_MULTIPLIER_RE = re.compile(r'^\*?\s*10\s*\*\*\s*([+-]?\d+)$')


def _layout(line):
    line = line.rstrip('\r\n')
    if '\t' in line:
        cells = line.split('\t')
        if cells and not cells[0].strip():
            cells = cells[1:]
        while cells and not cells[-1].strip():
            cells.pop()
        return [cell.strip() for cell in cells], None

    matches = list(_CELL_RE.finditer(line))
    if not matches:
        return [], None
    return [match.group() for match in matches], [match.start() for match in matches]


def _cells(line, starts, count):
    line = line.rstrip('\r\n')
    if starts is None:
        values = line.split('\t')
        if values and not values[0].strip():
            values = values[1:]
        while len(values) > count and not values[-1].strip():
            values.pop()
    else:
        values = [
            line[start:starts[i + 1] if i + 1 < count else len(line)].strip()
            for i, start in enumerate(starts)
        ]
    return [value.strip() for value in (values + [''] * count)[:count]]


def _is_data_value(value, key_name):
    if not value:
        return False
    if key_name.upper() != 'DATE':
        try:
            float(value.replace('D', 'E').replace('d', 'e'))
            return True
        except ValueError:
            return False
    return not pd.isna(_parse_date(value))


def _parse_date(value):
    for date_format in ('%d-%b-%Y', '%d-%b-%y', '%d %b %Y',
                        '%d/%m/%Y', '%Y-%m-%d', '%m/%d/%Y'):
        try:
            return pd.Timestamp(datetime.strptime(value, date_format))
        except ValueError:
            continue
    return pd.NaT


def _parse_number(value):
    normalized = str(value).strip()
    if normalized.upper() in ('', '-', 'NA', 'N/A', 'NAN') or (
            normalized and set(normalized) == {'*'}):
        return float('nan')
    try:
        return float(normalized.replace('D', 'E').replace('d', 'e'))
    except ValueError as exc:
        raise ValueError("Invalid numeric value in RSM data table: {!r}.".format(value)) from exc


def _unique_names(names):
    seen = {}
    result = []
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        result.append(name if seen[name] == 1 else '{}_{}'.format(name, seen[name]))
    return result


def _multipliers(rows, count):
    """Take the rows of multipliers, like ``*10**3``, out of ``rows`` and return the factor of each column."""
    factors = [1.0] * count
    others = []
    for row in rows:
        cells = [_MULTIPLIER_RE.match(value.strip()) for value in row]
        if any(cells) and all(cell or not value.strip() for cell, value in zip(cells, row)):
            for i, cell in enumerate(cells):
                if cell:
                    factors[i] *= 10.0 ** int(cell.group(1))
        else:
            others.append(row)
    return factors, others


def _prepare_section(section, separator):
    names = section['names']
    key_index = section['key_index']
    continuations = section['continuations']
    units_row = continuations[0] if continuations else []
    section['factors'], entity_rows = _multipliers(continuations[1:], len(names))

    columns = []
    units = {}
    index_unit = None
    for i, name in enumerate(names):
        unit = units_row[i].strip() if i < len(units_row) else ''
        if i == key_index:
            index_unit = unit or None
            continue
        # the well or group name, and the number of the region, connection or block
        entity = separator.join(row[i].strip() for row in entity_rows if i < len(row) and row[i].strip())
        column = '{}{}{}'.format(name, separator, entity) if entity else name
        columns.append(column)
        if unit:
            units[column] = unit

    unique_columns = _unique_names(columns)
    if unique_columns != columns:
        units = {
            new: units[old]
            for old, new in zip(columns, unique_columns)
            if old in units
        }
    section['columns'] = unique_columns
    section['units'] = units
    section['index_unit'] = index_unit
    section['index_name'] = names[key_index].upper()
    section['index_values'] = array('q' if section['index_name'] == 'DATE' else 'd')
    section['data_arrays'] = [array('d') for _ in unique_columns]


def _append_record(section, values):
    key_value = values[section['key_index']]
    if section['index_name'] == 'DATE':
        date = _parse_date(key_value)
        if pd.isna(date):
            raise ValueError("Invalid date value in RSM data section: {!r}.".format(key_value))
        section['index_values'].append(date.value)
    else:
        time_value = _parse_number(key_value)
        if pd.isna(time_value):
            raise ValueError("Invalid time value in RSM data section: {!r}.".format(key_value))
        section['index_values'].append(time_value * section['factors'][section['key_index']])

    data_index = 0
    for i, value in enumerate(values):
        if i == section['key_index']:
            continue
        section['data_arrays'][data_index].append(_parse_number(value) * section['factors'][i])
        data_index += 1


def _make_section(section):
    if section.get('index_values') is None:
        return None

    data = {
        column: np.frombuffer(values, dtype=np.float64)
        for column, values in zip(section['columns'], section['data_arrays'])
    }
    if data:
        frame = pd.DataFrame(data, copy=False)
    else:
        frame = pd.DataFrame(index=range(len(section['index_values'])))

    if section['index_name'] == 'DATE':
        index_values = np.frombuffer(section['index_values'], dtype=np.int64)
        index = pd.DatetimeIndex(pd.to_datetime(index_values, unit='ns'), name='DATE')
    else:
        index_values = np.frombuffer(section['index_values'], dtype=np.float64)
        index = pd.Index(index_values, name=section['index_name'])

    frame.index = index
    return frame, section['units'], section['index_unit']


def read_rsm(path,
             nameSeparator=':',
             intersectionCharacter=None,
             autoAppend=False,
             operatePerName=False,
             verbose=False):
    """Read an Eclipse-style report summary file into a ``SimDataFrame``.

    Multi-page RSM reports are combined horizontally by their DATE or TIME
    index. Repeated pages containing the same columns are appended vertically.
    """
    path = str(path)
    separator = nameSeparator or ':'
    sections = []
    current = None
    title = None

    def finish():
        result = _make_section(current) if current else None
        if result is not None:
            sections.append(result)

    with open(path, 'r', encoding='utf-8-sig', errors='replace') as stream:
        for line in stream:
            if 'SUMMARY OF RUN' in line.upper():
                title = line.strip()

            names, starts = _layout(line)
            key_indexes = [i for i, name in enumerate(names)
                           if name.upper() in ('DATE', 'TIME')]
            # the first row after the names contains the units, which could be 'date'
            is_units_row = (current is not None and current['index_values'] is None and
                            len(current['continuations']) == 0)
            if key_indexes and len(names) > 1 and not is_units_row:
                finish()
                key_index = next(
                    (i for i in key_indexes if names[i].upper() == 'DATE'),
                    key_indexes[0],
                )
                current = {
                    'names': names,
                    'starts': starts,
                    'key_index': key_index,
                    'continuations': [],
                    'index_values': None,
                    'data_arrays': None,
                }
                continue

            if current is None:
                continue
            values = _cells(line, current['starts'], len(current['names']))
            if _is_data_value(values[current['key_index']], current['names'][current['key_index']]):
                if current['index_values'] is None:
                    _prepare_section(current, separator)
                _append_record(current, values)
            elif current['index_values'] is None and (
                    any(value.strip() for value in values) or
                    # in tab delimited files, an empty row of units means there are no units
                    (is_units_row and current['starts'] is None and '\t' in line)):
                current['continuations'].append(values)

    finish()
    if not sections:
        raise ValueError("No DATE/TIME data table found in RSM file '{}'.".format(path))

    grouped = {}
    for frame, units, index_unit in sections:
        signature = tuple(frame.columns)
        if signature in grouped:
            old_frame, old_units, old_index_unit = grouped[signature]
            old_units.update(units)
            grouped[signature] = (
                pd.concat([old_frame, frame]).loc[lambda data: ~data.index.duplicated(keep='last')],
                old_units,
                old_index_unit or index_unit,
            )
        else:
            grouped[signature] = (frame, units, index_unit)

    frames = [item[0] for item in grouped.values()]
    result = pd.concat(frames, axis=1, join='outer').sort_index()
    original_columns = [str(column) for column in result.columns]
    unique_columns = _unique_names(original_columns)
    result.columns = unique_columns
    raw_units = {}
    index_units = None
    for _, section_units, section_index_units in grouped.values():
        raw_units.update(section_units)
        index_units = index_units or section_index_units
    units = {
        new: raw_units[old]
        for old, new in zip(original_columns, unique_columns)
        if old in raw_units
    }

    return SimDataFrame(
        data=result,
        units=units,
        index_units=index_units,
        name_separator=separator,
        intersection_character=intersectionCharacter,
        auto_append=autoAppend,
        operate_per_name=operatePerName,
        verbose=verbose,
        source_path=path,
        meta={'rsm': {'title': title}},
    )
