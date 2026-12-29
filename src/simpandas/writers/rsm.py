"""Writer for Eclipse-style report summary files (.RSM)."""

import warnings

import pandas as pd

__version__ = '0.94.0'
__release__ = 20261130

__all__ = ['write_rsm']


def _plain_frame(sdf):
    if hasattr(sdf, 'as_dataframe'):
        return sdf.as_dataframe()
    return pd.DataFrame(sdf)


def _format_value(value):
    if pd.isna(value):
        return ''
    return str(value)


def write_rsm(sdf, path, title=None):
    """Write a tab-delimited, RSM-style report summary from a SimDataFrame."""
    df = _plain_frame(sdf)
    if isinstance(df.index, pd.DatetimeIndex):
        key_name = 'DATE'
        if (df.index != df.index.normalize()).any():
            warnings.warn("RSM files store only the day of the DATE, the time of the day will be lost.")
        index_values = df.index.strftime('%d-%b-%Y').str.upper()
    else:
        key_name = str(df.index.name or 'TIME').upper()
        if key_name == 'DATE':
            key_name = 'TIME'
        index_values = df.index

    separator = getattr(sdf, 'name_separator', ':') or ':'
    try:
        raw_units = sdf.get_units()
        units = raw_units.to_dict() if hasattr(raw_units, 'to_dict') else raw_units
        if not isinstance(units, dict):
            units = {df.columns[0]: units} if len(df.columns) == 1 else {}
    except (AttributeError, TypeError):
        units = {}

    labels = []
    entities = []
    for column in df.columns:
        variable, found, entity = str(column).rpartition(separator)
        if found and entity:
            labels.append(variable)
            entities.append(entity)
        else:
            labels.append(str(column))
            entities.append('')

    index_unit = getattr(sdf, 'index_units', None) or ''
    header = [key_name] + labels
    unit_row = [str(index_unit)] + [str(units.get(column) or '') for column in df.columns]
    entity_row = [''] + entities

    meta = getattr(sdf, 'meta', None) or {}
    rsm_meta = meta.get('rsm', {}) if isinstance(meta, dict) else {}
    if title is None:
        title = rsm_meta.get('title') or 'SUMMARY OF RUN SimPandas'
    title = str(title).strip()
    if not title.upper().startswith('SUMMARY OF RUN'):
        title = 'SUMMARY OF RUN ' + title

    with open(path, 'w', encoding='utf-8', newline='') as stream:
        stream.write('1\n')
        stream.write(' ' + '-' * 79 + '\n')
        stream.write(' ' + title + '\n')
        stream.write(' ' + '-' * 79 + '\n')
        stream.write('\t' + '\t'.join(header) + '\n')
        stream.write('\t' + '\t'.join(unit_row) + '\n')
        stream.write('\t' + '\t'.join(entity_row) + '\n\n')
        for index_value, row in zip(index_values, df.itertuples(index=False, name=None)):
            values = [_format_value(index_value)]
            values.extend(_format_value(value) for value in row)
            stream.write('\t' + '\t'.join(values) + '\n')
