"""Writer for tab-delimited Eclipse volume files (.VOL)."""

import pandas as pd

__version__ = '0.94.0'
__release__ = 20261130

__all__ = ['write_vol']

_DEFAULT_DIRECTIVES = [
    '*METRIC',
    '*DAILY',
    '*IGNORE_MISSING',
    '*UPTIME_FRACTIONS',
    '*UUCRATES',
]


def _plain_frame(sdf):
    if hasattr(sdf, 'as_dataframe'):
        return sdf.as_dataframe()
    return pd.DataFrame(sdf)


def _format_value(value):
    if pd.isna(value):
        return ''
    if isinstance(value, (int, float)):
        return '{:.15g}'.format(value)
    return str(value)


def write_vol(sdf, path, name=None, unit_system=None, date_format='%d/%m/%Y'):
    """Write a date-indexed SimDataFrame to a tab-delimited ``.VOL`` file."""
    df = _plain_frame(sdf)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("VOL output requires a DatetimeIndex.")

    separator = getattr(sdf, 'name_separator', ':') or ':'
    meta = getattr(sdf, 'meta', None) or {}
    vol_meta = meta.get('vol', {}) if isinstance(meta, dict) else {}
    if name is None:
        name = vol_meta.get('name') or ''

    variables = []
    entities = set()
    for column in df.columns:
        variable, found, entity = str(column).rpartition(separator)
        variables.append(variable if found and entity else str(column))
        if found and entity:
            entities.add(entity)
    if name:
        if entities and entities != {name}:
            raise ValueError("VOL column well suffixes do not match name=.")
    if len(entities) > 1:
        raise ValueError("VOL files support one *NAME value per output file.")
    if not name and entities:
        name = next(iter(entities))
    if any(separator not in str(column) for column in df.columns) and not name:
        raise ValueError("Pass name= when writing VOL columns without a well suffix.")

    directives = list(vol_meta.get('directives') or _DEFAULT_DIRECTIVES)
    if not directives:
        directives = list(_DEFAULT_DIRECTIVES)
    if unit_system:
        directives[0] = '*' + str(unit_system).lstrip('*')

    with open(path, 'w', encoding='utf-8', newline='') as stream:
        for directive in directives:
            stream.write(str(directive).rstrip() + '\n')
        stream.write('\t'.join(['*DATE'] + ['*' + variable for variable in variables]) + '\n')
        if name:
            stream.write('*NAME\t{}\n'.format(name))
        for date, row in zip(df.index, df.itertuples(index=False, name=None)):
            values = [date.strftime(date_format)]
            values.extend(_format_value(value) for value in row)
            stream.write('\t'.join(values) + '\n')
