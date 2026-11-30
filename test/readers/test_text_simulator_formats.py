import pandas as pd

from simpandas import (
    SimDataFrame,
    read_auto,
    read_obsh,
    read_rsm,
    read_vol,
    write_obsh,
    write_rsm,
    write_vol,
)


def _make_rsm(path):
    path.write_text(
        '1\n'
        ' SUMMARY OF RUN SYNTHETIC\n'
        '\tDATE\tFOPR\tWBHP\n'
        '\tDAYS\tSM3/DAY\tBAR\n'
        '\t\t\tPROD1\n'
        '\t01-JAN-2020\t100\t250\n'
        '\t02-JAN-2020\t90\t240\n'
        ' SUMMARY OF RUN SYNTHETIC\n'
        '\tDATE\tFWPR\n'
        '\tDAYS\tSM3/DAY\n'
        '\t\t\n'
        '\t01-JAN-2020\t10\n'
        '\t02-JAN-2020\t12\n',
        encoding='utf-8',
    )
    return path


def _make_fixed_width_rsm(path):
    rows = [
        '1',
        ' ' + '-' * 40,
        ' SUMMARY OF RUN FIXED WIDTH',
        ' ' + '-' * 40,
    ]
    rows.append(' ' + ''.join('{:<13}'.format(value) for value in ('TIME', 'YEARS', 'WBHP')))
    rows.append(' ' + ''.join('{:<13}'.format(value) for value in ('DAYS', 'YEARS', 'PSIA')))
    rows.append(' ' + ''.join('{:<13}'.format(value) for value in ('', '', 'PROD1')))
    rows.append(' ' + ''.join('{:<13}'.format(value) for value in ('0', '0', '3000')))
    rows.append(' ' + ''.join('{:<13}'.format(value) for value in ('30', '0.1', '2900')))
    path.write_text('\n'.join(rows) + '\n', encoding='utf-8')
    return path


def _make_vol(path):
    path.write_text(
        '*METRIC\n'
        '*DAILY\n'
        '*IGNORE_MISSING\n'
        '*UPTIME_FRACTIONS\n'
        '*UUCRATES\n'
        '*DATE\t*GAS\t*THP\n'
        '*NAME\tWELL-A\n'
        '01/01/2020\t12.5\t30\n'
        '02/01/2020\t15\t31\n',
        encoding='utf-8',
    )
    return path


def _make_obsh(path):
    path.write_text(
        '#SYNTHETIC.obsh\n'
        'ECLIPSE_FIELD\n'
        'DMY\n'
        'WELL DATE OIL_PRODUCTION_CUML WATER_INJECTION_CUML\n'
        'WELL-A 01 JAN 2020 10 0\n'
        'WELL-B 01 JAN 2020 0 5\n'
        'WELL-A 02 JAN 2020 12 0\n'
        'WELL-B 02 JAN 2020 0 6\n',
        encoding='utf-8',
    )
    return path


def test_read_rsm_combines_report_sections_and_units(tmp_path):
    path = _make_rsm(tmp_path / 'case.RSM')

    sdf = read_rsm(path)

    assert sdf.index.name == 'DATE'
    assert list(sdf.columns) == ['FOPR', 'WBHP:PROD1', 'FWPR']
    assert sdf['FOPR'].tolist() == [100, 90]
    assert sdf.get_units()['WBHP:PROD1'] == 'BAR'
    assert sdf.get_units()['FWPR'] == 'SM3/DAY'


def test_read_fixed_width_rsm(tmp_path):
    sdf = read_rsm(_make_fixed_width_rsm(tmp_path / 'fixed.RSM'))

    assert sdf.index.name == 'TIME'
    assert sdf.index.tolist() == [0, 30]
    assert sdf['WBHP:PROD1'].tolist() == [3000, 2900]
    assert sdf.get_units()['WBHP:PROD1'] == 'PSIA'


def test_rsm_writer_round_trip(tmp_path):
    sdf = SimDataFrame(
        {'FOPR': [100.0, 90.0], 'WBHP:PROD1': [250.0, 240.0]},
        index=pd.date_range('2020-01-01', periods=2, name='DATE'),
        units={'FOPR': 'SM3/DAY', 'WBHP:PROD1': 'BAR'},
        index_units='datetime',
    )
    path = tmp_path / 'written.RSM'

    write_rsm(sdf, path)
    result = read_auto(path)

    assert result.index.equals(sdf.index)
    assert result['FOPR'].tolist() == [100.0, 90.0]
    assert result['WBHP:PROD1'].tolist() == [250.0, 240.0]
    assert result.get_units()['FOPR'] == 'SM3/DAY'
    assert result.get_units()['WBHP:PROD1'] == 'BAR'


def test_vol_reader_auto_dispatch_and_round_trip(tmp_path):
    source = _make_vol(tmp_path / 'case.vol')

    sdf = read_auto(source)

    assert sdf.index.name == 'DATE'
    assert sdf['GAS:WELL-A'].tolist() == [12.5, 15.0]
    assert sdf['THP:WELL-A'].tolist() == [30.0, 31.0]

    output = tmp_path / 'written.VOL'
    sdf.to_vol(output)
    result = read_vol(output)
    assert result['GAS:WELL-A'].tolist() == [12.5, 15.0]
    assert result.meta['vol']['name'] == 'WELL-A'


def test_obsh_reader_and_writer_round_trip(tmp_path):
    source = _make_obsh(tmp_path / 'case.obsh')

    sdf = read_obsh(source)

    assert list(sdf.columns) == [
        'OIL_PRODUCTION_CUML:WELL-A',
        'OIL_PRODUCTION_CUML:WELL-B',
        'WATER_INJECTION_CUML:WELL-A',
        'WATER_INJECTION_CUML:WELL-B',
    ]
    assert sdf['OIL_PRODUCTION_CUML:WELL-A'].tolist() == [10, 12]
    assert sdf['WATER_INJECTION_CUML:WELL-B'].tolist() == [5, 6]

    output = tmp_path / 'written.obsh'
    write_obsh(sdf, output)
    result = read_auto(output)
    assert result.index.equals(sdf.index)
    assert result['OIL_PRODUCTION_CUML:WELL-A'].tolist() == [10, 12]
