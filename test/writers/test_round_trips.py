# -*- coding: utf-8 -*-
"""
What is written must be recovered when reading the file back:
values, units, names and index.
"""
import os

import numpy as np
import pandas as pd
import pytest

from simpandas import SimDataFrame, read_rsm, read_schedule, write_rsm, write_schedule
from simpandas.readers.json import read_json
from simpandas.readers.summary import read_summary
from simpandas.writers.json import write_json
from simpandas.writers.summary import write_summary

DATES = pd.to_datetime(['2020-01-01', '2020-01-02', '2020-01-05'])


def dated(units='stb/day', index=None):
    index = pd.DatetimeIndex(DATES, name='DATE') if index is None else index
    return SimDataFrame({'WOPR:P1': [1., 2., 3.], 'WWPR:P1': [4., 5., 6.]}, index=index,
                        units={'WOPR:P1': units, 'WWPR:P1': units})


def units_of(obj):
    return dict(zip(obj.columns, obj._units_list()))


def by_time(units='days'):
    result = dated(index=pd.Index([1.5, 2., 10.], name='TIME'))
    result.index_units = units
    return result


class TestRSM:
    @pytest.mark.parametrize('index_units', [None, 'date'])
    def test_units_and_names(self, tmp_path, index_units):
        source = dated()
        if index_units:
            source.index_units = index_units
        write_rsm(source, tmp_path / 'a.RSM')
        result = read_rsm(tmp_path / 'a.RSM')
        assert units_of(result) == units_of(source)
        assert result.index.to_list() == source.index.to_list()
        assert result.values.tolist() == source.values.tolist()

    def test_without_units(self, tmp_path):
        source = SimDataFrame({'WOPR:P1': [1., 2.]}, index=pd.Index([0., 1.], name='TIME'))
        write_rsm(source, tmp_path / 'a.RSM')
        assert read_rsm(tmp_path / 'a.RSM').columns.to_list() == ['WOPR:P1']

    @pytest.mark.parametrize('fixed_width', [True, False])
    def test_multipliers(self, tmp_path, fixed_width):
        rows = [('TIME', 'FOPT', 'WOPT', 'COPT'), ('DAYS', 'STB', 'STB', 'STB'), ('', '*10**3', '*10**6', ''),
                ('', '', 'P1', 'P1'), ('', '', '', '7'), ('0', '0', '0', '1'), ('1', '5', '2', '3')]
        if fixed_width:
            text = '\n'.join(' ' + ''.join(f'{cell:<13}' for cell in row) for row in rows)
        else:
            text = '\n'.join('\t' + '\t'.join(row) for row in rows)
        (tmp_path / 'a.RSM').write_text(' SUMMARY OF RUN X\n' + text + '\n')
        result = read_rsm(tmp_path / 'a.RSM')
        assert result.columns.to_list() == ['FOPT', 'WOPT:P1', 'COPT:P1:7']
        assert result.values[-1].tolist() == [5000., 2e6, 3.]


class TestSummary:
    def test_short_steps(self, tmp_path):
        index = pd.date_range('2020-01-01', periods=200, freq='6h', name='DATE')
        source = SimDataFrame({'FOPR': np.arange(200.)}, index=index, units={'FOPR': 'stb/day'})
        write_summary(source, tmp_path / 'A.SMSPEC')
        assert (read_summary(str(tmp_path / 'A.SMSPEC')).index == index).all()

    def test_minutes_after_many_years(self, tmp_path):
        index = pd.DatetimeIndex(['2000-01-01', '2000-01-01 00:01:30', '2020-01-01', '2030-01-01 06:00'], name='DATE')
        source = SimDataFrame({'FOPR': np.arange(4.)}, index=index, units={'FOPR': 'stb/day'})
        write_summary(source, tmp_path / 'A.SMSPEC')
        assert (read_summary(str(tmp_path / 'A.SMSPEC')).index == index).all()

    def test_time_in_hours(self, tmp_path):
        source = by_time('HOURS')
        write_summary(source, tmp_path / 'A.SMSPEC', startdat=[1, 1, 2020])
        result = read_summary(str(tmp_path / 'A.SMSPEC'))
        assert result.index.to_list() == [pd.Timestamp('2020-01-01') + pd.Timedelta(hours=h) for h in (1.5, 2, 10)]

    def test_long_names(self, tmp_path):
        source = SimDataFrame({'WOPR:LONGWELL-01': [1.], 'WOPR:LONGWELL-02': [2.]},
                              index=pd.Index([0.], name='TIME'))
        with pytest.raises(ValueError, match='8 characters'):
            write_summary(source, tmp_path / 'A.SMSPEC')
        assert not (tmp_path / 'A.SMSPEC').exists()
        with pytest.warns(UserWarning, match='will be cut'):
            write_summary(SimDataFrame({'WOPR:LONGWELL-01': [1., 2.]}, index=pd.Index([0., 1.], name='TIME')),
                          tmp_path / 'A.SMSPEC')


@pytest.mark.parametrize('source', [dated(), by_time()], ids=['date', 'time'])
class TestIndex:
    def check(self, source, result):
        assert result.index.to_list() == source.index.to_list()
        assert result.index.name == source.index.name
        assert result.values.tolist() == source.values.tolist()
        assert units_of(result) == units_of(source)

    def test_json(self, tmp_path, source):
        write_json(source, str(tmp_path / 'a.json'))
        self.check(source, read_json(str(tmp_path / 'a.json')))
        self.check(source, read_json(write_json(source)))

    def test_hdf5(self, tmp_path, source):
        pytest.importorskip('h5py')
        from simpandas.readers.h5 import read_hdf5
        from simpandas.writers.h5 import write_hdf5
        write_hdf5(source, tmp_path / 'a.h5')
        self.check(source, read_hdf5(tmp_path / 'a.h5'))

    def test_parquet(self, tmp_path, source):
        pytest.importorskip('pyarrow')
        from simpandas.readers.parquet import read_parquet
        from simpandas.writers.parquet import write_parquet
        write_parquet(source, tmp_path / 'a.parquet')
        self.check(source, read_parquet(tmp_path / 'a.parquet'))

    def test_witsml(self, tmp_path, source):
        from simpandas.readers.witsml import read_witsml
        from simpandas.writers.witsml import write_witsml
        write_witsml(source, str(tmp_path / 'a.xml'))
        self.check(source, read_witsml(str(tmp_path / 'a.xml')))

    def test_resqml(self, tmp_path, source):
        pytest.importorskip('h5py')
        from simpandas.readers.resqml import read_resqml
        from simpandas.writers.resqml import write_resqml
        other = dated() * 9
        write_resqml(other, str(tmp_path / 'a_first.epc'))
        write_resqml(source, str(tmp_path / 'z_second.epc'))
        result = read_resqml(str(tmp_path / 'z_second.epc'))
        self.check(source, result)
        assert result.index_units == source.index_units
        os.remove(tmp_path / 'z_second.h5')
        with pytest.raises(FileNotFoundError):
            read_resqml(str(tmp_path / 'z_second.epc'))

    def test_xlsx(self, tmp_path, source):
        pytest.importorskip('xlsxwriter')
        openpyxl = pytest.importorskip('openpyxl')
        from simpandas.writers.xlsx import write_excel
        write_excel(source, str(tmp_path / 'a.xlsx'))
        rows = list(openpyxl.load_workbook(tmp_path / 'a.xlsx').worksheets[0].iter_rows(values_only=True))
        assert rows[0][0] == source.index.name
        assert rows[1] == (source.index_units, 'stb/day', 'stb/day')


def test_hdf5_does_not_damage_the_file_if_it_fails(tmp_path):
    pytest.importorskip('h5py')
    from simpandas.readers.h5 import read_hdf5
    from simpandas.writers.h5 import write_hdf5
    write_hdf5(dated(), tmp_path / 'a.h5')
    with pytest.raises(ValueError):
        write_hdf5(SimDataFrame({'A': ['text']}), tmp_path / 'a.h5')
    assert len(read_hdf5(tmp_path / 'a.h5')) == 3


class TestSchedule:
    @pytest.fixture
    def wells(self):
        return SimDataFrame({'WOPR:P1': [100., 0., 50.], 'WGPR:P1': [1e3, 0., 9e5], 'WWIR:I1': [0., 10., 20.],
                             'WBHP:P1': [100., 110., 120.], 'FOPR': [100., 0., 50.]},
                            index=pd.DatetimeIndex(DATES, name='DATE'),
                            units={'WOPR:P1': 'sm3/day', 'WGPR:P1': 'sm3/day', 'WWIR:I1': 'sm3/day',
                                   'WBHP:P1': 'barsa', 'FOPR': 'sm3/day'})

    def test_well_status(self, wells):
        status = wells.well_status().as_pandas()
        assert status['WSTATUS:P1'].to_list() == ['PRODUCER'] * 3
        assert status['WSTATUS:I1'].to_list() == ['INJECTOR'] * 3
        assert 'WSTATUS:P1' not in wells.columns

    def test_records(self, wells, tmp_path):
        write_schedule(wells, tmp_path / 'a.sch', units='METRIC')
        text = (tmp_path / 'a.sch').read_text().split('\n')
        assert [line for line in text if line.startswith(' P1')] == [
            ' P1 OPEN ORAT 100 1* 1000 2* 100 /', ' P1 STOP ORAT 0 1* 0 2* 110 /', ' P1 OPEN GRAT 50 1* 900000 2* 120 /']
        assert [line for line in text if line.startswith(' I1')] == [
            ' I1 WATER STOP RATE 0 /', ' I1 WATER OPEN RATE 10 /', ' I1 WATER OPEN RATE 20 /']
        with pytest.raises(Exception):
            write_schedule(wells, tmp_path / 'a.sch')

    @pytest.mark.parametrize('system, factor', [('METRIC', 1.), ('FIELD', 6.289814)])
    def test_round_trip(self, wells, tmp_path, system, factor):
        pytest.importorskip('schedule_reader')
        write_schedule(wells, tmp_path / 'a.sch', units=system)
        result = read_schedule(tmp_path / 'a.sch', units=system).as_pandas()
        producer = result[result['well'] == 'P1']
        assert producer['date'].to_list() == list(DATES)
        assert producer['OIL rate'].astype(float).to_list() == pytest.approx([100 * factor, 0, 50 * factor], rel=1e-5)

    def test_time_index_and_history(self, tmp_path):
        source = SimDataFrame({'WOPRH:P1': [1., 2.], 'WWIRH:I1': [3., 4.]}, index=pd.Index([24., 72.], name='TIME'),
                              units={'WOPRH:P1': 'stb/day', 'WWIRH:I1': 'stb/day'}, index_units='hours')
        write_schedule(source, tmp_path / 'a.sch', dates_first=False)
        lines = (tmp_path / 'a.sch').read_text().split('\n')
        assert lines[0] == 'WCONHIST' and 'WCONINJH' in lines
        assert [lines[i + 1] for i, line in enumerate(lines) if line == 'TSTEP'] == [' 1 /', ' 2 /']

    def test_control_mode(self, wells, tmp_path):
        write_schedule(wells, tmp_path / 'a.sch', units='METRIC', ControlMode={'P1': 'BHP'}, ShutStop='SHUT')
        text = (tmp_path / 'a.sch').read_text()
        assert ' P1 SHUT BHP' in text and ' I1 WATER OPEN RATE' in text
