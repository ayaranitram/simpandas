# -*- coding: utf-8 -*-
"""
Created on Sun Oct 11 11:14:32 2020

@author: Martín Carlos Araya <martinaraya@gmail.com>
"""

__version__ = '0.92.5'
__release__ = 20260901
__all__ = ['SimDataFrame']

import logging
from warnings import warn
from os.path import commonprefix
from pandas import Series, DataFrame, Index, MultiIndex, DatetimeIndex, Timestamp, to_datetime, concat as _pd_concat
import fnmatch
from numbers import Number as _Number
from numpy import ndarray, datetime64, integer, bool_, asarray, broadcast_to
import datetime as dt
import matplotlib.pyplot as plt
from packaging.version import Version
from pandas import __version__ as _pandas_version

from .common.lazy_unyts import convertible as _convertible, convert_for_SimPandas as _converter, unitless_names as _unitless_names, number, Unit, units, is_Unit

from .basics import SimBasics
from .common.slope import slope as _slope
from .common.stringformat import multisplit as _multisplit, is_date as _is_date, date as _date
from .indexer import _SimLocIndexer, _iSimLocIndexer
from .index import SimIndex
from .series import SimSeries
from .common.helpers import clean_axis as _clean_axis, hashable
from .common.units import ColumnUnits
from .common.unit_operations import compatible as _compatible, is_ratio as _is_ratio, is_unitless as _is_unitless, \
    power_units as _power_units, set_method_units as _set_method_units, unit_value as _unit_value, ratio_units as _ratio_units, \
    is_percent as _is_percent, by_hundred as _by_hundred, one_column as _one_column, \
    other_quantity as _other_quantity

# DataFrame methods, and the operator that gives the same result with the operands in the other order
_METHODS = {'+': 'add', '-': 'sub', '*': 'mul', '/': 'truediv', '//': 'floordiv', '%': 'mod', '**': 'pow', '^': 'pow',
            '==': 'eq', '!=': 'ne', '>=': 'ge', '<=': 'le', '>': 'gt', '<': 'lt'}
_SWAPPED = {'+': '+', '==': '==', '!=': '!=', '>=': '<=', '<=': '>=', '>': '<', '<': '>'}

logging.basicConfig(level=logging.INFO)


def _series_to_frame(a_SimSeries, params_=None):
    """
    when a row is extracted from a DataFrame, Pandas returns a Series in wich
    the columns of the DataFrame are converted to the indexes of the Series and
    the extracted index from the DataFrame is set as the Name of the Series.

    This function returns the proper DataFrame view of such Series.

    Works with SimSeries as well as with Pandas standard Series
    """
    if isinstance(a_SimSeries, DataFrame):
        if params_ is None:
            return a_SimSeries
        else:
            return SimDataFrame(a_SimSeries, **params_)
    if type(a_SimSeries) is Series and params_ is not None:
        a_SimSeries = SimSeries(a_SimSeries)
    if type(a_SimSeries) is SimSeries:
        if params_ is None:
            params_ = a_SimSeries.params_
        try:
            return SimDataFrame(data=dict(zip(list(a_SimSeries.index),
                                              a_SimSeries.to_list())),
                                index=[a_SimSeries.name],
                                **params_)
        except Exception:
            return a_SimSeries
    if type(a_SimSeries) is Series:
        try:
            return DataFrame(data=dict(zip(list(a_SimSeries.index),
                                           a_SimSeries.to_list()
                                           )
                                       ),
                             index=a_SimSeries.columns)
        except Exception:
            return a_SimSeries


def _method_name(name, args):
    """Return the name of the method applied by a proxy, also if it is requested as ``.agg('name')``."""
    if name in ('agg', 'aggregate', 'transform') and len(args) > 0 and type(args[0]) is str:
        return args[0]
    return name


class _SimWindowProxy:
    """Proxy pandas window objects and wrap aggregated results back to Sim types."""

    def __init__(self, window_obj, parent):
        self._window_obj = window_obj
        self._parent = parent

    def _wrap_result(self, result, method=None):
        return _set_method_units(self._wrap(result), method)

    def _wrap(self, result):
        if isinstance(result, DataFrame):
            wrapped = SimDataFrame(result, **self._parent.params_)
            try:
                parent_units = self._parent.get_units()
                if isinstance(parent_units, (dict, ColumnUnits)):
                    wrapped.set_units({c: parent_units.get(c, None) for c in wrapped.columns})
            except Exception:
                pass
            return wrapped
        if isinstance(result, Series):
            params = self._parent.params_.copy()
            try:
                unit_str = self._parent.get_units_string(result.name)
                if isinstance(unit_str, str) and unit_str != 'unitless':
                    params['units'] = unit_str
                else:
                    params['units'] = None
            except Exception:
                params['units'] = None
            if 'name' in params:
                del params['name']
            return SimSeries(result, **params)
        return result

    def __getattr__(self, name):
        target = getattr(self._window_obj, name)
        if callable(target):
            def _wrapped(*args, **kwargs):
                return self._wrap_result(target(*args, **kwargs), _method_name(name, args))
            return _wrapped
        return target


class _SimGroupBy:
    """Proxy for pandas GroupBy that wraps aggregated results back into Sim types."""

    def __init__(self, groupby_obj, parent):
        self._groupby_obj = groupby_obj
        self._parent = parent

    def _wrap_result(self, result, method=None):
        return _set_method_units(self._wrap(result), method)

    def _wrap(self, result):
        if isinstance(result, DataFrame):
            wrapped = SimDataFrame(result, **self._parent.params_)
            try:
                parent_units = self._parent.get_units()
                if isinstance(parent_units, (dict, ColumnUnits)):
                    wrapped.set_units({c: parent_units.get(c, None)
                                       for c in wrapped.columns if c in parent_units})
            except Exception:
                pass
            return wrapped
        if isinstance(result, Series):
            params = self._parent.params_.copy()
            try:
                unit_str = self._parent.get_units_string(result.name)
                if isinstance(unit_str, str) and unit_str != 'unitless':
                    params['units'] = unit_str
                else:
                    params['units'] = None
            except Exception:
                params['units'] = None
            if 'name' in params:
                del params['name']
            return SimSeries(result, **params)
        return result

    # Explicitly wrap common aggregation methods
    def sum(self, *args, **kwargs):
        return self._wrap_result(self._groupby_obj.sum(*args, **kwargs))

    def mean(self, *args, **kwargs):
        return self._wrap_result(self._groupby_obj.mean(*args, **kwargs))

    def median(self, *args, **kwargs):
        return self._wrap_result(self._groupby_obj.median(*args, **kwargs))

    def std(self, *args, **kwargs):
        return self._wrap_result(self._groupby_obj.std(*args, **kwargs))

    def var(self, *args, **kwargs):
        return self._wrap_result(self._groupby_obj.var(*args, **kwargs), 'var')

    def min(self, *args, **kwargs):
        return self._wrap_result(self._groupby_obj.min(*args, **kwargs))

    def max(self, *args, **kwargs):
        return self._wrap_result(self._groupby_obj.max(*args, **kwargs))

    def count(self, *args, **kwargs):
        return self._wrap_result(self._groupby_obj.count(*args, **kwargs), 'count')

    def first(self, *args, **kwargs):
        return self._wrap_result(self._groupby_obj.first(*args, **kwargs))

    def last(self, *args, **kwargs):
        return self._wrap_result(self._groupby_obj.last(*args, **kwargs))

    def agg(self, *args, **kwargs):
        return self._wrap_result(self._groupby_obj.agg(*args, **kwargs), _method_name('agg', args))

    aggregate = agg

    def apply(self, *args, **kwargs):
        if Version(_pandas_version) >= Version('2.2.0'):
            kwargs.setdefault('include_groups', False)
        return self._wrap_result(self._groupby_obj.apply(*args, **kwargs))

    def transform(self, *args, **kwargs):
        return self._wrap_result(self._groupby_obj.transform(*args, **kwargs))

    def filter(self, *args, **kwargs):
        return self._wrap_result(self._groupby_obj.filter(*args, **kwargs))

    def __iter__(self):
        for key, group in self._groupby_obj:
            yield key, self._wrap_result(group)

    def __len__(self):
        return len(self._groupby_obj)

    def __getitem__(self, key):
        return _SimGroupBy(self._groupby_obj[key], self._parent)

    def __getattr__(self, name):
        target = getattr(self._groupby_obj, name)
        if callable(target):
            def _wrapped(*args, **kwargs):
                return self._wrap_result(target(*args, **kwargs), _method_name(name, args))
            return _wrapped
        return target


class _SimResampleProxy:
    """Proxy pandas Resample objects and wrap results back to Sim types."""

    def __init__(self, resample_obj, parent):
        self._resample_obj = resample_obj
        self._parent = parent

    def _wrap_result(self, result, method=None):
        return _set_method_units(self._wrap(result), method)

    def _wrap(self, result):
        if isinstance(result, DataFrame):
            wrapped = SimDataFrame(result, **self._parent.params_)
            try:
                parent_units = self._parent.get_units()
                if isinstance(parent_units, (dict, ColumnUnits)):
                    wrapped.set_units({c: parent_units.get(c, None)
                                       for c in wrapped.columns if c in parent_units})
            except Exception:
                pass
            return wrapped
        if isinstance(result, Series):
            params = self._parent.params_.copy()
            # Restore the series name if pandas dropped it during resample
            effective_name = result.name if result.name is not None else params.get('name')
            try:
                unit_str = self._parent.get_units_string(effective_name)
                if isinstance(unit_str, str) and unit_str != 'unitless':
                    params['units'] = unit_str
                else:
                    params['units'] = None
            except Exception:
                params['units'] = None
            if 'name' in params:
                del params['name']
            if result.name is None and effective_name is not None:
                result = result.rename(effective_name)
            return SimSeries(result, **params)
        return result

    def __getattr__(self, name):
        target = getattr(self._resample_obj, name)
        if callable(target):
            def _wrapped(*args, **kwargs):
                return self._wrap_result(target(*args, **kwargs), _method_name(name, args))
            return _wrapped
        return target

    def __iter__(self):
        for key, group in self._resample_obj:
            yield key, self._wrap_result(group)


class SimDataFrame(SimBasics, DataFrame):
    """
    A SimDataFrame object is a pandas.DataFrame with units associated with each column.
    
    In addition to the standard DataFrame constructor arguments, SimDataFrame also 
    accepts the following keyword arguments for unit tracking and configuration:

    Parameters
    ----------
    data : array-like, Iterable, dict, or DataFrame, optional
        Data to initialize DataFrame with.
    index : Index or array-like, optional
        Index to use for resulting DataFrame.
    columns : Index or array-like, optional
        Column labels to use for resulting DataFrame.
    dtype : str, numpy.dtype, or ExtensionDtype, optional
        Data type to force.
    copy : bool, default False
        Copy data from inputs.
    units : str, dict, or ColumnUnits, optional
        Units for columns. Can be a single string (applied to all columns), 
        or a dict mapping column names to unit strings. Only units accepted 
        by the UnitConverter will be considered for arithmetic operations.
    verbose : bool, default False
        Enable verbose logging for operations.
    index_units : str, optional
        Units for the index.
    name_separator : str, default ':'
        Character used to separate name components in column names.
    intersection_character : str, default '&'
        Character used for intersection operations in column names.
    auto_append : bool, default False
        Automatically append units to column names.
    operate_per_name : bool, default False
        Perform operations per name component.
    transposed_ : bool, default False
        Whether the DataFrame is transposed.
    meta : dict, optional
        Additional metadata.
    source_path : str, optional
        Path to the source file.
    return_singles : bool, optional
        Whether to return single values instead of Series.

    See Also
    --------
    SimSeries : One-dimensional unit-aware Series.
    pandas.DataFrame : Base pandas DataFrame class.

    Examples
    --------
    >>> import simpandas as sp
    >>> df = sp.SimDataFrame({'A': [1, 2], 'B': [3, 4]}, units={'A': 'm', 'B': 'kg'})
    >>> df.get_units()
    {'A': 'm', 'B': 'kg'}
    """
    _metadata = ['units',
                 'verbose',
                 'index_units_',
                 'name_separator',
                 'intersection_character',
                 'spdLocator',
                 'spdiLocator',
                 'name',
                 'meta',
                 'source_path',
                 '_auto_append_',
                 '_operate_per_name_',
                 '_transposed_',
                 '_reverse_',
                 '_return_singles_']

    def __init__(self,
                 data=None,
                 index=None,
                 columns=None,
                 units=None,
                 dtype=None,
                 name=None,
                 copy=None,
                 verbose=False,
                 index_name=None,
                 index_units=None,
                 name_separator=None,
                 intersection_character=None,
                 auto_append=False,
                 operate_per_name=False,
                 transposed_=False,
                 meta=None,
                 source_path=None,
                 return_singles=None,
                 *args, **kwargs):

        # Initialize attributes needed by units property FIRST using object.__setattr__ to bypass pandas
        object.__setattr__(self, '_units_', [])  # Will be resized after DataFrame init
        object.__setattr__(self, 'verbose', bool(verbose))
        object.__setattr__(self, 'index_units_', None)
        object.__setattr__(self, 'name_separator', None)
        object.__setattr__(self, 'intersection_character', intersection_character if type(intersection_character) is str else '&')
        object.__setattr__(self, 'spdLocator', _SimLocIndexer("loc", self))
        object.__setattr__(self, 'spdiLocator', _iSimLocIndexer("iloc", self))
        object.__setattr__(self, 'name', name)
        object.__setattr__(self, 'meta', meta)
        object.__setattr__(self, 'source_path', source_path)
        object.__setattr__(self, '_auto_append_', bool(auto_append))
        object.__setattr__(self, '_operate_per_name_', bool(operate_per_name))
        object.__setattr__(self, '_transposed_', bool(transposed_))
        object.__setattr__(self, '_reverse_', kwargs['reverse'] if 'reverse' in kwargs else False)
        object.__setattr__(self, '_return_singles_', False if return_singles is None else bool(return_singles))

        # get units from data if it is SimDataFrame or SimSeries
        if units is None or (isinstance(units, (list, dict, ColumnUnits)) and len(units) == 0):
            if hasattr(data, 'get_units'):
                units = data.get_units()
        elif type(units) is str:
            units = units.strip()

        # get name_separator
        if name_separator is None and hasattr(data, 'name_separator'):
            name_separator = data.name_separator
        elif name_separator is not None and type(name_separator) is str and len(name_separator.strip()) > 0:
            pass
        elif name_separator is False:
            name_separator = ''
        else:
            name_separator = ':'
        self.name_separator = name_separator

        # define default dtype
        if data is None and dtype is None:
            dtype = object

        # catch index name as index argument
        if type(index) is str:
            set_index_, index = index, None
            if index_name is None:
                index_name = set_index_
        else:
            set_index_ = False

        # catch index units if index is instance of SimIndex
        if index_units is None and hasattr(index, 'units'):
            idx_units = index.units
            # If units is a dict, extract the value for the index name (or single value)
            if isinstance(idx_units, dict) and len(idx_units) == 1:
                index_units = list(idx_units.values())[0]
            elif isinstance(idx_units, dict) and index_name is not None and index_name in idx_units:
                index_units = idx_units[index_name]
            elif isinstance(idx_units, str):
                index_units = idx_units
            # else: leave index_units = None (dict with multiple values not handled as a string)

        # initialize DataFrame
        if isinstance(data, SimBasics):
            pd_data = data.to_pandas()
        else:
            pd_data = data
        super().__init__(data=pd_data, index=index, columns=columns, dtype=dtype, copy=copy)

        # Initialize _units_ list to match number of columns
        object.__setattr__(self, '_units_', [None] * len(self.columns))

        # set catched index (if catched)
        if bool(set_index_) and set_index_ in self.columns:
            super().set_index(set_index_, inplace=True)

        # override index.name with index_name
        if index_name is not None:
            # Note: index units are handled separately via index_units_
            self.index.name = index_name

        # set units
        self.set_units(units)

        # get index_units
        if index_units is None:
            if self.index.name is not None:
                # Get index units from proper storage (works with both dict and list formats)
                if isinstance(self.units, (dict, ColumnUnits)) and self.index.name in self.units:
                    self.index_units_ = self.units[self.index.name]
                elif self.index.name in list(self.columns):
                    idx = list(self.columns).index(self.index.name)
                    self.index_units_ = self._units_[idx] if idx < len(self._units_) else None
            if self.index_units_ is None and hasattr(data, 'index_units'):
                self.index_units_ = data.index_units.copy() if type(data.index_units) is dict else data.index_units
        else:  # override index.units with index_units
            self.index_units = index_units

        # change Index to SimIndex (skip if already a SimIndex to avoid unnecessary object creation)
        if not isinstance(self.index, SimIndex):
            self.index = SimIndex(self.index, units=self.index_units_)

    @property
    def _class(self):
        return SimDataFrame

    @property
    def _constructor(self):
        return SimDataFrame

    @property
    def _constructor_sliced(self):
        return SimSeries

    def rolling(self, *args, **kwargs):
        """Return a rolling window proxy that preserves SimPandas metadata on outputs."""
        return _SimWindowProxy(super().rolling(*args, **kwargs), self)

    def expanding(self, *args, **kwargs):
        """Return an expanding window proxy that preserves SimPandas metadata on outputs."""
        return _SimWindowProxy(super().expanding(*args, **kwargs), self)

    def ewm(self, *args, **kwargs):
        """Return an EWM window proxy that preserves SimPandas metadata on outputs."""
        return _SimWindowProxy(super().ewm(*args, **kwargs), self)

    def groupby(self, *args, **kwargs):
        """Return a GroupBy proxy that preserves SimPandas metadata on outputs."""
        return _SimGroupBy(super().groupby(*args, **kwargs), self)

    def resample(self, *args, **kwargs):
        """Return a Resample proxy that preserves SimPandas metadata on outputs."""
        return _SimResampleProxy(super().resample(*args, **kwargs), self)

    def join(self, other, on=None, how='left', lsuffix='', rsuffix='', sort=False, validate=None):
        """Join columns with other DataFrame, preserving units."""
        from .common.merger import joined_units
        others = list(other) if isinstance(other, (list, tuple)) else [other]
        if self.index_units is not None and on is None:
            others = [each.index_to(self.index_units) if isinstance(each, SimBasics) and each.index_units is not None
                      and each.index_units != self.index_units and _convertible(each.index_units, self.index_units)
                      else each for each in others]
        plain = [each.as_pandas() if hasattr(each, 'as_pandas') else each for each in others]
        result = self.as_dataframe().join(plain if isinstance(other, (list, tuple)) else plain[0],
                                          on=on, how=how, lsuffix=lsuffix, rsuffix=rsuffix,
                                          sort=sort, validate=validate)
        params_ = self.params_
        params_['units'] = joined_units(result.columns, [self] + others, [lsuffix] + [rsuffix] * len(others))
        return SimDataFrame(data=result, **params_)

    def stack(self, *args, **kwargs):
        """Stack prescribed level(s) of columns into index, preserving units."""
        return self._rewrap(self.as_dataframe().stack(*args, **kwargs))

    def unstack(self, *args, **kwargs):
        """Pivot a level of the index labels, preserving units."""
        return self._rewrap(self.as_dataframe().unstack(*args, **kwargs))

    def pivot_table(self, *args, **kwargs):
        """Create a spreadsheet-style pivot table, preserving units."""
        import pandas as pd
        return self._rewrap(pd.pivot_table(self.as_dataframe(), *args, **kwargs))

    def pivot(self, *args, **kwargs):
        """Return reshaped DataFrame organized by index/column values, preserving units."""
        return self._rewrap(self.as_dataframe().pivot(*args, **kwargs))

    def merge(self, right, *args, **kwargs):
        """Merge with another DataFrame, preserving units."""
        from .common.merger import merge as _merge
        return _merge(self, right, *args, **kwargs)

    def query(self, expr, *args, **kwargs):
        """Query the columns with a boolean expression, preserving units."""
        return self._rewrap(self.as_dataframe().query(expr, *args, **kwargs))

    def eval(self, expr, *args, **kwargs):
        """Evaluate a string describing operations on DataFrame columns, preserving units."""
        return self._rewrap(self.as_dataframe().eval(expr, *args, **kwargs), axis=1)

    def iterrows(self):
        """Iterate over DataFrame rows as (index, SimSeries) pairs."""
        for idx, row in self.as_dataframe().iterrows():
            params = self.params_.copy()
            if 'name' in params:
                del params['name']
            yield idx, SimSeries(row, **params)

    def itertuples(self, index=True, name='Pandas'):
        """Iterate over DataFrame rows as namedtuples."""
        yield from self.as_dataframe().itertuples(index=index, name=name)

    def to_pandas(self):
        return self.to_dataframe()

    def as_pandas(self):
        return self.as_dataframe()

    def to_series(self):
        return self.to_simseries().to_series()

    def as_series(self):
        return self.as_simseries().as_series()

    def to_simseries(self):
        if len(self.columns) == 1:
            return self[self.columns[0]]
        if len(self) <= 1:
            params = self.params_
            params['return_singles'] = True
            return SimSeries(
                data=Series(
                    self.to_pandas().iloc[0].to_list(),
                    name=self.index[0],
                    index=self.columns.to_list()),
                **params)
        raise TypeError('Not possible to converto to SimSeries')

    def as_simseries(self):
        return self.to_simseries()

    def to_dataframe(self):
        return DataFrame(self.copy())

    def as_dataframe(self):
        return DataFrame(self)

    def to_simdataframe(self):
        return self

    def as_simdataframe(self):
        return self

    def __call__(self, key=None):
        # Guard against pandas' apply_if_callable: when mask/where/assign
        # pass a SimDataFrame condition, pandas calls cond(self) because
        # callable(simdataframe) is True.  Return self so pandas treats
        # this SimDataFrame as a non-callable value.
        import pandas as pd
        if isinstance(key, (pd.Series, pd.DataFrame)):
            return self
        if key is None:
            key = self.columns
        result = self.__getitem__(key)
        if isinstance(result, SimSeries):
            result = result.__call__()
        return result

    def _column_key_matches(self, key):
        """Return True if ``key`` should be interpreted as a column selector.

        Exact column names are accepted as-is. For string keys with
        ``name_separator``-based column naming, semantic matches like
        ``'WOPR'`` -> ``['WOPR:WELL-1', 'WOPR:WELL-2']`` also count as
        column access.
        """
        if not isinstance(key, str):
            return False
        if key in self.columns:
            return True
        return bool(self.find_keys(key))

    def __getitem__(self, key):
        # if key is boolean filter, return the filtered SimDataFrame
        if isinstance(key, Series) or type(key) is ndarray:
            if str(key.dtype) == 'bool':
                return SimDataFrame(data=self._get_by_filter(key), **self.params_)

        # if key is a flag for each item, keep only the items selected
        if isinstance(key, DataFrame):
            return self._rewrap(self.as_pandas()[key.as_pandas() if isinstance(key, SimDataFrame) else key])

        # if key is Index or MultiIndex return selected rows or columns
        if isinstance(key, Index):
            key_cols = True
            for each in key:
                if each not in self.columns:
                    key_cols = False
                    break
            if key_cols:
                return SimDataFrame(data=self._get_by_column(key), **self.params_)
            else:
                result, by_index = self._get_by_index(key)
                if by_index:
                    result = _series_to_frame(result, self.params_)
                else:
                    result = SimDataFrame(data=result, **self.params_)
                return result

        # here below we try to guess what the user is requesting
        by_index = False
        index_filter = None
        indexes = None
        result = None  # initialize variable

        # convert tuple argument to list
        if type(key) is tuple:
            key = list(key)

        # if key is a string, decide whether it resolves to a column selector
        # (exact match or name-pattern match) before falling back to index/filter
        # semantics. This prevents ambiguous date-like row labels from being
        # mistaken for columns, while still supporting the project's
        # magic-string column naming conventions.
        if type(key) is str:
            if self._column_key_matches(key):
                if key not in self.columns:
                    key = list(self.find_keys(key))
            elif key in [self.index.name, self.index_name]:  # key is the name of the index
                return SimSeries(data=self.index.values,
                                 name=self.index.name,
                                 units=self.index.units if type(self.index) is SimIndex else self.index_units)
            else:  # key is not a column name
                try:  # to evaluate as a filter
                    result = self._get_by_criteria(key)
                except Exception:
                    try:  # to evaluate as an index value
                        result, by_index = self._get_by_index(key)
                    except Exception:
                        raise KeyError(
                            'The requested key is not a valid column name, pattern, index or filter criteria:\n   ' + key)

        # key is a list, have to check every item in the list
        elif type(key) is list:
            key_list, key, filters, indexes = key, [], [], []
            for each in key_list:
                # the key is a column name
                if type(each) is slice:
                    _temp_result, _temp_by_index  = self._get_by_index(each)
                    if _temp_by_index:
                        indexes += list(_temp_result.index)
                    else:
                        key += list(_temp_result.columns)
                elif each in self.columns:
                    key += [each]
                # if key is a string but not a column name, check if it is an item, attribute, pattern, filter or index
                elif type(each) is str:
                    if bool(self.find_keys(each)):  # catch the column names this key represent
                        key += list(self.find_keys(each))
                    else:  # key is not a column name, might be a filter or index
                        try:  # to evaluate as a filter
                            _ = self.filter(each, return_filter=True)
                            filters += [each]
                        except Exception:
                            try:  # to evaluate as an index value
                                _temp_result, _temp_by_index  = self._get_by_index(each)
                                if _temp_by_index:
                                    if isinstance(_temp_result, DataFrame):
                                        indexes += list(_temp_result.index)
                                    elif isinstance(self, DataFrame):
                                        indexes += [_temp_result.name]
                                    else:
                                        indexes += list(_temp_result.index)
                                else:
                                    key += list(_temp_result.columns)
                            except Exception:
                                # discard this item
                                logging.error('The parameter ' + str(each) + ' is not valid.')

                # must be an index, not a column name o relative, not a filter, not in the index
                else:
                    indexes += [each]

            # get the filter array, if filter criteria was provided
            if bool(filters):
                try:
                    index_filter = self.filter(filters, return_filter=True)
                except Exception:
                    warn('filter conditions are not valid:\n   ' + ' and '.join(filters))
                if index_filter is not None and not index_filter.any():
                    warn('filter conditions removed every row :\n   ' + ' and '.join(filters))

        # in case already got results, postprocess it
        # if type(key) is list and len(key) == 1:
        #     key = key[0]
        if result is not None:
            params_ = self.params_
            if by_index:
                result = _series_to_frame(result, params_)
            else:
                result = SimDataFrame(data=result, **params_)
        elif bool(key) or key in [0]:
            # attempt to get the desired keys, first as column names, then as indexes
            try:
                result = self._get_by_column(key)
            except Exception:
                try:
                    result, by_index = self._get_by_index(key)
                except Exception:
                    if key is None:
                        raise KeyError("None is not a valid column name, pattern, index or filter criteria.")
                    else:
                        raise KeyError(str(key) + ' is not a valid column name, pattern, index or filter criteria.')
        else:
            if key is None:
                raise KeyError("None is not a valid column name, pattern, index or filter criteria.")
            else:
                raise KeyError(str(key) + ' is not a valid column name, pattern, index or filter criteria.')

        # convert returned object to SimDataFrame or SimSeries accordingly
        if type(result) is DataFrame:
            params = self.params_
            # When units are stored as a positional list (duplicate column names),
            # the full list length won't match a column-subset result.  Extract
            # only the units that correspond to the columns actually present in
            # 'result', using a greedy left-to-right match so duplicates are
            # handled correctly.
            if isinstance(params.get('units'), list):
                src_cols = list(self.columns)
                available = list(range(len(src_cols)))
                subset_units = []
                units_list = params['units']
                for col in result.columns:
                    for pos in available:
                        if src_cols[pos] == col:
                            subset_units.append(
                                units_list[pos] if pos < len(units_list) else None)
                            available.remove(pos)
                            break
                    else:
                        subset_units.append(None)
                params['units'] = subset_units
            result = SimDataFrame(data=result, **params)
        elif type(result) is Series:
            if len(self.get_units()) > 0:
                if result.name is None or result.name not in self.get_units():
                    # this Series is one index for multiple columns
                    try:
                        result_units = self.get_units(result.index)
                    except Exception:
                        result_units = {result.name: 'unitless'}
                else:
                    result_units = self.get_units_string(result.name)
            else:
                result_units = {result.name: 'unitless'}
            params_ = self.params_
            params_['units'] = result_units
            if 'name' in params_:
                del params_['name']
            result = SimSeries(data=result, **params_)

        # apply filter array if applicable
        if index_filter is not None:
            result = result.iloc[index_filter if type(index_filter) is ndarray else index_filter.to_numpy()]

        # apply indexes and slices
        if bool(indexes):
            if type(result) is SimDataFrame:
                i_result, by_index = result._get_by_index(indexes)
            else:
                i_result, by_index = result[indexes], False
            if by_index and isinstance(i_result, (Series, SimSeries)):
                i_result = _series_to_frame(i_result, self.params_)
            try:
                result = i_result.sort_index()
            except Exception:
                result = i_result

        # if is a single row return it as a DataFrame instead of a Series
        if by_index and isinstance(result, (Series, SimSeries)):
            result = _series_to_frame(result)

        if self._return_singles_ and isinstance(result, Series) and len(result) == 1:
            if type(result.iloc[0]) in number:
                result = units(result.iloc[0], result.get_units_string(),
                               name={'index': result.index[0], 'name': result.name})
            else:
                result = result.iloc[0]
        elif self._return_singles_ and isinstance(result, DataFrame) and len(result) == 1 and len(result.columns) == 1:
            if type(result.iloc[0, 0]) in number:
                result = units(result.iloc[0, 0], self.get_units_string(list(result.columns)[0]),
                               name={'index': result.index[0], 'name': result.columns[0]})
            else:
                result = result.iloc[0, 0]
        elif type(result) is DataFrame:
            result = SimDataFrame(result, **self.params_)
        elif type(result) is Series:
            result = SimSeries(result, **self.params_)
        return result

    def __repr__(self):
        """
        Return a string representation for a particular DataFrame, with Units.
        """
        return self._DataFrame_with_MultiIndex().__repr__()

    def __setitem__(self, key, value, units=None):
        u_dict = {}
        if type(key) is str:
            key = key.strip()
        if type(value) is tuple and units is None and len(value) == 2 and type(value[1]) in [str, dict]:  # and type(value[0]) in [SimSeries, Series, list, tuple, ndarray,float,int,str]
            value, units = value[0], value[1]
        if isinstance(key, (list, slice, ndarray, Index, Series, DataFrame)):
            self._set_several(key, value, units)
            return None
        if type(value) is SimDataFrame and len(value.index) == 1 and type(key) is not slice and (
                (key in self.index or to_datetime(key) in self.index) and (
                key not in self.columns and to_datetime(key) not in self.columns)):
            self.loc[key] = value
            return None
        if units is None:
            if type(value) is SimSeries:
                if type(value.units) is str:
                    u_dict = {key: value.units}
                elif type(value.units) is dict:
                    u_dict = value.units
                else:
                    u_dict = {key: 'unitless'}
                if self.index_units is None and value.index_units is not None:
                    self.index_units = value.index_units
            elif isinstance(value, SimDataFrame):
                if len(value.columns) == 1:
                    # Get unit for first column using helper method
                    units_dict = value._units_as_dict()
                    u_dict = {key: units_dict.get(value.columns[0], 'unitless')}
                else:
                    u_dict = value.units.copy() if type(value.units) is dict else {key: value.units}
                    if value.index.name not in value.columns and value.index.name in u_dict:
                        del u_dict[value.index.name]
                    if key not in u_dict and len(set(u_dict.values())) == 1:
                        u_dict[key] = list(set(u_dict.values()))[0]
                    if self.index_units is None and value.index_units is not None:
                        self.index_units = value.index_units
                    elif self.index_units is not None and value.index_units is not None and self.index_units != value.index_units:
                        if _convertible(value.index_units, self.index_units):
                            try:
                                value.index = _converter(value.index, value.index_units, self.index_units,
                                                         print_conversion_path=self.verbose)
                            except Exception:
                                warn(
                                    "WARNING: failed to convert the provided index to the units of this SimDataFrame index.")
                        else:
                            warn(
                                "WARNING: not able to convert the provided index to the units of this SimDataFrame index.")

            else:
                u_dict = {key: 'unitless'}
        elif type(units) is str:
            u_dict = {key: units.strip()}
        elif type(units) is dict:
            u_dict = units
        else:
            raise NotImplementedError

        if isinstance(value, SimDataFrame):
            if len(value.columns) == 1:
                value = value.to_simseries()
            elif len(value.columns) > 2:
                for col in value.columns:
                    self.__setitem__(col, value[col])
                return None

        before = len(self.columns)
        super().__setitem__(key, value)
        after = len(self.columns)

        if after == before:
            incoming_unit = u_dict.get(key)
            if incoming_unit is not None and incoming_unit != 'unitless':
                # The incoming value explicitly carries a unit — use it.
                self.new_units(key, incoming_unit)
            elif key in self.columns:
                # The incoming value has no explicit unit (plain Series, array,
                # list, etc.) or was tagged 'unitless'. Preserve the column's
                # existing unit rather than overwriting it — this is the common
                # case when users do sdf["col"] = sdf["col"].mask(...) or
                # assign a numpy array back to the same column.
                existing_unit = self.get_units(key)
                if existing_unit is None:
                    existing_unit = incoming_unit if incoming_unit is not None else 'unitless'
                self.new_units(key, existing_unit)
            else:
                self.new_units(key, incoming_unit if incoming_unit is not None else 'unitless')
        elif after > before:
            new_cols = set(self.columns[before: after])
            for c in range(before, after):
                if self.columns[c] in new_cols and self.columns[c] in u_dict:
                    self.new_units(self.columns[c], u_dict[self.columns[c]])
                else:
                    self.new_units(self.columns[c], 'unitless')

    def _set_several(self, key, value, units_=None):
        """
        ** helper function to __setitem__ method **

        assign to a list of columns, a slice of rows or to the items selected
        by a boolean mask. The columns that already exist keep their units.
        """
        columns = [key] if type(key) is str else list(key) if not isinstance(key, (slice, DataFrame)) else []
        if isinstance(key, ndarray) and key.ndim == 2:
            key, columns = DataFrame(key, index=self.index, columns=self.columns), []
        rows = isinstance(key, (slice, DataFrame)) or (
            len(columns) > 0 and all(isinstance(each, (bool, bool_)) for each in columns))
        if rows and (is_Unit(value) or isinstance(value, (SimSeries, SimDataFrame))):
            # the assigned values must be in the units of each column
            data = self.as_pandas().copy()
            if isinstance(key, DataFrame):
                key = key.as_pandas() if isinstance(key, SimDataFrame) else key
                if not key.columns.equals(data.columns):
                    key = key.reindex(columns=data.columns, fill_value=False)
                if not key.index.equals(data.index):
                    key = key.reindex(index=data.index, fill_value=False)
            for i, unit in enumerate(self._units_list()):
                if isinstance(key, DataFrame) and not key.iloc[:, i].any():
                    continue  # nothing to assign in this column
                new = value
                if isinstance(value, SimDataFrame):
                    if data.columns[i] not in value.columns:
                        continue
                    new = value[data.columns[i]]
                if not _is_unitless(unit) and not _is_unitless(new.units):
                    if not _compatible(new.units, unit):
                        raise ValueError(f"not possible to convert {new.units} to {unit}, the units of the column "
                                         f"'{data.columns[i]}'")
                    new = new.to(unit)
                if isinstance(new, SimSeries):
                    new = new.as_pandas()
                else:
                    new = new.value if _is_unitless(unit) else _unit_value(new, new.units)
                column = data.iloc[:, i].copy()
                column[key.iloc[:, i] if isinstance(key, DataFrame) else key] = new
                data.isetitem(i, column)
            for i in range(len(data.columns)):
                super().isetitem(i, data.iloc[:, i])
        else:
            super().__setitem__(key, value)
        self._sync_units()
        if units_ is not None and not rows:
            self.set_units(units_ if type(units_) is dict else {col: units_ for col in columns})

    def _arithmethic_operation(self, other, operation: str=None, level=None, fill_value=None, axis=None,
                               intersection_character=None):
        params_ = self.params_
        params_['reverse'] = False  # the flag belongs to this operation, not to its result
        _comparisons = ['==', '!=', '>=', '<=', '>', '<']
        valid_operations = {
            # operator, Series.method, proposed fill_value
            '+': [DataFrame.add, 'Addition', 0],
            '-': [DataFrame.sub, 'Subtraction', 0],
            '*': [DataFrame.mul, 'Product', 1],
            '/': [DataFrame.truediv, 'Division', None],
            '//': [DataFrame.floordiv, 'Floor Division', None],
            '%': [DataFrame.mod, 'Module', None],
            '**': [DataFrame.pow, 'Power', None],
            '^': [DataFrame.pow, 'Power', None],
            '==': [DataFrame.eq, 'Equality', None],
            '!=': [DataFrame.ne, 'Inequality', None],
            '>=': [DataFrame.ge, 'Greater or Equal', None],
            '<=': [DataFrame.le, 'Lower or Equal', None],
            '>': [DataFrame.gt, 'Greater', None],
            '<': [DataFrame.lt, 'Lower', None],
        }
        assert operation in valid_operations
        intersection_character = operation if intersection_character is None else intersection_character
        op_method = valid_operations[operation][0]
        op_label = valid_operations[operation][1]
        requested_fill, given_fill = None if fill_value is True else fill_value, fill_value
        fill_value = valid_operations[operation][2] if fill_value is True else fill_value

        # ensure self.index is SimIndex
        if not hasattr(self.index, 'units'):
            self.index = SimIndex(self.index, units=self.index_units)

        # both are SimDataFrame
        if isinstance(other, SimDataFrame):
            if self.index.name is not None and other.index.name is not None and self.index.name != other.index.name:
                Warning(
                    "indexes of both SimDataFrames are not of the same kind:\n   '" + self.index.name + "' != '" + other.index.name + "'")

            # ensure other.index is SimIndex
            if not hasattr(other.index, 'units'):
                other.index = SimIndex(other.index, units=other.index_units)

            # convert other.index.units if required and possible
            if self.index.units == other.index.units:
                pass
            elif self.index.units not in _unitless_names and other.index.units not in _unitless_names and \
                    _convertible(other.index.units, self.index.units):
                other = other.index_to(self.index.units)

            self_i, other_i = self._joined_index(other)
            result = self_i.copy()
            options = {'operation': operation, 'level': level, 'intersection_character': intersection_character}
            common = [col for col in other_i.columns if col in self_i.columns]
            for col in common:
                result[col] = _one_column(self_i[col]._arithmethic_operation(other_i[col], fill_value=fill_value,
                                                                             **options))

            renamed = None if len(common) > 0 else \
                self_i._operate_renamed(other_i, fill_value=given_fill, **options)
            if renamed is not None and self._auto_append_:
                for col in renamed.columns:
                    result[col] = renamed[col]
            elif renamed is not None:
                result = renamed
            # what is only in the other frame is a new column, as (4_m, 1_kg) + 3_s is (4_m, 1_kg, 3_s)
            elif operation in ['+', '-'] or self._auto_append_ and len(common) == 0:
                result = result._append_columns(other_i, operation, common, fill_value=requested_fill)
            elif len(common) == 0 and len(other_i.columns) == 1:
                return self_i._arithmethic_operation(other_i.to_simseries(), fill_value=given_fill, axis='index',
                                                     **options)
            elif len(common) == 0 and len(other_i.columns) > 0:
                raise NotImplementedError("Not possible to operate SimDataFrames if there aren't common columns.")
            if operation in _comparisons:  # a flag is not a physical quantity
                result.set_units([None] * len(result.columns))
            return result

        # other is a plain number
        elif isinstance(other, _Number) and not isinstance(other, bool):
            is_power = operation in ['**', '^'] and not isinstance(other, complex)
            options = {} if requested_fill is None else {'fill_value': requested_fill}
            result = self._scale_percent(op_method(self._scale_percent(self.as_pandas(), -1), other, **options), 1) \
                if is_power else op_method(self.as_pandas(), other, **options)
            if operation in _comparisons:
                params_['units'] = [None] * len(self.columns)
            elif is_power:
                params_['units'] = [_power_units(unit, other) for unit in self._units_list()]
            else:
                params_['units'] = self._units_list()
            return SimDataFrame(data=result, **params_)

        # other is SimSeries, operate column by column to take care of the units
        elif isinstance(other, SimSeries):
            return self._operate_series(other, operation, level=level, fill_value=given_fill, axis=axis)

        # other is an instance of unyts Unit
        elif is_Unit(other):
            functions = (lambda column: column._arithmethic_operation(other, operation=operation,
                                                                      fill_value=fill_value),
                         lambda values: op_method(values.to_frame(), other.value).iloc[:, 0])
            if operation in ['+', '-']:
                return self._add_to_columns(other, *functions)
            return self._by_column(*functions, operation=operation)

        # fallback: let pandas handle it, preserve units and metadata
        else:
            options = {'level': level, 'fill_value': requested_fill, 'axis': axis}
            result = op_method(self.as_pandas(), other, **{k: v for k, v in options.items() if v is not None})
            if isinstance(result, DataFrame):
                return SimDataFrame(data=result, **params_)
            return result

    def _operate_series(self, other, operation, level=None, fill_value=None, axis=None, reflected=False):
        """
        Return ``self operation other``, or ``other operation self`` if it is
        ``reflected``, where ``other`` is a SimSeries. It is operated column by
        column to take care of the units.

        If ``axis`` is not provided, the index of ``other`` are the columns of
        this frame if all of them are there, otherwise they are the rows.
        """
        if reflected and operation == '-':
            return -self._operate_series(other, '-', level=level, fill_value=fill_value, axis=axis) + 0  # 0 instead of -0
        if reflected and operation in _SWAPPED:
            operation, reflected = _SWAPPED[operation], False
        requested_fill = None if fill_value is True else fill_value
        if fill_value is True:
            fill_value = {'+': 0, '-': 0, '*': 1}.get(operation)
        other_units = other.units

        def _operand(item, value):
            """One item of ``other`` as a number, or as a Unit if it has units"""
            unit = other_units.get(item) if isinstance(other_units, dict) else other_units
            if _is_unitless(unit):
                return value
            return units(value, unit)

        def _operate(operand):
            if reflected:
                return lambda column: column._reflected_method(operand, operation, level=level), None
            # there is nothing to align with a single value: NaN remains NaN
            return (lambda column: column._arithmethic_operation(operand, operation=operation, level=level),
                    lambda values: getattr(values.to_frame(), _METHODS[operation])(
                        getattr(operand, 'value', operand)).iloc[:, 0])

        # the index of the SimSeries are the column names of this frame: one value per column
        if axis in (1, 'columns') or axis is None and set(other.index).issubset(set(self.columns)):
            operands = {item: _operand(item, value) for item, value in other.as_pandas().items()}
            return self._by_column(*zip(*[_operate(operands.get(col, float('nan'))) for col in self.columns]),
                                   operation=operation)
        # another quantity is not added to any column, it is a new one
        elif operation in ['+', '-'] and self._is_another_quantity(other):
            return self._append_column(other, operation, level=level, fill_value=requested_fill)
        # a single value for the whole frame
        elif axis is None and len(other) == 1 and operation in ['+', '-']:
            return self._add_to_columns(other, *_operate(_operand(other.index[0], other.as_pandas().iloc[0])))
        elif axis is None and len(other) == 1:
            return self._by_column(*_operate(_operand(other.index[0], other.as_pandas().iloc[0])),
                                   operation=operation)
        # the index of the SimSeries are the rows of this frame
        else:
            def _by_rows(column):
                method = column._reflected_method if reflected else column._arithmethic_operation
                return method(other, operation=operation, level=level, fill_value=fill_value)

            def _aligned(column):
                """The same column, with the rows of ``other`` too"""
                values = column.as_pandas().align(self._same_index_units(other).as_pandas(), level=level)[0]
                return SimSeries(values if requested_fill is None else values.fillna(requested_fill),
                                 units=column.units)
            if operation in ['+', '-']:
                return self._add_to_columns(other, _by_rows, kept=_aligned)
            return self._by_column(_by_rows, operation=operation)

    def _operate_renamed(self, other, operation, level=None, fill_value=None, intersection_character=None):
        """
        Operate the columns that only have in common one side of the name:
        ``WOPR:1`` + ``WWPR:1`` is ``WOPR+WWPR:1``. Returns None if there aren't any,
        or if they are different quantities, that can't be added.
        """
        if self.name_separator is None or other.name_separator is None or \
                len(self.columns) == 0 or len(other.columns) == 0:
            return None
        # the side of the name that gives fewer names is used, but it could be the one that is the same in all of them
        for side in (None, 'left', 'right'):
            self_c, other_c, new_names = self._common_rename(other, intersection_character=intersection_character,
                                                             left_right=side)
            if new_names is None or self_c.columns.is_unique and other_c.columns.is_unique:
                break
        else:
            return None
        if new_names is None:
            return None
        self_units, other_units = (dict(zip(frame.columns, frame._units_list())) for frame in (self_c, other_c))
        common = [col for col in other_c.columns if col in self_units]
        if len(common) == 0 or operation in ['+', '-'] and any(_other_quantity(self_units[col], other_units[col])
                                                               for col in common):
            return None
        result = self_c._arithmethic_operation(other_c, operation=operation, level=level, fill_value=fill_value,
                                               intersection_character=intersection_character)
        return result.rename(columns=new_names)

    def _append_columns(self, other, operation, common, fill_value=None):
        """
        Return this frame with the columns of ``other`` that are not in ``common``,
        with their sign changed in a subtraction. Both have the same index.
        """
        data = [self.as_pandas(), other.as_pandas().loc[:, [col not in common for col in other.columns]]]
        if fill_value is not None:
            data[0] = data[0].fillna({col: fill_value for col in self.columns if col not in common})
            data[1] = data[1].fillna(fill_value)
        if operation == '-':
            data[1] = -data[1]
        params_ = self.params_
        params_.update(units=self._units_list() + [unit for col, unit in zip(other.columns, other._units_list())
                                                   if col not in common], reverse=False)
        return SimDataFrame(data=_pd_concat(data, axis=1), **params_)

    def _add_to_columns(self, other, with_units, without_units=None, kept=lambda column: column):
        """
        Add ``other``, a SimSeries or a Unit, to the columns of the same quantity,
        like ``unyts`` does with a tuple: ``(4_m, 1_kg) + 4_m`` is ``(8_m, 1_kg)``.

        ``with_units`` and ``without_units`` are the functions for ``_by_column``,
        and ``kept`` is applied to the columns that are a different quantity. If
        none is the same quantity ``with_units`` is used, that raises.
        """
        if not self._is_another_quantity(other):
            with_units = [kept if _other_quantity(unit, other.units) else with_units for unit in self._units_list()]
        return self._by_column(with_units, without_units)

    def _same_index_units(self, other):
        """Return ``other`` with its index in the units of the index of this frame, if they can be converted."""
        if self.index_units == other.index_units or _is_unitless(self.index_units) or \
                _is_unitless(other.index_units) or not _convertible(other.index_units, self.index_units):
            return other
        return other.index_to(self.index_units)

    def _append_column(self, other, operation, level=None, fill_value=None):
        """
        Return this frame with the SimSeries ``other`` as the last column, with
        its sign changed in a subtraction: ``(4_m, 1_kg) + 3_s`` is ``(4_m, 1_kg, 3_s)``.
        """
        data, values = self.as_pandas().align(self._same_index_units(other).as_pandas(), axis=0, level=level)
        if fill_value is not None:
            data, values = data.fillna(fill_value), values.fillna(fill_value)
        name = other.units if other.name is None else other.name
        new_name, i = name, len(self.columns)
        while new_name in self.columns:
            i += 1
            new_name = f'{name}_{i}'
        data = data.copy()
        data[new_name] = -values if operation == '-' else values
        params_ = self.params_
        params_.update(units=self._units_list() + [other.units], reverse=False)
        return SimDataFrame(data=data, **params_)

    def _units_list(self):
        """Return the units of the columns by position, safe for repeated column names."""
        units_ = list(self._units_) if isinstance(self._units_, list) else list(self._units_as_dict().values())
        return units_[:len(self.columns)] + [None] * (len(self.columns) - len(units_))

    def _by_column(self, with_units, without_units=None, operation=None):
        """
        Apply an operation to each column, as SimSeries, so SimDataFrame and
        SimSeries follow the same rules for the units.

        Parameters
        ----------
        with_units : callable or list of callables (one per column)
            Receives the column as SimSeries and returns a SimSeries.
        without_units : callable or list of callables (one per column), optional
            Used for the columns that do not have units: receives the pandas
            Series and returns a pandas Series, the column stays without units.
            Not used for products and divisions, where the result has units.
        operation : str, optional
            The operator, to recognize the comparisons.
        """
        if operation in ['*', '/', '//']:
            without_units = None
        frame = self.as_pandas()
        data, new_units = [], []
        for i, unit in enumerate(self._units_list()):
            values = frame.iloc[:, i]
            if _is_unitless(unit) and without_units is not None:
                function = without_units[i] if isinstance(without_units, (list, tuple)) else without_units
                data.append(function(values))
                new_units.append(unit)
            else:
                function = with_units[i] if isinstance(with_units, (list, tuple)) else with_units
                column = SimSeries(values, units='dimensionless' if _is_unitless(unit) else unit,
                                   index_units=self.index_units, name_separator=self.name_separator)
                result = _one_column(function(column))
                data.append(result.as_pandas())
                new_units.append(None if _is_unitless(unit) and _is_unitless(result.units) else result.units)
        if operation in ['==', '!=', '>=', '<=', '>', '<']:
            new_units = [None] * len(new_units)
        params_ = self.params_
        params_['reverse'] = False
        params_['units'] = new_units
        if len(data) == 0:
            return SimDataFrame(data=frame, **params_)
        result = _pd_concat(data, axis=1)
        result.columns = self.columns
        return SimDataFrame(data=result, **params_)

    def set_index(self, key, drop=True, append=False, inplace=False, verify_integrity=False, **kwargs):
        if type(key) is list:
            if False in [k in self.columns for k in key]:
                k = [str(k) for k in key if k not in self.columns]
                raise ValueError("The key '" + ', '.join(k) + "' is not a column name of this SimDataFrame.")
        elif key not in self.columns:
            raise ValueError("The key '" + str(key) + "' is not a column name of this SimDataFrame.")

        # Capture pre-operation units to preserve correct mapping after in-place column drops
        pre_index_units = self.get_units(key)
        if isinstance(pre_index_units, dict):
            pre_index_units = pre_index_units.get(key)
        elif isinstance(pre_index_units, list) and len(pre_index_units) == 1:
            pre_index_units = pre_index_units[0]

        if verify_integrity:
            candidate = self.as_pandas().set_index(key, drop=drop, append=append, inplace=False, **kwargs)
            if candidate.index.has_duplicates:
                raise ValueError("Index has duplicate values.")

        if inplace:
            pre_units = self.get_units()
            if isinstance(pre_units, ColumnUnits):
                pre_units = pre_units.to_dict()
            elif isinstance(pre_units, list):
                pre_units = dict(zip(list(self.columns), pre_units))

            super().set_index(key, drop=drop, append=append, inplace=inplace, **kwargs)

            # Keep _units_ aligned with current columns then apply remaining units
            self._sync_units()
            remaining_units = {col: pre_units.get(col) for col in self.columns} if isinstance(pre_units, dict) else None
            if remaining_units is not None:
                self.set_units(remaining_units)

            self.set_index_units(pre_index_units)
        else:
            params_ = self.params_
            params_['index'] = None
            params_['index_name'] = key
            params_['index_units'] = pre_index_units
            return SimDataFrame(data=self.as_pandas().set_index(key, drop=drop, append=append, inplace=inplace,
                                                       **kwargs), **params_)

    def get_index_units(self):
        if not isinstance(self.index, SimIndex) and type(self.index_units_) is str:
            self.index = SimIndex(self.index, units=self.index_units_)
        elif isinstance(self.index, SimIndex) and type(self.index.units) is str and len(self.index.units) > 0:
            self.index_units_ = self.index.units
        return self.index_units_

    def set_index_units(self, units):
        if hasattr(units, 'units') and type(units.units) is str:
            units = units.units
        elif hasattr(units, 'unit') and type(units.unit) is str:
            units = units.unit
        if type(units) is str and len(units.strip()) > 0:
            self.index_units_ = units.strip()
        else:
            raise TypeError("`units` must be a not-empty string.")
        if not isinstance(self.index, SimIndex) and type(self.index_units_) is str:
            self.index = SimIndex(self.index, units=self.index_units_)
        elif type(self.index_units_) is str:
            self.index.set_units(self.index_units_)

    def transpose(self):
        params_ = self.params_
        units_ = self._units_list()
        # the stored units are not valid if the units of this frame were changed after transposing it
        row_units, transposed_units = getattr(self, '_row_units_', (None, None))
        if transposed_units != [None if _is_unitless(unit) else unit for unit in units_]:
            row_units = None
        # a column of the transposed frame has units only if all its items have the same units
        if row_units is not None and len(row_units) == len(self.index):
            params_['units'] = list(row_units)
        else:
            params_['units'] = [units_[0] if len(set(units_)) == 1 else None] * len(self.index)
        params_['index_name'], params_['index_units'] = self.columns.name, None
        result = SimDataFrame(data=self.as_pandas().T, **params_)
        # keep the original units, to recover them when transposing back
        object.__setattr__(result, '_row_units_', (
            units_, [None if _is_unitless(unit) else unit for unit in result._units_list()]))
        return result

    def convert(self, units):
        """
        returns the SimDataFrame converted to the requested units if possible,
        else returns None
        """
        if isinstance(units, (Unit, SimSeries, SimDataFrame)):
            units = units.units
        if self._ensure_transposed_exists():
            return self.transpose().convert(units).transpose()
        elif type(units) is str:
            # Get units as dict for comparison
            units_dict = self._units_as_dict()
            unique_units = set(u for u in units_dict.values() if u is not None)
            
            if len(unique_units) == 1:
                # All columns have same unit
                current_unit = list(unique_units)[0]
                if _convertible(current_unit, units):
                    params_ = self.params_
                    params_['units'] = units
                    params_['columns'] = self.columns
                    params_['index'] = self.index
                    return SimDataFrame(data=_converter(self, current_unit,
                                                        units, print_conversion_path=self.verbose),
                                        **params_)
                else:
                    return None
            else:
                # Different units per column
                result = SimDataFrame(index=self.index, columns=self.columns, **self.params_)
                valid = False
                for col in self.columns:
                    col_unit = units_dict.get(col)
                    if _convertible(col_unit, units):
                        result[col] = self[col].to(units)
                        valid = True
                    else:
                        result[col] = self[col]
                if valid:
                    return result
        elif type(units) not in (str, dict) and hasattr(units, '__iter__'):
            result = self.copy()
            units_dict = self._units_as_dict()
            valid = False
            for col in self.columns:
                col_unit = units_dict.get(col)
                for ThisUnits in units:
                    if _convertible(col_unit, ThisUnits):
                        result[col] = self[col].to(ThisUnits)
                        valid = True
                        break
            if valid:
                return result
            else:
                logging.warning('No columns could be to converted to the requested units.')
                return self
        elif type(units) is dict:
            units_dict_keys = {i: v for k, v in units.items() for i in self.find_keys(k)}
            result = self.copy()
            current_units = self._units_as_dict()
            for col in self.columns:
                if col in units_dict_keys:
                    col_unit = current_units.get(col)
                    target_unit = units_dict_keys[col][col] if type(units_dict_keys[col]) is dict else units_dict_keys[col]
                    if _convertible(col_unit, target_unit):
                        result[col] = self[col].to(target_unit)
            return result

    def corr(self, method='pearson', min_periods=1, numeric_only=True):
        """
        Compute pairwise correlation of columns.

        Correlation coefficients are dimensionless by definition, so the
        returned SimDataFrame carries no units regardless of the source
        columns' units.
        """
        result = self.as_pandas().corr(method=method, min_periods=min_periods, numeric_only=numeric_only)
        return SimDataFrame(data=result, index=result.index, columns=result.columns)

    def cov(self, min_periods=None, ddof=1, numeric_only=False):
        """
        Compute pairwise covariance of columns.

        The unit of ``Cov(A, B)`` is the product of the units of ``A`` and
        ``B``, which SimPandas does not currently track for a matrix
        result; the returned SimDataFrame is left without units rather
        than mislabeling entries with a single column's unit.
        """
        result = self.as_pandas().cov(min_periods=min_periods, ddof=ddof, numeric_only=numeric_only)
        return SimDataFrame(data=result, index=result.index, columns=result.columns)

    def corrwith(self, other, axis=0, drop=False, method='pearson', numeric_only=False, min_periods=None):
        """
        Compute pairwise correlation between rows or columns of two objects.

        Correlation coefficients are dimensionless by definition, so the
        returned SimSeries carries no units.
        """
        other_pd = other.as_pandas() if hasattr(other, 'as_pandas') else other
        result = self.as_pandas().corrwith(other_pd, axis=axis, drop=drop, method=method,
                                           numeric_only=numeric_only,
                                           **({} if min_periods is None else {'min_periods': min_periods}))
        return SimSeries(data=result, index=result.index, name=result.name)

    def reindex(self, labels=None, index=None, columns=None, axis=None, **kwargs):
        """
        wrapper for pandas.DataFrame.reindex

        labels : array-like, optional
            New labels / index to conform the axis specified by 'axis' to.
            When only ``labels`` is given (no ``axis``), axis 0 (index) is
            assumed -- matching pandas' own default behaviour.
        index, columns : array-like, optional
            New labels for axis 0 (index) and axis 1 (columns) respectively.
            Both may be supplied simultaneously to reindex both axes at once.
        axis : int or str, optional
            Axis to target. Can be either the axis name ('index', 'columns')
            or number (0, 1). Only relevant when ``labels`` is provided.
        """
        # Both index= and columns= supplied -- forward directly to pandas
        if index is not None and columns is not None:
            return SimDataFrame(
                data=self.to_pandas().reindex(index=index, columns=columns, **kwargs),
                **self.params_)

        # Only index= supplied
        if index is not None:
            labels, axis = index, 0

        # Only columns= supplied
        elif columns is not None:
            labels, axis = columns, 1

        # Positional labels with no axis -- default to axis 0 (pandas default)
        elif labels is not None and axis is None:
            axis = 0

        axis = _clean_axis(axis)
        return SimDataFrame(data=self.to_pandas().reindex(labels=labels, axis=axis, **kwargs), **self.params_)

    # not shared methods
    def to_DataFrameMultiIndex(self):
        return self._DataFrame_with_MultiIndex()

    def append(self, other, ignore_index=False, verify_integrity=False, sort=False):
        """
        wrapper of Pandas.DataFrame append method considering the units of both Frames

        Append rows of other to the end of caller, returning a new object.

        Parameters
        ----------
        other : SimDataFrame, SimSeries or DataFrame, Series/dict-like object, or list of these
            The data to append.

        ignore_index : bool, default False
            If True, the resulting axis will be labeled 0, 1, …, n - 1.

        verify_integrity: bool, default False
            If True, raise ValueError on creating index with duplicates.

        sort : bool, default False
            Sort columns if the columns of self and other are not aligned.

        Changed in version 1.0.0: Changed to not sort by default.

        Returns
        -------
            SimDataFrame
        """
        if type(other) in (SimDataFrame, SimSeries):
            otherC = other.copy()
            newUnits = self.get_units(self.columns).copy()
            for col, units in self.get_units(self.columns).items():
                if col in otherC.columns:
                    other_unit = otherC.get_units(col)
                    if isinstance(other_unit, dict):
                        other_unit = other_unit.get(col)
                    if units != other_unit:
                        if _convertible(other_unit, units):
                            otherC[col] = otherC[col].to(units)
                        else:
                            newUnits[col + '_2nd'] = other_unit
                            otherC.rename(columns={col: col + '_2nd'}, inplace=True)
            for col in otherC.columns:
                if col not in newUnits:
                    other_unit = otherC.get_units(col)
                    if isinstance(other_unit, dict):
                        other_unit = other_unit.get(col)
                    newUnits[col] = other_unit
            params_ = self.params_
            params_['units'] = newUnits
            data = _pd_concat([self.as_pandas(), otherC], axis=0)
            return SimDataFrame(data=data, **params_)
        else:
            # append and return SimDataFrame
            data = _pd_concat([self.as_pandas(), other], axis=0)
            return SimDataFrame(data=data, **self.params_)

    def drop(self, labels=None, axis=0, index=None, columns=None, level=None, inplace=False, errors='raise'):
        """
        Drop specified labels from rows or columns, keeping units in sync.

        Parameters
        ----------
        labels : single label or list-like, optional
            Index or column labels to drop, depending on ``axis``. Names
            (or name patterns resolved via ``find_keys``, e.g. partial
            matches) are accepted in addition to exact labels.
        axis : {0 or 'index', 1 or 'columns'}, default 0
            Whether ``labels`` refers to rows (0) or columns (1).
        index : single label or list-like, optional
            Alternative to ``labels, axis=0``.
        columns : single label or list-like, optional
            Alternative to ``labels, axis=1``.
        level : int or level name, optional
            For a MultiIndex, the level from which the labels are removed.
        inplace : bool, default False
            If True, drop in place and return None.
        errors : {'ignore', 'raise'}, default 'raise'
            If 'ignore', suppress errors and only drop existing labels.

        Returns
        -------
        SimDataFrame or None
            A new SimDataFrame with the given labels removed (or ``None``
            if ``inplace=True``). When columns are dropped, the per-column
            units are dropped alongside the matching columns.
        """
        axis = _clean_axis(axis)
        if labels is not None:
            if axis == 1 and type(labels) is not str and hasattr(labels, '__iter__'):
                labels = list(self.find_keys(labels))
            elif axis == 1 and type(labels) is str and labels not in self.columns:
                if len(self.find_keys(labels)) > 0:
                    labels = list(self.find_keys(labels))
        elif columns is not None:
            if type(columns) is not list and columns not in self.columns:
                if len(self.find_keys(columns)) > 0:
                    columns = list(self.find_keys(columns))
        if inplace:
            # For column drops, track which indices to keep for units synchronization
            # Check if we're dropping columns (axis=1 or columns parameter specified)
            dropping_columns = (axis == 1) or (columns is not None)
            
            if dropping_columns and isinstance(self._units_, list):
                old_columns = list(self.columns)
                
            super().drop(labels=labels, axis=axis, index=index, columns=columns, level=level, inplace=inplace,
                         errors=errors)
            
            # Sync units after column drop
            if dropping_columns and isinstance(self._units_, list):
                new_columns = list(self.columns)
                # Map new columns to their original positions
                keep_indices = [old_columns.index(col) for col in new_columns]
                self._units_ = [self._units_[i] for i in keep_indices]
        else:
            return SimDataFrame(data=self.as_pandas().drop(labels=labels, axis=axis, index=index, columns=columns,
                                                           level=level, inplace=inplace, errors=errors),
                                **self.params_)

    def insert(self, loc, column, value, allow_duplicates=False):
        """
        Insert column at specified location with proper units synchronization.
        
        Parameters
        ----------
        loc : int
            Insertion index. Must be 0 <= loc <= len(columns)
        column : str, number, or hashable object
            Label of the inserted column
        value : int, Series, or array-like
            Values to insert
        allow_duplicates : bool, default False
            Allow duplicate column labels
        """
        # Extract unit if value is a tuple (value, unit)
        unit = None
        if isinstance(value, tuple) and len(value) == 2:
            value, unit = value
        
        # Call parent insert - this is inplace
        super().insert(loc, column, value, allow_duplicates=allow_duplicates)
        
        # Sync units - insert None or extracted unit at the correct position
        if isinstance(self._units_, list):
            self._units_.insert(loc, unit)
        elif isinstance(self._units_, dict):
            # Convert dict to list first
            self._units_ = [self._units_.get(col) for col in list(self.columns)]
            # Set the new column's unit
            self._units_[loc] = unit

    def dropna(self, axis=0, how='all', thresh=None, subset=None, inplace=False):
        """
        Remove rows or columns containing missing (NaN) values.

        Parameters
        ----------
        axis : {0 or 'index', 1 or 'columns'}, default 0
            Drop rows (0) or columns (1) that contain missing values.
        how : {'any', 'all'}, default 'all'
            'any': drop the row/column if any value is missing.
            'all': drop it only if every value is missing.
        thresh : int, optional
            Require this many non-NaN values to keep the row/column; when
            given it takes precedence over ``how``.
        subset : column label or list of labels (row labels when axis=1), optional
            Only consider these columns/rows when looking for missing
            values. Name patterns resolved via ``find_keys`` are accepted.
        inplace : bool, default False
            If True, drop in place and return None.

        Returns
        -------
        SimDataFrame or None
            A new SimDataFrame with missing data dropped (or ``None`` if
            ``inplace=True``).
        """
        axis = _clean_axis(axis)
        if subset is not None:
            if type(subset) is str and subset in self.columns:
                pass
            elif len(self.find_keys(subset)) > 0:
                subset = list(self.find_keys(subset))
        if inplace:
            if thresh is None:
                super().dropna(axis=axis, how=how, subset=subset, inplace=inplace)
            else:
                super().dropna(axis=axis, thresh=thresh, subset=subset, inplace=inplace)
        else:
            if thresh is None:
                data = self.as_pandas().dropna(axis=axis, how=how, subset=subset, inplace=inplace)
            else:
                data = self.as_pandas().dropna(axis=axis, thresh=thresh, subset=subset, inplace=inplace)
            return SimDataFrame(data=data, **self.params_)

    def drop_duplicates(self, subset=None, keep='first', inplace=False, ignore_index=False):
        """
        Remove duplicate rows.

        Parameters
        ----------
        subset : column label or list of labels, optional
            Only consider these columns when identifying duplicates;
            defaults to using every column.
        keep : {'first', 'last', False}, default 'first'
            Which duplicate occurrence to keep: the first, the last, or
            (with False) drop all occurrences of a duplicated row.
        inplace : bool, default False
            If True, drop duplicates in place and return None.
        ignore_index : bool, default False
            If True, the resulting index is relabelled 0, 1, ..., n-1
            instead of keeping the original index values.

        Returns
        -------
        SimDataFrame or None
            A new SimDataFrame with duplicate rows removed (or ``None`` if
            ``inplace=True``).
        """
        if inplace:
            super().drop_duplicates(subset=subset, keep=keep, inplace=inplace, ignore_index=ignore_index)
        else:
            return SimDataFrame(
                data=self.as_pandas().drop_duplicates(subset=subset, keep=keep, inplace=inplace, ignore_index=ignore_index),
                **self.params_)

    def duplicated(self, subset=None, keep='first'):
        """
        Return a boolean Series denoting duplicate rows.

        Parameters
        ----------
        subset : column label or list of labels, optional
            Only consider these columns when identifying duplicates;
            defaults to using every column.
        keep : {'first', 'last', False}, default 'first'
            Mark all duplicates as True except the first occurrence, the
            last occurrence, or (with False) mark every duplicated row.

        Returns
        -------
        SimSeries
            Boolean flags indexed like this SimDataFrame. The result has no
            units: a duplication flag is not a physical quantity, so it is
            not tagged with any column's unit.
        """
        result = self.as_pandas().duplicated(subset=subset, keep=keep)
        return SimSeries(data=result, index=self.index, name=result.name)

    def drop_zeros(self, axis=None, inplace=False):
        """
        drop the axis(rows or columns) where all the values are zeros.

        axis parameter can be:
            'columns' or 1 : removes all the columns fill with zeroes
            'index' or 'rows' 0 : removes all the rows fill with zeroes
            'both' or 2 : removes all the rows and columns fill with zeroes
        """
        axis = _clean_axis(axis)
        if inplace:
            if axis == 2:
                filt = self.zeros(axis=0)
                self.drop(columns=filt[filt == True].index, inplace=True)
                filt = self.zeros(axis=1)
                self.drop(index=filt[filt == True].index, inplace=True)
                filt = self.zeros(axis=0)
                self.drop(columns=filt[filt == True].index, inplace=True)
            elif axis == 0:
                filt = self.zeros(axis=0)
                self.drop(columns=filt[filt == True].index, inplace=True)
            elif axis == 1:
                filt = self.zeros(axis=1)
                self.drop(index=filt[filt == True].index, inplace=True)
            else:
                raise ValueError(" valid `axis` argument are 0 or 'index', 1 or 'columns' or 2 for 'both'.")
        else:
            if axis == 2:
                filt = self.zeros(axis=0)
                temp = self.drop(columns=filt[filt == True].index, inplace=False)
                filt = temp.zeros(axis=1)
                temp = temp.drop(index=filt[filt == True].index, inplace=False)
                filt = temp.zeros(axis=0)
                return temp.drop(columns=filt[filt == True].index, inplace=False)
            elif axis == 0:
                filt = self.zeros(axis=0)
                return self.drop(columns=filt[filt == True].index, inplace=False)
            elif axis == 1:
                filt = self.zeros(axis=1)
                return self.drop(index=filt[filt == True].index, inplace=False)
            else:
                raise ValueError(" valid `axis´ argument are 'index', 'columns' or 'both'.")

    def deduplicate_columns(self, inplace=False):
        """Rename duplicate column names to make them unique.

        The first occurrence of each name is unchanged.  Subsequent
        occurrences receive a ``_<k>`` numeric suffix (e.g. ``BHP``,
        ``BHP_1``, ``BHP_2``).  A warning is logged listing every column
        that was renamed.

        This method is called automatically by writers that cannot represent
        duplicate column names without losing unit metadata (JSON, PRODML,
        WITSML).

        Parameters
        ----------
        inplace : bool, default False
            Whether to modify *self* in place.  When ``False`` (default) a
            new ``SimDataFrame`` is returned.

        Returns
        -------
        SimDataFrame or None
            The deduplicated frame (``inplace=False``) or ``None``
            (``inplace=True``).
        """
        from .common.renamer import deduplicate_column_names

        current_names = list(self.columns)
        new_names = deduplicate_column_names(current_names)

        if current_names == new_names:
            return None if inplace else self

        renamed = {old: new for old, new in zip(current_names, new_names)
                   if old != new}
        logging.warning(
            "SimDataFrame.deduplicate_columns: renamed columns to avoid "
            "duplicate keys (which would cause unit metadata loss): %s",
            renamed,
        )

        if inplace:
            self.columns = new_names
            return None
        else:
            pandas_df = self.as_pandas().copy()
            pandas_df.columns = new_names
            units = list(self._units_) if isinstance(self._units_, list) else self._units_
            params = {k: v for k, v in self.params_.items() if k != 'units'}
            return self._class(data=pandas_df, units=units, **params)

    def rename(self, mapper=None, index=None, columns=None, axis=None, copy=True,
               inplace=False, level=None, errors='ignore'):
        """
        wrapper of rename function from Pandas.

        Alter axes labels.

        Function / dict values must be unique(1-to-1).
        Labels not contained in a dict / Series will be left as-is.
        Extra labels listed don’t throw an error.

        Parameters:
            mapper: dict-like or function
                Dict-like or functions transformations to apply to that axis’ values.
                Use either mapper and axis to specify the axis to target with mapper,
                or index and columns.

            index: dict-like or function
                Alternative to specifying axis(mapper, axis=0 is equivalent to index=mapper).

            columns: dict-like or function
                Alternative to specifying axis(mapper, axis=1 is equivalent to columns=mapper).

            axis: {0 or ‘index’, 1 or ‘columns’}, default 0
                Axis to target with mapper. Can be either the axis name(‘index’, ‘columns’) or number(0, 1). The default is ‘index’.

            copy: bool, default True
                Also copy underlying data.

            inplace:bool, default False
                Whether to apply the chanes directly in the dataframe.
                Always return a new DataFrame.
                If True then value of copy is ignored.

            level: int or level name, default None
                In case of a MultiIndex, only rename labels in the specified level.

            errors: {‘ignore’, ‘raise’}, default ‘ignore’
                If ‘raise’, raise a KeyError when a dict-like mapper, index, or columns
                contains labels that are not present in the Index being transformed.
                If ‘ignore’, existing keys will be renamed and extra keys will be ignored.
        """
        col_before = list(self.columns)
        old_units_dict = self._units_as_dict()  # before the names change
        if inplace:
            super().rename(mapper=mapper, index=index, columns=columns, axis=axis, inplace=inplace,
                           level=level, errors=errors)
            col_after = list(self.columns)
        else:
            catch = super().rename(mapper=mapper, index=index, columns=columns, axis=axis, inplace=inplace,
                                   level=level, errors=errors)
            col_after = list(catch.columns)
        
        # Map units from old column names to new column names/positions
        # Use helper method to get units as dict for lookup
        new_units_list = []
        
        for i in range(len(col_before)):
            old_col = col_before[i]
            new_col = col_after[i]
            # Get unit for old column and apply to new position
            new_units_list.append(old_units_dict.get(old_col))
        
        if inplace:
            object.__setattr__(self, '_units_', new_units_list)
            self.spdLocator = _SimLocIndexer("loc", self)
            return None
        else:
            object.__setattr__(catch, '_units_', new_units_list)
            catch.spdLocator = _SimLocIndexer("loc", catch)
            return catch

    def renameItem(self, mapper=None, index=None, columns=None, axis=None,
                    copy=True, inplace=False, level=None, errors='ignore'):
        """
        alias for renameItem method.

        Like the regular rename method but renameItem change all the columns or indexes where the item appears.
        The item is the right part of the column or index name:
                main_part:item_part

        Parameters
        ----------
        mapper : dict, optional
            Dict-like transformations to apply to that axis’ values.
            Use either mapper and axis to specify the axis to target with mapper, or index and columns.
        index : TYPE, optional
            Alternative to specifying axis (mapper, axis=0)
        columns : dict, optional
            Alternative to specifying axis (mapper, axis=1)
        axis : {0 or ‘index’, 1 or ‘columns’}, default 1
            Axis to target with mapper.
            Can be either the axis name (‘index’, ‘columns’) or number (0, 1).
            The default is ‘index’.
        copy : bool, default True
            Also copy underlying data.
        inplace : bool, default False
            Whether to return a new DataFrame. If True then value of copy is ignored.
        level : int or level name, default None
            In case of a MultiIndex, only rename labels in the specified level.
            *** NOT YET IMPLEMENTED ***
        errors : TYPE, optional
            If ‘raise’, raise a KeyError when a dict-like mapper, index, or columns
            contains labels that are not present in the Index being transformed.
            If ‘ignore’, existing keys will be renamed and extra keys will be ignored.

        Returns
        -------
        DataFrame or None
            DataFrame with the renamed axis labels or None if inplace=True.

        """
        return self.rename_item(mapper=mapper, index=index, columns=columns,
                               axis=axis, copy=copy, inplace=inplace, level=level,
                               errors=errors)

    def rename_item(self, mapper=None, index=None, columns=None, axis=None,
                   copy=True, inplace=False, level=None, errors='ignore'):
        """
        Like the regular rename method but renameItem change all the columns or indexes where the item appears.
        The item is the right part of the column or index name:
                main_part:item_part

        Parameters
        ----------
        mapper : dict, optional
            Dict-like transformations to apply to that axis’ values.
            Use either mapper and axis to specify the axis to target with mapper, or index and columns.
        index : TYPE, optional
            Alternative to specifying axis (mapper, axis=0)
        columns : dict, optional
            Alternative to specifying axis (mapper, axis=1)
        axis : {0 or ‘index’, 1 or ‘columns’}, default 1
            Axis to target with mapper.
            Can be either the axis name (‘index’, ‘columns’) or number (0, 1).
            The default is ‘index’.
        copy : bool, default True
            Also copy underlying data.
        inplace : bool, default False
            Whether to return a new DataFrame. If True then value of copy is ignored.
        level : int or level name, default None
            In case of a MultiIndex, only rename labels in the specified level.
            *** NOT YET IMPLEMENTED ***
        errors : TYPE, optional
            If ‘raise’, raise a KeyError when a dict-like mapper, index, or columns
            contains labels that are not present in the Index being transformed.
            If ‘ignore’, existing keys will be renamed and extra keys will be ignored.

        Returns
        -------
        DataFrame or None
            DataFrame with the renamed axis labels or None if inplace=True.

        """
        def _item_columns(sdf, itemMapper, axis):
            itemsDict = {}
            for item in itemMapper:
                pattern = '*' + sdf.name_separator + str(item)
                keys = tuple(fnmatch.filter(map(str, tuple(sdf.columns if axis == 1 else sdf.index)), pattern))
                kMapper = {k: k.replace(sdf.name_separator + str(item), sdf.name_separator + str(itemMapper[item])) for
                           k in keys}
                itemsDict.update(kMapper)
            return itemsDict

        if mapper is not None:
            if axis is None:
                axis = 1
            elif type(axis) is str:
                axis = {'index': 0, 'columns': 1}.get(axis, axis)
            mapper = _item_columns(self, mapper, axis)
        elif index is not None:
            index = _item_columns(self, index, 0)
        elif columns is not None:
            columns = _item_columns(self, columns, 1)
        return self.rename(mapper=mapper, index=index, columns=columns, axis=axis, copy=copy, inplace=inplace,
                           level=level, errors=errors)

    def count(self, axis=0, **kwargs):
        axis = _clean_axis(axis)
        if axis == 0:
            return _set_method_units(self._rewrap(self.as_pandas().count(axis=axis, **kwargs)), 'count')
        if axis == 1:
            new_name = '.count'
            if len(set(self.columns)) == 1:
                new_name = list(set(self.columns))[0] + new_name
            elif len(set(self.rename_right(inplace=False).columns)) == 1:
                new_name = list(set(self.rename_right(inplace=False).columns))[0] + new_name
            elif len(set(self.rename_left(inplace=False).columns)) == 1:
                new_name = list(set(self.rename_left(inplace=False).columns))[0] + new_name
            data = self.as_pandas().count(axis=axis, **kwargs)
            data.columns = [new_name]
            data.name = new_name
            params_ = self.params_
            params_['units'] = 'dimensionless'
            return self._class(data=data, **params_)

    def rms(self, axis=0, **kwargs):
        axis = _clean_axis(axis)
        if axis == 0:
            return self._rewrap(((self.as_pandas() ** 2).mean(axis=axis, **kwargs)) ** 0.5)
        if axis == 1:
            data, unit = self._in_common_units('rms')
            return self._row_aggregate('.rms', ((data ** 2).mean(axis=axis, **kwargs)) ** 0.5, unit)

    def min(self, axis=0, **kwargs):
        axis = _clean_axis(axis)
        if axis == 0:
            return self._rewrap(self.as_pandas().min(axis=axis, **kwargs))
        if axis == 1:
            data, unit = self._in_common_units('min')
            return self._row_aggregate('.min', data.min(axis=axis, **kwargs), unit)

    def max(self, axis=0, **kwargs):
        axis = _clean_axis(axis)
        if axis == 0:
            return self._rewrap(self.as_pandas().max(axis=axis, **kwargs))
        if axis == 1:
            data, unit = self._in_common_units('max')
            return self._row_aggregate('.max', data.max(axis=axis, **kwargs), unit)

    def mean(self, axis=0, **kwargs):
        axis = _clean_axis(axis)
        if axis == 0:
            return self._rewrap(self.as_pandas().mean(axis=axis, **kwargs))
        if axis == 1:
            data, unit = self._in_common_units('mean')
            return self._row_aggregate('.mean', data.mean(axis=axis, **kwargs), unit)

    def median(self, axis=0, **kwargs):
        axis = _clean_axis(axis)
        if axis == 0:
            return self._rewrap(self.as_pandas().median(axis=axis, **kwargs))
        if axis == 1:
            data, unit = self._in_common_units('median')
            return self._row_aggregate('.median', data.median(axis=axis, **kwargs), unit)

    def mode(self, axis=0, **kwargs):
        axis = _clean_axis(axis)
        if axis == 0:
            return self._rewrap(self.as_pandas().mode(axis=axis, **kwargs))
        if axis == 1:
            data, unit = self._in_common_units('mode')
            return self._row_aggregate('.mode', data.mode(axis=axis, **kwargs), unit)

    def prod(self, axis=0, **kwargs):
        axis = _clean_axis(axis)
        if axis == 0:
            values = self._scale_percent(self.as_pandas(), -1)
            raw = values.prod(axis=axis, **kwargs)
            new_units = {col: _power_units(unit, count) for col, unit, count in
                         zip(self.columns, self._units_list(), values.count())}
            if len(raw) == len(self.columns):
                raw = self._scale_percent(raw, 1)
            return SimSeries(data=raw, units={col: new_units.get(col) for col in raw.index}, name=raw.name)
        if axis == 1:
            units_ = self._units_list()
            data, unit = self._in_common_units('prod', warn_if_not_possible=False)
            if unit is None:  # not converted
                data = self._scale_percent(data, -1)
                if not all(_is_unitless(u) for u in units_):
                    unit = '*'.join(u for u in units_ if not _is_unitless(u) and not _is_ratio(u)) or None
                return self._row_aggregate('.prod', data.prod(axis=axis, **kwargs), unit)
            percent = int(_is_percent(unit))
            return self._row_aggregate('.prod', _by_hundred(_by_hundred(data, -percent).prod(axis=axis, **kwargs), percent),
                                       _power_units(unit, len(units_)))

    def quantile(self, q=0.5, axis=0, **kwargs):
        axis = _clean_axis(axis)
        if axis == 0:
            return self._rewrap(self.as_pandas().quantile(q=q, axis=axis, **kwargs))
        if axis == 1:
            decimals = kwargs.pop('namedecimals', None)
            if type(decimals) is not int:
                decimals = len(str(q)) - 2 if not hasattr(q, '__iter__') else 1
            data, unit = self._in_common_units('quantile')
            data = data.quantile(q=q, axis=axis, **kwargs)
            if hasattr(q, '__iter__'):  # q is a list
                return self._row_aggregate(['.Q' + str(round(each * 100, decimals)) for each in q],
                                           data.transpose(), unit)
            return self._row_aggregate('.Q' + str(round(q * 100, decimals)), data, unit)

    def std(self, axis=0, **kwargs):
        axis = _clean_axis(axis)
        if axis == 0:
            return self._rewrap(self.as_pandas().std(axis=axis, **kwargs))
        if axis == 1:
            data, unit = self._in_common_units('std')
            return self._row_aggregate('.std', data.std(axis=axis, **kwargs), unit)

    def sum(self, axis=0, **kwargs):
        axis = _clean_axis(axis)
        if axis == 0:
            return self._rewrap(self.as_pandas().sum(axis=axis, **kwargs))
        if axis == 1:
            data, unit = self._in_common_units('sum')
            return self._row_aggregate('.sum', data.sum(axis=axis, **kwargs), unit, use_prefix=True).to_simseries()
        if axis == 2:
            return self.sum(axis=1).sum(axis=0)

    def var(self, axis=0, **kwargs):
        axis = _clean_axis(axis)
        if axis == 0:
            raw = self.as_pandas().var(axis=axis, **kwargs)
            if len(raw) == len(self.columns):
                raw = self._scale_percent(raw, -1)
            units_ = {col: _power_units(unit, 2) for col, unit in zip(self.columns, self._units_list())}
            units_ = {col: units_.get(col) for col in raw.index}
            if len(set(units_.values())) == 1:
                units_ = list(units_.values())[0]
            return SimSeries(data=raw, units=units_, name=raw.name)
        if axis == 1:
            data, unit = self._in_common_units('var')
            return self._row_aggregate('.var', _by_hundred(data.var(axis=axis, **kwargs), -int(_is_percent(unit))),
                                       _power_units(unit, 2))

    def _in_common_units(self, operation, warn_if_not_possible=True):
        """
        Return this frame as pandas DataFrame with all the columns converted to
        the units of the first one, and that unit.

        If the units are not compatible the values are not converted, and the
        returned unit is None.
        """
        units_ = self._units_list()
        data = self.as_pandas()
        if len(set(units_)) <= 1:
            return data, units_[0] if len(units_) > 0 else None
        target = units_[0]
        if any(_is_unitless(unit) for unit in units_):
            possible = all(_is_unitless(unit) for unit in units_)
            if possible:
                return data, None
        else:
            possible = all(unit == target or _compatible(unit, target) for unit in units_)
        if not possible:
            if warn_if_not_possible:
                warn(f"`{operation}` along the rows of columns with not compatible units {units_}: "
                     "the values are used without conversion and the result has no units.")
            return data, None
        columns = [data.iloc[:, i] if unit == target else _converter(data.iloc[:, i], unit, target,
                                                                     print_conversion_path=self.verbose)
                   for i, unit in enumerate(units_)]
        data = _pd_concat([Series(column, index=data.index) for column in columns], axis=1)
        data.columns = self.columns
        return data, target

    def _row_aggregate(self, suffix, data, unit, use_prefix=False):
        """Wrap the result of an aggregation along the rows, naming it after the common part of the columns."""
        prefix = ''
        right, left = self.rename_right(inplace=False).columns, self.rename_left(inplace=False).columns
        if len(set(self.columns)) == 1:
            prefix = self.columns[0]
        elif len(set(right)) == 1:
            prefix = right[0]
        elif len(set(left)) == 1:
            prefix = left[0]
        elif use_prefix:
            common_l, common_r = commonprefix([str(c) for c in left]), commonprefix([str(c) for c in right])
            prefix = common_l if len(common_l) >= len(common_r) else common_r
        if isinstance(data, Series):
            data = data.to_frame()
        data.columns = [str(prefix) + s for s in suffix] if isinstance(suffix, list) else \
            [str(prefix) + suffix + ('' if i == 0 else '_' + str(i)) for i in range(len(data.columns))]
        params_ = self.params_
        params_['units'] = [unit] * len(data.columns)
        if len(data.columns) == 1:
            params_['name'] = data.columns[0]
        return self._class(data=data, **params_)

    def round(self, decimals=0, **kwargs):
        return self._class(data=self.as_pandas().round(decimals=decimals, **kwargs), **self.params_)

    def _get_by_filter(self, key):
        """
        ** helper function to __getitem__ method **

        try to get a filtered DataFrame or Series(.filter[key] )
        """
        if not isinstance(key, (SimSeries, Series)) and type(key) is not ndarray:
            raise TypeError("Filter must be a Series or Array")
        else:
            if str(key.dtype) != 'bool':
                raise TypeError("Filter dtype must be 'bool'")
        if len(key) == len(self):
            return self.loc[key]
        elif len(key) == len(self.columns):
            return self.iloc[:, [i for i in range(len(key)) if bool(key.values[i])]]
        else:
            raise ValueError('Filter wrong length ' + str(len(key)) + ' instead of ' + str(len(self)))

    def _get_by_criteria(self, key):
        """
        ** helper function to __getitem__ method **

        try to get a filtered DataFrame or Series(.filter[key] )
        """
        return self.filter(key)

    def _get_by_column(self, key):
        """
        ** helper function to __getitem__ method **

        try to get a column by column name(.__getitem__[key] )
        """
        pandas_df = self.as_pandas()
        if isinstance(key, str):
            if key in pandas_df.columns:
                return pandas_df.loc[:, key]
            raise KeyError(str(key) + ' is not a valid column name.')
        return pandas_df.__getitem__(key)

    def _get_by_index(self, key):
        """
        ** helper function to __getitem__ method **

        try to get a row by index value(.loc[key] ) or by position(.iloc[key] )
        """
        # if index is date try to undestand key as a date
        if type(self.index) is DatetimeIndex and type(key) not in [DatetimeIndex, Timestamp, int, float, ndarray]:
            try:
                return (self._get_by_dateIndex(key), True)
            except Exception:
                pass

        # try to find key by index value using .loc
        try:
            return (self.as_pandas().loc[key], True,)
        except Exception:
            # try to find key by index position using .iloc
            try:
                return (self.as_pandas().iloc[key], True,)
            except Exception:
                # try to find key as a column name using .loc and .iloc
                try:
                    return (self.as_pandas().loc[:, key], False,)
                except Exception:
                    try:
                        return (self.as_pandas().iloc[:, key], False,)
                    except Exception:
                        raise ValueError(' ' + str(key) + ' is not a valid index value or position.')

    def _get_by_dateIndex(self, key):
        """
        ** helper function to __getitem__ method **

        try to get a row by index value(.loc[key] ) or by position(.iloc[key] )
        """
        if type(self.index) is DatetimeIndex:
            if type(key) in [DatetimeIndex, Timestamp, datetime64, ndarray, dt.date]:
                try:
                    return self.as_pandas().loc[key]
                except Exception:
                    pass

            if type(key) is not str and (_is_date(key) or type(key) not in [DatetimeIndex, Timestamp]):
                try:
                    return self.as_pandas().loc[key]
                except Exception:
                    try:
                        return self.as_pandas().iloc[key]
                    except Exception:
                        pass

            if type(key) is str and len(
                    _multisplit(key, ('==', '!=', '>=', '<=', '<>', '><', '>', '<', '=', ' '))) == 1 and _is_date(key):
                try:
                    key = _date(key, speak=self.verbose)
                except Exception:
                    try:
                        key = _date(key, formatIN=_is_date(key, returnFormat=True), formatOUT='DD-MMM-YYYY', speak=self.verbose)
                    except Exception:
                        raise Warning('\n Not able to undertand the key as a date.\n')
                try:
                    return self.as_pandas().loc[key]
                except Exception:
                    pass

            if type(key) is str:
                keyParts = _multisplit(key, ('==', '!=', '>=', '<=', '<>', '><', '>', '<', '=', ' '))
                keySearch = ''
                datesDict = {}
                temporal = SimDataFrame(index=self.index, **self.params_)
                datesN = len(self)
                for P in range(len(keyParts)):
                    if _is_date(keyParts[P]):
                        keySearch += ' D' + str(P)
                        datesDict['D' + str(P)] = keyParts[P]
                        temporal.__setitem__('D' + str(P), DatetimeIndex([Timestamp(
                            _date(keyParts[P], formatIN=_is_date(keyParts[P], returnFormat=True, speak=self.verbose),
                                  formatOUT='YYYY-MMM-DD'))] * datesN).to_numpy())
                    else:
                        keySearch += ' ' + keyParts[P]
                datesFilter = temporal.filter(keySearch, return_filter=True)
                return self._class(self.as_pandas().iloc[datesFilter.array], **self.params_)

            else:
                return self._class(self.as_pandas().iloc[key], **self.params_)

    def _columns_name_and_units_to_MultiIndex(self):
        out = []  # out = {}
        units = self.get_units()
        if units is None or len(units) == 0:
            return self.columns  # there are not units, return column names as they are
        if len(self.columns) == 0:
            return self.columns  # is an empty DataFrame
        if isinstance(units, list):
            # Duplicate column names → units stored positionally
            for col, unit in zip(self.columns, units):
                out.append((col, unit))
        else:
            for col in self.columns:
                if col in units:
                    out.append((col, units[col]))  # out[col] = units[col]
                else:
                    out.append((col, None))  # out[col] = None
        out = MultiIndex.from_tuples(out)  # out = MultiIndex.from_tuples(out.items())
        return out

    def _DataFrame_with_MultiIndex(self):
        if self._ensure_transposed_exists():
            result = self.as_pandas().copy()
            units = []
            for i in result.index:
                if i in self.units:
                    units.append(self.units[i])
                else:
                    units.append('unitless')
            joker = ('*', '@', '$', '-', '%', '_', ' ')
            for unitsCol in [s + 'units' for s in joker] + [s + 'units' + s for s in joker] + [s + 'UNITS' for s in
                                                                                               joker] + [s + 'UNITS' + s
                                                                                                         for s in
                                                                                                         joker]:
                if unitsCol not in result.columns:
                    result[unitsCol] = units
                    break
                elif list(result[unitsCol]) == units:
                    break
            result.index.name = None
            return result
        else:
            result = self.to_dataframe()
            new_name = self._columns_name_and_units_to_MultiIndex()
            result.columns = new_name
            result.index = self.index
            return result

    def _repr_html_(self):
        """
        Return a html representation for a particular DataFrame, with Units.
        """
        return self._DataFrame_with_MultiIndex()._repr_html_()

    def get_keys(self, pattern=None):
        """
        Will return a tuple of all the key names in case.

        If the pattern variable is different from None only keys
        matching the pattern will be returned; the matching is based
        on fnmatch():
            Pattern     Meaning
            *           matches everything
            ?           matches any single character
            [seq]       matches any character in seq
            [!seq]      matches any character not in seq

        """
        if pattern is not None and type(pattern) not in [str, int, float]:
            raise TypeError(
                'pattern argument must be a string.\nreceived ' + str(type(pattern)) + ' with value ' + str(pattern))
        if type(pattern) in [int, float]:
            if pattern in self.columns:
                return self[pattern]
            else:
                raise KeyError("The requested key: " + str(pattern) + " is not present in this SimDataFrame.")
        if pattern is None:
            return list(self.columns)
        else:
            return list(fnmatch.filter(map(str, tuple(self.columns)), pattern))

    def find_keys(self, criteria=None):
        """
        Will return a tuple of all the key names in case.

        If criteria is provided, only keys matching the pattern will be returned.
        Accepted criterias can be:
            > well, group or region names.
              All the keys related to that name will be returned
            > attributes.
              All the keys related to that attribute will be returned
            > a fmatch compatible pattern:
                Pattern     Meaning
                *           matches everything
                ?           matches any single character
                [seq]       matches any character in seq
                [!seq]      matches any character not in seq

            additionally, ! can be prefixed to a key to return other keys but
            that particular one:
                '!KEY'     will return every key but not 'KEY'.
                           It will only work with a single key.
        """
        if criteria is None:
            return tuple(self.columns)
        keys = []
        if type(criteria) is str and len(criteria.strip()) > 0:
            if criteria.strip()[0] == '!' and len(criteria.strip()) > 1:
                keys = list(self.columns)
                keys.remove(criteria[1:])
                return tuple(keys)
            criteria = [criteria]
        elif type(criteria) is not list:
            try:
                criteria = list(criteria)
            except Exception:
                pass
        for key in criteria:
            if type(key) is str and key not in self.columns:
                if key in self.wells or key in self.groups or key in self.regions:
                    keys += list(self.get_keys('*' + self.name_separator + key))
                elif key in self.attributes:
                    keys += list(self.keygen(key, self.attributes[key]))
                else:
                    keys += list(self.get_keys(key))
            elif type(key) is str and key in self.columns:
                keys += [key]
            else:
                keys += list(self.find_keys(key))
        return tuple(keys)

    def _sync_units(self):
        """
        Synchronize _units_ list with current DataFrame columns.
        Called after inplace operations that modify columns.
        """
        if not isinstance(self._units_, list):
            # Convert dict to list if needed
            if isinstance(self._units_, dict):
                self._units_ = [self._units_.get(col) for col in self.columns]
            else:
                self._units_ = [None] * len(self.columns)
            return
        
        # Adjust _units_ list length to match columns
        if len(self._units_) < len(self.columns):
            # Columns added - extend with None
            self._units_.extend([None] * (len(self.columns) - len(self._units_)))
        elif len(self._units_) > len(self.columns):
            # Columns removed - truncate
            # We can't know which positions were removed, so we keep the first N units
            # This is a limitation - for accurate tracking, use non-inplace operations
            self._units_ = self._units_[:len(self.columns)]

    def _units_as_dict(self):
        """
        Helper to safely get units as a dict.
        Works with both list-based (new) and dict-based (legacy) units storage.
        
        Returns
        -------
        dict
            Dictionary mapping column names to units
        """
        if isinstance(self._units_, list):
            return {col: self._units_[i] for i, col in enumerate(self.columns)}
        elif isinstance(self._units_, dict):
            return self._units_.copy()
        else:
            return {col: None for col in self.columns}

    def get_units(self, items=None):
        """
        Returns units for specified columns or all columns.
        
        For unique column names: returns dict {column: unit}
        For duplicate column names: returns list [unit1, unit2, ...]

        Parameters
        ----------
        items : str, int, or iterable, optional
            - str: column name
            - int: column position
            - list/tuple: multiple column names or positions
            - None (default): return all units

        Returns
        -------
        dict or list or str
            - dict if no duplicate columns and items is None or contains names
            - list if duplicate columns or items contains positions
            - str if items is a single column name/position
        """
        cols = list(self.columns)
        
        # Ensure _units_ is initialized as a list
        if not isinstance(self._units_, list) or len(self._units_) != len(cols):
            object.__setattr__(self, '_units_', [None] * len(cols))
        
        # If no items specified, return all units
        if items is None:
            # Use the units property which returns dict or list based on duplicates
            result = self.units
            
            # Add index units if needed
            if isinstance(result, (dict, ColumnUnits)) and self.index_name is not None:
                if self.index_name not in result and self.index_units is not None:
                    # Convert to a plain dict so we can add the index key
                    if isinstance(result, ColumnUnits):
                        result = result.to_dict()
                    result[self.index_name] = self.index_units
            
            return result
        
        # Handle single item
        if isinstance(items, (str, int, integer)):
            items = [items]
        elif not isinstance(items, (list, tuple)):
            items = list(items)
        
        # Collect units for requested items
        units_result = {}
        has_positions = False
        
        for item in items:
            if isinstance(item, (int, integer)) and item not in cols:
                # Position-based access
                has_positions = True
                if 0 <= item < len(self._units_):
                    units_result[item] = self._units_[item]
            elif isinstance(item, str) or item in cols:
                # Name-based access (first match)
                if item in cols:
                    idx = cols.index(item)
                    units_result[item] = self._units_[idx]
                elif item == self.index_name:
                    units_result[item] = self.index_units
                else:
                    # Try pattern matching or special keys
                    matched_keys = self.get_keys(item) if hasattr(self, 'get_keys') else []
                    for key in matched_keys:
                        if key in cols:
                            idx = cols.index(key)
                            units_result[key] = self._units_[idx]
        
        # Return single value, dict, or list based on request
        if len(items) == 1 and not has_positions:
            return list(units_result.values())[0] if units_result else None
        
        return units_result

    def set_units(self, units, item=None):
        """
        Set units for columns using position-based storage (handles duplicate column names).

        Parameters
        ----------
        units : str, list, or dict
            - str: single unit to apply to specified item(s)
            - list: units for all columns (must match column count)
            - dict: {column_name: unit} mapping
        item : str, int, list, or None
            - str: column name to apply units to (uses first match if duplicates)
            - int: column position
            - list: list of column names or positions
            - None: apply to all columns (units must be list/dict)

        Raises
        ------
        ValueError
            when units can't be applied.
        TypeError
            when units or item has the wrong format.
        """
        if units is None and item is None:
            return None

        # Handle Series (convert to dict)
        if isinstance(units, (Series, SimSeries)):
            units = units.to_dict()

        # Handle ColumnUnits (convert to positional list)
        if isinstance(units, ColumnUnits):
            units = units.to_list()

        # Case 1: units is a list
        if isinstance(units, list):
            if item is not None:
                # list of units for list of items
                if hasattr(item, '__iter__') and not isinstance(item, str):
                    if len(item) != len(units):
                        raise ValueError("item and units lists must have same length")
                    for it, u in zip(item, units):
                        self.set_units(u, it)
                    return
                else:
                    raise TypeError("When units is a list, item must be a list or None")
            else:
                # list of units for all columns
                cols = self.index if self._ensure_transposed_exists() else self.columns
                if len(units) != len(cols):
                    # Column count changed (e.g. after groupby/set_index); truncate or pad
                    units = list(units)[:len(cols)] + [None] * max(0, len(cols) - len(units))
                object.__setattr__(self, '_units_', list(units))
                return

        # Case 2: units is a dict  
        if isinstance(units, dict):
            if item is not None:
                raise TypeError("When units is a dict, item must be None")
            
            cols = list(self.index if self._ensure_transposed_exists() else self.columns)
            
            # Decide if dict is {column:unit} or {unit:column}
            key_matches = sum(1 for k in units.keys() if k in cols)
            value_matches = sum(1 for v in units.values() if isinstance(v, str) and v in cols)
            
            if key_matches >= value_matches:
                # Dict is {column: unit}
                new_units = list(self._units_) if isinstance(self._units_, list) else [None] * len(cols)
                for col_name, unit in units.items():
                    # Find ALL positions with this column name (handles duplicates)
                    for i, col in enumerate(cols):
                        if col == col_name:
                            new_units[i] = unit.strip() if isinstance(unit, str) else unit
                object.__setattr__(self, '_units_', new_units)
            else:
                # Dict is {unit: column} - swap and recurse
                swapped = {v: k for k, v in units.items()}
                self.set_units(swapped)
            return

        # Case 3: units is a string
        if isinstance(units, str):
            units = units.strip().strip('[').strip(']')
            cols = list(self.index if self._ensure_transposed_exists() else self.columns)
            
            # Ensure _units_ is a proper list
            if not isinstance(self._units_, list):
                object.__setattr__(self, '_units_', [None] * len(cols))
            elif len(self._units_) < len(cols):
                # Extend the list to match new columns (preserves existing units)
                self._units_.extend([None] * (len(cols) - len(self._units_)))
            elif len(self._units_) > len(cols):
                # Columns were dropped - truncate units list
                self._units_ = self._units_[:len(cols)]
            
            if item is None:
                # Apply to all columns (or single column if only one exists)
                if len(cols) == 1:
                    self._units_[0] = units
                elif len(cols) > 1:
                    raise ValueError("Multiple columns exist; item parameter must be specified")
            elif isinstance(item, (int, integer)) and item not in cols:
                # Position-based assignment
                if 0 <= item < len(self._units_):
                    self._units_[item] = units
                else:
                    raise IndexError(f"Column position {item} out of range")
            elif isinstance(item, str) or (not isinstance(item, (list, ndarray)) and item in cols):
                # Name-based assignment (applies to FIRST match only for duplicates)
                if item in cols:
                    idx = cols.index(item)  # Find first occurrence
                    self._units_[idx] = units
                elif item == self.index.name or item in self.index.names:
                    # Index units handled separately
                    self.index_units = units
                else:
                    raise ValueError(f"Column '{item}' not found in DataFrame")
            elif hasattr(item, '__iter__'):
                # List of items
                for it in item:
                    self.set_units(units, it)
            else:
                raise TypeError(f"item must be str, int, list, or None, got {type(item)}")
            return

        # Case 4: units is None
        if units is None:
            # Setting to None/unitless
            if item is None:
                object.__setattr__(self, '_units_', [None] * len(self.columns))
            elif isinstance(item, int):
                self._units_[item] = None
            elif isinstance(item, str):
                cols = list(self.columns)
                if item in cols:
                    self._units_[cols.index(item)] = None
            return

        raise TypeError(f"units must be str, list, dict, or None; got {type(units)}")

    def keys_by_units(self):
        """
        returns a dictionary of the units present in the SimDataFrame as keys
        and a list of the columns that has that units.
        """
        kDic = {}
        for k, v in self.units.items():
            if v in kDic:
                kDic[v] += [k]
            else:
                kDic[v] = [k]
        return kDic

    def new_units(self, key, units):
        """Set or update units for a column by name or position.
        
        Parameters
        ----------
        key : str or int
            Column name or position
        units : str
            Unit string to assign
        """
        if isinstance(key, str):
            key = key.strip()
        if isinstance(units, str):
            units = units.strip()

        # Check if column exists and warn if overwriting
        if isinstance(key, str) and key in self.columns:
            cols = list(self.columns)
            idx = cols.index(key)
            if isinstance(self._units_, list) and idx < len(self._units_):
                old_unit = self._units_[idx]
                if old_unit is not None and old_unit != units and self.verbose:
                    logging.warning(f"Overwriting existing units for '{key}': {old_unit} -> {units}")
        
        # Use set_units for the actual assignment
        self.set_units(units, key)

    def is_key(self, Key):
        if type(Key) != str or len(Key) == 0:
            return False
        if Key in self.get_keys():
            return True
        else:
            return False

    def keygen(self, mainKeys=[], itemKeys=[]):
        """
        returns the combination of every key in keys with all the items.
        keys and items must be list of strings
        """
        if type(itemKeys) is str:
            itemKeys = [itemKeys]
        if type(mainKeys) is str:
            mainKeys = [mainKeys]
        ListOfKeys = []
        for k in mainKeys:
            k.strip(self.name_separator)
            if self.is_key(k):
                ListOfKeys.append(k)
            for i in itemKeys:
                i = i.strip(self.name_separator)
                if self.is_key(k + self.name_separator + i):
                    ListOfKeys.append(k + self.name_separator + i)
                elif k[0].upper() == 'W':
                    wells = self.get_wells(i)
                    if len(wells) > 0:
                        for w in wells:
                            if self.is_key(k + self.name_separator + w):
                                ListOfKeys.append(k + self.name_separator + w)
                elif k[0].upper() == 'R':
                    pass
                elif k[0].upper() == 'G':
                    pass
        return ListOfKeys

    def filter(self, conditions=None, **kwargs):
        """
        Returns a filtered SimDataFrame based on conditions argument.

        To filter over a column simply use the name of the column in the
        condition:
            'NAME>0'

        In case the column name has white spaces, enclose it in ' or " or [ ]:
            "'BLANK SPACE'>0"
            '"BLANK SPACE">0'
            '[BLANK SPACE]>0'

        To set several conditions together the operatos 'and' and 'or'
        are accepted:
            'NAME>0 and LAST>0'

        To filter only over the index set the condition directly:
            '>0'
        or use the key '.index' or '.i' to refer to the index of the SimDataFrame.

        To remove null values append '.notnull' to the column name:
            'NAME.notnull'
        To keep only null values append '.null' to the column name:
            'NAME'.null

        In case the filter criteria is applied on a DataFrame, not a Series,
        the resulting filter needs to be aggregated into a single column.
        By default, the aggregation criteria will return True if any of the
        columns is True.
        This aggregation behaviour can be changed to return True only if all
        the columns are True:
            'MULTIPLE_COLUMNS'.any  needs just one column True to return True
            'MULTIPLE_COLUMNS'.any  needs all the columns True to return True

        """
        from simpandas.common.filters import key_to_string

        unknown = set(kwargs) - {'return_string', 'return_filter', 'return_frame'}
        if len(unknown) > 0:
            raise TypeError("filter() got an unexpected keyword argument '" + "', '".join(sorted(unknown)) + "'")

        return_string = False
        if 'return_string' in kwargs:
            return_string = bool(kwargs['return_string'])
        return_filter = False
        if 'return_filter' in kwargs:
            return_filter = bool(kwargs['return_filter'])
        return_frame = False
        if 'return_frame' in kwargs:
            return_frame = bool(kwargs['return_frame'])
        if not return_filter and not return_string and 'return_frame' not in kwargs:
            return_frame = True

        special_operation = ['.notnull', '.null', '.isnull', '.abs']
        numpy_operation = ['.sqrt', '.log10', '.log2', '.log', '.ln']
        pandas_aggregation = ['.any', '.all']
        pandas_agg = ''
        last = ['']

        if type(conditions) is not str:
            if type(conditions) is not list:
                try:
                    conditions = list(conditions)
                except Exception:
                    raise TypeError('conditions argument must be a string.')
            conditions = ' and '.join(conditions)

        conditions = conditions.strip() + ' '

        # find logical operators and translate to correct key
        and_or_not = False
        if ' and ' in conditions:
            conditions = conditions.replace(' and ', ' & ')
        if ' or ' in conditions:
            conditions = conditions.replace(' or ', ' | ')
        if ' not ' in conditions:
            conditions = conditions.replace(' not ', ' ~ ')
        if '&' in conditions:
            and_or_not = True
        elif '|' in conditions:
            and_or_not = True
        elif '~' in conditions:
            and_or_not = True

        # create Pandas compatible condition string
        filter_str = ' ' + '(' * and_or_not
        key = ''
        cond, oper = '', ''
        i = 0
        while i < len(conditions):

            # catch logital operators
            if conditions[i] in ['&', "|", '~']:
                filter_str, key, pandas_agg = key_to_string(filter_str, key, pandas_agg, special_operation, numpy_operation, pandas_aggregation, caller=self, conditions=conditions)
                filter_str = filter_str.rstrip()
                auto = ' self.as_pandas().index' if last[-1] in ['(', 'cond', 'oper'] else ''
                filter_str += auto + ' )' + pandas_agg + ' ' + conditions[i] + '('
                last.append('log')
                pandas_agg = ''
                i += 1
                continue

            # catch enclosed strings
            if conditions[i] in ['"', "'", '[']:
                if conditions[i] in ['"', "'"]:
                    try:
                        f = conditions.index(conditions[i], i + 1)
                    except Exception:
                        raise ValueError('wrong syntax, closing ' + conditions[i] + ' not found in:\n   ' + conditions)
                else:
                    try:
                        f = conditions.index(']', i + 1)
                    except Exception:
                        raise ValueError("wrong syntax, closing ']' not found in:\n   " + conditions)
                if f > i + 1:
                    key = conditions[i + 1:f]
                    last.append('key')
                    filter_str, key, pandas_agg = key_to_string(filter_str, key, pandas_agg, special_operation, numpy_operation, pandas_aggregation, caller=self, conditions=conditions,
                                                                quoted=conditions[i] != '[')
                    i = f + 1
                    continue

            # pass blank spaces
            if conditions[i] == ' ':
                had_key = len(key) > 0
                filter_str, key, pandas_agg = key_to_string(filter_str, key, pandas_agg, special_operation, numpy_operation, pandas_aggregation, caller=self, conditions=conditions)
                if had_key:
                    last.append('key')
                if len(filter_str) > 0 and filter_str[-1] != ' ':
                    filter_str += ' '
                i += 1
                continue

            # pass parenthesis
            if conditions[i] in ['(', ')']:
                if conditions[i] == ')' and filter_str.rstrip()[-1] == '(':
                    filter_str = filter_str.rstrip()[:-1]
                    last.pop()
                else:
                    if key == '' and last[-1] in ['cond', 'oper']:
                        key = 'self.as_pandas().index'
                    filter_str, key, pandas_agg = key_to_string(filter_str, key, pandas_agg, special_operation, numpy_operation, pandas_aggregation, caller=self, conditions=conditions)
                    filter_str += conditions[i]
                    last.append(conditions[i])
                i += 1
                continue

            # catch conditions
            if conditions[i] in ['=', '>', '<', '!']:
                cond = ''
                f = i + 1
                while conditions[f] in ['=', '>', '<', '!']:
                    f += 1
                cond = conditions[i:f]
                if cond == '=':
                    cond = '=='
                elif cond in ['=>', '=<', '=!']:
                    cond = cond[::-1]
                elif cond in ['><', '<>']:
                    cond = '!='
                if key == '' and last[-1] not in ['key']:
                    key = 'self.as_pandas().index'
                filter_str, key, pandas_agg = key_to_string(filter_str, key, pandas_agg, special_operation, numpy_operation, pandas_aggregation, caller=self, conditions=conditions)
                filter_str = filter_str.rstrip()
                filter_str += ' ' + cond
                last.append('cond')
                i += len(cond)
                continue

            # catch names patterns, like WOPR* or *:P1, the '*' is not a product in them
            if conditions[i] == '*' and key not in self.columns and (key != '' or last[-1] not in ['key', ')']):
                f = i + 1
                while conditions[f] not in ' =<>!()&|~+-/%^"\'':
                    f += 1
                pattern = key + conditions[i:f]
                suffix = next((each for each in special_operation + numpy_operation + pandas_aggregation
                               if pattern.endswith(each)), '')
                name = pattern[:len(pattern) - len(suffix)]
                if len(name.strip('*')) > 0 and len(self.find_keys(name)) > 0:
                    key = pattern
                    i = f
                    continue

            # catch operations
            if conditions[i] in ['+', '-', '*', '/', '%', '^']:
                oper = ''
                f = i + 1
                while conditions[f] in ['+', '-', '*', '/', '%', '^']:
                    f += 1
                oper = conditions[i:f]
                oper = oper.replace('^', '**')
                if key == '' and last[-1] not in ['key', ')']:
                    key = 'self.as_pandas().index'
                filter_str, key, pandas_agg = key_to_string(filter_str, key, pandas_agg, special_operation, numpy_operation, pandas_aggregation, caller=self, conditions=conditions)
                filter_str = filter_str.rstrip()
                filter_str += ' ' + oper
                last.append('oper')
                i += len(oper)
                continue

            # catch other characters
            else:
                key += conditions[i]
                i += 1
                continue

        # clean up
        filter_str = filter_str.strip()
        # check missing key, means .index by default
        if filter_str[0] in ['=', '>', '<', '!']:
            filter_str = 'self.as_pandas().index ' + filter_str
        elif filter_str[-1] in ['=', '>', '<', '!']:
            filter_str = filter_str + ' self.as_pandas().index'
        # close last parethesis and aggregation
        filter_str += ' )' * bool(and_or_not + bool(pandas_agg)) + pandas_agg
        # open parenthesis for aggregation, if needed
        if not and_or_not and bool(pandas_agg):
            filter_str = '(' + filter_str

        ret_tuple = []
        if return_string:
            ret_tuple += [filter_str]
        if return_filter or return_frame:
            try:
                filter_array = eval(filter_str)
            except Exception as error:
                raise ValueError("not possible to evaluate the filter conditions:\n   " + conditions) from error
        if return_filter:
            ret_tuple += [filter_array]
        if return_frame:
            filtered = self.as_pandas()[filter_array]
            ret_tuple += [self._rewrap(filtered)]

        if len(ret_tuple) == 1:
            return ret_tuple[0]
        else:
            return tuple(ret_tuple)




    def sort_values(self, by=None, axis='--auto', ascending=True, inplace=False, kind='quicksort', na_position='last',
                    ignore_index=False, key=None):
        """
        Sort the SimDataFrame by the values along rows or columns.

        Parameters
        ----------
        by : str or list of str, optional
            Name(s) of the column(s) to sort by when ``axis=0`` (or of the
            row(s)/index label(s) to sort by when ``axis=1``).
        axis : {0, 'index', 1, 'columns', '--auto'}, default '--auto'
            Axis to sort along. With the default ``'--auto'`` and no
            ``by``:
            - a single-row, multi-column frame is sorted by that row's
              values (equivalent to ``axis=1``);
            - a multi-row, single-column frame is sorted by that column's
              values (equivalent to ``axis=0, by=<that column>``);
            - otherwise it falls back to ``axis=0`` (sort by index).
        ascending : bool or list of bool, default True
            Sort ascending vs. descending; use a list matching ``by`` for
            per-column order.
        inplace : bool, default False
            If True, sort in place and return None.
        kind : {'quicksort', 'mergesort', 'heapsort', 'stable'}, default 'quicksort'
            Sorting algorithm, forwarded to numpy.
        na_position : {'first', 'last'}, default 'last'
            Where to place NaN values.
        ignore_index : bool, default False
            If True, the resulting index is relabelled 0, 1, ..., n-1.
        key : callable, optional
            Function applied to the values before sorting.

        Returns
        -------
        SimDataFrame or None
            A new sorted SimDataFrame with units preserved (or ``None`` if
            ``inplace=True``).
        """
        axis = _clean_axis(axis)
        if by is None and axis == '--auto':
            if len(self.index) == 1 and len(self.columns) > 1:
                result = SimDataFrame(data=self.as_pandas().T[self.as_pandas().T.columns[0]].sort_values(axis=0,
                                                                                       ascending=ascending,
                                                                                       inplace=False,
                                                                                       kind=kind,
                                                                                       na_position=na_position,
                                                                                       ignore_index=ignore_index,
                                                                                       key=key).T,
                                      **self.params_)
                if inplace:
                    self = result
                    return None
                else:
                    return result
            elif len(self.index) > 1 and len(self.columns) == 1:
                if inplace:
                    super().sort_values(by=self.columns[0], axis=0, ascending=ascending, inplace=inplace, kind=kind,
                                        na_position=na_position, ignore_index=ignore_index, key=key)
                    return None
                else:
                    return SimDataFrame(
                        data=self.as_pandas().sort_values(by=self.columns[0], axis=0, ascending=ascending, inplace=inplace,
                                                 kind=kind, na_position=na_position, ignore_index=ignore_index,
                                                 key=key), **self.params_)
            else:
                if axis == '--auto':
                    axis = 0
                if inplace:
                    super().sort_values(axis=axis, ascending=ascending, inplace=inplace, kind=kind,
                                        na_position=na_position, ignore_index=ignore_index, key=key)
                    return None
                else:
                    return SimDataFrame(
                        data=self.as_pandas().sort_values(axis=axis, ascending=ascending, inplace=inplace, kind=kind,
                                                 na_position=na_position, ignore_index=ignore_index, key=key),
                        **self.params_)
        else:
            if axis == '--auto':
                axis = 0
            if inplace:
                super().sort_values(by=by, axis=axis, ascending=ascending, inplace=inplace, kind=kind,
                                    na_position=na_position, ignore_index=ignore_index, key=key)
                return None
            else:
                return SimDataFrame(
                    data=self.as_pandas().sort_values(by=by, axis=axis, ascending=ascending, inplace=inplace, kind=kind,
                                             na_position=na_position, ignore_index=ignore_index, key=key),
                    **self.params_)

    def melt(self, *args, **kwargs):
        """
        Unpivot the SimDataFrame from wide to long format.

        When any of the arguments that select columns is provided (`id_vars`,
        `value_vars`, `col_level`, `ignore_index`) this method behaves as
        pandas.DataFrame.melt. Otherwise the columns names are splitted into
        `attribute` and `item`, and a column with the units is added if the
        columns have different units.
        """
        if len(args) > 0 or any(key in kwargs for key in ('id_vars', 'value_vars', 'col_level', 'ignore_index')):
            result = self.as_dataframe().melt(*args, **kwargs)
            own_units = self._units_as_dict()
            new_units = {col: own_units.get(col) for col in result.columns}
            var_name, value_name = result.columns[-2:]
            values_units = {own_units.get(col) for col in result[var_name].unique()}
            new_units[value_name] = list(values_units)[0] if len(values_units) == 1 else None
            params_ = self.params_
            params_['units'] = [new_units[col] for col in result.columns]
            params_['index_name'], params_['index_units'] = None, None
            return SimDataFrame(data=result, **params_)
        from simpandas.common.shape import melt
        melted = melt(self, full_output=False, **kwargs)
        if len(melted[melted.columns[-1]].unique()) == 1:
            params_ = self.params_
            params_['units'] = {melted.columns[0]: melted[melted.columns[-1]].unique()[0]}
            return SimDataFrame(data=melted.iloc[:, :-1], **params_)
        else:
            return melted

    def slope(self, x=None, y=None, axis=None, window=None, slope=True, intercept=False):
        """
        Calculates the slope of column Y vs column X or vs index if 'x' is None

        Parameters
        ----------
        x : str, optional
            The name of the column to be used as X.
            If None, the index of the DataFrame will be used as X.
            The default is None.
        y : str, optional
            The name of the column to be used as Y.
            If None, the first argument will be considered as Y (not as X).
            The default is None.
        window : int, float or str, optional
            The half-size of the rolling window to calculate the slope.
            if None : the slope will be calculated from the entire dataset.
            if int : window rows before and after of each row will be used to calculate the slope
            if float : the window size will be variable, with window values of X arround each row's X. Not compatible with datetime columns
            if str : the window string will be used as timedelta arround the datetime X
            The default is None.
        slope : bool, optional
            Set it True to return the slope of the linear fit. The default is True.
        intercept : bool, optional
            Set it True to return the intersect of the linear fit. The default is False.
        if both slope and intercept are True, a tuple of both results will be returned

        Returns
        -------
        numpy array
            The array containing the desired output.

        """
        axis = _clean_axis(axis)
        if axis == 1:
            return self.transpose().slope(x=x, y=y, axis=0, window=window, slope=slope, intercept=intercept).transpose()

        params_ = self.params_
        # the columns used as Y
        own_units = dict(zip(self.columns, self._units_list()))
        if x is not None and hashable(x) and x in self.columns:
            x_units = 'days' if 'datetime' in str(self.as_pandas()[x].dtype) else own_units[x]
        else:
            x_units = 'days' if isinstance(self.index, DatetimeIndex) else self.index_units
        y_columns = [col for col in self.columns if not (hashable(x) and x is not None and col == x)]
        if y is not None and hashable(y) and y in self.columns:
            y_columns = [y]
        frame = self
        if slope and not intercept and not _is_unitless(x_units):
            # the slope of a length against another length has no units only if both are in the same units
            to_x_units = {col: x_units for col in y_columns if own_units[col] != x_units and
                          not _is_unitless(own_units[col]) and _compatible(own_units[col], x_units)}
            if to_x_units:
                frame = self.to(to_x_units)
                own_units.update(to_x_units)
        slope_df = _slope(df=frame, x=x, y=y, window=window, slope=slope, intercept=intercept)
        if slope and intercept:  # the coefficients as provided by numpy.polyfit
            return slope_df

        name = 'slope_of_' if slope else 'intercept_of_'
        new_units = {}
        for col in y_columns:
            unit = own_units[col]
            new_units[name + str(col)] = _ratio_units(unit, x_units) if slope else None if _is_unitless(unit) else unit
        params_['units'] = new_units
        slope_df = asarray(slope_df)
        if slope_df.ndim < 2 and len(slope_df.ravel()) == len(new_units) != len(self):
            slope_df = broadcast_to(slope_df.ravel(), (len(self), len(new_units)))  # single slope for all the rows
        return SimDataFrame(data=slope_df, index=self.index, columns=list(new_units), **params_)

    def plot(self, y=None, x=None, others=None, figsize=None, dpi=None, labels=None, **kwargs):
        """
        wrapper of Pandas plot method, with some superpowers

        Parameters
        ----------
        y : string, list or index; optional
            Column name to plot. The default is None.
        x : string, optional
            The columns to be used for x coordinates. The default is the index.
        others : SimDataFrame, SimSeries, DataFrame or Series; optional
            Other Frames to include in the plot, for the same selected columns. The default is None.
        figsize : (float, float), optional
            Width, height in inches.
            It will be passed to matplotlib.pyplot.figure to create the figure.
            Only valid for a new figure ('figure' keyword not found in kwargs).
        dpi : float, optional
            The resolution of the figure in dots-per-inch.
            It will be passed to matplotlib.pyplot.figure to create the figure.
            Only valid for a new figure ('figure' keyword not found in kwargs).
        labels : list of str, optional
            Override the legend labels for the plotted columns.  The list must
            have the same length as the number of columns being plotted (``y``).
            A single string is also accepted when only one column is plotted.
            When ``others`` is provided this parameter labels only ``self``;
            use the ``labels`` kwarg with length ``len(others)+1`` for
            per-source labelling across multiple frames.
        xMin, xMin, yMin, yMax : as per values of X or Y axes.
            A shorcut to xlim and ylim matplotlib keywords,
            must be provided as keyword arguments.
        **kwargs : matplotlib_keyword='paramenter'
            any other keyword argument for matplolib.

        Returns
        -------
        matplotlib AxesSubplot.
        """
        y = self.columns if y is None else [y] if type(y) is str else y
        y = [i for i in y if i != x] if x is not None else y

        if 'xMin' in kwargs:
            if 'xlim' in kwargs:
                kwargs['xlim'] = (kwargs['xMin'], kwargs['xlim'][1])
            else:
                kwargs['xlim'] = (kwargs['xMin'], None)
            del kwargs['xMin']
        if 'xMax' in kwargs:
            if 'xlim' in kwargs:
                kwargs['xlim'] = (kwargs['xlim'][0], kwargs['xMax'])
            else:
                kwargs['xlim'] = (None, kwargs['xMax'])
            del kwargs['xMax']
        if 'yMin' in kwargs:
            if 'ylim' in kwargs:
                kwargs['ylim'] = (kwargs['yMin'], kwargs['ylim'][1])
            else:
                kwargs['ylim'] = (kwargs['yMin'], None)
            del kwargs['yMin']
        if 'yMax' in kwargs:
            if 'ylim' in kwargs:
                kwargs['ylim'] = (kwargs['ylim'][0], kwargs['yMax'])
            else:
                kwargs['ylim'] = (None, kwargs['yMax'])
            del kwargs['yMax']

        if type(others) is str:
            marker = [m for m in '.,ov^<>12348spP*hH+xXDd|_' if m in others]
            if len(marker) > 0:
                kwargs['marker'] = marker[0]
            linestyle = [l for l in ['--', '-', '-.', ':'] if l in others]
            if len(linestyle) > 0:
                kwargs['linestyle'] = linestyle[0]
            else:
                kwargs['linestyle'] = 'None'
            color = [c for c in 'bgrcmykw' if c in others]
            if len(color) > 0:
                if 'marker' in kwargs:
                    kwargs['markerfacecolor'] = color[0]
                kwargs['color'] = color[0]
            others = None

        if figsize is not None or dpi is not None:
            if 'figure' not in kwargs and 'ax' not in kwargs:
                kwargs['figure'], kwargs['ax'] = plt.subplots(figsize=figsize, dpi=dpi)

        # Merge legacy kwargs['labels'] into the named parameter (backward compat)
        if labels is None and 'labels' in kwargs:
            labels = kwargs.pop('labels')

        # Normalise to list and validate length
        _labels = None
        if labels is not None:
            if not isinstance(labels, list):
                labels = [labels]
            if len(labels) == len(y):
                _labels = labels

        labels = _labels
        if others is None:
            if 'ylabel' not in kwargs:
                ylabel_parts = []
                for yi in y:
                    unit = self.get_units(yi)
                    if isinstance(unit, dict):
                        unit = unit.get(yi)
                    ylabel_parts.append(str(yi) + (' [' + str(unit) + ']' if unit is not None else ''))
                kwargs['ylabel'] = ('\n').join(ylabel_parts)
            if x is not None:
                if x in self.columns:
                    _ax = kwargs.get('ax')
                    if _ax is not None:
                        _leg = _ax.get_legend()
                        if _leg is not None and not hasattr(_leg, 'legendHandles'):
                            _leg.legendHandles = getattr(_leg, 'legend_handles', [])
                    if labels is None:
                        fig = self.as_pandas().plot(x=x, y=y, **kwargs)
                    else:
                        col_map = dict(zip(list(y), labels))
                        fig = self.as_pandas().rename(columns=col_map).plot(x=x, y=labels, **kwargs)
                    plt.tight_layout()
                    return fig
                else:
                    raise ValueError("Required 'x', " + str(x) + " is not a column name in this SimDataFrame")
            else:
                _ax = kwargs.get('ax')
                if _ax is not None:
                    _leg = _ax.get_legend()
                    if _leg is not None and not hasattr(_leg, 'legendHandles'):
                        _leg.legendHandles = getattr(_leg, 'legend_handles', [])
                if labels is None:
                    fig = self[y].as_pandas().plot(**kwargs)
                else:
                    col_map = dict(zip(list(y), labels))
                    fig = self[y].as_pandas().rename(columns=col_map).plot(**kwargs)
                plt.tight_layout()
                return fig
        else:
            if type(others) not in (list, tuple):
                others = [others]
            if len(others) > 10 and 'legend' not in kwargs:
                kwargs['legend'] = False
            if 'labels' in kwargs:
                if type(kwargs['labels']) is list:
                    if len(kwargs['labels']) == len(others) + 1:
                        if len(y) == 1:
                            labels = [(la if type(la) is list else [str(la)]) for la in kwargs['labels']]
                        else:
                            labels = [(la if type(la) is list else [str(ys) + ' ' + str(la) for ys in y]) for la in
                                      kwargs['labels']]
                del kwargs['labels']
            if 'ax' in kwargs and kwargs['ax'] is not None:
                if labels is None:
                    kwargs['ax'] = self.plot(y=y, x=x, others=None, **kwargs)
                else:
                    kwargs['ax'] = self.plot(y=y, x=x, others=None, label=labels[0], **kwargs)
            else:
                fig = self.plot(y=y, x=x, others=None, **kwargs)
                kwargs['ax'] = fig

            labcount = 0
            for oth in others:
                labcount += 1
                if type(oth) in (SimDataFrame, SimSeries):
                    newY = [ny for ny in self.columns if ny in oth]
                    if labels is None:
                        kwargs['ax'] = oth[newY].to(self.get_units()).plot(y=y, x=x, others=None, **kwargs)
                    else:
                        kwargs['ax'] = oth[newY].to(self.get_units()).plot(y=y, x=x, others=None,
                                                                           label=labels[labcount], **kwargs)
                elif isinstance(oth, DataFrame):
                    newY = [ny for ny in self.columns if ny in oth]
                    if labels is None:
                        kwargs['ax'] = oth[newY].plot(**kwargs)
                    else:
                        kwargs['ax'] = oth[newY].plot(label=labels[labcount], **kwargs)
                elif isinstance(oth, Series):
                    if labels is None:
                        kwargs['ax'] = oth.plot(**kwargs)
                    else:
                        kwargs['ax'] = oth.plot(label=labels[labcount], **kwargs)
                else:
                    raise TypeError("others must be SimDataFrame, DataFrame, SimSeries or Series")
            return kwargs['ax']

    def to_SimationResults(self):
        """
        loads the current frame into a SimulationResults excelObject.

        return XLSX instance from Simulation Results
        """
        from datafiletoolbox.SimulationResults.excelObject import XLSX
        return XLSX(frames=self)

    def well_status(self, inplace=False):
        """
        define if a well if producer or injector at each row

        Parameters
        ----------
        inplace : bool, optional
            apply the results to the original dataframe. The default is False.

        Returns
        -------
        SimDataFrame
            with a new categorical column for each well 'WSTATUS'
            containing the string 'PRODUCER' or 'INJECTOR'.

        """
        result = self if inplace else self.copy()
        data = self.as_pandas()

        def flowing(pattern):
            """Count how many of the vectors of the well are not zero, at each row."""
            columns = [col for col in data.columns if fnmatch.fnmatchcase(str(col), pattern)]
            values = data[columns].fillna(0)
            return (values != 0).sum(axis=1)

        for w in self.wells:
            producing = flowing('W?PR*' + self.name_separator + str(w))
            injecting = flowing('W?IR*' + self.name_separator + str(w))
            status = Series(None, index=data.index, dtype=object)
            status[(producing > injecting).to_numpy()] = 'PRODUCER'
            status[(producing < injecting).to_numpy()] = 'INJECTOR'
            result['WSTATUS' + self.name_separator + str(w)] = status.ffill().bfill().astype('category').array
        if not inplace:
            return result
