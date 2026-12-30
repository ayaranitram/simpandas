# -*- coding: utf-8 -*-
"""
Created on Sun Oct 11 11:14:32 2020

@author: MartÃ­n Carlos Araya <martinaraya@gmail.com>
"""

__version__ = '0.93.0'
__release__ = 20261014
__all__ = ['SimBasics']

import fnmatch
import logging
from pandas import DataFrame, DatetimeIndex, MultiIndex, Series, concat, to_datetime, date_range
from numpy import array, nan, log as np_log, log2 as np_log2, log10 as np_log10, append as np_append, diff as np_diff, \
    minimum as np_minimum, maximum as np_maximum, cumsum as np_cumsum
from sys import getsizeof
from warnings import warn

from .common.lazy_unyts import is_Unit, units, convertible as _convertible, unit_inverse as _unit_inverse, unitless_names as _unitless_names

from .indexer import _SimLocIndexer, _iSimLocIndexer
from .common.compat import concat_compat
from .common.daterelated import days_in_year, real_year, days_in_month, check_day, check_month
from .common.math import znorm as _znorm, minmaxnorm as _minmaxnorm, jitter as _jitter
from .common.renamer import right as _right, left as _left, common_rename as _common_rename
from .common.helpers import clean_axis as _clean_axis, hashable
from .common.units import ColumnUnits
from .common.unit_operations import other_quantity as _other_quantity, is_ratio as _is_ratio, is_unitless as _is_unitless, \
    set_method_units as _set_method_units, compatible as _compatible, is_percent as _is_percent, by_hundred as _by_hundred, \
    unit_value as _unit_value, ratio_units as _ratio_units, units_operation as _units_operation

logging.basicConfig(level=logging.INFO)


_REFLECTED_METHODS = {'+': 'radd', '-': 'rsub', '*': 'rmul', '/': 'rtruediv', '//': 'rfloordiv', '%': 'rmod', '**': 'rpow'}
_COMPARISON_METHODS = {'==': 'eq', '!=': 'ne', '>=': 'ge', '<=': 'le', '>': 'gt', '<': 'lt'}


class SimType(type):
    def __repr__(self):
        """Return class name for pretty printing.

        Used by the metaclass to make the representation of the type readable.
        """
        return self.__name__


class SimBasics(object, metaclass=SimType):
    """
    Mixin class providing common functionality for SimDataFrame and SimSeries.

    This class contains shared methods and properties used by both SimDataFrame
    and SimSeries, including unit handling, metadata management, and common
    operations that preserve units through pandas transformations.

    Notes
    -----
    SimBasics uses a custom metaclass (SimType) to enable dynamic type checking
    and method wrapping for unit-aware operations.
    """

    def __contains__(self, item):
        """Membership test against columns or index name.

        ``item in obj`` returns ``True`` if ``item`` matches a column label, an
        index value or the index name itself.  This mirrors pandas behaviour
        but also allows checking the index name string.
        """
        if item in self.columns:
            return True
        elif item in self.index:
            return True
        elif item == self.index.name:
            return True
        else:
            return False

    @property
    def labels(self):
        """Axis labels taking ``_transposed_`` into account.

        The property returns ``self.columns`` normally or ``self.index`` when the
        object has been transposed via the custom ``.T`` implementation.
        """
        # Defensive initialization for _transposed_ in case pandas operations created this without it
        if not hasattr(self, '_transposed_'):
            object.__setattr__(self, '_transposed_', False)
        return self.index if self._transposed_ else self.columns

    def _ensure_transposed_exists(self):
        """Ensure _transposed_ attribute exists (defensive for pandas operations).
        
        Some pandas operations may create new instances without calling __init__,
        which can leave _transposed_ uninitialized. This helper ensures it exists.
        """
        if not hasattr(self, '_transposed_'):
            object.__setattr__(self, '_transposed_', False)
        return self._transposed_

    def _rewrap(self, result, axis=0):
        """Wrap a pandas result back into the appropriate Sim type with metadata.

        Handles DataFrame -> SimDataFrame, Series -> SimSeries, and passes
        through scalars and other types unchanged.

        ``axis`` is the one used to calculate a Series: 0 if it has one value
        per column, 1 if it has one value per row.
        """
        import pandas as pd
        from .frame import SimDataFrame
        from .series import SimSeries
        if isinstance(result, pd.DataFrame):
            wrapped = SimDataFrame(data=result, **self.params_)
            try:
                parent_units = self.get_units()
                if isinstance(parent_units, dict):
                    wrapped.set_units({c: parent_units.get(c, None)
                                       for c in wrapped.columns if c in parent_units})
            except Exception:
                pass
            return wrapped
        if isinstance(result, pd.Series):
            params = self.params_.copy()
            if self._is_frame() and axis in (0, 'index', 'rows') and \
                    result.name not in self.columns and len(result) > 0 and \
                    all(label in self.columns for label in result.index):
                # one value per column, as returned by the aggregations: each one keeps the units of its column
                column_units = dict(zip(self.columns, self._units_list()))
                column_units = {label: column_units[label] for label in result.index}
                params['units'] = column_units if len(set(column_units.values())) > 1 else \
                    list(column_units.values())[0]
                params.pop('name', None)
                params['index_name'], params['index_units'] = None, None
                return SimSeries(data=result, **params)
            try:
                unit_str = self.get_units_string(result.name)
                if isinstance(unit_str, str) and unit_str != 'unitless':
                    params['units'] = unit_str
                else:
                    params['units'] = None
            except Exception:
                params['units'] = None
            if 'name' in params:
                del params['name']
            return SimSeries(data=result, **params)
        return result

    def _scale_percent(self, values, power):
        """
        Multiply by 100 raised to ``power`` the part of ``values`` that corresponds
        to a percentage in this object: -1 to get fractions, and 1 for percentages.

        ``values`` is a pandas object with the columns of this frame or the
        index of this series, or a single value.
        """
        if self._is_frame():
            columns = [i for i, unit in enumerate(self._units_list()) if _is_percent(unit)]
            if len(columns) == 0:
                return values
            if isinstance(values, DataFrame):
                return concat([_by_hundred(values.iloc[:, i], power) if i in columns else values.iloc[:, i]
                               for i in range(len(values.columns))], axis=1)
            return Series([_by_hundred(value, power) if i in columns else value for i, value in enumerate(values)],
                          index=values.index, name=values.name)
        if type(self.units) is dict:
            if isinstance(values, Series) and any(_is_percent(unit) for unit in self.units.values()):
                return Series([_by_hundred(value, power) if _is_percent(self.units.get(item)) else value
                               for item, value in values.items()], index=values.index, name=values.name)
            return values
        return _by_hundred(values, power) if _is_percent(self.units) else values

    def _reverse(self):
        """Return a copy of this object with the ``_reverse_`` flag toggled.

        This is used internally by certain operations that invert the sense of
        names or units.  The object itself is never modified, otherwise an
        expression like ``5 + df`` would alter later operations with ``df``.
        """
        reversed_ = self.copy()
        reversed_._reverse_ = not self._reverse_
        return reversed_

    @staticmethod
    def _alignment_fill(other, fill_value):
        """Return ``fill_value`` only if ``other`` has an index to align to.

        ``series + series`` fills the labels missing in one of the operands.
        A plain number or a Unit is never misaligned, so there a NaN has to
        remain NaN.
        """
        return fill_value if isinstance(other, (Series, DataFrame)) else None

    @property
    def _SimParameters(self) -> dict:
        """Alias for :pyattr:`params_`.

        Some internal routines expect ``_SimParameters``; this property simply
        forwards to the canonical ``params_`` dictionary used for metadata
        propagation.
        """
        return self.params_

    @property
    def loc(self) -> _SimLocIndexer:
        """Custom ``.loc`` indexer handling unit conversion and metadata.

        Returns a fresh ``_SimLocIndexer`` instance bound to this object.
        """
        return _SimLocIndexer("loc", self)

    @property
    def iloc(self) -> _iSimLocIndexer:
        """Position-based indexer analogous to pandas ``.iloc``.

        The returned ``_iSimLocIndexer`` converts results back to Sim objects
        and performs unit-aware assignment.
        """
        return _iSimLocIndexer("iloc", self)

    @property
    def units(self):
        """Return units as dict (no duplicates) or list (has duplicates).

        The internal ``_units_`` attribute is stored as a list parallel to columns.
        This property returns:
        - dict {column: unit} when all column names are unique (backward compatible)
        - list [unit, unit, ...] when duplicate column names exist (position-based)
        - For Series with string units, returns the string directly
        """
        # Some pandas internals may materialize subclass instances without
        # calling our __init__. Ensure _units_ always exists.
        if not hasattr(self, '_units_'):
            labels = list(self.labels) if hasattr(self, 'labels') else []
            object.__setattr__(self, '_units_', [None] * len(labels))

        # Handle string units (for Series)
        if isinstance(self._units_, str):
            return self._units_
        
        # Handle list units (standard storage)
        if isinstance(self._units_, list):
            labels = list(self.labels)
            # Keep positional units aligned with current axis labels.
            if len(self._units_) < len(labels):
                self._units_.extend([None] * (len(labels) - len(self._units_)))
            elif len(self._units_) > len(labels):
                object.__setattr__(self, '_units_', self._units_[:len(labels)])
            return ColumnUnits(labels, self._units_)
        
        # Handle legacy dict storage (convert to list internally)
        if isinstance(self._units_, dict):
            labels = list(self.labels)
            units_list = [self._units_.get(label, None) for label in labels]
            object.__setattr__(self, '_units_', units_list)
            return ColumnUnits(labels, units_list)
        
        # Fallback: empty ColumnUnits
        return ColumnUnits()

    @units.setter
    def units(self, units) -> None:
        # `set_units` implementations in subclasses no longer accept `inplace`
        # (the parameter was removed).  Call without keyword to avoid errors.
        self.set_units(units)

    def isna(self):
        """Return boolean mask of missing values using underlying pandas object.
        """
        return self.as_pandas().isna()

    def concat(self, objs, axis=0, join='outer', ignore_index=False,
               keys=None, levels=None, names=None, verify_integrity=False,
               sort=False, copy=True, squeeze=True):
        """
        wrapper of pandas.concat enhanced with units support

        Return:
            SimDataFrame
        """
        from .common.merger import concat as _concat
        from .frame import SimDataFrame, SimSeries
        from pandas import DataFrame, Series

        if type(objs) is list:
            for each in objs:
                if not isinstance(each, (SimDataFrame, DataFrame, SimSeries, Series)):
                    raise TypeError("`objs` must be a list of Series, DataFrames, SimSeries or SimDataFrames")
        elif not isinstance(objs, (SimDataFrame, DataFrame, SimSeries, Series)):
            raise TypeError("objs must be a list of DataFrames or SimDataFrames")
        else:
            objs = [objs]

        if len(objs) == 0:
            warn("WARNING: no DataFrames received, nothing to concatenate!")
            return self

        return _concat([self] + objs, axis=axis, join=join,
                       ignore_index=ignore_index, keys=keys, levels=levels,
                       names=names, verify_integrity=verify_integrity,
                       sort=sort, copy=copy, squeeze=squeeze)

    def auto_append(self, switch: bool = None) -> None:
        """Enable/disable automatic appending behaviour.

        If ``switch`` is provided the internal flag is set.  The method logs
        the current state at INFO level.
        """
        if switch is not None:
            self._auto_append_ = bool(switch)
        logging.info("`auto_append` is %s", self._auto_append_)

    def copy(self, deep=True):
        return self._class(data=self.as_pandas().copy(deep=deep), **self.params_)

    def cumsum(self, skipna=True, *args, **kwargs):
        """
        Return cumulative sum over a SimDataFrame.

        Returns a SimDataFrame or SimSeries of the same size containing the cumulative sum.

        Parameters:
            axis : {0 or 'index', 1 or 'columns'}, default 0
                The index or the name of the axis. 0 is equivalent to None or 'index'.

        skipna: bool, default True
            Exclude NA/null values. If an entire row/column is NA, the result will be NA.

        *args, **kwargs
            Additional keywords have no effect but might be accepted for compatibility with NumPy.

        Returns
            SimSeries or SimDataFrame
            Return cumulative sum of Series or DataFrame.
        """
        return self._class(data=self.as_pandas().cumsum(skipna=skipna, *args, **kwargs), **self.params_)

    def describe(self, *args, **kwargs):
        return self._class(data=self.to_pandas().describe(*args, **kwargs),
                           **self.params_)

    def apply(self, func, axis=0, raw=False, result_type=None, args=(), **kwargs):
        """Apply a function along an axis of the DataFrame/Series, preserving units."""
        return self._rewrap(self.as_pandas().apply(func, axis=axis, raw=raw,
                                                   result_type=result_type, args=args, **kwargs), axis=axis)

    def transform(self, func, axis=0, *args, **kwargs):
        """Call func on self producing a same-shaped object, preserving units."""
        return self._rewrap(self.as_pandas().transform(func, axis=axis, *args, **kwargs))

    def pipe(self, func, *args, **kwargs):
        """Apply chainable functions that expect DataFrames/Series, preserving units."""
        return self._rewrap(self.as_pandas().pipe(func, *args, **kwargs))

    def map(self, func, na_action=None, **kwargs):
        """Apply a function element-wise, preserving units."""
        return self._rewrap(self.as_pandas().map(func, na_action=na_action, **kwargs))

    def where(self, cond, other=None, *args, **kwargs):
        """Replace values where the condition is False, preserving units."""
        if hasattr(cond, 'as_pandas'):
            cond = cond.as_pandas()
        if hasattr(other, 'as_pandas'):
            other = other.as_pandas()
        return self._rewrap(self.as_pandas().where(cond, other, *args, **kwargs))

    def mask(self, cond, other=None, *args, **kwargs):
        """Replace values where the condition is True, preserving units."""
        if hasattr(cond, 'as_pandas'):
            cond = cond.as_pandas()
        if hasattr(other, 'as_pandas'):
            other = other.as_pandas()
        return self._rewrap(self.as_pandas().mask(cond, other, *args, **kwargs))

    def sample(self, *args, **kwargs):
        """Return a random sample of items, preserving units."""
        return self._rewrap(self.as_pandas().sample(*args, **kwargs))

    def cummax(self, axis=0, skipna=True, *args, **kwargs):
        """Return cumulative maximum, preserving units."""
        return self._rewrap(self.as_pandas().cummax(axis=axis, skipna=skipna, *args, **kwargs))

    def cummin(self, axis=0, skipna=True, *args, **kwargs):
        """Return cumulative minimum, preserving units."""
        return self._rewrap(self.as_pandas().cummin(axis=axis, skipna=skipna, *args, **kwargs))

    def cumprod(self, axis=0, skipna=True, *args, **kwargs):
        """Return cumulative product. It has no units, because each item has a different power of the original ones."""
        values = self._scale_percent(self.as_pandas(), -1).cumprod(axis=axis, skipna=skipna, *args, **kwargs)
        result = self._rewrap(self._scale_percent(values, 1))

        def convert(unit):
            return unit if _is_unitless(unit) or _is_ratio(unit) else None

        if self._is_frame():
            result.set_units([convert(unit) for unit in self._units_list()])
        elif type(self.units) is dict:
            object.__setattr__(result, '_units_', {item: convert(unit) for item, unit in self.units.items()})
        else:
            object.__setattr__(result, '_units_', convert(self.units))
        return result

    def skew(self, axis=0, skipna=True, numeric_only=False, **kwargs):
        """Return unbiased skew, preserving wrapper type."""
        return _set_method_units(self._rewrap(self.as_pandas().skew(axis=axis, skipna=skipna,
                                                  numeric_only=numeric_only, **kwargs), axis=axis), 'skew')

    def kurtosis(self, axis=0, skipna=True, numeric_only=False, **kwargs):
        """Return unbiased kurtosis, preserving wrapper type."""
        return _set_method_units(self._rewrap(self.as_pandas().kurtosis(axis=axis, skipna=skipna,
                                                      numeric_only=numeric_only, **kwargs), axis=axis), 'kurtosis')

    kurt = kurtosis

    def sem(self, axis=0, skipna=True, ddof=1, numeric_only=False, **kwargs):
        """Return unbiased standard error of the mean, preserving wrapper type."""
        return self._rewrap(self.as_pandas().sem(axis=axis, skipna=skipna, ddof=ddof,
                                                 numeric_only=numeric_only, **kwargs), axis=axis)

    def all(self, axis=0, bool_only=False, skipna=True, **kwargs):
        """Return whether every element is True, unitless (boolean result).

        Computed via the plain pandas object to avoid a pandas-internal
        single-column boolean reduction edge case that otherwise raises
        ``AttributeError`` when going through the Sim* constructor path.
        """
        import pandas as pd
        from .series import SimSeries
        result = self.as_pandas().all(axis=axis, bool_only=bool_only, skipna=skipna, **kwargs)
        if isinstance(result, pd.Series):
            return SimSeries(data=result, index=result.index, name=result.name)
        return result

    def any(self, axis=0, bool_only=False, skipna=True, **kwargs):
        """Return whether any element is True, unitless (boolean result).

        Computed via the plain pandas object to avoid a pandas-internal
        single-column boolean reduction edge case that otherwise raises
        ``AttributeError`` when going through the Sim* constructor path.
        """
        import pandas as pd
        from .series import SimSeries
        result = self.as_pandas().any(axis=axis, bool_only=bool_only, skipna=skipna, **kwargs)
        if isinstance(result, pd.Series):
            return SimSeries(data=result, index=result.index, name=result.name)
        return result

    def idxmin(self, axis=0, skipna=True, numeric_only=False):
        """Return index label of first occurrence of minimum, preserving wrapper type.

        The result is an index/column label (not a physical quantity), so
        it is returned without units.
        """
        import pandas as pd
        from .series import SimSeries
        try:
            # pandas.Series.idxmin() has no `numeric_only` kwarg (DataFrame-only param)
            result = self.as_pandas().idxmin(axis=axis, skipna=skipna, numeric_only=numeric_only)
        except TypeError:
            result = self.as_pandas().idxmin(axis=axis, skipna=skipna)
        if isinstance(result, pd.Series):
            return SimSeries(data=result, index=result.index, name=result.name)
        return result

    def idxmax(self, axis=0, skipna=True, numeric_only=False):
        """Return index label of first occurrence of maximum, preserving wrapper type.

        The result is an index/column label (not a physical quantity), so
        it is returned without units.
        """
        import pandas as pd
        from .series import SimSeries
        try:
            # pandas.Series.idxmax() has no `numeric_only` kwarg (DataFrame-only param)
            result = self.as_pandas().idxmax(axis=axis, skipna=skipna, numeric_only=numeric_only)
        except TypeError:
            result = self.as_pandas().idxmax(axis=axis, skipna=skipna)
        if isinstance(result, pd.Series):
            return SimSeries(data=result, index=result.index, name=result.name)
        return result

    def explode(self, column=None, ignore_index=False):
        """Transform each element of a list-like to a row, preserving units."""
        if column is not None:
            return self._rewrap(self.as_pandas().explode(column, ignore_index=ignore_index))
        return self._rewrap(self.as_pandas().explode(ignore_index=ignore_index))

    def rank(self, axis=0, method='average', numeric_only=False, na_option='keep',
             ascending=True, pct=False):
        """Compute numerical data ranks, preserving wrapper type."""
        return _set_method_units(self._rewrap(self.as_pandas().rank(axis=axis, method=method,
                                                  numeric_only=numeric_only,
                                                  na_option=na_option,
                                                  ascending=ascending, pct=pct)), 'rank')

    def clip(self, lower=None, upper=None, axis=None, *args, **kwargs):
        """Trim values at input thresholds, preserving units."""
        return self._rewrap(self.as_pandas().clip(lower=lower, upper=upper, axis=axis,
                                                  *args, **kwargs))

    def abs(self):
        """Return element-wise absolute value, preserving units."""
        return self._rewrap(self.as_pandas().abs())

    def round(self, decimals=0, *args, **kwargs):
        """Round values, preserving units."""
        return self._rewrap(self.as_pandas().round(decimals=decimals, *args, **kwargs))

    def drop_duplicates(self, *args, **kwargs):
        """Return with duplicate rows removed, preserving units."""
        return self._rewrap(self.as_pandas().drop_duplicates(*args, **kwargs))

    def sort_values(self, *args, **kwargs):
        """Sort by the values, preserving units."""
        return self._rewrap(self.as_pandas().sort_values(*args, **kwargs))

    def sort_index(self, *args, **kwargs):
        """Sort by the index, preserving units."""
        return self._rewrap(self.as_pandas().sort_index(*args, **kwargs))

    def nlargest(self, n=5, columns=None, keep='first'):
        """Return the first n rows ordered by columns in descending order, preserving units."""
        if columns is not None:
            return self._rewrap(self.as_pandas().nlargest(n, columns, keep=keep))
        return self._rewrap(self.as_pandas().nlargest(n, keep=keep))

    def nsmallest(self, n=5, columns=None, keep='first'):
        """Return the first n rows ordered by columns in ascending order, preserving units."""
        if columns is not None:
            return self._rewrap(self.as_pandas().nsmallest(n, columns, keep=keep))
        return self._rewrap(self.as_pandas().nsmallest(n, keep=keep))

    def value_counts(self, *args, **kwargs):
        """Return a Series containing counts of unique values."""
        return self._rewrap(self.as_pandas().value_counts(*args, **kwargs))

    def nunique(self, axis=0, dropna=True):
        """Count number of distinct elements."""
        if not self._is_frame():
            return self.as_pandas().nunique(dropna=dropna)
        return _set_method_units(self._rewrap(self.as_pandas().nunique(axis=axis, dropna=dropna), axis=axis), 'nunique')

    def astype(self, dtype, copy=True, errors='raise'):
        """Cast to a specified dtype, preserving units."""
        result = self.as_pandas().astype(dtype, errors=errors)
        if copy is True:
            result = result.copy()
        return self._rewrap(result)

    def head(self, n=5):
        """
        Return the first n rows.

        This function returns first n rows from the object based on position. It is useful for quickly verifying data, for example, after sorting or appending rows.

        For negative values of n, this function returns all rows except the last n rows, equivalent to df[n:].

        Parameters:
        ----------
            n : int, default 5
            Number of rows to select.

        Returns
        -------
            type of caller
            The first n rows of the caller object.
        """
        return self._class(data=self.to_pandas().head(n), **self.params_)

    def operate_per_name(self, switch: bool = None) -> None:
        """Toggle the ``operate_per_name`` mode.

        When True operations are applied separately to each name/group.  The
        flag is logged at INFO level.
        """
        if switch is not None:
            self._operate_per_name_ = bool(switch)
        logging.info("`operate_per_name` is %s", self._operate_per_name_)

    @property
    def params_(self):
        """Gather all metadata parameters associated with this object.

        The returned dictionary is used when constructing new objects after
        operations so that properties such as units, index units, verbosity,
        etc. are preserved.
        """
        _units_val = self.units
        if isinstance(_units_val, ColumnUnits):
            # Use dict so set_units can handle column-count changes (e.g. set_index)
            _units_val = _units_val.to_dict()
        return {'name': self.name if hasattr(self, 'name') else None,
                'units': _units_val,
                'index_name': self.index.name if hasattr(self.index, 'name') else None,
                'index_units': self.index_units if hasattr(self, 'index_units') else None,
                'name_separator': self.name_separator if hasattr(self, 'name_separator') else None,
                'intersection_character': self.intersection_character if hasattr(self,
                                                                                 'intersection_character') else '&',
                'verbose': self.verbose if hasattr(self, 'verbose') else False,
                'auto_append': self._auto_append_ if hasattr(self, '_auto_append_') else \
                    self.auto_append if hasattr(self, 'auto_append') else False,
                # option to cover old versions of SimSeries and SimDataFrames
                'operate_per_name': self._operate_per_name_ if hasattr(self, '_operate_per_name_') else \
                    self.operate_per_name if hasattr(self, 'operate_per_name') else False,
                # option to cover old versions of SimSeries and SimDataFrames
                'transposed': self._transposed_ if hasattr(self, '_transposed_') else \
                    self.transposed if hasattr(self, 'transposed') else False,
                # option to cover old versions of SimSeries and SimDataFrames
                'reverse': self._reverse_ if hasattr(self, '_reverse_') else \
                    self.reverse if hasattr(self, 'reverse') else False,
                # option to cover old versions of SimSeries and SimDataFrames
                'meta': self.meta if hasattr(self, 'meta') else False,
                'source_path': self.source_path if hasattr(self, 'source_path') else None,
                'return_singles': self._return_singles_ if hasattr(self, '_return_singles_') else None,
                }

    def tail(self, n=5):
        """
        Return the last n rows.

        This function returns last n rows from the object based on position. It is useful for quickly verifying data, for example, after sorting or appending rows.

        For negative values of n, this function returns all rows except the first n rows, equivalent to df[n:].

        Parameters:
        ----------
            n : int, default 5
            Number of rows to select.

        Returns
        -------
            type of caller
            The last n rows of the caller object.
        """
        return self._class(data=self.to_pandas().tail(n), **self.params_)

    def int(self):
        return self.astype(int)

    def inv(self):
        params_ = self.params_
        if type(self.units) is str:
            params_['units'] = _unit_inverse(self.units)
        elif type(self.units) is dict and not self._is_frame():
            params_['units'] = {k: _unit_inverse(v) if v is not None else None for k, v in self.units.items()}
        elif isinstance(self.units, (dict, ColumnUnits)):
            params_['units'] = [_unit_inverse(v) if v is not None else None
                                 for v in (self.units.to_list() if isinstance(self.units, ColumnUnits)
                                           else self.units.values())]
        return self._class(data=self._scale_percent(1 / self._scale_percent(self.as_pandas(), -1), 1), **params_)

    def reciprocal(self):
        """Return the reciprocal of the values and their units, the same as ``1 / self`` and ``self.inv()``.

        The ``unyts`` units have the same method.

        Returns
        -------
        SimSeries or SimDataFrame
            50000 scf/stb are 0.00002 stb/scf.
        """
        return self.inv()

    def neg(self):
        """Return the negation of this object.

        Returns
        -------
        SimSeries or SimDataFrame
            Negated values with units and metadata preserved.
        """
        return self.__neg__()

    def add(self, other, level=None, fill_value=None, axis=None, intersection_character=None):
        """Add `other` to this object with unit conversion support.

        Parameters
        ----------
        other : scalar, Series, DataFrame, or Unit
            Value(s) to add; may be a single value or index-aligned object.
        level : int or str, optional
            Level name or position for broadcasting on MultiIndex.
        fill_value : scalar, optional
            Fill missing values with this before addition.
        axis : {0, 1, 'index', 'columns'}, optional
            Match the labels of a Series with the index or with the columns of a
            SimDataFrame. By default, the columns if all the labels are there.
        intersection_character : str, optional
            Character used when combining column names.

        Returns
        -------
        SimSeries or SimDataFrame
            Result with units combined appropriately.
        """
        return self._arithmethic_operation(other, operation='+', level=level, fill_value=fill_value, axis=axis,
                                           intersection_character=intersection_character)

    def sub(self, other, level=None, fill_value=None, axis=None, intersection_character=None):
        """Subtract `other` from this object with unit conversion support.

        Parameters
        ----------
        other : scalar, Series, DataFrame, or Unit
            Value(s) to subtract; may be a single value or index-aligned object.
        level : int or str, optional
            Level name or position for broadcasting on MultiIndex.
        fill_value : scalar, optional
            Fill missing values with this before subtraction.
        axis : {0, 1, 'index', 'columns'}, optional
            Match the labels of a Series with the index or with the columns of a
            SimDataFrame. By default, the columns if all the labels are there.
        intersection_character : str, optional
            Character used when combining column names.

        Returns
        -------
        SimSeries or SimDataFrame
            Result with units combined appropriately.
        """
        return self._arithmethic_operation(other, operation='-', level=level, fill_value=fill_value, axis=axis,
                                           intersection_character=intersection_character)

    def mul(self, other, level=None, fill_value=None, axis=None, intersection_character=None):
        """Multiply this object by `other` with unit multiplication.

        Parameters
        ----------
        other : scalar, Series, DataFrame, or Unit
            Value(s) to multiply; may be a single value or index-aligned object.
        level : int or str, optional
            Level name or position for broadcasting on MultiIndex.
        fill_value : scalar, optional
            Fill missing values with this (typically 1 for multiplication).
        axis : {0, 1, 'index', 'columns'}, optional
            Match the labels of a Series with the index or with the columns of a
            SimDataFrame. By default, the columns if all the labels are there.
        intersection_character : str, optional
            Character used when combining column names.

        Returns
        -------
        SimSeries or SimDataFrame
            Result with units multiplied appropriately.
        """
        return self._arithmethic_operation(other, operation='*', level=level, fill_value=fill_value, axis=axis,
                                           intersection_character=intersection_character)

    def truediv(self, other, level=None, fill_value=None, axis=None, intersection_character=None):
        """Divide this object by `other` with unit division.

        Parameters
        ----------
        other : scalar, Series, DataFrame, or Unit
            Value(s) to divide by; may be a single value or index-aligned object.
        level : int or str, optional
            Level name or position for broadcasting on MultiIndex.
        fill_value : scalar, optional
            Fill missing values with this before division.
        axis : {0, 1, 'index', 'columns'}, optional
            Match the labels of a Series with the index or with the columns of a
            SimDataFrame. By default, the columns if all the labels are there.
        intersection_character : str, optional
            Character used when combining column names.

        Returns
        -------
        SimSeries or SimDataFrame
            Result with units divided appropriately.
        """
        return self._arithmethic_operation(other, operation='/', level=level, fill_value=fill_value, axis=axis,
                                           intersection_character=intersection_character)

    def div(self, other, level=None, fill_value=None, axis=None, intersection_character=None):
        """Alias for :py:meth:`truediv`; divide by `other`.

        This method is provided for compatibility with older code.
        """
        return self.truediv(other, level=level, fill_value=fill_value, axis=axis,
                            intersection_character=intersection_character)

    def eq0(self, other):
        """Test equality with `other` at 0 decimal places precision.

        Parameters
        ----------
        other : scalar or array-like
            Value(s) to compare against.

        Returns
        -------
        bool or array-like
            Boolean result(s) of equality test.
        """
        return self.eq(other, precision=0)

    def eq1(self, other):
        """Test equality with `other` at 1 decimal place precision.

        Parameters
        ----------
        other : scalar or array-like
            Value(s) to compare against.

        Returns
        -------
        bool or array-like
            Boolean result(s) of equality test.
        """
        return self.eq(other, precision=1)

    def eq2(self, other):
        """Test equality with `other` at 2 decimal places precision.

        Parameters
        ----------
        other : scalar or array-like
            Value(s) to compare against.

        Returns
        -------
        bool or array-like
            Boolean result(s) of equality test.
        """
        return self.eq(other, precision=2)

    def eq3(self, other):
        """Test equality with `other` at 3 decimal places precision.

        Parameters
        ----------
        other : scalar or array-like
            Value(s) to compare against.

        Returns
        -------
        bool or array-like
            Boolean result(s) of equality test.
        """
        return self.eq(other, precision=3)

    def eq4(self, other):
        """Test equality with `other` at 4 decimal places precision.

        Parameters
        ----------
        other : scalar or array-like
            Value(s) to compare against.

        Returns
        -------
        bool or array-like
            Boolean result(s) of equality test.
        """
        return self.eq(other, precision=4)

    def eq6(self, other):
        """Test equality with `other` at 6 decimal places precision.

        Parameters
        ----------
        other : scalar or array-like
            Value(s) to compare against.

        Returns
        -------
        bool or array-like
            Boolean result(s) of equality test.
        """
        return self.eq(other, precision=6)

    def ge0(self, other):
        """Test >= against `other` at 0 decimal places precision."""
        return self.ge(other, precision=0)

    def ge1(self, other):
        """Test >= against `other` at 1 decimal place precision."""
        return self.ge(other, precision=1)

    def ge2(self, other):
        """Test >= against `other` at 2 decimal places precision."""
        return self.ge(other, precision=2)

    def ge3(self, other):
        """Test >= against `other` at 3 decimal places precision."""
        return self.ge(other, precision=3)

    def ge4(self, other):
        """Test >= against `other` at 4 decimal places precision."""
        return self.ge(other, precision=4)

    def ge6(self, other):
        """Test >= against `other` at 6 decimal places precision."""
        return self.ge(other, precision=6)

    def gt0(self, other):
        """Test > against `other` at 0 decimal places precision."""
        return self.gt(other, precision=0)

    def gt1(self, other):
        """Test > against `other` at 1 decimal place precision."""
        return self.gt(other, precision=1)

    def gt2(self, other):
        """Test > against `other` at 2 decimal places precision."""
        return self.gt(other, precision=2)

    def gt3(self, other):
        """Test > against `other` at 3 decimal places precision."""
        return self.gt(other, precision=3)

    def gt4(self, other):
        """Test > against `other` at 4 decimal places precision."""
        return self.gt(other, precision=4)

    def gt6(self, other):
        """Test > against `other` at 6 decimal places precision."""
        return self.gt(other, precision=6)

    def le0(self, other):
        """Test <= against `other` at 0 decimal places precision."""
        return self.le(other, precision=0)

    def le1(self, other):
        """Test <= against `other` at 1 decimal place precision."""
        return self.le(other, precision=1)

    def le2(self, other):
        """Test <= against `other` at 2 decimal places precision."""
        return self.le(other, precision=2)

    def le3(self, other):
        """Test <= against `other` at 3 decimal places precision."""
        return self.le(other, precision=3)

    def le4(self, other):
        """Test <= against `other` at 4 decimal places precision."""
        return self.le(other, precision=4)

    def le6(self, other):
        """Test <= against `other` at 6 decimal places precision."""
        return self.le(other, precision=6)

    def lt0(self, other):
        """Test < against `other` at 0 decimal places precision."""
        return self.lt(other, precision=0)

    def lt1(self, other):
        """Test < against `other` at 1 decimal place precision."""
        return self.lt(other, precision=1)

    def lt2(self, other):
        """Test < against `other` at 2 decimal places precision."""
        return self.lt(other, precision=2)

    def lt3(self, other):
        """Test < against `other` at 3 decimal places precision."""
        return self.lt(other, precision=3)

    def lt4(self, other):
        """Test < against `other` at 4 decimal places precision."""
        return self.lt(other, precision=4)

    def lt6(self, other):
        """Test < against `other` at 6 decimal places precision."""
        return self.lt(other, precision=6)

    def ne0(self, other):
        """Test != against `other` at 0 decimal places precision."""
        return self.ne(other, precision=0)

    def ne1(self, other):
        """Test != against `other` at 1 decimal place precision."""
        return self.ne(other, precision=1)

    def ne2(self, other):
        """Test != against `other` at 2 decimal places precision."""
        return self.ne(other, precision=2)

    def ne3(self, other):
        """Test != against `other` at 3 decimal places precision."""
        return self.ne(other, precision=3)

    def ne4(self, other):
        """Test != against `other` at 4 decimal places precision."""
        return self.ne(other, precision=4)

    def ne6(self, other):
        """Test != against `other` at 6 decimal places precision."""
        return self.ne(other, precision=6)

    def floordiv(self, other, level=None, fill_value=None, axis=None, intersection_character=None):
        """Floor division of this object by `other`.

        Parameters
        ----------
        other : scalar, Series, DataFrame, or Unit
            Value(s) to divide by; may be a single value or index-aligned object.
        level : int or str, optional
            Level name or position for broadcasting on MultiIndex.
        fill_value : scalar, optional
            Fill missing values with this before division.
        axis : {0, 1, 'index', 'columns'}, optional
            Match the labels of a Series with the index or with the columns of a
            SimDataFrame. By default, the columns if all the labels are there.
        intersection_character : str, optional
            Character used when combining column names.

        Returns
        -------
        SimSeries or SimDataFrame
            Result with units divided appropriately.
        """
        return self._arithmethic_operation(other, operation='//', level=level, fill_value=fill_value, axis=axis,
                                           intersection_character=intersection_character)

    def mod(self, other, level=None, fill_value=None, axis=None, intersection_character=None):
        """Modulo operation: this object mod `other`.

        Parameters
        ----------
        other : scalar, Series, DataFrame, or Unit
            Value(s) for modulo; may be a single value or index-aligned object.
        level : int or str, optional
            Level name or position for broadcasting on MultiIndex.
        fill_value : scalar, optional
            Fill missing values with this before modulo.
        axis : {0, 1, 'index', 'columns'}, optional
            Match the labels of a Series with the index or with the columns of a
            SimDataFrame. By default, the columns if all the labels are there.
        intersection_character : str, optional
            Character used when combining column names.

        Returns
        -------
        SimSeries or SimDataFrame
            Modulo result with units adjusted appropriately.
        """
        return self._arithmethic_operation(other, operation='%', level=level, fill_value=fill_value, axis=axis,
                                           intersection_character=intersection_character)

    def pow(self, other, level=None, fill_value=None, axis=None, intersection_character=None):
        """Raise this object to the power of `other`.

        Parameters
        ----------
        other : scalar, Series, DataFrame, or Unit
            Exponent value(s); may be a single value or index-aligned object.
        level : int or str, optional
            Level name or position for broadcasting on MultiIndex.
        fill_value : scalar, optional
            Fill missing values with this before exponentiation.
        axis : {0, 1, 'index', 'columns'}, optional
            Match the labels of a Series with the index or with the columns of a
            SimDataFrame. By default, the columns if all the labels are there.
        intersection_character : str, optional
            Character used when combining column names.

        Returns
        -------
        SimSeries or SimDataFrame
            Result with units raised to the power appropriately.
        """
        return self._arithmethic_operation(other, operation='**', level=level, fill_value=fill_value, axis=axis,
                                           intersection_character=intersection_character)

    def subtract(self, other, level=None, fill_value=None, axis=None, intersection_character=None):
        """Alias for :py:meth:`sub`."""
        return self.sub(other, level=level, fill_value=fill_value, axis=axis,
                        intersection_character=intersection_character)

    def multiply(self, other, level=None, fill_value=None, axis=None, intersection_character=None):
        """Alias for :py:meth:`mul`."""
        return self.mul(other, level=level, fill_value=fill_value, axis=axis,
                        intersection_character=intersection_character)

    def divide(self, other, level=None, fill_value=None, axis=None, intersection_character=None):
        """Alias for :py:meth:`truediv`."""
        return self.truediv(other, level=level, fill_value=fill_value, axis=axis,
                            intersection_character=intersection_character)

    def divmod(self, other, level=None, fill_value=None, axis=None):
        """Return the floor division and the modulo of this object by `other`."""
        return (self.floordiv(other, level=level, fill_value=fill_value, axis=axis),
                self.mod(other, level=level, fill_value=fill_value, axis=axis))

    def _reflected_method(self, other, operation, level=None, fill_value=None, axis=None):
        """
        Calculate ``other operation self``, following the same rules for the
        units as the operator, with the arguments of the pandas methods.
        """
        if isinstance(other, SimBasics):
            return other._arithmethic_operation(self, operation=operation, level=level, fill_value=fill_value, axis=axis)
        if is_Unit(other):
            operand = self if fill_value is None else self.fillna(fill_value)
            return getattr(operand, f'__{_REFLECTED_METHODS[operation]}__')(other)
        options = {'level': level, 'fill_value': fill_value, 'axis': axis}
        if operation in ('+', '*'):
            return self._reverse()._arithmethic_operation(other, operation=operation, **options)
        if operation == '-':
            return -self._reverse()._arithmethic_operation(other, operation='-', **options) + 0  # 0 instead of -0
        options = {key: value for key, value in options.items() if value is not None}
        if operation == '%':
            return self._reflected_modulo(other, **options)
        if operation == '**':
            return self._reflected_power(other, **options)
        return self._reflected_division(other, _REFLECTED_METHODS[operation], **options)

    def radd(self, other, level=None, fill_value=None, axis=None):
        """Return ``other + self``, with the same rules for the units as the operator."""
        return self._reflected_method(other, '+', level=level, fill_value=fill_value, axis=axis)

    def rsub(self, other, level=None, fill_value=None, axis=None):
        """Return ``other - self``, with the same rules for the units as the operator."""
        return self._reflected_method(other, '-', level=level, fill_value=fill_value, axis=axis)

    def rmul(self, other, level=None, fill_value=None, axis=None):
        """Return ``other * self``, with the same rules for the units as the operator."""
        return self._reflected_method(other, '*', level=level, fill_value=fill_value, axis=axis)

    def rtruediv(self, other, level=None, fill_value=None, axis=None):
        """Return ``other / self``, with the same rules for the units as the operator."""
        return self._reflected_method(other, '/', level=level, fill_value=fill_value, axis=axis)

    def rdiv(self, other, level=None, fill_value=None, axis=None):
        """Alias for :py:meth:`rtruediv`."""
        return self.rtruediv(other, level=level, fill_value=fill_value, axis=axis)

    def rfloordiv(self, other, level=None, fill_value=None, axis=None):
        """Return ``other // self``, with the same rules for the units as the operator."""
        return self._reflected_method(other, '//', level=level, fill_value=fill_value, axis=axis)

    def rmod(self, other, level=None, fill_value=None, axis=None):
        """Return ``other % self``, with the same rules for the units as the operator."""
        return self._reflected_method(other, '%', level=level, fill_value=fill_value, axis=axis)

    def rpow(self, other, level=None, fill_value=None, axis=None):
        """Return ``other ** self``, with the same rules for the units as the operator."""
        return self._reflected_method(other, '**', level=level, fill_value=fill_value, axis=axis)

    def rdivmod(self, other, level=None, fill_value=None, axis=None):
        """Return the floor division and the modulo of `other` by this object."""
        return (self.rfloordiv(other, level=level, fill_value=fill_value, axis=axis),
                self.rmod(other, level=level, fill_value=fill_value, axis=axis))

    def __add__(self, other):
        """Implement self + other."""
        return self._arithmethic_operation(other, operation='+', fill_value=self._alignment_fill(other, True))

    def __sub__(self, other):
        """Implement self - other."""
        return self._arithmethic_operation(other, operation='-', fill_value=self._alignment_fill(other, True))

    def _is_another_quantity(self, other) -> bool:
        """
        Return True if ``other``, a SimSeries or a Unit, can't be added to anything
        here with units. The columns without units don't decide it.
        """
        own_units = [unit for unit in (self._units_list() if self._is_frame() else [self.units])
                     if not _is_unitless(unit)]
        return len(own_units) > 0 and all(_other_quantity(unit, other.units) for unit in own_units)

    def _in_place(self, other, operator):
        """
        Update this object with the values and the units of ``operator(other)``.
        If the result has other columns it can't be updated, it is returned instead.
        """
        result = getattr(self, operator)(other)
        if result.ndim != self.ndim or self._is_frame() and list(result.columns) != list(self.columns):
            if isinstance(other, SimBasics):
                return result
            result = result[list(self.columns)]  # as pandas does
        new_units = result._units_list() if self._is_frame() else result.units
        if new_units == (self._units_list() if self._is_frame() else self.units):
            return self._inplace_method(other, lambda *_: result)
        # not in the same memory: other object sharing it would keep the previous units
        if hasattr(self, '_reset_cacher'):
            self._reset_cacher()
        self._update_inplace(result.reindex_like(self))
        object.__setattr__(self, '_units_', new_units)
        return self

    def __iadd__(self, other):
        """Implement self += other."""
        return self._in_place(other, '__add__')

    def __isub__(self, other):
        """Implement self -= other."""
        return self._in_place(other, '__sub__')

    def __imul__(self, other):
        """Implement self *= other."""
        return self._in_place(other, '__mul__')

    def __itruediv__(self, other):
        """Implement self /= other."""
        return self._in_place(other, '__truediv__')

    def __ifloordiv__(self, other):
        """Implement self //= other."""
        return self._in_place(other, '__floordiv__')

    def __imod__(self, other):
        """Implement self %= other."""
        return self._in_place(other, '__mod__')

    def __ipow__(self, other):
        """Implement self **= other."""
        return self._in_place(other, '__pow__')

    def __divmod__(self, other):
        """Implement divmod(self, other)."""
        return self // other, self % other

    def __rdivmod__(self, other):
        """Implement divmod(other, self)."""
        return self.__rfloordiv__(other), self.__rmod__(other)

    def __mul__(self, other):
        """Implement self * other."""
        return self._arithmethic_operation(other, operation='*', fill_value=self._alignment_fill(other, True))

    def __truediv__(self, other):
        """Implement self / other (true division)."""
        return self._arithmethic_operation(other, operation='/', fill_value=None)

    def __floordiv__(self, other):
        """Implement self // other (floor division)."""
        return self._arithmethic_operation(other, operation='//', fill_value=None, intersection_character='/')

    def __mod__(self, other):
        """Implement self % other (modulo)."""
        return self._arithmethic_operation(other, operation='%', fill_value=None)

    def __pow__(self, other):
        """Implement self ** other (exponentiation)."""
        return self._arithmethic_operation(other, operation='**', fill_value=None)

    def __eq__(self, other):
        """Implement self == other."""
        return self._arithmethic_operation(other, operation='==', fill_value=None)

    def __ne__(self, other):
        """Implement self != other."""
        return self._arithmethic_operation(other, operation='!=', fill_value=None)

    def __ge__(self, other):
        """Implement self >= other."""
        return self._arithmethic_operation(other, operation='>=', fill_value=None)

    def __le__(self, other):
        """Implement self <= other."""
        return self._arithmethic_operation(other, operation='<=', fill_value=None)

    def __gt__(self, other):
        """Implement self > other."""
        return self._arithmethic_operation(other, operation='>', fill_value=None)

    def __lt__(self, other):
        """Implement self < other."""
        return self._arithmethic_operation(other, operation='<', fill_value=None)

    def _compare(self, other, operation, level=None, axis=None, precision=None):
        """Compare with ``other``, both rounded to ``precision`` decimals if it is provided."""
        if precision is not None:
            if type(precision) is not int:
                raise ValueError("`precision` must be an integer.")
            # `other` must be rounded in the units of this object
            if self._is_frame() and isinstance(other, DataFrame):
                if hasattr(other, '_units_list'):
                    own_units = self._units_as_dict()
                    other = other.to({col: own_units[col] for col in other.columns
                                      if not _is_unitless(own_units.get(col))})
                other = other.round(precision)
            elif self._is_frame():
                return self._by_column(lambda column: getattr(column, _COMPARISON_METHODS[operation])(
                    other, precision=precision), operation=operation)
            return self.round(precision)._arithmethic_operation(other, operation=operation, level=level,
                                                                fill_value=None, axis=axis)
        return self._arithmethic_operation(other, operation=operation, level=level, fill_value=None, axis=axis)

    def eq(self, other, axis=None, level=None, precision=None):
        """Flexible equality comparison, unit-aware equivalent of ``self == other``.

        Unlike ``pandas.DataFrame.eq``/``Series.eq`` (which compare raw
        values), this converts ``other`` to this object's units first when
        the units are convertible but not identical (e.g. comparing a
        column in ``m`` against one in ``mm``).
        """
        return self._compare(other, '==', level=level, axis=axis, precision=precision)

    def ne(self, other, axis=None, level=None, precision=None):
        """Flexible inequality comparison, unit-aware equivalent of ``self != other``."""
        return self._compare(other, '!=', level=level, axis=axis, precision=precision)

    def ge(self, other, axis=None, level=None, precision=None):
        """Flexible ``>=`` comparison, unit-aware equivalent of ``self >= other``."""
        return self._compare(other, '>=', level=level, axis=axis, precision=precision)

    def le(self, other, axis=None, level=None, precision=None):
        """Flexible ``<=`` comparison, unit-aware equivalent of ``self <= other``."""
        return self._compare(other, '<=', level=level, axis=axis, precision=precision)

    def gt(self, other, axis=None, level=None, precision=None):
        """Flexible ``>`` comparison, unit-aware equivalent of ``self > other``."""
        return self._compare(other, '>', level=level, axis=axis, precision=precision)

    def lt(self, other, axis=None, level=None, precision=None):
        """Flexible ``<`` comparison, unit-aware equivalent of ``self < other``."""
        return self._compare(other, '<', level=level, axis=axis, precision=precision)

    def __neg__(self):
        """Implement -self (unary negation)."""
        return self._class(data=self.as_pandas().__neg__(), **self.params_)

    def __abs__(self):
        """Implement abs(self) (absolute value)."""
        return self._class(data=abs(self.as_pandas()), **self.params_)

    def __radd__(self, other):
        """Implement other + self (reflected addition).

        When other is a unyts.Unit, attempt unit conversion and addition.
        """
        if is_Unit(other):
            if self._is_frame():
                return self._add_to_columns(other, lambda column: column.__radd__(other),
                                            lambda values: other.value + values)
            if type(self.units) is dict:
                return self._by_item(lambda item: item.__radd__(other))
            if _compatible(self.units, other.units) or _is_unitless(self.units):
                return self._reflected_operation(other, '+')
            else:
                raise NotImplementedError("Addition of SimSeries with not convertible Unyts is not implemented.")
        return self._reverse().__add__(other)

    def __rsub__(self, other):
        """Implement other - self (reflected subtraction).

        When other is a unyts.Unit, attempt unit conversion and subtraction.
        """
        if is_Unit(other):
            if self._is_frame():
                return self._add_to_columns(other, lambda column: column.__rsub__(other),
                                            lambda values: other.value - values, kept=lambda column: -column)
            if type(self.units) is dict:
                return self._by_item(lambda item: item.__rsub__(other))
            if _compatible(self.units, other.units) or _is_unitless(self.units):
                return self._reflected_operation(other, '-')
            else:
                raise NotImplementedError("Subtraction of SimSeries with not convertible Unyts is not implemented.")
        return self.__neg__()._reverse().add(other, intersection_character='-')

    def _reflected_operation(self, other, operation):
        """
        Calculate ``other operation self``, where ``other`` is a Unit and this is
        a SimSeries, following the same rules as the operations of two SimSeries.
        """
        params_ = self.params_
        params_['reverse'] = False
        params_['units'] = 'dimensionless' if _is_unitless(other.units) else other.units
        operand = self._class(data=Series(_unit_value(other, other.units), index=self.index), **params_)
        second = self
        if _is_unitless(self.units):
            params_['units'] = 'dimensionless'
            second = self._class(data=self.as_pandas(), **params_)
        result = operand._arithmethic_operation(second, operation=operation)
        if operation in ('+', '-', '%') and _is_unitless(self.units):
            result = self._class(data=result.as_pandas(), **{**params_, 'units': other.units})
        result.name = self.name
        return result

    def __rmul__(self, other):
        """Implement other * self (reflected multiplication).

        When other is a unyts.Unit, attempt unit conversion and multiplication.
        """
        if is_Unit(other):
            if self._is_frame():
                return self._by_column(lambda column: column.__rmul__(other))
            if type(self.units) is dict:
                return self._by_item(lambda item: item.__rmul__(other))
            return self._reflected_operation(other, '*')
        else:
            return self._reverse().__mul__(other)

    def __rtruediv__(self, other):
        """Implement other / self (reflected division).

        When other is a unyts.Unit, attempt unit conversion and division.
        """
        if is_Unit(other):
            if self._is_frame():
                return self._by_column(lambda column: column.__rtruediv__(other))
            if type(self.units) is dict:
                return self._by_item(lambda item: item.__rtruediv__(other))
            return self._reflected_operation(other, '/')
        else:
            return self._reflected_division(other, 'rtruediv')

    def __rfloordiv__(self, other):
        """Implement other // self (reflected floor division).

        When other is a unyts.Unit, attempt unit conversion and floor division.
        """
        if is_Unit(other):
            if self._is_frame():
                return self._by_column(lambda column: column.__rfloordiv__(other))
            if type(self.units) is dict:
                return self._by_item(lambda item: item.__rfloordiv__(other))
            return self._reflected_operation(other, '//')
        else:
            return self._reflected_division(other, 'rfloordiv')

    def _is_frame(self) -> bool:
        return isinstance(self, DataFrame)

    def _reflected_division(self, other, method, **kwargs):
        """Divide ``other``, that is not a Unit, by this object using the pandas ``method``."""
        values = self._scale_percent(getattr(self._scale_percent(self.as_pandas(), -1), method)(other, **kwargs), 1)
        params_ = self.inv().params_
        params_['reverse'] = False
        if isinstance(other, Series) and isinstance(self, Series):
            # the product takes care of finding the common name
            params_['name'] = self.inv()._reverse().mul(other, intersection_character='/').name
        return self._class(data=values, **params_)

    def __rmod__(self, other):
        """Implement other % self (reflected modulo).

        When other is a unyts.Unit, perform modulo with unit assignment.
        """
        if is_Unit(other):
            params_ = self.params_
            if hasattr(other, 'name') and type(other.name) is str:
                params_['name'] = other.name
            if self._is_frame():
                return self._by_column(lambda column: column.__rmod__(other))
            if type(self.units) is dict:
                return self._by_item(lambda item: item.__rmod__(other))
            # like `series % unit`: the values are used without conversion if the units are not compatible
            params_['units'] = other.units
            result = self._reflected_operation(other, '%')
            return self._class(data=result.as_pandas(), **params_)
        else:
            return self._reflected_modulo(other)

    def _reflected_modulo(self, other, **kwargs):
        """Return ``other % self``, where ``other`` is not a Unit."""
        params_ = self.params_
        if not self._is_frame() and type(getattr(other, 'name', None)) is str:
            params_['name'] = other.name
        params_['units'] = None
        return self._class(data=self.as_pandas().rmod(other, **kwargs), **params_)

    def __rpow__(self, other):
        """Implement other ** self (reflected exponentiation)."""
        if is_Unit(other):
            if self._is_frame():
                return self._by_column(lambda column: column.__rpow__(other))
            if type(self.units) is dict:
                return self._by_item(lambda item: item.__rpow__(other))
            return self._reflected_operation(other, '**')
        return self._reflected_power(other)

    def _reflected_power(self, other, **kwargs):
        """
        Return ``other ** self``, where ``other`` is not a Unit. The result has
        no units, unless the exponent has them: that is not a number.
        """
        def _unit(unit):
            return None if _is_unitless(unit) or _is_ratio(unit) else _units_operation('dimensionless', unit, '**')
        params_ = self.params_
        params_['reverse'] = False
        if self._is_frame():
            params_['units'] = [_unit(unit) for unit in self._units_list()]
        elif type(self.units) is dict:
            params_['units'] = {item: _unit(unit) for item, unit in self.units.items()}
        else:
            params_['units'] = _unit(self.units)
        return self._class(data=self._scale_percent(self.as_pandas(), -1).rpow(other, **kwargs), **params_)

    @staticmethod
    def _units_ratio(units_1, units_2):
        """Name the ratio of two units. If the second one is compound, m by stb/day is not m/stb/day."""
        return _ratio_units(units_1, units_2) if any(c in units_2 for c in '*/') else units_1 + '/' + units_2

    def __matmul__(self, other):
        """Implement self @ other (matrix multiplication for units).

        Used to express unit ratios like `length @ speed` for length/speed.
        """
        if is_Unit(other):
            result = self.__truediv__(other.value)
            if other.units not in _unitless_names:
                if type(self.units) is str:
                    result.units = self._units_ratio(self.units, other.units)
                elif isinstance(self.units, (dict, ColumnUnits)):
                    result.units = {k: self._units_ratio(str(u), other.units) for k, u in self.units.items()}
            return result
        else:
            return super().__matmul__(other)

    def __rmatmul__(self, other):
        """Implement other @ self (reflected matrix multiplication for units).

        Used to express unit ratios like `speed @ length` for speed/length.
        """
        if is_Unit(other):
            result = self.inv().__mul__(other.value)
            if other.units not in _unitless_names:
                if type(self.units) is str:
                    result.units = self._units_ratio(other.units, self.units)
                elif isinstance(self.units, (dict, ColumnUnits)):
                    result.units = {k: self._units_ratio(other.units, str(u)) for k, u in self.units.items()}
            return result
        else:
            return super().__rmatmul__(other)

    def avg(self, axis=0, **kwargs):
        """Compute the mean (average) along the specified axis.

        Alias for :py:meth:`mean`.
        """
        return self.mean(axis=axis, **kwargs)

    def avg0(self, axis=0, **kwargs):
        """Compute the mean excluding zero values.

        Zeros are replaced with NaN before computing the mean.
        """
        return self.mean0(axis=axis, **kwargs)

    def average(self, axis=0, **kwargs):
        """Compute the average along the specified axis.

        Alias for :py:meth:`mean`.
        """
        return self.mean(axis=axis, **kwargs)

    def average0(self, axis=0, **kwargs):
        """Compute the average excluding zero values.

        Zeros are replaced with NaN before computing the average.
        """
        return self.mean0(axis=axis, **kwargs)

    def mean0(self, axis=0, **kwargs):
        """Compute the mean excluding zero values.

        Parameters
        ----------
        axis : {0, 1, 'index', 'columns'}, default 0
            Axis along which to compute the mean.
        **kwargs : optional
            Additional arguments passed to :py:meth:`pandas.DataFrame.mean` or :py:meth:`pandas.Series.mean`.

        Returns
        -------
        SimSeries or SimDataFrame
            Mean value(s) with units preserved.
        """
        return self.replace(0, nan).mean(axis=axis, **kwargs)

    def median0(self, axis=0, **kwargs):
        """Compute the median excluding zero values.

        Parameters
        ----------
        axis : {0, 1, 'index', 'columns'}, default 0
            Axis along which to compute the median.
        **kwargs : optional
            Additional arguments passed to :py:meth:`pandas.DataFrame.median` or :py:meth:`pandas.Series.median`.

        Returns
        -------
        SimSeries or SimDataFrame
            Median value(s) with units preserved.
        """
        return self.replace(0, nan).median(axis=axis, **kwargs)

    def mode0(self, axis=0, **kwargs):
        """Compute the mode (most frequent value) excluding zeros.

        Parameters
        ----------
        axis : {0, 1, 'index', 'columns'}, default 0
            Axis along which to compute the mode.
        **kwargs : optional
            Additional arguments passed to :py:meth:`pandas.DataFrame.mode` or :py:meth:`pandas.Series.mode`.

        Returns
        -------
        SimSeries or SimDataFrame
            Mode value(s) with units preserved.
        """
        return self.replace(0, nan).mode(axis=axis, **kwargs)

    def count0(self, axis=0, **kwargs):
        """Count non-null values excluding zeros.

        Parameters
        ----------
        axis : {0, 1, 'index', 'columns'}, default 0
            Axis along which to count.
        **kwargs : optional
            Additional arguments passed to :py:meth:`pandas.DataFrame.count` or :py:meth:`pandas.Series.count`.

        Returns
        -------
        int or Series
            Count of non-null, non-zero values.
        """
        return self.replace(0, nan).count(axis=axis, **kwargs)

    def log(self, base=10):
        """
        returns the logarithm of the values

        Parameters
        ----------
        base : 10, 2 or 'e'
            base of the log.
            valid `base` are:
                10 for log10
                 2 for log2
                'e' for natural logarithm

        Returns
        -------
        SimSeries or SimDataFrame

        """
        if type(base) is str:
            base = base.lower()
        if base in [10, '10']:
            result = np_log10(self.values)
        elif base in [2, '2']:
            result = np_log2(self.values)
        elif base in ['e', 'n']:
            result = np_log(self.values)
        return self._class(data=result,
                           columns=self.columns,
                           index=self.index,
                           **self.params_)

    def log0(self, base=10):
        """
        ignore zeros and return the logarithm of the values at the desired base.

        Parameters
        ----------
        base : 10, 2 or 'e'
            base of the log.
            valid `base` are:
                10 for log10
                 2 for log2
                'e' for natural logarithm

        Returns
        -------
        SimSeries or SimDataFrame

        """
        return self.replace(0, nan).log(base=base)

    def ln(self):
        """
        return the natural logarithm of the values
        """
        return self.log(base='e')

    def log10(self):
        """
        return the base-10-logarithm of the values
        """
        return self.log(base=10)

    def log2(self):
        """
        return the base-2-logarithm of the values
        """
        return self.log(base=2)

    def min0(self, axis=0, **kwargs):
        """Return the minimum value excluding zeros.

        Parameters
        ----------
        axis : {0, 1, 'index', 'columns'}, default 0
            Axis along which to find the minimum.
        **kwargs : optional
            Additional arguments passed to pandas minimum method.

        Returns
        -------
        scalar, Series, or SimSeries
            Minimum non-zero value.
        """
        return self.replace(0, nan).min(axis=axis, **kwargs)

    def max0(self, axis=0, **kwargs):
        """Return the maximum value excluding zeros.

        Parameters
        ----------
        axis : {0, 1, 'index', 'columns'}, default 0
            Axis along which to find the maximum.
        **kwargs : optional
            Additional arguments passed to pandas maximum method.

        Returns
        -------
        scalar, Series, or SimSeries
            Maximum non-zero value.
        """
        return self.replace(0, nan).max(axis=axis, **kwargs)

    def prod0(self, axis=0, **kwargs):
        """Return the product of values excluding zeros.

        Parameters
        ----------
        axis : {0, 1, 'index', 'columns'}, default 0
            Axis along which to compute the product.
        **kwargs : optional
            Additional arguments passed to pandas product method.

        Returns
        -------
        scalar, Series, or SimSeries
            Product of non-zero values.
        """
        return self.replace(0, nan).prod(axis=axis, **kwargs)

    def quantile0(self, axis=0, **kwargs):
        """Return the quantile excluding zeros.

        Parameters
        ----------
        axis : {0, 1, 'index', 'columns'}, default 0
            Axis along which to compute quantiles.
        **kwargs : optional
            Additional arguments passed to pandas quantile method.

        Returns
        -------
        scalar, Series, or SimSeries
            Quantile value(s) excluding zeros.
        """
        return self.replace(0, nan).quantile(axis=axis, **kwargs)

    def rms0(self, axis=0, **kwargs):
        """Return the root mean square excluding zeros.

        Parameters
        ----------
        axis : {0, 1, 'index', 'columns'}, default 0
            Axis along which to compute RMS.
        **kwargs : optional
            Additional arguments passed to pandas rms method.

        Returns
        -------
        scalar, Series, or SimSeries
            RMS value(s) of non-zero values.
        """
        return self.replace(0, nan).rms(axis=axis, **kwargs)

    def std0(self, axis=0, **kwargs):
        """Return the standard deviation excluding zeros.

        Parameters
        ----------
        axis : {0, 1, 'index', 'columns'}, default 0
            Axis along which to compute standard deviation.
        **kwargs : optional
            Additional arguments passed to pandas std method.

        Returns
        -------
        scalar, Series, or SimSeries
            Standard deviation of non-zero values.
        """
        return self.replace(0, nan).std(axis=axis, **kwargs)

    def sum0(self, axis=0, **kwargs):
        """Return the sum with zeros replaced by NaN (effectively excluding them).

        Parameters
        ----------
        axis : {0, 1, 'index', 'columns'}, default 0
            Axis along which to sum.
        **kwargs : optional
            Additional arguments passed to pandas sum method.

        Returns
        -------
        scalar, Series, or SimSeries
            Sum of values (zeros excluded via NaN replacement).
        """
        return self.sum(axis=axis, **kwargs)

    def var0(self, axis=0, **kwargs):
        """Return the variance excluding zeros.

        Parameters
        ----------
        axis : {0, 1, 'index', 'columns'}, default 0
            Axis along which to compute variance.
        **kwargs : optional
            Additional arguments passed to pandas var method.

        Returns
        -------
        scalar, Series, or SimSeries
            Variance of non-zero values.
        """
        return self.replace(0, nan).var(axis=axis, **kwargs)

    def diff(self, periods=1, axis=0, forward=False):
        """Calculate the first discrete difference of object over the requested axis.

        Parameters
        ----------
        periods : int, default 1
            Number of periods to shift for calculation (can be negative).
        axis : {0, 1, 'index', 'columns'}, default 0
            Axis along which to calculate difference.
        forward : bool, default False
            If True, calculate difference in the forward direction (negated).

        Returns
        -------
        SimSeries or SimDataFrame
            First differences with units and metadata preserved.
        """
        axis = _clean_axis(axis)
        if type(periods) is bool:
            periods, forward = 1, periods
        if axis == 0:
            if forward:
                return self._class(data=-1 * self.as_pandas().diff(periods=-1 * periods), **self.params_)
            else:
                return self._class(data=self.as_pandas().diff(periods=periods), **self.params_)
        if axis == 1:
            data, unit = self._in_common_units('diff')
            data = -1 * data.diff(periods=-1 * periods, axis=axis) if forward else data.diff(periods=periods, axis=axis)
            params_ = self.params_
            params_['units'] = [unit] * len(data.columns)
            return self._class(data=data, **params_)

    def znorm(self):
        """
        return standard normalization

        """
        return _znorm(self)

    def znorm0(self):
        """
        return standard normalization ignoring zeroes

        """
        return _znorm(self.replace(0, nan))

    def minmaxnorm(self):
        """
        return min-max normalization
        """
        return _minmaxnorm(self)

    def minmaxnorm0(self):
        """
        return min-max normalization
        """
        return _minmaxnorm(self.replace(0, nan))

    def jitter(self, std=0.10):
        """
        add jitter the values of the SimSeries or SimDataFrame
        """
        return _jitter(self, std)

    def _extract_keys_initial(self, initial):
        if self.name_separator in [None, False, '']:
            raise ValueError("`.name_separator` must not be a not empty string.")
        if len(self.columns) == 1 and type(self.columns[0]) is not str:
            if type(self.name) is str:
                if self.name.split(self.name_separator)[0] == initial:
                    objs = [self.name.split(self.name_separator)[-1]]
                else:
                    objs = []
            else:
                objs = [each.split(self.name_separator)[-1] for each in self.index if
                        self.name_separator in each and each[0] == initial]
        else:
            objs = [each.split(self.name_separator)[-1] for each in self.columns if
                    self.name_separator in each and each[0] == initial]
        return list(dict.fromkeys(objs))

    @property
    def wells(self):
        if self.name_separator in [None, '', False]:
            return []
        return self._extract_keys_initial('W')

    @property
    def groups(self):
        if self.name_separator in [None, '', False]:
            return []
        return self._extract_keys_initial('G')

    @property
    def regions(self):
        if self.name_separator in [None, '', False]:
            return []
        return self._extract_keys_initial('R')

    @property
    def attributes(self):
        if self.name_separator in [None, '', False]:
            return {col: [] for col in self.columns}
        atts = {}
        for each in list(self.columns):
            if type(each) is str and self.name_separator in each:
                if each.split(self.name_separator)[0] in atts:
                    atts[each.split(self.name_separator)[0]].append(each.split(self.name_separator)[-1])
                else:
                    atts[each.split(self.name_separator)[0]] = [each.split(self.name_separator)[-1]]
            else:
                if each not in atts:
                    atts[each] = []
        atts = {att: list(dict.fromkeys(atts[att])) for att in atts}
        return atts

    @property
    def properties(self):
        if len(self.attributes.keys()) > 0:
            return list(self.attributes.keys())
        else:
            return []

    def set_name_separator(self, separator):
        """Set the string used to separate parts of column names.

        The separator is used to extract left/right parts of hierarchical names.
        Common choices include ':' or '_'. Operators like '=-+&*/!%' trigger warnings.

        Parameters
        ----------
        separator : str
            Non-empty string to use as name separator.

        Raises
        ------
        TypeError
            If separator is not a non-empty string.
        """
        if type(separator) is str and len(separator) > 0:
            if separator in '=-+&*/!%':
                logging.warning(
                    "The separator '" + separator + "' could be confused with operators.\n it is recommended to use ':' as separator.")
            self.name_separator = separator
        else:
            raise TypeError("The `separator` must be a string.")

    def get_name_separator(self):
        """Get the current name separator string.

        Returns
        -------
        str
            The current name separator, or empty string if not defined.
        """
        if self.name_separator in [None, '', False]:
            warn("`name_separator` is not defined.")
            return ''
        else:
            return self.name_separator

    def interpolate(self, method='slinear', axis='index', limit=None, inplace=False,
                    limit_direction=None, limit_area=None, **kwargs):
        """Fill NaN values using interpolation.

        This wraps :py:meth:`pandas.DataFrame.interpolate` or :py:meth:`pandas.Series.interpolate`
        while preserving units and metadata.

        Parameters
        ----------
        method : str, default 'slinear'
            Interpolation method to use. See pandas documentation for options.
        axis : {0, 1, 'index', 'columns'}, default 'index'
            Axis along which to interpolate.
        limit : int, optional
            Maximum number of consecutive NaN values to fill.
        inplace : bool, default False
            Modify in place if True, return new object if False.
        limit_direction : {'forward', 'backward', 'both'}, optional
            Direction for limit parameter.
        limit_area : {'inside', 'outside'}, optional
            Whether to fill NaN values inside or outside known values.
        **kwargs : optional
            Additional arguments passed to pandas interpolate method.

        Returns
        -------
        SimSeries or SimDataFrame or None
            Interpolated object (or None if inplace=True).
        """
        # Note: ``downcast`` was removed from pandas.interpolate in pandas 2.2;
        # do not forward it to avoid FutureWarning / TypeError.
        axis = _clean_axis(axis)
        if inplace:
            super().interpolate(method=method, axis=axis, limit=limit, inplace=inplace,
                                limit_direction=limit_direction, limit_area=limit_area, **kwargs)
        else:
            return self._class(data=self.as_pandas().interpolate(method=method, axis=axis, limit=limit,
                                                                 inplace=inplace,
                                                                 limit_direction=limit_direction,
                                                                 limit_area=limit_area, **kwargs),
                               **self.params_)

    def fillna(self, value=None, method=None, axis='index', inplace=False,
               limit=None):
        """Fill NaN values with a value or method.

        This wraps :py:meth:`pandas.DataFrame.fillna` or :py:meth:`pandas.Series.fillna`
        while preserving units and metadata.

        Parameters
        ----------
        value : scalar, dict, Series, or DataFrame, optional
            If a scalar, fill all NaN values with this value.
        method : {'backfill', 'bfill', 'pad', 'ffill', None}, optional
            Deprecated fill method.  ``'ffill'``/``'pad'`` delegates to
            :py:meth:`ffill`; ``'bfill'``/``'backfill'`` delegates to
            :py:meth:`bfill`.  Prefer calling those methods directly.
        axis : {0, 1, 'index', 'columns'}, default 'index'
            Axis along which to fill.
        inplace : bool, default False
            Modify in place if True, return new object if False.
        limit : int, optional
            Maximum number of consecutive NaN values to fill.

        Returns
        -------
        SimSeries or SimDataFrame or None
            Filled object (or None if inplace=True).
        """
        # ``method`` and ``downcast`` were removed from pandas.fillna in
        # pandas 2.2.  Translate ``method`` to the appropriate directional
        # fill call; ``downcast`` is silently dropped.
        if method is not None:
            method_lower = str(method).lower()
            if method_lower in ('ffill', 'pad'):
                return self.ffill(axis=axis, inplace=inplace, limit=limit)
            elif method_lower in ('bfill', 'backfill'):
                return self.bfill(axis=axis, inplace=inplace, limit=limit)
        axis = _clean_axis(axis)
        if inplace:
            super().fillna(value=value, axis=axis, inplace=inplace, limit=limit)
        else:
            return self._class(
                data=self.as_pandas().fillna(value=value, axis=axis, inplace=inplace, limit=limit),
                **self.params_)

    def replace(self, to_replace=None, value=None, inplace=False, limit=None, regex=False):
        """Replace values in the object.

        This wraps :py:meth:`pandas.DataFrame.replace` or :py:meth:`pandas.Series.replace`
        while preserving units and metadata.

        Parameters
        ----------
        to_replace : str, regex, list, dict, Series, int, float, or None
            How to find the values that will be replaced.
        value : scalar, dict, list, str, regex, or None
            Value replacement (required if to_replace is not a dictionary, Series, or None).
        inplace : bool, default False
            Modify in place if True, return new object if False.
        limit : int, optional
            Maximum size gap to forward or backward fill.
        regex : bool, default False
            Whether to interpret to_replace and/or value as regular expressions.

        Returns
        -------
        SimSeries or SimDataFrame or None
            Object with replaced values (or None if inplace=True).
        """
        kwargs = dict(to_replace=to_replace, value=value, regex=regex)

        if inplace:
            try:
                super().replace(inplace=True, limit=limit, **kwargs)
            except TypeError:
                super().replace(inplace=True, **kwargs)
        else:
            try:
                pandas_result = self.as_pandas().replace(inplace=False, limit=limit, **kwargs)
            except TypeError:
                pandas_result = self.as_pandas().replace(inplace=False, **kwargs)
            return self._class(data=pandas_result, **self.params_)

    def ffill(self, axis=0, inplace=False, limit=None):
        """Forward fill NaN values, preserving units and metadata."""
        if inplace:
            super().ffill(axis=axis, inplace=True, limit=limit)
        else:
            return self._class(data=self.as_pandas().ffill(axis=axis, limit=limit),
                               **self.params_)

    def bfill(self, axis=0, inplace=False, limit=None):
        """Backward fill NaN values, preserving units and metadata."""
        if inplace:
            super().bfill(axis=axis, inplace=True, limit=limit)
        else:
            return self._class(data=self.as_pandas().bfill(axis=axis, limit=limit),
                               **self.params_)

    def pct_change(self, periods=1, freq=None, **kwargs):
        """Fractional change between current and prior element, preserving metadata.

        Units become dimensionless since the result is a fractional change.

        Note: ``fill_method`` and ``limit`` were removed from
        ``pandas.DataFrame.pct_change`` in pandas 2.2.  Fill any NA values
        before calling this method if that behaviour is needed.
        """
        # Explicitly pass fill_method=None to suppress pandas' deprecated
        # default of fill_method='pad', which triggers a FutureWarning.
        result = self.as_pandas().pct_change(periods=periods, fill_method=None,
                                             freq=freq, **kwargs)
        params = self.params_
        # All output values are dimensionless; build a per-column dict when
        # there are multiple columns so that set_units() succeeds.
        if hasattr(self, 'columns') and len(self.columns) > 1:
            params['units'] = {col: 'dimensionless' for col in self.columns}
        else:
            params['units'] = 'dimensionless'
        return self._class(data=result, **params)

    def asfreq(self, freq, method=None, how=None, normalize=False, fill_value=None):
        """Convert time series to specified frequency, preserving units and metadata."""
        return self._class(data=self.as_pandas().asfreq(freq, method=method, how=how,
                                                        normalize=normalize, fill_value=fill_value),
                           **self.params_)

    def combine_first(self, other):
        """Update null elements with values from other, preserving units and metadata."""
        other_pd = other.as_pandas() if hasattr(other, 'as_pandas') else other
        return self._rewrap(self.as_pandas().combine_first(other_pd))

    def isin(self, values):
        """Element-wise check whether values are in the given set, preserving Sim type."""
        return self._rewrap(self.as_pandas().isin(values))

    def compare(self, other, align_axis=1, keep_shape=False, keep_equal=False, result_names=('self', 'other')):
        """Compare with another object, preserving Sim type."""
        other_pd = other.as_pandas() if hasattr(other, 'as_pandas') else other
        result = self.as_pandas().compare(other_pd, align_axis=align_axis,
                                          keep_shape=keep_shape, keep_equal=keep_equal,
                                          result_names=result_names)
        # compare() may change the column structure, so build with minimal metadata
        from .frame import SimDataFrame
        from .series import SimSeries
        if isinstance(result, DataFrame):
            return SimDataFrame(data=result)
        return SimSeries(data=result)

    def swaplevel(self, i=-2, j=-1, axis=0):
        """Swap levels i and j in a MultiIndex, preserving units and metadata."""
        return self._class(data=self.as_pandas().swaplevel(i, j, axis=axis), **self.params_)

    def update(self, other, **kwargs):
        """Modify in place using values from other, preserving units."""
        other_pd = other.as_pandas() if hasattr(other, 'as_pandas') else other
        super().update(other_pd, **kwargs)

    def align(self, other, join='outer', axis=None, level=None, copy=None,
              fill_value=None):
        """Align two objects on their axes, returning two Sim objects."""
        other_pd = other.as_pandas() if hasattr(other, 'as_pandas') else other
        align_kwargs = dict(join=join, axis=axis, level=level, fill_value=fill_value)
        if copy is not None:
            align_kwargs['copy'] = copy
        left, right = self.as_pandas().align(other_pd, **align_kwargs)
        left_wrapped = self._rewrap(left)
        right_wrapped = other._rewrap(right) if hasattr(other, '_rewrap') else right
        return left_wrapped, right_wrapped

    @property
    def type(self):
        return str(type(self))

    def to_frame(self):
        return self.to_simdataframe()

    def to_Pandas(self):
        return self.to_pandas()

    def toPandas(self):
        return self.to_pandas()

    def as_Pandas(self):
        return self.as_pandas()

    def asPandas(self):
        return self.as_pandas()

    def to_Series(self):
        return self.to_series()

    def toSeries(self):
        return self.to_series()

    def as_Series(self):
        return self.as_series()

    def asSeries(self):
        return self.as_series()

    def to_SimSeries(self):
        return self.to_simseries()

    def toSimSeries(self):
        return self.to_simseries()

    def as_SimSeries(self):
        return self.as_simseries()

    def asSimSeries(self):
        return self.as_simseries()

    def to_DataFrame(self):
        return self.to_dataframe()

    def toDataFrame(self):
        return self.to_dataframe()

    def as_DataFrame(self):
        return self.as_dataframe()

    def asDataFrame(self):
        return self.as_dataframe()

    def to_SimDataFrame(self):
        return self.to_simdataframe()

    def toSimDataFrame(self):
        return self.to_simdataframe()

    def as_SimDataFrame(self):
        return self.as_simdataframe()

    def asSimDataFrame(self):
        return self.as_simdataframe()

    @property
    def Series(self):
        return self.as_series()

    @property
    def s(self):
        return self.as_series()

    @property
    def S(self):
        return self.as_series()

    @property
    def DataFrame(self):
        return self.as_dataframe()

    @property
    def df(self):
        return self.as_dataframe()

    @property
    def DF(self):
        return self.as_dataframe()

    @property
    def ss(self):
        return self.to_simseries()

    @property
    def SS(self):
        return self.to_simseries()

    @property
    def SimDataFrame(self):
        return self.as_simdataframe()

    @property
    def sdf(self):
        return self.as_simdataframe()

    @property
    def SDF(self):
        return self.as_simdataframe()

    def zeros(self, axis=None, value=0):
        """
        Finds the columns or rows where all its values are equal to `value` (by default is 0).
        Returns a Series with bool indicating True at the columns or rows that match the condition.

        Parameters
        ----------
        axis = int or str
            0 for rows,
            1 for columns

        Returns
        -------
            Series
        """
        axis = 1 if axis is None and len(self.columns) == 1 else 0
        axis = _clean_axis(axis)
        if axis == 2:
            return self.zeros(axis=0, value=value) + self.zero(axis=1, value=value)
        limit = len(self) if axis == 0 else len(self.columns)
        return (self == value).sum(axis=axis) == limit

    def dropzeros(self, axis=None):
        """
        alias for .drop_zeros() method
        """
        return self.drop_zeros(axis=axis)

    def dropZeros(self, axis=None):
        """
        alias for .drop_zeros() method
        """
        return self.drop_zeros(axis=axis)

    def aggregate(self, func=None, axis=0, *args, **kwargs):
        axis = _clean_axis(axis)
        return self._class(data=self.to_pandas().aggregate(func=func, axis=axis, *args, **kwargs), **self.params_)

    def squeeze(self, axis=None):
        """
        wrapper of pandas.squeeze

        SimSeries with a single element and no units (or unitless) are squeezed to a scalar.
        SimSeries without units or unitless are squeezed to a Series.
        SimDataFrame without units or unitless are squeezed to a DataFrame.
        SimDataFrame with a single row or column are squeezed to a SimSeries.
        SimDataFrame with a single row or column and without units or unitless are squeezed to a Series.
        SimDataFrame with a single element and no units (or unitless) are squeezed to a scalar.

        Parameters
        ----------
        axis : {0 or 'index', 1 or 'columns', None}, default None
            A specific axis to squeeze. By default, all length-1 axes are squeezed., optional

        Returns
        -------
        SimDataFrame, DataFrame, SimSeries, Series, or scalar
            The projection after squeezing axis or all the axes and units

        """
        from .frame import SimDataFrame
        from .series import SimSeries
        if self._class is SimDataFrame:
            if len(self.columns) == 1 or len(self.index) == 1:
                return self.to_simseries().squeeze()
            elif len(self.get_units()) == 0 or \
                    array([(u is None or str(u).lower().strip() in ['unitless', 'dimensionless']) for u in
                           self.get_units().values()]).all():
                return self.as_DataFrame()
            else:
                return self
        elif self._class is SimSeries:
            if len(self) == 1:
                if len(self.get_units()) == 0 or array(
                        [(u is None or str(u).lower().strip() in ['unitless', 'dimensionless']) for u in
                         self.get_units().values()]).all():
                    return self.iloc[0]
                unit = self.units if type(self.units) is str else self.units.get(self.index[0], self.units.get(self.name))
                return units(self.as_pandas().iloc[0], unit)
            elif len(self.get_units()) == 0 or array(
                    [(u is None or str(u).lower().strip() in ['unitless', 'dimensionless']) for u in
                     self.get_units().values()]).all():
                return self.as_Series()
            elif type(self.get_units()) is dict and len(set(self.get_units(self.index).values())) == 1:
                params_ = self.params_
                params_['units'] = list(set(self.get_units(self.index).values()))[0]
                return SimSeries(self.as_Series(), **params_)
            else:
                return self
        else:
            return self

    @property
    def T(self):
        return self.transpose()

    @property
    def right(self):
        return list(set(_right(self, self.name_separator).values()))

    @property
    def left(self):
        return list(set(_left(self, self.name_separator).values()))

    def rename_right(self, inplace=False):
        from .frame import SimDataFrame
        from .series import SimSeries
        if self.name_separator in [None, '', False]:
            warn("`name_separator` is not defined. Set it using `.set_name_separator('string')`")
            return self
        new_names = _right(self, self.name_separator)
        if self._class is SimDataFrame:
            if len(set(new_names.keys())) != len(set(new_names.values())):
                new_names = dict(zip(new_names.keys(), new_names.keys()))
        elif self._class is SimSeries:
            if len(self.columns) == 1:
                new_names = list(new_names.values())[0]
        if inplace:
            self.rename(columns=new_names, inplace=True)
        else:
            return self.rename(columns=new_names, inplace=False)

    def rename_left(self, inplace=False):
        from .frame import SimDataFrame
        from .series import SimSeries
        if self.name_separator in [None, '', False]:
            warn("`name_separator` is not defined. Set it using `.set_name_separator('string')`")
            return self
        new_names = _left(self, self.name_separator)
        if self._class is SimDataFrame:
            if len(set(new_names.keys())) != len(set(new_names.values())):
                new_names = dict(zip(new_names.keys(), new_names.keys()))
        elif self._class is SimSeries:
            if len(self.columns) == 1:
                new_names = list(new_names.values())[0]
        if inplace:
            self.rename(columns=new_names, inplace=True)
        else:
            return self.rename(columns=new_names, inplace=False)

    def renameRight(self, inplace=False):
        return self.rename_right(inplace=inplace)

    def renameLeft(self, inplace=False):
        return self.rename_left(inplace=inplace)

    def _common_rename(self, other,
                       intersection_character=None,
                       other_name_separator=None,
                       complex_names=False,
                       **kwargs):
        if intersection_character is None:
            intersection_character = self.intersection_character
        if hasattr(other, 'name_separator') and other.name_separator is not None:
            other_name_separator = other.name_separator
        elif other_name_separator is None:
            other_name_separator = self.name_separator
            logging.warning(
                "'other' does not have `.name_separator` attribute or it is defined as None, my `.name_separator` will be used: '" + str(
                    self.name_separator) + "'.")
        if self._reverse_:
            return _common_rename(other, self,
                                  intersection_character=intersection_character,
                                  name_separator_2=other_name_separator,
                                  complex_names=complex_names,
                                  **kwargs)
        else:
            return _common_rename(self, other,
                                  intersection_character=intersection_character,
                                  name_separator_2=other_name_separator,
                                  complex_names=complex_names,
                                  **kwargs)

    def _joined_index(self, other, *, drop_duplicates=False, keep='first'):
        from .common.merger import merge_index
        return merge_index(self, other, how='outer', drop_duplicates=drop_duplicates, keep=keep)

    def _common_index(self, other, *, drop_duplicates=True, keep='first'):
        from .common.merger import merge_index
        return merge_index(self, other, how='inner', drop_duplicates=drop_duplicates, keep=keep)

    def _merge_index(self, other, how='outer', *, drop_duplicates=True, keep='first'):
        from .common.merger import merge_index
        return merge_index(self, other, how=how, drop_duplicates=drop_duplicates, keep=keep)

    def merge(self, right, how='inner', on=None, left_on=None, right_on=None, left_index=None, right_index=None,
              sort=False, suffixes=('_x', '_y'), copy=True, indicator=False, validate=None):
        from .common.merger import merge as _merge
        if on is None and left_on is None and right_on is None and right_index is None and left_index is None:
            left_index, right_index = True, True
        return _merge(self, right, how=how, on=on, left_on=left_on, right_on=right_on, left_index=left_index,
                      right_index=right_index, sort=sort, suffixes=suffixes, copy=copy, indicator=indicator,
                      validate=validate)

    def shift(self, periods=1, freq=None, axis=0, fill_value=None):
        """
        wrapper for Pandas shift method

        Shift index by desired number of periods with an optional time freq.

        When freq is not passed, shift the index without realigning the data.
        If freq is passed (in this case, the index must be date or datetime,
        or it will raise a NotImplementedError), the index will be increased using the periods and the freq. freq can be inferred when specified as "infer" as long as either freq or inferred_freq attribute is set in the index.

        Parameters
periodsint
Number of periods to shift. Can be positive or negative.

freqDateOffset, tseries.offsets, timedelta, or str, optional
Offset to use from the tseries module or time rule (e.g. 'EOM'). If freq is specified then the index values are shifted but the data is not realigned. That is, use freq if you would like to extend the index when shifting and preserve the original data. If freq is specified as "infer" then it will be inferred from the freq or inferred_freq attributes of the index. If neither of those attributes exist, a ValueError is thrown.

axis{0 or 'index', 1 or 'columns', None}, default None
Shift direction.

fill_valueobject, optional
The scalar value to use for newly introduced missing values. the default depends on the dtype of self. For numeric data, np.nan is used. For datetime, timedelta, or period data, etc. NaT is used. For extension dtypes, self.dtype.na_value is used.

Changed in version 1.1.0.

Returns
SimDataFrame
Copy of input object, shifted.

        """
        return self._class(data=self.as_pandas().shift(periods=periods, freq=freq, axis=axis, fill_value=fill_value),
                           **self.params_)

    def to(self, units):
        """
        returns the dataframe converted to the requested units if possible, if not, returns the original values.
        """
        converted = self.convert(units)
        return self if converted is None else converted

    def index_to(self, units):
        """
        returns the dataframe with the index converted to the requested units if possible, if not, returns the original values.
        """
        if _convertible(self.index_units, units):
            params_ = self.params_
            params_['index_name'] = self.index_name if self.index.name is None else self.index.name
            params_['index_units'] = units
            if type(params_['units']) not in (str, type(None)) and self.index.name in params_['units']:
                params_['units'][self.index.name] = units
            data = self.as_pandas().copy()
            data.index = self.index.to(units)
            return self._class(data=data, **params_)
        else:
            return self

    def like(self, units):
        """
        returns the dataframe replacing its units by the requested `units`.
        NO CONVERSION IS APPLIED!
        """
        result = self.copy()
        result.set_units(units)
        return result

    @property
    def index_name(self):
        return self.index.name

    @index_name.setter
    def index_name(self, name):
        self.set_index_name(name)

    @property
    def index_units(self):
        return self.get_index_units()

    @index_units.setter
    def index_units(self, units):
        return self.set_index_units(units)

    def set_index_name(self, name):
        if type(name) is str and len(name.strip()) > 0:
            self.index.name = name.strip()
        elif name is None:
            logging.warning("The index_name has been set to `None`.")
        elif name == '':
            logging.warning("The index_name has been set to an empty string.")
        else:
            try:
                self.index.name = name
            except Exception:
                raise ValueError("Not valid index name.")

    def get_wells(self, pattern=None):
        """
        Will return a tuple of all the well names in case.

        If the pattern variable is different from None only wells
        matching the pattern will be returned; the matching is based
        on fnmatch():
            Pattern     Meaning
            *           matches everything
            ?           matches any single character
            [seq]       matches any character in seq
            [!seq]      matches any character not in seq

        """
        if pattern is not None and type(pattern) is not str:
            raise TypeError('pattern argument must be a string.')
        if pattern is None:
            return tuple(self.wells)
        else:
            return tuple(fnmatch.filter(self.wells, pattern))

    def get_groups(self, pattern=None):
        """
        Will return a tuple of all the group names in case.

        If the pattern variable is different from None only groups
        matching the pattern will be returned; the matching is based
        on fnmatch():
            Pattern     Meaning
            *           matches everything
            ?           matches any single character
            [seq]       matches any character in seq
            [!seq]      matches any character not in seq

        """
        if pattern is not None and type(pattern) is not str:
            raise TypeError('pattern argument must be a string.')
        if pattern is None:
            return self.groups
        else:
            return tuple(fnmatch.filter(self.groups, pattern))

    def get_regions(self, pattern=None):
        """
        Will return a tuple of all the region names in case.

        If the pattern variable is different from None only regions
        matching the pattern will be returned; the matching is based
        on fnmatch():
            Pattern     Meaning
            *           matches everything
            ?           matches any single character
            [seq]       matches any character in seq
            [!seq]      matches any character not in seq
        """
        if pattern is not None and type(pattern) is not str:
            raise TypeError('pattern argument must be a string.')
        if pattern is None:
            return self.regions
        else:
            return tuple(fnmatch.filter(self.regions, pattern))

    def get_attributes(self, pattern=None):
        """
        Will return a dictionary of all the attributes names in case as keys
        and their related items as values.

        If the pattern variable is different from None only attributes
        matching the pattern will be returned; the matching is based
        on fnmatch():
            Pattern     Meaning
            *           matches everything
            ?           matches any single character
            [seq]       matches any character in seq
            [!seq]      matches any character not in seq
        """
        if pattern is None:
            return tuple(self.attributes.keys())
        else:
            return tuple(fnmatch.filter(tuple(self.attributes.keys()), pattern))

    def days_in_year(self, column=None):
        """
        returns a SimSeries with the number of days in a particular year

        Parameters
        ----------
        column : str
            The selected column must be an array of dtype integer, date, datetime containing
            the year to calculate the number of day.

        Returns
        -------
        a new SimSeries with the resulting array and same index as the input.
        """
        from .frame import SimDataFrame
        from .series import SimSeries
        params_ = self.params_
        params_['index'] = self.index
        params_['name'] = 'days_in_year'
        if type(params_['units']) is dict:
            params_['units']['days_in_year'] = 'days'
        else:
            params_['units'] = 'days'
        if column is not None:
            if type(column) is str and column in self.columns:
                if self[column].dtype in ('int', 'int64') and self[column].min() > 0:
                    params_['name'] = 'days_in_year'
                    params_['units'] = 'days'
                    return SimSeries(data=days_in_year(self[column].to_numpy()), **params_)
                elif 'datetime' in str(self[column].dtype):
                    return days_in_year(self[column])
                else:
                    raise ValueError('selected column is not a valid date or year integer')
            elif type(column) is str and column not in self.columns:
                raise ValueError('the selected column is not in this SimDataFrame')
            elif type(column) is not str and hasattr(column, '__iter__'):
                result = SimDataFrame(data={}, index=self.index, **self.params_)
                for col in column:
                    if col in self.columns:
                        result[col] = days_in_year(self[col])
                        result.set_units('days', col)
                return result
        else:
            params_['name'] = 'days_in_year'
            params_['index'] = self.index
            params_['index_units'] = self.index_units
            params_['units'] = 'days'
            if self.index.dtype in ('int', 'int64') and self.index.min() > 0:
                return SimSeries(data=list(days_in_year(self.index.to_numpy())), **params_)
            elif 'datetime' in str(self.index.dtype):
                return SimSeries(data=list(days_in_year(self.index)), **params_)
            else:
                raise ValueError('index is not a valid date or year integer')

    def real_year(self, column=None):
        """
        returns a SimSeries with the year and cumulative days as fraction

        Parameters
        ----------
        column : str
            The selected column must be a datetime array.

        Returns
        -------
        a new SimSeries with the resulting array and same index as the input.
        """
        from .frame import SimDataFrame
        from .series import SimSeries
        params_ = self.params_
        params_['index'] = self.index
        params_['name'] = 'realYear'
        params_['units'] = 'Years'
        if column is not None:
            if type(column) is str and column in self.columns:
                if 'datetime' in str(self[column].dtype):
                    return SimSeries(data=real_year(self[column]), **params_)
                else:
                    raise ValueError('selected column is not a valid date format')
            elif type(column) is str and column not in self.columns:
                raise ValueError('the selected column is not in this SimDataFrame')
            elif type(column) is not str and hasattr(column, '__iter__'):
                result = SimDataFrame(data={}, index=self.index, **self.params_)
                for col in column:
                    if col in self.columns:
                        result[col] = real_year(self[col])
                return result
        else:
            if 'datetime' in str(self.index.dtype):
                return SimSeries(data=list(real_year(self.index)), **params_)
            else:
                raise ValueError('index is not a valid date or year integer')

    # function alias
    def daysInYear(self, column=None):
        """
        returns a SimSeries with the number of days in a particular year

        Parameters
        ----------
        column : str
            The selected column must be an array of dtype integer, date, datetime containing
            the year to calculate the number of day.

        Returns
        -------
        a new SimSeries with the resulting array and same index as the input.
        """
        return self.days_in_year(column=column)

    def daysinyear(self, column=None):
        """
        returns a SimSeries with the number of days in a particular year

        Parameters
        ----------
        column : str
            The selected column must be an array of dtype integer, date, datetime containing
            the year to calculate the number of day.

        Returns
        -------
        a new SimSeries with the resulting array and same index as the input.
        """
        return self.days_in_year(column=column)

    def DaysInYear(self, column=None):
        """
        returns a SimSeries with the number of days in a particular year

        Parameters
        ----------
        column : str
            The selected column must be an array of dtype integer, date, datetime containing
            the year to calculate the number of day.

        Returns
        -------
        a new SimSeries with the resulting array and same index as the input.
        """
        return self.days_in_year(column=column)

    def realYear(self, column=None):
        """
        returns a SimSeries with the year and cumulative days as fraction

        Parameters
        ----------
        column : str
            The selected column must be a datetime array.

        Returns
        -------
        a new SimSeries with the resulting array and same index as the input.
        """
        return self.real_year(column=column)

    def realyear(self, column=None):
        """
        returns a SimSeries with the year and cumulative days as fraction

        Parameters
        ----------
        column : str
            The selected column must be a datetime array.

        Returns
        -------
        a new SimSeries with the resulting array and same index as the input.
        """
        return self.real_year(column=column)

    def RealYear(self, column=None):
        """
        returns a SimSeries with the year and cumulative days as fraction

        Parameters
        ----------
        column : str
            The selected column must be a datetime array.

        Returns
        -------
        a new SimSeries with the resulting array and same index as the input.
        """
        return self.real_year(column=column)

    def _check_by(self, by, raise_by_error=True):
        if by is None:
            by = []
        elif type(by) is not str and hasattr(by, '__iter__'):
            new_by = []
            for each in by:
                if not hashable(each):
                    each = tuple(each)
                if each in self.columns:
                    new_by.append(each)
                elif isinstance(self.index, DatetimeIndex) and each in [self.index.year, self.index.month,
                                                                        self.index.day]:
                    new_by.append(each)
                elif isinstance(self.index, MultiIndex) and each in [self.index.get_level_values(i) for i in
                                                                     range(len(self.index.levels))] + list(
                        self.index.levels):
                    new_by.append(each)
                elif raise_by_error:
                    raise ValueError("The column '" + str(each) + "' is not present in this frame")
                else:
                    logging.warning("The column '" + str(by) + "' is not present in this frame")
            by = new_by
        elif by in self.columns:
            by = [by]
        elif raise_by_error:
            raise ValueError("The column '" + str(by) + "' is not present in this frame")
        else:
            by = []
            logging.warning("The column '" + str(by) + "' is not present in this frame")
        user_by = by if len(by) > 0 else None
        return by, user_by

    def _aggregated_calculation(self, by, agg):
        if not self._is_frame() and (agg[:3] in ('int', 'rep') or agg in ('cum', 'cumulative')):
            return self.sdf._aggregated_calculation(by, agg).to_simseries()
        result = self.as_pandas().groupby(by=by)
        params_ = self.params_
        if agg == 'first':
            result = result.first()
        elif agg == 'last':
            result = result.last()
        elif agg == 'max':
            result = result.max()
        elif agg == 'min':
            result = result.min()
        elif agg in ['mean', 'avg']:
            result = result.mean()
        elif agg == 'median':
            result = result.median()
        elif agg == 'std':
            result = result.std()
        elif agg == 'sum':
            result = result.sum()
        elif agg == 'count':
            result = result.count()
        elif agg[:3] == 'int':  # from 'integrate', 'integral'
            # from the first row of each group to the first row of the next group
            integral = self.integrate()
            params_['units'] = integral._units_list()
            result = integral.as_pandas().groupby(by=by)
            values = concat_compat([result.first(), result.last().iloc[-1:]])
            result = DataFrame(data=np_diff(values.to_numpy(), axis=0), index=result.first().index,
                               columns=self.columns)
        elif agg[:3] == 'rep':  # from 'representative'
            result = self.integrate()
            result = result.as_pandas().groupby(by=by)  # self.index.year
            index = DataFrame(data=self.index, index=self.index).groupby(by=by)  # self.index.year
            index = np_append(index.first().to_numpy(), index.last().to_numpy()[-1])
            delta_index = np_diff(index)
            if isinstance(self.index, DatetimeIndex):
                delta_index = delta_index.astype('timedelta64[s]').astype('float64') / 60 / 60 / 24
            values = concat_compat([result.first(), result.last().iloc[-1:]])
            delta_values = np_diff(values.transpose())
            result = DataFrame(data=(delta_values / delta_index).transpose(), index=result.first().index,
                               columns=self.columns)
            # params_['units'] = result.get_units()
        elif agg in ['cum', 'cumulative', 'cumsum']:  # the cumulative at the end of each group
            result = self.cumsum().as_pandas().groupby(by=by).last()
        else:
            raise ValueError("`agg` parameter is not valid.")
        return _set_method_units(self._class(data=result, **params_), agg)

    def _fill_daily(self, group_by=None, fillna_method=False, raise_by_error=True, **kwargs):
        """
        Fill the gaps in DateTimeIndex, completing the missing days in the index and populating the missing values if requiered.

        Returns
        -------

        """
        result = self.copy()

        by = group_by

        if len(by) > 3:  # user criteria to group by
            index_backup = MultiIndex.from_tuples([(int(i[0]), int(i[1]), int(i[2])) for i in self.index])
            result.index.names = by[3:]
            result.index = MultiIndex.from_tuples([tuple(i[3:]) for i in result.index]) if len(by) > 4 else [i[3] for i
                                                                                                             in
                                                                                                             result.index]
            result = result.reset_index()
        else:
            index_backup = result.index

        result.index = to_datetime(['-'.join(map(str, i)) for i in index_backup])
        result.index.name = 'DATE'
        if len(by) == 4:
            new_df = None
            for group in result[by[3]].unique():
                group_df = result[result[by[3]] == group]
                if len(group_df) == 0:
                    continue
                daily_index = date_range(min(group_df.index), max(group_df.index), freq='D')
                group_df = group_df.reindex(index=daily_index)

                if fillna_method is False:
                    pass
                elif fillna_method is None:
                    group_df = group_df.interpolate(method='time').ffill()
                elif fillna_method in ['pad', 'ffill']:
                    group_df = group_df.ffill()
                elif fillna_method in ['backfill', 'bfill']:
                    group_df = group_df.bfill()
                elif fillna_method in ['linear', 'time', 'index', 'values', 'nearest',
                                       'zero', 'slinear', 'quadratic', 'cubic', 'barycentric']:
                    group_df = group_df.interpolate(method=fillna_method).ffill()
                elif fillna_method in ['polynomial', 'spline']:
                    group_df = group_df.interpolate(method=fillna_method, order=kwargs['order']).ffill()
                if new_df is None:
                    new_df = group_df.copy()
                else:
                    new_df = concat_compat([new_df, group_df])
        elif len(by) == 3:
            daily_index = date_range(min(result.index), max(result.index), freq='D')
            result = result.reindex(index=daily_index)
            if fillna_method is False:
                pass
            elif fillna_method is None:
                result = result.interpolate(method='time')
            elif fillna_method in ['pad', 'ffill']:
                result = result.ffill()
            elif fillna_method in ['backfill', 'bfill']:
                result = result.bfill()
            elif fillna_method in ['linear', 'time', 'index', 'values', 'nearest',
                                   'zero', 'slinear', 'quadratic', 'cubic', 'barycentric']:
                result = result.interpolate(method=fillna_method)
            elif fillna_method in ['polynomial', 'spline']:
                result = result.interpolate(method=fillna_method, order=kwargs['order'])
        else:
            raise NotImplementedError('Not able to reindex grouping by more than one column.')

        by = [result.index.year, result.index.month, result.index.day] + by[3:]
        result = result.groupby(by=by).first()
        return result

    def _fill_timely(self, group_by=None, fillna_method=False, raise_by_error=True, freq=None, **kwargs):
        """
        Fill the gaps in DateTimeIndex, completing the missing days in the index and populating the missing values if requiered.

        Returns
        -------

        """
        if freq is None:
            raise ValueError('`freq` parameter must not be None.')

        result = self.copy()

        by = group_by

        if len(by) > 3:  # user criteria to group by
            index_backup = MultiIndex.from_tuples([(int(i[0]), int(i[1]), int(i[2])) for i in self.index])
            result.index.names = by[3:]
            result.index = MultiIndex.from_tuples([tuple(i[3:]) for i in result.index]) if len(by) > 4 else [i[3] for
                                                                                                             i in
                                                                                                             result.index]
            result = result.reset_index()
        else:
            index_backup = result.index

        result.index = to_datetime(['-'.join(map(str, i)) for i in index_backup])
        result.index.name = 'DATE'
        if len(by) == 4:
            new_df = None
            for group in result[by[3]].unique():
                group_df = result[result[by[3]] == group]
                if len(group_df) == 0:
                    continue
                new_index = date_range(min(group_df.index), max(group_df.index), freq=freq)
                group_df = group_df.reindex(index=new_index)

                if fillna_method is False:
                    pass
                elif fillna_method is None:
                    group_df = group_df.interpolate(method='time').ffill()
                elif fillna_method in ['pad', 'ffill']:
                    group_df = group_df.ffill()
                elif fillna_method in ['backfill', 'bfill']:
                    group_df = group_df.bfill()
                elif fillna_method in ['linear', 'time', 'index', 'values', 'nearest',
                                       'zero', 'slinear', 'quadratic', 'cubic', 'barycentric']:
                    group_df = group_df.interpolate(method=fillna_method).ffill()
                elif fillna_method in ['polynomial', 'spline']:
                    group_df = group_df.interpolate(method=fillna_method, order=kwargs['order']).ffill()
                if new_df is None:
                    new_df = group_df.copy()
                else:
                    new_df = concat_compat([new_df, group_df])
        elif len(by) == 3:
            new_index = date_range(min(result.index), max(result.index), freq=freq)
            result = result.reindex(index=new_index)
            if fillna_method is False:
                pass
            elif fillna_method is None:
                result = result.interpolate(method='time')
            elif fillna_method in ['pad', 'ffill']:
                result = result.ffill()
            elif fillna_method in ['backfill', 'bfill']:
                result = result.bfill()
            elif fillna_method in ['linear', 'time', 'index', 'values', 'nearest',
                                   'zero', 'slinear', 'quadratic', 'cubic', 'barycentric']:
                result = result.interpolate(method=fillna_method)
            elif fillna_method in ['polynomial', 'spline']:
                result = result.interpolate(method=fillna_method, order=kwargs['order'])
        else:
            raise NotImplementedError('Not able to reindex grouping by more than one column.')

        by = [result.index.year, result.index.month, result.index.day] + by[3:]
        result = result.groupby(by=by).first()
        return result

    def _make_day(self, day: str, MM: int, YYYY: int) -> str:
        if day not in ['-first', '-last', '-max', '-mid']:
            if int(day.strip('-')) >= 1 and int(day.strip('-')) <= 28:
                return day
            if int(day.strip('-')) <= 0:
                return '-01'
            last_day_of_month = days_in_month(MM, YYYY)
            if int(day.strip('-')) <= last_day_of_month:
                return day
            else:
                return '-' + str(last_day_of_month)
        if day == '-first':
            return '-' + str(self.index.where((self.index.year == YYYY) & (self.index.month == MM)).min().day).zfill(2)
        elif day == '-last':
            return '-' + str(self.index.where((self.index.year == YYYY) & (self.index.month == MM)).max().day).zfill(2)
        elif day == '-max':
            return '-' + str(days_in_month(MM, YYYY))
        elif day == '-mid':
            return '-14' if MM == 2 else '-15'

    def _make_month(self, month: str, YYYY: int) -> str:
        if month not in ['-first', '-last', '-max', '-mid']:
            if int(month.strip('-')) >= 1 and int(month.strip('-')) <= 12:
                return month
            if int(month.strip('-')) <= 0:
                return '-01'
            else:  # int(month.strip('-')) > 12
                return '-12'
        if month == '-first':
            return '-' + str(self.index.where(self.index.year == YYYY).min().month).zfill(2)
        elif month == '-last':
            return '-' + str(self.index.where(self.index.year == YYYY).max().month).zfill(2)
        elif month == '-max':
            return '-12'
        elif month == '-mid':
            return '-07'

    def _make_month_day(self, day: str, month: str, YYYY: int) -> str:
        MM = self._make_month(month, YYYY)
        DD = '-01' if month == '-mid' else self._make_day(day, int(MM[1:]), YYYY)
        return MM + DD

    def daily(self, agg='mean', datetime_index=True, by=None,
              complete_index=False, fillna_method=None, raise_by_error=True, **kwargs):
        """
        return a dataframe with a single row per day.
        index must be a date type.

        available gropuing calculations are:
            first : keeps the first row per day
            last : keeps the last row per day
            max : returns the maximum value per day
            min : returns the minimum value per day
            mean or avg : returns the average value per day
            median : returns the median value per day
            std : returns the standard deviation per day
            sum : returns the summation of all the values per day
            count : returns the number of rows per day
            integrate : calculates the numerical integration per day, over the index (a datetime-index)
            representative : calculates the representative mean per day, as the numerical integration of the column over the index (a datetime-index) then divided by the elapsed time between the first and las row of each day
            cumsum or cumulative : run cumsum per day, over the columns and then return the last value of each year

        datetime_index : bool
            if True the index will converted to DateTimeIndex
            if False the index will be a MultiIndex (Year, Month, Day)

        by : label or list of labels, optional.
            Used to determine the groups for the groupby.
            If by is a function, it's called on each value of the object's index.
            If a dict or Series is passed, the Series or dict VALUES will be used
            to determine the groups (the Series' values are first aligned; see .align() method).
            If an ndarray is passed, the values are used as-is to determine the groups.
            A label or list of labels may be passed to group by the columns in self.
            Notice that a tuple is interpreted as a (single) key.

        complete_index : bool, optional. Default False
            Will reindex the dataframe to new index containing every day between
            the first and the last dates in the input index.
            If set to True, by default will autocomplete the null values using
            linear interpolation considering the length of time intervals from
            the index.
            This behavior can be changed by setting the `fillna_method` parameter.

        fillna_method : str or False, optional. Default is False
            Ignored if `complete_index` is False
            If not False, will fill null values using the indicated method.
            Available method to fill NA are the methods from Pandas fillna and
            Pandas interpolate.
            Methods from fillna:
                'pad' / 'ffill': propagate last valid observation forward to
                                 next valid observation.
                'backfill' / 'bfill': use next valid observation to fill gap.
            Methods from interpolate:
                'linear': Ignore the index and treat the values as equally spaced.
                'time': Works on daily and higher resolution data to interpolate given length of interval.
                'index', 'values': use the actual numerical values of the index.
            Methods from scipy.interpolate.interp1d (passed from interpolate):
                'nearest'
                'zero'
                'slinear'
                'quadratic'
                'cubic'
                'spline'
                'barycentric'
                'polynomial'
                These methods use the numerical values of the index.
                Both 'polynomial' and 'spline' require that you also specify
                an order (int), e.g.
                    df.daily(fillna_method='polynomial', order=5).

        """
        if not isinstance(self.index, DatetimeIndex):
            raise TypeError('index must be of datetime type.')

        if fillna_method in ['polynomial', 'spline']:
            if 'order' not in kwargs:
                raise ValueError(
                    "The '" + fillna_method + "' fillna_method requieres one additional parameter 'order':\n   df.daily(fillna_method='polynomial', order=5)")
            if type(kwargs['order']) is not int:
                raise ValueError(
                    "The 'order' parameter must be an integer:\n   df.daily(fillna_method='polynomial', order=5)")

        if type(agg) is bool and type(datetime_index) is not bool:
            agg, datetime_index = datetime_index, agg
        elif type(agg) is bool and datetime_index is True:
            agg, datetime_index = 'mean', agg

        raise_by_error = bool(raise_by_error)

        by, user_by = self._check_by(by, raise_by_error=raise_by_error)
        by = [self.index.year, self.index.month, self.index.day] + by

        output = self._aggregated_calculation(by, agg)

        if complete_index:
            output = output._fill_daily(group_by=by, fillna_method=fillna_method, raise_by_error=raise_by_error,
                                        **kwargs)

        if user_by is None:
            output.index = MultiIndex.from_tuples([(int(y), int(m), int(d)) for y, m, d in output.index])
        elif len(user_by) == 1:
            output.index = MultiIndex.from_tuples([(int(i[0]), int(i[1]), int(i[2]), i[3]) for i in output.index])
        else:
            output.index = MultiIndex.from_tuples(
                [(int(i[0]), int(i[1]), int(i[2]),) + tuple(i[3:]) for i in output.index])

        if datetime_index:
            if user_by is None:
                output.index = to_datetime(
                    [str(YYYY) + '-' + str(MM).zfill(2) + '-' + str(DD).zfill(2) for YYYY, MM, DD in output.index])
                output.index.names = ['DATE']
                output.index.name = 'DATE'
                if 'DATE' not in output.get_units():
                    output.set_units('date', 'DATE')
            elif len(user_by) == 1:
                output.index = MultiIndex.from_tuples(
                    [(to_datetime(str(i[0]) + '-' + str(i[1]).zfill(2) + '-' + str(i[2]).zfill(2)), i[3]) for i in
                     output.index])
            else:
                output.index = MultiIndex.from_tuples(
                    [(to_datetime(str(i[0]) + '-' + str(i[1]).zfill(2) + '-' + str(i[2]).zfill(2)),) + tuple(i[3:])
                     for i in output.index])
            if user_by is not None:
                output.index.names = ['DATE'] + user_by
                output.index.name = 'DATE' + '_' + '_'.join(map(str, user_by))
        elif user_by is None:
            output.index.names = ['YEAR', 'MONTH', 'DAY']
            output.index.name = 'YEAR_MONTH_DAY'
        else:
            output.index.names = ['YEAR', 'MONTH', 'DAY'] + user_by
            output.index.name = 'YEAR_MONTH_DAY' + '_' + '_'.join(map(str, user_by))

        if not datetime_index:
            if 'YEAR' not in output.get_units():
                output.set_units('year', 'YEAR')
            if 'MONTH' not in output.get_units():
                output.set_units('month', 'MONTH')
            if 'DAY' not in output.get_units():
                output.set_units('day', 'DAY')

        return output

    def monthly(self, agg='mean', datetime_index=False, by=None, day=None,
                complete_index=False, fillna_method=None, raise_by_error=True):
        """
        Return a dataframe with a single row per month.
        index must be a date type.

        available gropuing aggregations are:
            first : keeps the first row per month
            last : keeps the last row per month
            max : returns the maximum value per month
            min : returns the minimum value per month
            mean or avg : returns the average value per month
            median : returns the median value per month
            std : returns the standard deviation per month
            sum : returns the summation of all the values per month
            count : returns the number of rows per month
            integrate : calculates the numerical integration per month, over the index (a datetime-index)
            representative : calculates the representative mean per month, as the numerical integration of the column over the index (a datetime-index) then divided by the elapsed time between the first and last rows of each month
            cumsum or cumulative : run cumsum per month, over the columns and then return the last value of each year
            date : keep the value at the exact day and month requested by `day` and `month`

        datetimeIndex : bool
            if True the index will converted to DateTimeIndex with Day=`day` for each month
            if False the index will be a MultiIndex (Year, Month)

        by :  label, or list of labels
            Used to determine the groups for the groupby.
            If by is a function, it's called on each value of the object's index.
            If a dict or Series is passed, the Series or dict VALUES will be used
            to determine the groups (the Series' values are first aligned; see .align() method).
            If an ndarray is passed, the values are used as-is to determine the groups.
            A label or list of labels may be passed to group by the columns in self.
            Notice that a tuple is interpreted as a (single) key.

        day : str or int
            The day of the month to write on the datetime index.
            If integer or string number, this number will be used as the day for the index.
            If string 'first' the first day in the data for the month will be used.
            If string 'last' the last day in the data for each month will be used.
            If string 'max' the number of days of each month will be used (28, 29, 30 or 31).
            Setting a not None `day` parameter will turn datetimeIndex True.

        complete_index : bool, optional. Default False
            Will reindex the dataframe to new index containing every day between
            the first and the last dates in the input index.
            If set to True, by default will autocomplete the null values using
            linear interpolation considering the length of time intervals from
            the index.
            This behavior can be changed by setting the `fillna_method` parameter.

        fillna_method : str or False, optional. Default is `time` first filling remaining NaN with `pad`.
            Ignored if `complete_index` is False
            If not False, will fill null values using the indicated method.
            Available method to fill NA are the methods from Pandas fillna and
            Pandas interpolate.
            Methods from fillna:
                'pad' / 'ffill': propagate last valid observation forward to
                                 next valid observation.
                'backfill' / 'bfill': use next valid observation to fill gap.
            Methods from interpolate:
                'linear': Ignore the index and treat the values as equally spaced.
                'time': Works on daily and higher resolution data to interpolate given length of interval.
                'index', 'values': use the actual numerical values of the index.
            Methods from scipy.interpolate.interp1d (passed from interpolate):
                'nearest'
                'zero'
                'slinear'
                'quadratic'
                'cubic'
                'spline'
                'barycentric'
                'polynomial'
                These methods use the numerical values of the index.
                Both 'polynomial' and 'spline' require that you also specify
                an order (int), e.g.
                    df.monthly(fillna_method='polynomial', order=5).

        """
        if not isinstance(self.index, DatetimeIndex):
            raise TypeError('index must be of datetime type.')

        if type(agg) is int and day is None:
            agg, day = 'mean', agg

        if type(agg) is bool and type(datetime_index) is not bool:
            if type(datetime_index) is str:
                agg, datetime_index = datetime_index, agg
            if type(datetime_index) is int:
                agg, datetime_index, day = 'mean', True, datetime_index
        elif type(agg) is bool and datetime_index is False:
            agg, datetime_index = 'mean', agg

        if type(datetime_index) is not bool:
            if day is None:
                day = datetime_index
            datetime_index = True

        if day is not None:
            datetime_index = True

        if complete_index:
            # the integral and the cumulative are calculated only once, after completing the days
            daily_agg = 'mean' if agg[:3] == 'int' else 'sum' if agg[:3] == 'cum' else agg
            output = self.daily(agg=daily_agg, datetime_index=True, by=by,
                                complete_index=True, fillna_method=fillna_method, raise_by_error=raise_by_error)
        else:
            output = self

        day = check_day(day)
        by, user_by = output._check_by(by, raise_by_error=bool(raise_by_error))
        by = [output.index.year, output.index.month] + by

        output = output._aggregated_calculation(by, agg)

        if user_by is None:
            output.index = MultiIndex.from_tuples([(int(y), int(m)) for y, m in output.index])
        elif len(user_by) == 1:
            output.index = MultiIndex.from_tuples([(int(i[0]), int(i[1]), i[2]) for i in output.index])
        else:
            output.index = MultiIndex.from_tuples([(int(i[0]), int(i[1]),) + tuple(i[2:]) for i in output.index])

        if datetime_index:
            if user_by is None:
                output.index = to_datetime(
                    [str(YYYY) + '-' +
                     str(MM).zfill(2) +
                     self._make_day(day, MM, YYYY)
                     for YYYY, MM in output.index])
                output.index.names = ['DATE']
                output.index.name = 'DATE'
                if 'DATE' not in output.get_units():
                    output.set_units('date', 'DATE')
            elif len(user_by) == 1:
                output.index = MultiIndex.from_tuples([
                    (to_datetime(
                        str(i[0]) + '-' +
                        str(i[1]).zfill(2) +
                        self._make_day(day, i[1], i[0])
                    ), i[2],)
                    for i in output.index])
            else:
                output.index = MultiIndex.from_tuples([
                    (to_datetime(
                        str(i[0]) + '-' +
                        str(i[1]).zfill(2) +
                        self._make_day(day, i[1], i[0])),
                    ) + tuple(i[2:])
                    for i in output.index])
            if user_by is not None:
                output.index.names = ['DATE'] + user_by
                output.index.name = 'DATE' + '_' + '_'.join(map(str, user_by))
        elif user_by is None:
            output.index.names = ['YEAR', 'MONTH']
            output.index.name = 'YEAR_MONTH'
        else:
            output.index.names = ['YEAR', 'MONTH'] + user_by
            output.index.name = 'YEAR_MONTH' + '_' + '_'.join(map(str, user_by))
        if not datetime_index:
            if 'YEAR' not in output.get_units():
                output.set_units('year', 'YEAR')
            if 'MONTH' not in output.get_units():
                output.set_units('month', 'MONTH')
        return output

    def yearly(self, agg='mean', datetime_index=False, by=None, day=None, month=None,
               complete_index=False, fillna_method=None, raise_by_error=True):
        """
        return a dataframe with a single row per year.
        index must be a date type.

        available gropuing aggregations are:
            first : keeps the first row
            last : keeps the last row
            max : returns the maximum value per year
            min : returns the minimum value per year
            mean or avg : returns the average value per year
            median : returns the median value per year
            std : returns the standard deviation per year
            sum : returns the summation of all the values per year
            count : returns the number of rows per year
            integrate : calculates the numerical integration per year, over the index (a datetime-index)
            representative : calculates the representative mean per year, as the numerical integration of the column over the index (a datetime-index) then divided by the elapsed time between the first and last row of each year
            cumsum or cumulative : run cumsum per year, over the columns and then return the last value of each year
            date : keep the value at the exact day and month requested by `day` and `month`

        datetime_index : bool, optional
            if True the index will converted to DateTimeIndex with Day=`day` and Month=`month` for each year
            if False the index will be a integer (Year)

        by :  label, or list of labels, optional
            Used to determine the groups for the groupby.
            If by is a function, it's called on each value of the object's index.
            If a dict or Series is passed, the Series or dict VALUES will be used
            to determine the groups (the Series' values are first aligned; see .align() method).
            If an ndarray is passed, the values are used as-is to determine the groups.
            A label or list of labels may be passed to group by the columns in self.
            Notice that a tuple is interpreted as a (single) key.

        day : str or int, optional
            Ignored if datetimeIndex is False.
            The day of the month to write on the datetime index.
            If integer or string number, this number will be used as the day for the index.
            If string 'first' the first day of the 'month' will be used, always 1.
            If string 'last' the last day of 'month' will be used.
            Default is 'first'.

        month : str or int, optional
            Ignored if datetimeIndex is False.
            The month of the year to write on the datetime index.
            If integer or string number, this number will be used as the month for the index.
            If string 'first' the first month of the year will be used, always 1.
            If string 'last' the last month of the year will be used, always 12.
            Default is None.

        complete_index : bool, optional. Default False
            Will reindex the dataframe to new index containing every day between
            the first and the last dates in the input index.
            If set to True, by default will autocomplete the null values using
            linear interpolation considering the length of time intervals from
            the index.
            This behavior can be changed by setting the `fillna_method` parameter.

        fillna_method : str or False, optional. Default is `time` first filling remaining NaN with `pad`.
            Ignored if `complete_index` is False
            If not False, will fill null values using the indicated method.
            Available method to fill NA are the methods from Pandas fillna and
            Pandas interpolate.
            Methods from fillna:
                'pad' / 'ffill': propagate last valid observation forward to
                                 next valid observation.
                'backfill' / 'bfill': use next valid observation to fill gap.
            Methods from interpolate:
                'linear': Ignore the index and treat the values as equally spaced.
                'time': Works on daily and higher resolution data to interpolate given length of interval.
                'index', 'values': use the actual numerical values of the index.
            Methods from scipy.interpolate.interp1d (passed from interpolate):
                'nearest'
                'zero'
                'slinear'
                'quadratic'
                'cubic'
                'spline'
                'barycentric'
                'polynomial'
                These methods use the numerical values of the index.
                Both 'polynomial' and 'spline' require that you also specify
                an order (int), e.g.
                    df.yearly(fillna_method='polynomial', order=5).

        """
        if not isinstance(self.index, DatetimeIndex):
            raise TypeError('index must be of datetime type.')

        if type(agg) is int and month is None:
            agg, month = 'mean', agg

        if type(agg) is bool and type(datetime_index) is not bool:
            if type(datetime_index) is str:
                agg, datetime_index = datetime_index, agg
            if type(datetime_index) is int:
                agg, datetime_index, month = 'mean', True, datetime_index
        elif type(agg) is bool and datetime_index is False:
            agg, datetime_index = 'mean', agg

        if type(datetime_index) is not bool:
            if day is None:
                day = datetime_index
            if month is None:
                month = datetime_index
            datetime_index = True

        if day is not None and month is None:
            month = day
        if month is not None:
            datetime_index = True
            if day is None and type(month) is str and not month.isdigit():
                day = month

        if complete_index:
            # the integral and the cumulative are calculated only once, after completing the days
            daily_agg = 'mean' if agg[:3] == 'int' else 'sum' if agg[:3] == 'cum' else agg
            output = self.daily(agg=daily_agg, datetime_index=True, by=by,
                                complete_index=True, fillna_method=fillna_method, raise_by_error=raise_by_error)
        else:
            output = self

        day = check_day(day)
        month = check_month(month)
        by, user_by = output._check_by(by, raise_by_error=bool(raise_by_error))
        by = [output.index.year] + by
        if len(by) == 1:
            by = by[0]

        output = output._aggregated_calculation(by, agg)

        if user_by is None:
            output.index = [int(y) for y in output.index]
        elif len(user_by) == 1:
            output.index = MultiIndex.from_tuples([(int(i[0]), i[1]) for i in output.index])
        else:
            output.index = MultiIndex.from_tuples([(int(i[0]),) + tuple(i[1:]) for i in output.index])

        if datetime_index:
            if user_by is None:
                output.index = to_datetime([str(YYYY) +
                                            self._make_month_day(day, month, YYYY)
                                            for YYYY in output.index])
                output.index.names = ['DATE']
                output.index.name = 'DATE'
                if 'DATE' not in output.get_units():
                    output.set_units('date', 'DATE')
            elif len(user_by) == 1:
                output.index = MultiIndex.from_tuples([(to_datetime(
                    str(i[0]) + self._make_month_day(day, month, i[0])), i[1],)
                    for i in output.index])
            else:
                output.index = MultiIndex.from_tuples([(to_datetime(
                    str(i[0]) + self._make_month_day(day, month, i[0])),) + tuple(
                    i[1:]) for i in output.index])
            if user_by is not None:
                output.index.names = ['DATE'] + user_by
                output.index.name = 'DATE' + '_' + '_'.join(map(str, user_by))
        elif user_by is None:
            output.index.names = ['YEAR']
            output.index.name = 'YEAR'
        else:
            output.index.names = ['YEAR', ] + user_by
            output.index.name = 'YEAR' + '_' + '_'.join(map(str, user_by))
        if not datetime_index:
            output.set_units('year', 'YEAR')
            output.index_units = 'year'
        return output

    def integrate(self, method='trapz', at=None):
        """
        Calculates numerical integration, using trapezoidal method,
        or constant value of the columns values over the index values.

        method parameter can be: 'trapz' to use trapezoidal method
                                 'const' or 'avg' constant vale multiplied
                                         by delta-index
                                 'month' constant value multiplied by days in month
                                         index must be a datetime-index
                                 'year'  constant value multiplied by days in year
                                         index must be a DatetimeIndex
                                         or integer representing a year

        at parameter defines the row where cumulative will written, only for the
        'const' method
            Possible values are: 'same' to write the cumulative in the same row
                                        of the input value, considering the cumulative
                                        is at the end of the period represented by the row index.
                                 'next' to write the cumulative in the next row, considering the
                                        cumulative is reached at the instant represented
                                        by the row index.

        Returns a new SimDataFrame
        """
        if not self._is_frame():
            return self.sdf.integrate(method=method, at=at).to_simseries()

        method = method.lower().strip()

        data = self.as_pandas()
        sl1 = slice(0, -1)
        sl2 = slice(1, len(self))

        if method[0] == 't':
            pass
        elif method[0] in 'ac':
            if at is None:
                at = 'next'
            elif str(at).lower().strip() not in ['same', 'next']:
                raise ValueError("parameter 'at' must be 'same' or 'next'.")
            else:
                at = str(at).lower().strip()
        elif method[0] in 'my':
            pass
        else:
            raise ValueError("'method' parameter must be 'trapz' or 'const'")

        if len(self) < 2:
            warn("less than two rows, nothing to integrate.")
            return self

        if method[0] in 'tac':
            dt = np_diff(self.index)
            dt_units = self.index_units or 'dimensionless'
            if str(dt.dtype).startswith('timedelta'):
                dt = dt.astype('timedelta64[s]').astype('float64') / 60 / 60 / 24
                dt_units = 'days'
        elif method[0] in 'm':
            dt = days_in_month(self.index)
            dt_units = 'days'
        elif method[0] in 'y':
            dt = days_in_year(self.index)
            dt_units = 'days'

        if method[0] in 't':
            v_min = np_minimum(data.iloc[sl1].set_index(self.index[sl2]), data.iloc[sl2])
            v_max = np_maximum(data.iloc[sl1].set_index(self.index[sl2]), data.iloc[sl2])
            cumulative = (dt * v_min.transpose()).transpose() + (dt * (v_max - v_min).transpose() / 2.0).transpose()
        elif method[0] in 'ac':
            if at == 'same':
                cumulative = (dt * (data.iloc[sl1]).transpose()).transpose()
            if at == 'next':
                cumulative = (dt * (data.iloc[sl1].set_index(self.index[sl2])).transpose()).transpose()
        elif method[0] in 'my':
            cumulative = (dt * self.as_pandas().transpose()).transpose()

        new_units = {}
        for col, unit in self.units.items():
            if unit is None:
                new_units[col] = None
            elif _is_unitless(dt_units):
                new_units[col] = unit
            elif len(unit.split('/')) == 2 and (unit.split('/')[-1].lower() == dt_units.lower() or (
                    unit.split('/')[-1].lower() in ['day', 'days'] and dt_units.lower() == 'days')):
                new_units[col] = unit.split('/')[0]
            else:
                new_units[col] = unit + '*' + dt_units

        params_ = self.params_
        params_['units'] = new_units

        if method[0] in 't' or (method[0] in 'ac' and at == 'next'):
            if str(dt.dtype).startswith('timedelta'):
                first_row = DataFrame(dict(zip(self.columns, [0.0] * len(self.columns))),
                                      index=DatetimeIndex([self.index[0]]))
            else:
                first_row = DataFrame(dict(zip(self.columns, [0.0] * len(self.columns))), index=[self.index[0]])
            return self._class(data=np_cumsum(concat_compat([first_row, cumulative])), **params_)
        elif method[0] in 'ac' and at == 'same':
            if str(dt.dtype).startswith('timedelta'):
                last_row = DataFrame(dict(zip(self.columns, [0.0] * len(self.columns))),
                                     index=DatetimeIndex([self.index[-1]]))
            else:
                last_row = DataFrame(dict(zip(self.columns, [0.0] * len(self.columns))), index=[self.index[-1]])
            return self._class(data=np_cumsum(concat_compat([cumulative, last_row])), **params_)
        else:
            return self._class(data=np_cumsum(cumulative), **params_)

    def differentiate(self, na_position='last'):
        """
        Calculates numerical differentiation of the columns values over the index values.

        Returns a new SimDataFrame
        """
        if not self._is_frame():
            return self.sdf.differentiate(na_position=na_position).to_simseries()

        if len(self) < 2:
            logging.warning("Less than two rows, nothing to differenciate.")
            return self

        dt = np_diff(self.index)
        dt_units = self.index_units or 'dimensionless'
        if str(dt.dtype).startswith('timedelta'):
            dt = dt.astype('timedelta64[s]').astype('float64') / 60 / 60 / 24
            dt_units = 'days'

        diff = np_diff(self.as_pandas().to_numpy(), axis=0)
        diff = diff / dt.reshape(-1, 1)

        new_units = {}
        if self.units is not None:
            for col, unit in self.units.items():
                if unit is None:
                    new_units[col] = str(unit) + '/' + str(dt_units)
                elif _is_unitless(dt_units):
                    new_units[col] = unit
                elif len(unit.split('/')) == 2 and (unit.split('/')[-1].lower() == dt_units.lower() or (
                        unit.split('/')[-1].lower() in ['day', 'days'] and dt_units.lower() == 'days')):
                    new_units[col] = unit + '/' + unit.split('/')[-1]
                elif len(unit.split('*')) == 2 and (unit.split('*')[-1].lower() == dt_units.lower() or (
                        unit.split('*')[-1].lower() in ['day', 'days'] and dt_units.lower() == 'days')):
                    new_units[col] = unit.split('*')[0]
                else:
                    new_units[col] = str(unit) + '/' + str(dt_units)

        if na_position == 'first':
            if str(dt.dtype).startswith('timedelta'):
                nan_row = DataFrame(dict(zip(self.columns, [None] * len(self.columns))), index=['0']).set_index(
                    DatetimeIndex([self.index[0]]))
            else:
                nan_row = DataFrame(dict(zip(self.columns, [None] * len(self.columns))), index=[self.index[0]])
            diff = DataFrame(data=diff, index=self.index[1:], columns=self.columns)
            diff = concat_compat([nan_row, diff])
        else:
            if str(dt.dtype).startswith('timedelta'):
                nan_row = DataFrame(dict(zip(self.columns, [None] * len(self.columns))), index=['0']).set_index(
                    DatetimeIndex([self.index[-1]]))
            else:
                nan_row = DataFrame(dict(zip(self.columns, [None] * len(self.columns))), index=[self.index[-1]])
            diff = DataFrame(data=diff, index=self.index[:-1], columns=self.columns)
            diff = concat_compat([diff, nan_row])

        params_ = self.params_
        params_['units'] = new_units
        params_['index_units'] = self.index_units
        return self._class(data=diff, **params_)

    def get_Units(self, items=None):
        """
        Alias of .get_units method.
        """
        return self.get_units()

    def get_units_string(self, items=None):
        """
        Alias of .get_units method, but returns a string with the units instead of a dict.
        """
        items_units_dict = self.get_units(items)
        if items_units_dict is None:
            return 'unitless'
        if isinstance(items_units_dict, ColumnUnits):
            # Convert to dict for the string extraction logic below
            items_units_dict = items_units_dict.to_dict()
        if not isinstance(items_units_dict, dict):  # Already a string/unit object, return as-is
            return str(items_units_dict)
        # Now safe to proceed with dict operations
        if None in items_units_dict and items_units_dict[None] is None:
            del items_units_dict[None]
        if len(items_units_dict) == 0:
            return 'unitless'
        if 'SimSeries' in str(type(self)) and len(items_units_dict) <= 2:
            if items is None or items is not None and items not in items_units_dict:
                if self.name in items_units_dict:
                    return items_units_dict[self.name]
                else:
                    return list(items_units_dict.values())[0]
            else:  # items is not None and items in items_units_dict
                return items_units_dict[items]
        elif len(set(items_units_dict.values())) == 1:
            return list(set(items_units_dict.values()))[0]
        else:
            result = list(items_units_dict.values())[0]
            logging.warning(
                "More than one units found for the item '" + str(items) + "', returning the first one: '" + str(
                    result) + "'.")
            return result

    def get_UnitsString(self, items=None):
        """
        Alias of .get_units_string method.
        """
        return self.get_units_string(items)

    def set_Units(self, units, item=None):
        """
        Alias of .set_units method.
        This method can be used to define the units related to the values of a column (item).

        Parameters
        ----------
        units : str or list of str
            the units to be assigned
        item : str, optional
            The name of the column to apply the units.
            The default is None. In this case the units are applied to all columns.

        Raises
        ------
        ValueError
            when units can't be applied.
        TypeError
            when units or item has the wrong format.

        Returns
        -------
        None.

        """
        return self.set_units(units=units, item=item)

    def reset_index(self, level=None, drop=False, inplace=False, col_level=0, col_fill='',
                    allow_duplicates=True, names=None):
        """
        Wrapper of .reset_index method from Pandas, but keeping the units of the index if they exist and are compatible with the new index after reseting.
        If the new index is not compatible with the old one, the units of the index will be removed.
        """
        from .frame import SimDataFrame
        from .index import SimIndex
        if inplace:
            index_units, index_name = self.index_units, None if drop else self.index.name
            super().reset_index(level=level, drop=drop, inplace=inplace, col_level=col_level, col_fill='',
                                allow_duplicates=allow_duplicates, names=names)
            if type(index_units) in (str, dict) and index_name is not None:
                self.set_units(index_units, index_name)
            self.index = SimIndex(self.index, units=None)
        else:
            params_ = self.params_
            params_['index_name'] = None
            params_['index_units'] = None
            result = SimDataFrame(
                data=self.as_pandas().reset_index(level=level, drop=drop, inplace=inplace, col_level=col_level,
                                                  col_fill='', allow_duplicates=allow_duplicates, names=names),
                **params_)
            if not drop and type(self.index_units) in (str, dict) and self.index.name is not None:
                result.set_units(self.index_units, item=self.index.name)
            return result

    def to_csv(self, path_or_buf=None, units=True, index=True, **kwargs):
        """Write to CSV with a units row.  See ``writers.csv.write_csv``."""
        from simpandas.writers.csv import write_csv
        return write_csv(self, path_or_buf, units=units, index=index, **kwargs)

    def to_json(self, path_or_buf=None, **kwargs):
        """Write to JSON with units metadata.  See ``writers.json.write_json``."""
        from simpandas.writers.json import write_json
        return write_json(self, path_or_buf, **kwargs)

    def to_hdf5(self, filepath, group='simpandas', compression='gzip'):
        """Write to HDF5 with units metadata.  See ``writers.h5.write_hdf5``."""
        from simpandas.writers.h5 import write_hdf5
        return write_hdf5(self, filepath, group=group, compression=compression)

    def to_summary(self, smspec_path, unsmry_path=None, startdat=None, dimens=None):
        """Write to Eclipse binary summary format.  See ``writers.summary.write_summary``."""
        from simpandas.writers.summary import write_summary
        return write_summary(self, smspec_path, unsmry_path=unsmry_path,
                             startdat=startdat, dimens=dimens)

    def to_sr3(self, path, **kwargs):
        """Write to a CMG SR3 file.  See ``writers.sr3.write_sr3``."""
        from simpandas.writers.sr3 import write_sr3
        return write_sr3(self, path, **kwargs)

    def to_rsm(self, path, **kwargs):
        """Write to an Eclipse-style RSM file."""
        from simpandas.writers.rsm import write_rsm
        return write_rsm(self, path, **kwargs)

    def to_vol(self, path, **kwargs):
        """Write to an Eclipse VOL file."""
        from simpandas.writers.vol import write_vol
        return write_vol(self, path, **kwargs)

    def to_obsh(self, path, **kwargs):
        """Write to an Eclipse OBSH file."""
        from simpandas.writers.obsh import write_obsh
        return write_obsh(self, path, **kwargs)

    def to_parquet(self, filepath, compression='snappy', **kwargs):
        """Write to Parquet with units metadata.  See ``writers.parquet.write_parquet``."""
        from simpandas.writers.parquet import write_parquet
        return write_parquet(self, filepath, compression=compression, **kwargs)

    def to_prodml(self, filepath, style='timeseries', facility='SimPandas'):
        """Write to PRODML XML.  See ``writers.prodml.write_prodml``."""
        from simpandas.writers.prodml import write_prodml
        return write_prodml(self, filepath, style=style, facility=facility)

    def to_witsml(self, filepath, well_name='', wellbore_name='', log_name='SimPandas Export'):
        """Write to WITSML v1.4.1.1 log XML.  See ``writers.witsml.write_witsml``."""
        from simpandas.writers.witsml import write_witsml
        return write_witsml(self, filepath, well_name=well_name,
                            wellbore_name=wellbore_name, log_name=log_name)

    def to_resqml(self, filepath):
        """Write to RESQML EPC package.  See ``writers.resqml.write_resqml``."""
        from simpandas.writers.resqml import write_resqml
        return write_resqml(self, filepath)

    def to_excel(self, excel_writer, split_by=None, sheet_name=None, na_rep='',
                 float_format=None, columns=None, header=True, units=True, index=True,
                 index_label=None, startrow=0, startcol=0, engine=None,
                 merge_cells=True, encoding=None, inf_rep='inf', verbose=True,
                 freeze_panes=None, sort=None):
        """
        Wrapper of .to_excel method from Pandas.
        On top of Pandas method this method is able to split the data into different
        sheets based on the column names. See parameters `split_by` and `sheet_name`.

        Write {klass} to an Excel sheet.
        To write a single {klass} to an Excel .xlsx file it is only necessary to
        specify a target file name. To write to multiple sheets it is necessary to
        create an `ExcelWriter` object with a target file name, and specify a sheet
        in the file to write to.
        Multiple sheets may be written to by specifying unique `sheet_name`.
        With all data written to the file it is necessary to save the changes.
        Note that creating an `ExcelWriter` object with a file name that already
        exists will result in the contents of the existing file being erased.

        Parameters
        ----------
        excel_writer : str or ExcelWriter object from Pandas.
            File path or existing ExcelWriter.
        split_by: None, positive or negative integer or str 'left', 'right' or 'first'. Default is None
            If is string 'left' or 'right', creates a sheet grouping the columns by
            the corresponding left:right part of the column name.
            If is string 'first', creates a sheet grouping the columns by
            the first character of the column name.
            If None, all the columns will go into the same sheet.
            if integer i > 0, creates a sheet grouping the columns by the 'i' firsts
            characters of the column name indicated by the integer.
            if integer i < 0, creates a sheet grouping the columns by the 'i' last
            the number characters of the column name indicated by the integer.
        sheet_name : None or str, default None
            Name of sheet which will contain DataFrame.
            If None:
                the `left` or `right` part of the name will be used if is unique,
                or 'FIELD', 'WELLS', 'GROUPS' or 'REGIONS' if all the column names
                start with 'F', 'W', 'G' or 'R'.
            else 'Sheet1' will be used.
        na_rep : str, default ''
            Missing data representation.
        float_format : str, optional
            Format string for floating point numbers. For example
            ``float_format="%.2f"`` will format 0.1234 to 0.12.
        columns : sequence or list of str, optional
            Columns to write.
        header : bool or list of str, default True
            Write out the column names. If a list of string is given it is
            assumed to be aliases for the column names.
        units : bool, default True
            Write the units of the column under the header name.
        index : bool, default True
            Write row names(index).
        index_label : str or sequence, optional
            Column label for index column(s) if desired. If not specified, and
            `header` and `index` are True, then the index names are used. A
            sequence should be given if the DataFrame uses MultiIndex.
        startrow : int, default 0
            Upper left cell row to dump data frame.
        startcol : int, default 0
            Upper left cell column to dump data frame.
        engine : str, optional
            Write engine to use, 'openpyxl' or 'xlsxwriter'. You can also set this
            via the options ``io.excel.xlsx.writer``, ``io.excel.xls.writer``, and
            ``io.excel.xlsm.writer``.
        merge_cells : bool, default True
            Write MultiIndex and Hierarchical Rows as merged cells.
        encoding : str, optional
            Encoding of the resulting excel file. Only necessary for xlwt,
            other writers support unicode natively.
        inf_rep : str, default 'inf'
            Representation for infinity(there is no native representation for
            infinity in Excel).
        verbose : bool, default True
            Display more information in the error logs.
        freeze_panes : tuple of int(length 2), optional
            Specifies the one-based bottommost row and rightmost column that
            is to be frozen.
        sort: None, bool or int
            if None, default behaviour depends on split_by parameter:
                if split_by is None will keep the current order of the columns in the SimDataFrame.
                if split_by is not None will sort alphabetically ascending the names of the columns.
            if True (bool) will sort the columns alphabetically ascending.
            if False (bool) will maintain the current order.
            if int > 0 will sort the columns alphabetically ascending.
            if int < 0 will sort the columns alphabetically descending.
            if int == 0 will keep the current order of the columns.

        """
        from .writers.xlsx import write_excel
        return write_excel(self.to_SimDataFrame(),
                           excel_writer=excel_writer,
                           split_by=split_by,
                           sheet_name=sheet_name,
                           na_rep=na_rep,
                           float_format=float_format,
                           columns=columns,
                           header=header,
                           units=units,
                           index=index,
                           index_label=index_label,
                           startrow=startrow,
                           startcol=startcol,
                           engine=engine,
                           merge_cells=merge_cells,
                           encoding=encoding,
                           inf_rep=inf_rep,
                           verbose=verbose,
                           freeze_panes=freeze_panes,
                           sort=sort)

    def info(self, *args, **kwargs):
        """
        wrapper for pandas.DataFrame.info() but with Units.
        """

        def fillblank(string, length):
            if len(string.strip()) > length:
                return string.strip() + ' '
            return string.strip() + ' ' * (length - len(string.strip()) + 1)

        logging.warning(
            str(type(self.as_pandas().index)).split('.')[-1][:-2] + ': ' + str(len(self)) + ' entries, ' + str(
                self.index[0]) + ' to ' + str(self.index[-1]))

        columns = [str(col) for col in self.columns]
        notnulls = [str(self.iloc[:, col].notnull().sum()) for col in range(len(self.columns))]
        dtypes = [str(self.iloc[:, col].dtype) for col in range(len(self.columns))]
        units = [str(self.units[col]) for col in self.columns]

        logging.warning('Data columns (total ' + str(len(columns)) + ' columns):')

        line = ' ' + fillblank('#', len(str(len(columns))))
        line = line + ' ' + fillblank('Column', max(len('Column'), max(map(len, columns))))
        line = line + ' ' + fillblank('Non-Null Count',
                                      max(len('Non-Null Count'), len(str(len(self))) + len(' non-null')))
        line = line + ' ' + fillblank('Dtype', max(len('Dtype'), max(map(len, dtypes))))
        line = line + ' ' + fillblank('Units', max(len('Units'), max(map(len, units))))

        line = fillblank('---', len(str(len(columns))))
        line = line + ' ' + fillblank('------', max(map(len, columns)))
        line = line + ' ' + fillblank('--------------', len(str(len(self))) + len(' non-null '))
        line = line + ' ' + fillblank('-----', max(map(len, dtypes)))
        line = line + ' ' + fillblank('-----', max(map(len, units)))

        for i in range(len(columns)):
            line = ' ' + fillblank(str(i), max(len('# '), len(str(len(columns)))))
            line = line + ' ' + fillblank(columns[i], max(len('Column'), max(map(len, columns))))
            line = line + ' ' + fillblank(notnulls[i] + ' non-null',
                                          max(len('Non-Null Count'), len(str(len(self))) + len(' non-null')))
            line = line + ' ' + fillblank(dtypes[i], max(len('Dtype'), max(map(len, dtypes))))
            line = line + ' ' + fillblank(units[i], max(len('Units'), max(map(len, units))))

        logging.warning(
            'dtypes: ' + ', '.join([each + '(' + str(dtypes.count(each)) + ')' for each in sorted(set(dtypes))]))

        logging.warning('memory usage: ' + str(int(getsizeof(self) / 1024 / 1024 * 10) / 10) + '+ MB')

        return None


