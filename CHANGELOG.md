# Changelog

All notable changes to the simpandas project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `reciprocal()` for `SimSeries` and `SimDataFrame`, the same as `1 / x` and `inv()`, to have the same method as the units of `unyts`.

### Changed
- The sum of two `SimSeries` with units that are not compatible is a `SimDataFrame` with both as columns: `m + kg` has a column in `m` and other in `kg`, as `4_m + 1_kg` is `(4_m, 1_kg)` in `unyts`. In a subtraction the second column changes its sign. The values were added, with the units `m+kg`.
- A `SimSeries` or a `unyts` value is added only to the columns of a `SimDataFrame` with compatible units, and the others don't change, as `(4_m, 1_kg) + 4_m` is `(8_m, 1_kg)` in `unyts`. If there isn't any, the `SimSeries` is a new column, and the `unyts` value raises `NotImplementedError`. Columns without units take the value too, if other column is compatible or none has units.
- The sum of two `SimDataFrame` raises `NotImplementedError` if a column with the same name is not compatible.
- The sum or the difference of two `SimDataFrame` keeps the columns that are only in the second one, as new columns. They were lost, and without any column in common the result was the first `SimDataFrame`. Products, divisions and comparisons without any column in common use the second `SimDataFrame` as a `SimSeries` if it has a single column, otherwise they raise `NotImplementedError`.
- The arithmetic methods use the argument `axis` to match a `Series` with the rows or the columns of a `SimDataFrame`, as pandas does. It was ignored.
- `number ** series` has no units if the exponent has none, and a percentage is a fraction there too.
- **Percentages are fractions in products, divisions and powers**: `4 m * 50%` is `2 m`, it was `200 m`, and `(50%) ** 2` is `25%`. It was already so when multiplying by `units(50, '%')`. Sums, comparisons, and products by a plain number (`50% * 2` is `100%`) are not affected. `prod`, `cumprod` and `var` follow the same rule.
- `cumprod` has no units, because each row would have a different power of the original ones.
- `write_schedule` raises an error for a history that `WCONHIST` can't represent (only liquid, reservoir volume or THP). The rates were lost without any message.
- `read_sr3` returns the `ton` of CMG as `USton`, the short ton. It was understood as the long ton, 12% heavier, when converting it.

### Fixed
#### Units in calculations
- A `unyts` value operated with a `SimSeries` (`units(30, 'm') * series`) follows the same rules as two `SimSeries`: the values are converted, also for reciprocal units like `1/day`, and volume and mass are not added.
- Units of the division by a compound unit: `m` divided by `stb/day` is not `m/stb/day`, and `stb` divided by `stb/day` is `day`.
- `radd`, `rsub`, `rmul`, `rtruediv`, `rfloordiv`, `rmod`, `rpow`, `subtract`, `multiply`, `divide` and `divmod` follow the same rules as the operators. They ignored the units: `4 m` and `1 ft` were `5 m`.
- `*=`, `/=`, `//=`, `**=` and the other operators in place update the units too: `m *= kg` is in `m*kg`.
- `SimSeries * SimDataFrame`, and the other operators in that order.
- `rename(inplace=True)` keeps the units of the renamed columns, and so does the sum of `WOPR:1` and `WWPR:1`.
- An exponent without units, `series ** units(2, 'dimensionless')`, gives `m2` and not `m^dimensionless`.
- `prod` ignores the missing values in the power of the units, and raises every part of a compound unit. `rms(axis=1)` calculates the square root and has units.
- `slope` has the units of the values by the units of the index, by day if the index are dates.
- `integrate` with a decimal index.
- `index_to`, and the operations of two `SimSeries` with the index in different units, when the index has no name.
- `write_schedule` with a dictionary of units compares the gas-oil ratio in those units.
- `SimDataFrame` operators with a unit value (`df + units(1, 'ft')`) or with a `SimSeries` convert the operand to the units of each column, combine the units of products and divisions, and raise when the units are not compatible, as `SimSeries` does. Previously the units were ignored.
- Products and divisions such as `m * ft2` convert the second operand to `m2`. The conversion factor was not raised to the power of the unit.
- `**` with a number raises the units to that power (`m ** 2` is `m2`).
- Reflected operators (`5 + df`, `5 * df`) no longer modify the object, which inverted later subtractions and divisions. `number // series` follows pandas (floor, NaN allowed).
- Aggregations along the rows (`axis=1`) and `diff(axis=1)` convert the columns to common units, and warn if the units are not compatible. They also work on a `SimDataFrame` with a single column.
- `var()` has squared units on both axes and when grouped, resampled or rolling. `count`, `nunique`, `rank`, `skew` and `kurt` have no units. Aggregations keep the units of each column.
- `eq0`, `eq1`, ... `lt6`, and `SimSeries.gt(2)` and similar methods with plain numbers, work.
- Volume and mass are not converted into each other by operators (with versions of `unyts` that support `use_density`). Use `.to()` to convert them with the density.

#### Tables
- `concat` converts each column to the units of the column with the same name, and keeps the right units if the columns are not the same in all the objects.
- `merge` and `join` keep the units of both sides, and convert the keys to the same units. `SimSeries.merge` uses the argument `how`.
- `df[['A', 'B']] = x`, `df[mask] = x`, slices and column names that are not text can be assigned.
- `drop` raises `KeyError` if the label does not exist. It used to remove every row containing the label as part of its name.
- Filters combined with columns (`df[['A', 'B>15']]`), names patterns (`WOPR*>2`), quoted names, `(A>B)` and products of columns. `filter` raises if the condition or the arguments are not valid.
- `transpose` twice recovers the units; `melt` honours the arguments of pandas; `squeeze`, `SimSeries.rename`, `round`, `mode`, `diff` and `nunique`; `corrwith` with pandas 2.
- `integrate`, `representative` and `cumsum` by day, month or year give one value per period; `integrate(method='year')`; `integrate` and `differentiate` for `SimSeries` and for an index without units; `slope` for `SimDataFrame`; `daily(fillna_method='polynomial', order=n)`.

#### Files
- `read_rsm` applies the multipliers (`*10**3`) and keeps well name and connection number. `write_rsm` writes the units.
- `read_summary` keeps timesteps shorter than a day and uses the units of `TIME`. `write_summary` raises if two names are the same after cutting them to 8 characters.
- `read_resqml` only reads the HDF5 file that belongs to the package, and recovers the index. `read_witsml`, `read_json` and `read_hdf5` recover the date index, `write_hdf5` can write it, and `read_parquet` accepts an index without units. `write_excel` writes the units of the index.
- `read_schedule` does not depend on the `extract_wcon*` functions of `schedule_reader`, which fail with the current versions of pandas.

### Changed
- `write_schedule` was not able to write a file, it has been rewritten. By default the values of each row apply from its date onwards, as `read_schedule` understands them. Use `dates_first=False` if the rates are averages of the period ending at each date.
- Operators with a plain number or a unit value keep NaN, as pandas does. `series + series` and `df + df` still fill the missing values of one side: 0 for `+` and `-`, 1 for `*`.
- `SimSeries.round` returns a `SimSeries`.

---

## [0.93.0] - 2026-10-15

### Added
- `read_sr3()` / `write_sr3()`: read and write CMG SR3 (HDF5) files (IMEX, GEM, STARS). Requires `h5py`.
- Real SR3 example (`cartesian_grid_example.sr3`) from [nikolai-andrianov/sr3_reader](https://github.com/nikolai-andrianov/sr3_reader) (MIT) under `test/_testing_data/sr3_reader/`, with attribution and license, and the parametrized test `test_read_sr3_real_examples`.
- `read_schedule()` now also reads the forecast keywords `WCONPROD` and `WCONINJE`, in addition to `WCONHIST` and `WCONINJH`.
- `test/_testing_data/SAMPLE_SCHEDULE.DATA` extended with `TSTEP`, `WCONPROD` and `WCONINJE`; new test `test_read_schedule_repeats_dates_for_time_and_tstep`.

### Fixed
- `read_schedule()`: each record now carries the date in force (from `START`, `DATES`, `TIME` or `TSTEP`), repeated until the next date keyword. Dates were previously misaligned or `NaT` because of an index-aligned assignment in `schedule_reader`.
- `read_schedule()`: `DATES` strings are parsed in the Eclipse format `DD MMM YYYY [HH:MM:SS.SSSS]` (time optional, `JLY` accepted); ISO strings generated from `TIME`/`TSTEP` are no longer read day-first (e.g. `2021-02-01` was read as 2021-01-02 on some pandas versions).
- `schedule_reader.time_parser`: new strict `parse_date()` used by `parse_dates`, `tstep_to_dates` and `time_to_dates`, so `START`, `DATES`, `TIME` and `TSTEP` share one parser.

### Changed
- `read_schedule()` returns rows sorted by date (stable sort, so the keyword order of the deck is kept within a date) with a reset index.

---

## [0.91.0] - 2026-05-03

### Added
- All 10 writer functions (`write_excel`, `write_csv`, `write_json`, `write_hdf5`, `write_summary`, `write_parquet`, `write_prodml`, `write_witsml`, `write_resqml`, `write_schedule`) and `SimIndex` are now importable directly from `simpandas` (previously only accessible via sub-modules).
- `write_schedule` added to `simpandas.writers` public exports.
- `test/test_window_resample_query.py`: 31 new tests verifying unit-preservation through `rolling`, `expanding`, `ewm`, `resample`, `query`, `eval`, `join`, and `merge`.

### Fixed
- `writers/schedule.py`: keyword ranking implemented — when multiple keywords cover the same well, the highest-ranked keyword (WCONHIST > WCONINJH) is selected and the others are discarded.
- `_SimResampleProxy._wrap_result`: restored `SimSeries.name` that pandas drops when resampling a named Series (e.g. `s.resample('2D').mean()` now preserves the series name and its associated unit).
- Replaced 20+ bare `except:` clauses with `except Exception:` across `frame.py`, `series.py`, `basics.py`, `common/stringformat.py`, and `common/daterelated.py` — bare excepts were silently swallowing `SystemExit` and `KeyboardInterrupt`.
- `common/_internal_processes.py`: `_get_index_atts()` was truncated with no `return` statement; added `return indexInput`.

### Changed
- `pyproject.toml`: raised pandas version ceiling from `< 3.0.0` to `< 4.0.0` to support pandas 3.x.
- `basics.py`: removed stale commented-out code blocks from `_check_by()` and `_fill_daily()`.

---

## [0.90.12] - 2026-05-02

### Fixed
- `read_schedule()`: scoped the reader to history keywords only (`WCONHIST`, `WCONINJH`). For forecast keywords (`WCONPROD`, `WCONINJE`), use the `schedule_reader` package directly.
- `read_schedule()` / `schedule_reader.wcon`: added `None` guards to all four `extract_wcon*` functions to prevent `TypeError: object of type 'NoneType' has no len()` when a keyword is declared but contains no records.
- `SimDataFrame._SimGroupBy.apply()`: passes `include_groups=False` to suppress the pandas 2.2+ `FutureWarning` about grouping columns being included in the apply result.
- `read_xlsx()`: replaced deprecated `date_parser=` parameter with `date_format=` for pandas 2.x compatibility.
- `schedule_reader.wcon.extract_wconhist`: replaced deprecated `.fillna(method='ffill')` with `.ffill()`.
- `schedule_reader.wcon.extract_wconinjh`: fixed VFP forward-fill applied to full DataFrame instead of the `VFP` column only.

---

## [0.90.11] - 2026-05-02

### Fixed
- `SimDataFrame.reindex()`: removed an erroneous length-heuristic that raised `TypeError: labels does not match neither len(index) or len(columns)` when a positional label array had a different length from both current axes (the common case when reindexing to a new DatetimeIndex). Positional `labels` now default to axis 0 (rows), exactly matching pandas' own behaviour. Supplying both `index=` and `columns=` simultaneously to reindex both axes in one call is also now supported.
- `SimSeries.get_units()`: fixed index-unit leakage — the method previously always injected the index name/unit pair into the returned dict, causing downstream operations (e.g. `SimSeries(data, units=ss.get_units())`) to accidentally treat the index unit as a column unit. Index units are now opt-in via the new `include_index=False` parameter.

---

## [0.90.10] - 2026-05-02

### Fixed
- `SimSeries.plot()` and `SimDataFrame.plot()`: fixed `AttributeError: 'Legend' object has no attribute 'legendHandles'` when overlaying a second series onto an existing axis on matplotlib ≥ 3.7 (which renamed the attribute to `legend_handles`). A compatibility shim now backfills the old name before calling pandas' internal legend merge.

### Added
- `SimSeries.plot(label=...)`: new explicit `label` string parameter to override the legend label for the plotted series, replacing the default series name.
- `SimDataFrame.plot(labels=...)`: new explicit `labels` list-of-strings parameter to override the legend labels for all plotted columns. A single string is accepted when only one column is plotted. Wrong-length lists are silently ignored (falls back to column names). The legacy `plot(labels=[...])` via `**kwargs` continues to work for backward compatibility.

---

## [0.90.9] - 2026-04-27

### Fixed
- Fixed an interaction where `SimSeries` and `SimDataFrame` being callable (due to `__call__`) caused pandas internal helper `apply_if_callable` to crash operations like `.mask()`, `.where()`, and `.assign()` when they received a Sim type as an argument. The internal implementations of `__call__` now safely return `self` when invoked with another pandas Series or DataFrame.

---

## [0.90.8] - 2026-04-26

### Added
- `SimSeries.as_dict(data_only=False)`: converts a `SimSeries` to a dictionary.
  By default, values are returned as `unyts` instances (`100_psi`), preserving
  unit metadata intrinsically.  `data_only=True` returns plain raw values.
- `SimSeries.from_dict(d, name=None, ...)`: classmethod to reconstruct a
  `SimSeries` from a dictionary.  Extracts values and units from `unyts`
  instances if present.

### Fixed
- `SimDataFrame.__setitem__`: fixed a `KeyError` when re-assigning a value
  (plain Series, array, or list) to a column that was not previously registered 
  in the incoming units metadata.  The column's existing unit is now correctly 
  preserved instead of being lost or crashing.
- `SimSeries.__init__`: removed deprecated `fastpath` forwarding to pandas
  to eliminate `DeprecationWarning` in pandas 2.x/3.x.
- Documentation: added ambiguous truthiness warning to `SimSeries` docstring.

---

## [0.90.7] - 2026-04-24

### Added
- `ColumnUnits` class (`simpandas.common.units`): an ordered, duplicate-key-safe
  `Mapping` that stores column units positionally.  `SimDataFrame.units` now
  returns `ColumnUnits` instead of `dict` or `list`.
- `SimDataFrame.deduplicate_columns(inplace=False)`: rename duplicate column
  names to make them unique (`BHP`, `BHP_1`, `BHP_2`, …) with a warning.
  Called automatically by the JSON, PRODML, and WITSML writers.
- `simpandas.common.renamer.deduplicate_column_names(names)`: pure-function
  helper for the above.
- `read_auto(path, **kwargs)`: automatic reader dispatch based on file
  extension, with explicit `format='prodml'` or `format='witsml'` support for
  ambiguous XML inputs.
- `read_summary()` / `write_summary()` support Eclipse/OPM binary summary format
  (`.SMSPEC` + `.UNSMRY`) with grid dimensions and start date preservation.
- `read_summary()` now accepts OPM/ECHELON-style `NAMES` / `C008` metadata in
  addition to classic `WGNAMES` / `CHAR`.
- `write_summary(..., style='OPM')` and `write_summary(..., style='ECLIPSE')`
  for OPM/ECHELON vs classic Eclipse metadata formatting.
- `read_summary` / `write_summary` support Local Grid Refinement (LGR) vectors
  via `LGRS`, `NUMLX`, `NUMLY`, and `NUMLZ`.

### Fixed
- `write_csv` / `to_csv`: unit row now uses `ColumnUnits.to_list()` positionally
  so frames with duplicate column names retain all per-column units.
- `write_hdf5` / `to_hdf5`: same positional fix.
- `write_summary` / `to_summary`: same positional fix.
- `write_json` / `to_json`, `write_prodml` / `to_prodml`, `write_witsml` /
  `to_witsml`: duplicate column names are now deduplicated (with a warning)
  before the dict-based unit metadata is serialised, so no unit is silently lost.
- `read_summary` now preserves LGR vector metadata and does not drop `TIMESTEP:1`
  after reading OPM-style `NAMES` / `C008` metadata.

---

## [0.90.0] - 2026-04-20

### Added
- All writer methods (`to_csv`, `to_json`, `to_hdf5`, `to_summary`,
  `to_parquet`, `to_prodml`, `to_witsml`, `to_resqml`) consolidated into the
  shared `SimBasics` mixin — available on **both** `SimDataFrame` and
  `SimSeries` without duplication.
- `write_summary()` / `to_summary()` now accept a `dimens` parameter
  (`[nx, ny, nz]`) for correct round-trip of B-prefix block vectors.
- `read_summary()` now stores `dimens` and `startdat` in `sdf.meta` so the
  writer can recover them automatically without the caller re-specifying them.
- `readers/parquet.py` with `read_parquet()` and `writers/parquet.py` with
  `write_parquet()` — Parquet I/O with units stored as custom schema metadata
  (requires `pyarrow`).
- `to_parquet()` method on `SimDataFrame` and `SimSeries`.
- `readers/prodml.py` with `read_prodml()` — reads PRODML v1/v2 XML
  (production volumes, time series, well tests) with namespace auto-detection.
- `writers/prodml.py` with `write_prodml()` — writes PRODML v2 XML in
  timeseries or volumes style.
- `to_prodml()` method on `SimDataFrame` and `SimSeries`.
- `readers/witsml.py` with `read_witsml()` — reads WITSML v1.4.1.1/v2 XML
  (log curves, trajectories, mudlogs).
- `writers/witsml.py` with `write_witsml()` — writes WITSML v1.4.1.1 log XML.
- `to_witsml()` method on `SimDataFrame` and `SimSeries`.
- `readers/resqml.py` with `read_resqml()` — reads RESQML v2 EPC packages
  (ZIP + HDF5) for continuous/discrete property time series.
- `writers/resqml.py` with `write_resqml()` — writes RESQML EPC packages with
  HDF5 data and XML metadata.
- `to_resqml()` method on `SimDataFrame` and `SimSeries`.
- `read_parquet`, `read_prodml`, `read_witsml`, `read_resqml` exported from
  the top-level package.
- `writers/csv.py` with `write_csv()` — writes CSV with an embedded units row
  compatible with `read_csv(path, units=0)`.
- `writers/json.py` with `write_json()` — writes JSON with a
  `{data, units, index_units}` envelope compatible with `read_json()`.
- `write_csv` and `write_json` exported from the top-level package.
- `SimDataFrame.to_csv()` and `SimSeries.to_csv()` delegate to `write_csv`
  and produce units-aware output by default.
- `SimDataFrame.to_json()` and `SimSeries.to_json()` delegate to `write_json`
  and include `index_units` in the JSON envelope.
- `readers/h5.py` with `read_hdf5()` and `writers/h5.py` with `write_hdf5()`
  for HDF5 I/O with units metadata (requires `h5py`).
- `to_hdf5()` method on `SimDataFrame` and `SimSeries`.
- `readers/summary.py` with `read_summary()` for reading Eclipse binary
  summary (`.SMSPEC` + `.UNSMRY`) files.
- `writers/summary.py` with `write_summary()` for writing Eclipse binary
  summary files.
- `to_summary()` method on `SimDataFrame` and `SimSeries`.
- `read_hdf5` and `read_summary` exported from the top-level package.
- `readers/vdb.py` with `read_vdb()` for reading VIP / Nexus `.vdb` plot data
  (NT32 binary format).  Supports well and region tables, auto-detects case
  hierarchy, and extracts units from VARDESC blocks.
- `read_vdb` exported from the top-level package.
- Wrappers in `SimBasics` for: `ffill`, `bfill`, `pct_change`, `asfreq`,
  `combine_first`, `isin`, `compare`, `swaplevel`, `update`, `align`.
- `_SimResampleProxy` and `resample()` wrappers on `SimDataFrame` and
  `SimSeries`.
- `SimSeries.between(...)` wrapper.
- Tests: `test/readers/test_vdb.py` (21 tests), `test/readers/test_parquet.py`,
  `test/readers/test_prodml.py`, `test/readers/test_witsml.py`,
  `test/readers/test_resqml.py`, `test/writers/test_csv_json.py`,
  `test/readers/test_h5.py`, `test/readers/test_summary.py`,
  `test/test_missing_wrappers.py`.

### Fixed
- `read_summary`: region/aquifer (`R`/`A`-prefix) vectors were silently dropped
  due to incorrect ordering of the sentinel-WGNAME guard — now fixed.
- `read_summary`: block (`B`-prefix) vectors (`BPR:1,2,3`, …) were similarly
  dropped — now fixed.
- `write_summary`: writing a `SimDataFrame` with a `DatetimeIndex` (named
  `DATE`) now works correctly; the writer converts it back to float TIME days
  and derives `startdat` from the first timestamp.
- `write_summary`: `sdf.units` stored as a positional list is now handled
  (previously only dicts were supported).
- `write_summary`: when `dimens=None`, the writer consults `sdf.meta['dimens']`
  before falling back to column-name inference.
- `write_summary`: when `startdat=None`, the writer consults
  `sdf.meta['startdat']` before falling back to `[1, 1, 2000]`.
- `read_vdb`: well names were incorrectly returned as `'1.0.0'` (the VDB
  format-version string from the file header).  The `_parse_welist` function
  now uses a proper byte-aligned sentinel scanner (`_extract_8char_names`)
  that filters out header tokens, dot-containing version strings, and
  `#`-prefixed ordinal IDs.
- `read_vdb`: fallback entity names changed from `ENTITY_0` / `ENTITY_1`
  (0-indexed) to `WELL_1` / `WELL_2` (1-indexed, prefix based on table type:
  `WELL_N` for well tables, `REGION_N` for region tables).
- `read_csv`: when `units` is an integer and `index_col` is also given, the
  reader now correctly extracts the index column's units as `index_units`.
- `read_json`: the reader now extracts `index_units` from the SimPandas JSON
  envelope.
- `common.filters.key_to_string(...)` integration: filter parsing no longer
  fails with undefined operation variables.
- `SimDataFrame` and `SimSeries` filter flows now consistently return wrapped
  Sim objects and handle index-condition parsing more robustly.

---

## [0.84.0] - 2026-03-03

### Breaking Changes
- **Renamed folder:** `simpandas.writters` → `simpandas.writers` to fix spelling error.
  Backward compatibility maintained via deprecation shim at `writters.py`.
  Users should update imports to `from simpandas.writers import ...`.

### Added
- **Pandas 2.x compatibility layer** (`src/simpandas/common/compat.py`)
  - `concat_compat()` replaces deprecated `.append()`; supports pandas 1.x and 2.x.
  - `PANDAS_GE_20` flag for version detection.
  - `packaging` dependency for version parsing.
- **Comprehensive test suite** (~100 new tests):
  `test/test_errors.py`, `test/test_index.py`, `test/test_basics.py`,
  `test/readers/test_xlsx.py`, `test/writers/test_xlsx.py`,
  `test/writers/test_schedule.py`, `test/common/test_internal_processes.py`.
- **Backward compatibility shim** (`src/simpandas/writters.py`) — re-exports
  all functions from the new `writers` module.

### Changed
- All module `__version__` values updated to `0.84.0`.
- Replaced 8 deprecated `.append()` calls with `concat_compat()` (5 in
  `basics.py`, 3 in `writers/schedule.py`).

### Fixed
- Syntax error in `basics.py` (smart quote encoding).
- Typo: `__release` → `__release__` in `errors.py`.
- Typo: `.lowrt()` → `.lower()` in `readers/xlsx.py`.
- Missing import `clean_axis` in `common/filters.py`.
- `zeros()` called with missing `axis` argument in `common/filters.py`.
- Eager `unyts` import replaced with lazy-loading via `common/lazy_unyts.py`.
- Removed invalid `"datetime"` stdlib entry from `dependencies`.
- Added pandas version constraint `>=1.3.0,<3.0.0`; added `packaging`.

---

## [0.83.22] - 2022-11-16

### Previous Release
- Last stable release before major quality improvements.
- Various bug fixes and feature additions (see git history).

---

## Version Numbering

This project uses semantic versioning (MAJOR.MINOR.PATCH):
- **MAJOR:** Breaking API changes
- **MINOR:** New features, backward compatible
- **PATCH:** Bug fixes, backward compatible

---

## Links

- **PyPI:** https://pypi.org/project/simpandas/
- **Repository:** https://github.com/ayaranitram/simpandas
- **Issues:** https://github.com/ayaranitram/simpandas/issues
