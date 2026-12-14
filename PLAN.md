# Plan: UVIS geometry pipeline

Goal: walk the Cassini UVIS PDS3 archive (`COUVIS_0001` through `COUVIS_0060`), and for
every EUV or FUV cube write a FITS file holding every HDU of the layout memo (v2, 12 Aug
2026), as amended by K.-M. Aye's reply (4 Sep 2026). We compute the geometry HDUs; the
science HDUs need the counts and the calibration, so we write them with no data
(decided, 14 Dec 2026):

| HDU | EXTNAME | Type | Our content |
| --- | --- | --- | --- |
| 0 | (primary) | IMAGE | header only: identifiers, provenance, `PIPESTAT = 'GEOMETRY_ONLY'`; no data |
| 1 | `RAW_COUNTS` | IMAGE | no data |
| 2 | `CAL_FACTOR` | IMAGE | no data |
| 3 | `BACKGROUND` | IMAGE | no data; `BUNIT = 'count/s'` |
| 4 | `SC_GEOM` | BINTABLE | one row per body |
| 5 | `BODY_GEOM` | BINTABLE | one row per body |
| 6 | `GENERAL_GEOM` | BINTABLE | one row |
| 7 | `RING_GEOM` | BINTABLE | one row, or zero rows if no rings are in view |
| 8 | `KERNELS` | ASCII TABLE | one row per kernel |
| 9 | `WAVELENGTH` | IMAGE | no data; `BUNIT = 'Angstrom'` |

An empty HDU has NAXIS = 0 and a COMMENT card naming the array it will hold, so the HDU
indices are the memo's. cubegenpy fills the science arrays when it merges our files
into its products, so the HDU order, the column definitions and the science-HDU
keywords must match its v0.5 data-definition workbook exactly (`tests/test_workbook.py`
checks them). RAW_COUNTS' `BLANK` and `RAWWIDEN` describe the counts, so cubegenpy
writes them.

## Key observations from the research

- **Only the `.LBL` files are needed.** Geometry depends on the label (times, cadence,
  windows, binning, slit state) and on SPICE, never on the counts.
  `CassiniUVIS.from_file(label, astrometry=True)` builds the observation without reading
  the `.DAT`. So we fetch about 162k small labels, not about 0.3 TB of cubes.
- **`rms-host-cassini` already does the hard instrument work.** `CassiniUVIS` (in
  `host_cassini/oops/uvis.py`) handles QUBE parsing, multiple windows (one observation
  per window when `enclose=False`, which matches the memo's A/B/C files), line and band
  binning, the FOVs from the instrument kernel, SPICE frames, kernel loading per time
  range, and `obs.spice_kernels` (the KERNELS list). A cube with 64 lines becomes a
  `TimedImage(('v','ut','b'))`; a one-line cube becomes a `Pixel`.
- **The OOPS `Backplane` covers almost every quantity:** latitude
  (`lat_type='centric'|'graphic'`), longitude (IAU, west), incidence, emission and phase
  angles, distance, `limb_altitude` (for RAYHEIGHT), the ring quantities (`ring_radius`,
  `ring_longitude`, `ring_azimuth`, `ring_elevation`, ring incidence and emission),
  `ansa_radius` and `ansa_altitude` (for the EDGE_ON columns), `where_inside_shadow`,
  `where_in_front` and `where_in_back`, the `center_*` and `sub_*` quantities, and
  `body_diameter_in_pixels`. `Backplane(obs, meshgrid, time)` broadcasts an arbitrary
  meshgrid against an arbitrary time array, which is exactly what the
  (5, NYG, NZ, NT) sampling needs.
- **EUV/FUV data sets:** EUV and FUV products appear in the CUBE, SPEC and CALIB data
  sets (`CO-[SJ]-UVIS-2-{CUBE,SPEC,CALIB}-V1.2`); all of them are QUBEs, so all are
  processed. HDAC and HSP products (the SSB data sets) are skipped by file name.
- **Archive layout:** `COUVIS_0xxx/COUVIS_nnnn/DATA/Dyyyy_ddd/{EUV,FUV}yyyy_ddd_hh_mm[_ss].{LBL,DAT}`.
  Each volume also has `INDEX/INDEX.TAB`, but it lacks the window and binning keywords,
  so we read labels instead.

## Package layout (`src/uvis_geometry/`)

| Module | Responsibility |
| --- | --- |
| `schema.py` | Single source of truth for every column: TTYPE, TFORM kind, TDIM pattern, TUNIT, min/max and description. Ideally generated from, or checked against, cubegenpy's workbook. |
| `walker.py` | Walk one or more roots (local path or `https://…` through `rms-filecache` `FCPath`), choose volumes with a filter, yield `EUV*`/`FUV*` `.LBL` paths under `DATA/` in a stable order. Maps each input to its output path(s). |
| `products.py` | Label to OOPS observation(s): `CassiniUVIS.from_file(..., astrometry=True, enclose=False)`, assigning the window suffix (A, B, C) and building the window metadata (IMG_YMIN/YMAX/YBIN and so on). For each window, builds an unbinned geometry observation (a `TimedImage` with one row per detector line, even for one-line cubes) that the backplanes are computed on. Rejects anything that isn't a QUBE, with a logged reason. |
| `pointing.py` | Gaps in the C-kernel coverage (decided): where the CKs don't cover a product's span (with a 20-s margin), its geometry observations use a `BridgedFrame` instead of the host's SPICE frame. It returns the SPICE pointing exactly where covered, interpolates across gaps of up to 10 s with a rotation spline fitted to 1-s samples from the 5 s on each side, and masks the pointing in longer gaps, so those samples are NaN (flags 255). Readouts with masked pointing are left out of the smear median. |
| `sampling.py` | Time grid: TIME_ET[NZ, NT] = start + z·stride + frac_k·texp. NT from cubegenpy's `SubsamplingPolicy` (default rule), with `describe()` recorded as `NT_RULE`. Computes the smear in pixels that the policy takes as input. The five-point (center plus four corners) meshgrid along the slit. Chunking along Z. |
| `bodies.py` | Body selection (decided). Saturn and the named target are always included. Every other moon, classical or small, is included only if it crosses the swept FOV **and** its largest projected diameter is at least 0.5 pixel; otherwise it is omitted. "Largest projected diameter" is the maximum over all (NZ, NT) sample times of `Backplane.body_diameter_in_pixels(body, axis='max')`: the body's enclosing radius at its light-time-corrected distance, in units of the smaller angular dimension of an unbinned pixel. The same body list is used for SC_GEOM and BODY_GEOM. A cheap pre-pass from body-center directions and angular radii against the swept slit polygon does the FOV test first. |
| `sc_geom.py` | Per-body quantities on the (NZ, NT) grid: sub-spacecraft and sub-solar latitude (centric and graphic) and longitude, altitude, spacecraft position and velocity relative to the body center in the J2000 frame (VX/VY/VZ_SC in km, VEL_X/Y/Z_SC_RATE in km/s; the body's position is taken at the time light left it, i.e. corrected for light travel time), CENTER_RA/DEC, CENTER_PHASE_ANGLE, SUB_SC_LOCAL_TIME, PROJECTED_DIAMETER, CENTER_Y/Z, FULLY_INSIDE_FLAG. |
| `body_geom.py` | Per-body backplanes on (5, NYG, NZ, NT). |
| `general_geom.py` | TIME_ET (float64), RA and DEC backplanes. |
| `ring_geom.py` | Saturn ring backplanes. EDGE_ON_* only within 5° of the ring plane (NaN otherwise). **If the rings are never in view, RING_GEOM is an empty table (decided):** all 14 column definitions (TTYPE, TFORM, TDIM, TUNIT) are kept, so the HDU index and TFIELDS never change, but NAXIS2 = 0, with no data rows. "In view" means at least one sample's line of sight meets the ring plane at a radius of 141,000 km or less (decided). A header keyword (proposed `RINGS = F`) states it explicitly. The 141,000 km limit is used only for this in-view test. When the table has its row, ring values are filled wherever a line of sight meets the ring plane, at any radius, including beyond 141,000 km (decided). |
| `kernels.py` | KERNELS ASCII table from `obs.spice_kernels`, with the type inferred from the extension (bsp→SPK, bc→CK, tpc/bpc→PCK, ti→INST, tf→FK, tls→LSK, tsc→SCLK). Uses the conforming layout from Aye §6 (NAXIS1=36, TBCOL1=1, TBCOL2=33, no CR/LF). |
| `writer.py` | astropy.io.fits writer driven by `schema.py`. Array-valued columns with TDIM in FITS order (shape (NT, NZ, NYG, 5) in NumPy). Atomic write (temporary file, then rename). Runs `HDUList.verify('exception')` before the rename. |
| `pipeline.py` | One product end to end: label → observations → bodies → tables → file. Returns a status record. |
| `cli.py` | Console script `uvis-geometry`, described below. |

Dependencies to add: `rms-oops`, `rms-host-cassini`, `rms-filecache`, `rms-pdsparser`,
`rms-julian`, `rms-pdslogger`, `astropy`, `numpy`, and `cubegenpy` (for the NT policy).
cubegenpy isn't on PyPI, so pin it as
`cubegenpy @ git+https://github.com/Cassini-UVIS/cubegenpy@v0.2.1`. PyPI rejects
packages with direct-URL dependencies, so if uvis-geometry is ever published there,
cubegenpy will need to be on PyPI too (or the ~30-line policy vendored with
attribution).

## How the geometry is computed

1. **Observation.** One observation per window from `from_file`. The cadence gives the
   start time, stride and exposure time of each of the NZ readouts.
2. **Time grid.** A (NZ, NT) array of ET values, with the NT sub-samples spread evenly
   from the start to the end of each integration.
   **NT rule (decided): reuse cubegenpy's `SubsamplingPolicy`** (`cubegenpy/subsampling.py`,
   v0.2.1) with its defaults, so both tools agree:
   NT = clamp(ceil(smear_pixels / 1.0) + 1, 3, 33), meaning sample points at most one
   pixel apart along the smear track, at least 3 and at most 33.
   `policy.describe()` (for example `1px/sub, NT 3-33`) goes into the `NT_RULE` header
   keyword.
   cubegenpy leaves the smear computation to the geometry provider, which is us. One NT
   applies to the whole product, because TDIM is fixed per column: for each readout, measure how far the pointing moves between the start
   and end of the integration, in detector-pixel units, using SPICE. **Take the median
   over the readouts (decided),** not the maximum, so that a few readouts that include
   a slew don't multiply the size of the whole product. Those readouts are sampled
   more coarsely than the rule asks; the largest drift is kept for the header.
3. **Spatial sampling.** For slit row j, the FOV points are the center (0.5, j+0.5) and
   then the four corners in order around the pixel: (1, j+1), (0, j+1), (0, j), (1, j).
   This is Geometer's order (decided), kept for continuity with the existing files.
   Together with the times this
   gives a meshgrid and time array that broadcast to the NumPy shape (NT, NZ, NYG, 5),
   which is FITS TDIM `(5,NYG,NZ,NT)`. Compute in chunks of Z so memory stays bounded;
   some cubes have NZ in the thousands.
4. **Slit axis (decided).** Backplanes always sample every individual detector row, as
   if LINE_BIN = 1, whatever the actual LINE_BIN, and that includes one-line cubes that
   were binned on board. The host's observation can't be used for this as it stands: it
   applies `SubsampledFOV` for LINE_BIN > 1, and it returns a `Pixel` (the whole slit as
   one sample) for one-line cubes. So `products.py` builds a separate **geometry
   observation** for each window:
   `TimedImage(('v','ut'), cadence=obs.cadence, fov=SliceFOV(full_64_line_fov, (0, line0), (1, nlines)), path=obs.path, frame=obs.frame, …)`.
   It reuses the host observation's cadence, path, frame and target, but its FOV is
   unbinned. The slit range is the window only (decided): rows UL_CORNER_LINE through
   LR_CORNER_LINE of that window, so NYG = IMG_YMAX - IMG_YMIN + 1, whatever LINE_BIN is. (cubegenpy's workbook calls this backplane axis `NYG`, keeping `NY` for the binned slit axis of the science arrays; `schema.py` uses the same names.)
   Backplane row j is detector row IMG_YMIN + j. Columns given in detector coordinates,
   such as CENTER_Y ("0 is the center of the first detector"), stay in absolute
   detector rows, not window rows. The data arrays in HDUs 0–3 keep
   their binned NY, so the documentation must explain that difference.
5. **Per-body tables.** For each selected body, compute a `Backplane` with the event key
   `('SUN', body)`. Convert to float32 with NaN where the result is masked.
   **Flags (decided)** are stored as 1-byte unsigned integers (TFORM `B`) holding 0 or 1,
   not as FITS `L` logicals. This applies to RING_SHADOW_FLAG, BEHIND_RING_FLAG,
   IN_SATURN_SHADOW, IN_FRONT_OF_SATURN and FULLY_INSIDE_FLAG. Where the flag is
   undefined (no intercept), the value is a null declared as `TNULLn = 255` (decided),
   because NaN can't be stored in an integer column. In PDS4 this becomes
   `UnsignedByte` with a `Special_Constants` missing value.
6. **Quantities OOPS doesn't provide directly** (each gets a small helper and its own
   tests):
   - planetographic sub-spacecraft and sub-solar latitude (normal-to-surface
     definition)
   - SC_ALTITUDE (distance to the surface, not to the center)
   - SOLAR_HOUR_ANGLE and LOCAL_TIME (longitude relative to the anti-solar meridian)
   - RING_HOUR_ANGLE
   - CENTER_Y and CENTER_Z: interpolate the times when the body center crosses the slit
     (u = 0.5), allowing several crossings for back-and-forth sweeps
   - FULLY_INSIDE_FLAG

## Pipeline driver

```text
uvis-geometry SRC_ROOT OUT_ROOT [--volumes COUVIS_0040 COUVIS_0041-0045]
              [--workers N] [--skip-existing | --overwrite] [--dry-run]
              [--limit N] [--manifest run.csv] [--strict]
```

- **Output tree (decided)** mirrors the input:
  `OUT_ROOT/COUVIS_nnnn/DATA/Dyyyy_ddd/<PRODUCT_ID>[A|B|C]_geom.fits`. The A/B/C suffix
  appears only on products with more than one window, one file per window as in the
  memo. A single-window product has no suffix, for example
  `COUVIS_0040/DATA/D2012_242/EUV2012_242_00_39_geom.fits`.
- **Parallel by process,** because SPICE isn't thread-safe. Each worker calls
  `CassiniUVIS.initialize(ck='reconstructed', spk='reconstructed', asof='2026-12-12')`
  once. This kernel set is decided. The `asof` date is fixed in the configuration,
  not taken from the day of the run, so reruns use identical kernels. The other
  initialize options keep their defaults (decided): gapfill CKs, MST PCKs and irregular
  moons are all on. Work is handed out a whole day directory at a time, so
  each worker reuses the kernels it has already loaded.
- **Resumable.** `--skip-existing` uses the atomic writes and the manifest. Errors are
  logged per product and never stop the run. `--strict` makes them fatal, for debugging.
- **Manifest** (CSV or JSON), one row per output: status, reason, NZ, NT, NYG, bodies,
  ring-in-view, elapsed time, kernel-set hash.
- **Primary header (decided).** HDU 0 has no data yet. Its header carries the keywords
  of cubegenpy's workbook that need neither the counts nor the calibration, in the
  workbook's order (`tests/test_workbook.py` checks the order and the literal values),
  then our own identifiers and provenance, so each file describes itself until it's
  merged with cubegenpy's product:

  | Keyword | Content |
  | --- | --- |
  | `FILENAME` | output file name |
  | `PROD_ID` | PDS3 PRODUCT_ID, e.g. `EUV2012_242_00_39` |
  | `DATE` | when the file was written (UTC, no fractional seconds) |
  | `MISSION`, `TELESCOP`, `INSTRUME`, `VERSION` | `Cassini`, `Cassini`, `UVIS`, 1.0 |
  | `OBS_ID` | label OBSERVATION_ID, as a string (optional) |
  | `MPHASE` | label MISSION_PHASE_NAME, e.g. `CRUISE`, `XXM` (optional) |
  | `TARGET`, `OBJECT` | label TARGET_NAME |
  | `OBS_ET`, `END_ET` | label START_TIME and STOP_TIME as TDB seconds (rms-julian, which matches SPICE's `utc2et`) |
  | `OBS_UTC`, `END_UTC` | the same times in ISO calendar format, milliseconds, no time zone |
  | `OBS_SCLK`, `END_SCLK` | label clock counts; omitted when `UNK` (optional) |
  | `CHANNEL` | `EUV` or `FUV` |
  | `IMG_XMIN`, `IMG_XMAX`, `IMG_YMIN`, `IMG_YMAX`, `IMG_XBIN`, `IMG_YBIN` | window and binning, with the same names and meanings as the memo's primary header |
  | `INT_TIME` | label INTEGRATION_DURATION, seconds |
  | `SLITANGL` | position angle of the slit's +Y direction on the sky, degrees east of north, from GENERAL_GEOM's RA and DEC at the middle of the observation; omitted if the pointing is never defined |
  | `PIPESTAT` | `GEOMETRY_ONLY`, as in cubegenpy's skeleton files: the science arrays are not yet filled |
  | `NT_RULE` | cubegenpy `SubsamplingPolicy.describe()` |
  | `WINDOW` | window suffix `A`/`B`/`C`, or blank for a single window |
  | `NWINDOWS` | number of windows in the source product |
  | `NZ`, `NYG`, `NT` | backplane dimensions (NYG = IMG_YMAX - IMG_YMIN + 1, unbinned) |
  | `SMEAR`, `MAXSMEAR` | median and largest smear per readout in pixels; NT comes from the median (added in phase 5) |
  | `KERNASOF` | kernel `asof` date, `2026-12-12` |
  | `UVGEOVER`, `OOPSVER`, `HOSTVER` | versions of uvis-geometry, rms-oops and rms-host-cassini |
  | `SRCLABEL` | source label path relative to the volume root |

  Not written (`schema.UNWRITTEN_KEYWORDS`): `WAVEMIN`, `WAVEMAX`, `WAVESTEP` and
  `BUNIT` come with the calibrated array; `ORBNUM` has no source in the label or in
  rms-host-cassini (Geometer's Titan file gives 181).
  `RINGS` (T or F) goes in the RING_GEOM header, as described for `ring_geom.py`.
- **Sources.** For a full run, mirror only the labels
  (`rsync --include='*/' --include='*.LBL' --exclude='*'`) or use the holdings on local
  disk. The `https://pds-rings.seti.org/holdings/...` URL also works through FCPath, but
  162k HTTP fetches are slow.

## Phases

1. **Decisions and schema** (done). Settle the open questions below. Write `schema.py` and a
   test that checks it against cubegenpy's workbook (TFIELDS 22/13/3/14, after dropping
   the three RAM columns from SC_GEOM).
2. **Input layer** (done). `walker.py` and `products.py`, with tests on a hand-picked label set:
   - a simple Saturn cube (`COUVIS_0040/.../EUV2012_242_00_39`)
   - the Titan sample (`EUV2013_047_09_33_59`)
   - `EUV2004_018_01_12` (LINE_BIN=64)
   - `EUV2002_198_03_26` (BAND_BIN=512)
   - one product with two windows and one with three
   - a one-line cube
3. **Sampling** (done). The time grid, the NT policy and the five-point meshgrid. Unit tests
   check the shapes and the ordering (FITS against NumPy).
4. **Calculators** (done). `bodies`, `general_geom`, `body_geom`, `ring_geom`, `sc_geom`
   and `geometry`, which assembles the tables. Tested against independent ray-tracing
   in a toy Saturn system built without SPICE (`tests/toy_system.py`), with SPICE on
   the sample products, and against Geometer's file for the Titan sample
   (`tests/test_geometer.py`, which runs when `UVIS_GEOMETER_TITAN` names that file).
   At Geometer's sample times, pixel RA and DEC agree to 0.08 arcsec (median); Titan
   latitude, longitude, emission and incidence to about 0.04 degrees; phase to 0.0006
   degrees; sub-spacecraft and sub-solar points to 0.001 degrees; altitude to 0.03 km;
   and Saturn's position and velocity to 0.1 km and 0.0001 km/s.
5. **Writer and KERNELS** (done). `kernels.py` and `writer.py`. Every file gets CHECKSUM
   and DATASUM keywords, is written to a temporary file, read back and verified by
   astropy, then renamed into place. A round-trip test reads the file back and compares
   it with the in-memory arrays. `fitsverify` isn't installed here, so it hasn't been
   run.
6. **Driver** (done). `pipeline.py` processes one label and returns one result per
   output file; `cli.py` is the `uvis-geometry` command (also `python -m
   uvis_geometry`). Work goes to a pool of spawned processes one day directory at a
   time, with only a few days queued per worker, so a slow walk over a URL doesn't
   delay the start. Existing files are skipped unless `--overwrite` is given. A
   single-window file is skipped without reading its label. A multi-window product is
   read so that its windows can be checked one by one. The manifest is a CSV that is
   appended to and flushed row by row; its columns are `MANIFEST_FIELDS`. Errors are
   logged as one line on the console, with the traceback at DEBUG level, which the
   `--log` file always records. The exit status is 1 if any product failed. A smoke
   test on the first six labels of COUVIS_0040, read over HTTPS with two workers,
   wrote four files (NZ 2718 took about 45 s per window) and hit the CK gap described
   under "Other open items" (item 8). With `pointing.py` added, a resumed run skipped
   those four and wrote the two that had failed.
7. **Pilot run.** One full volume. Benchmark the time per product against NZ and the
   number of bodies, check the output size, and spot-check plots of the backplanes.
   Tune the Z chunk size and NT cap.
8. **Full run** over COUVIS_0001–0060. Reconcile the manifest against the volume indexes
   (Aye found 162,770 EUV+FUV products in the index, against 162,852 in the memo).

## Decisions (all settled)

1. **Slit range** (Aye Q3): backplanes cover the window rows IMG_YMIN–IMG_YMAX,
   unbinned. They do not cover all 64 detector rows.
2. **One-line cubes:** sampled at every unbinned row, like any other cube.
3. **Flags** (Aye §5): 1-byte unsigned 0/1, not FITS `L`. Undefined flags are 255,
   declared with `TNULLn = 255`.
4. **Position and velocity frame:** J2000, relative to the body center.
5. **RAM columns:** RAM_LONGITUDE, RAM_LAT_CENTRIC and RAM_LAT_GRAPHIC are dropped, so
   SC_GEOM has 22 fields.
6. **NT rule:** cubegenpy's `SubsamplingPolicy` with its defaults, given the median
   drift per integration over the readouts, not the maximum (see "How the geometry is
   computed", step 2).
7. **Small moons:** omit a moon whose largest projected diameter is under 0.5 pixel.
   Saturn and the named target are always kept.
8. **No rings in view:** RING_GEOM is a zero-row table with the usual columns. "Rings in
   view" means some sample's line of sight meets the ring plane at a radius of
   141,000 km or less (the main rings through the F ring). When the rings are in view,
   values are filled at every radius.
9. **Output files:** names and primary-header keywords as described under "Pipeline
   driver".
10. **Kernels:** reconstructed CKs and SPKs as of 2026-12-12, with the other
    `initialize` defaults. Each file's KERNELS HDU lists the kernels used, and the
    primary header records the `asof` date.

## Open questions

Choices made during the build that the memo and the workbook leave open, and other
items to raise with K.-M. Aye. Each definition is also documented in its module.

### Definitions chosen in phase 4 (to confirm)

1. **Local time and hour angles** increase eastward from the antisolar meridian, so
   local time advances with time on a prograde rotator (OOPS's `'sha'` reference with
   `direction='west'` runs backward, so `direction='east'` is used).
2. **RAYHEIGHT** is the OOPS limb altitude off the disk and 0 on it, for every line of
   sight.
3. **Ring emission and incidence** are measured from the normal on the observed face:
   emission is at most 90, and incidence exceeds 90 exactly when that face is unlit.
4. **IN_FRONT_OF_SATURN** is 1 only where Saturn lies behind the ring point. It is 0
   where the ring point is hidden and where the line of sight misses Saturn.
5. **The EDGE_ON columns** are filled where the line of sight is within 5 degrees of
   the ring plane, whether or not it meets the plane.
6. **CENTER_Y and CENTER_Z** come from the first time the body center crosses the middle
   of the slit while its disk overlaps the window rows; failing that, from the time
   sample at which the center is nearest the middle of the slit, if it is in the slit;
   otherwise NaN. The middle of readout 0 is CENTER_Z = 0.
7. **FULLY_INSIDE_FLAG** is 1 if, at that crossing, the disk lies within the window
   rows, and the slit swept across the whole disk.
8. **"Rings in view"** ignores ring points hidden behind Saturn.
9. **Bodies:** when the target is a planet or moon of another planet (Jupiter in
   2000–2001), that planet's moons are candidates too.

### Other open items

1. **Corner order** (decided): the five points are the center, then the corners in
   order around the pixel: (1, 1), (0, 1), (0, 0), (1, 0) in (u, v), as in Geometer.
   Neither memo nor cubegenpy fixes it; Aye should know.
2. **CALIB products:** EUV/FUV QUBEs in the CALIB data sets (mostly stellar
   calibrations) get geometry files like the rest unless they should be skipped.
3. **cubegenpy's workbook** needs updating for our deviations: flags as 0/1 bytes with
   TNULL 255, no RAM columns, a zero-row RING_GEOM, and the NYG axis. Aye should also
   know that the vendored copy of the workbook is in a public repository.
4. **Slews and NT:** NT comes from the median drift per readout, so readouts that span a
   slew are sampled more coarsely than the rule asks; the largest drift is recorded.
5. **Geometer comparison** (done; see phase 4). It raised these points:
   - **Times:** Geometer's sample times for the Titan sample begin 171.26 s before the
     label's START_TIME, though its own header's OBS_ET equals START_TIME. Ours start at
     START_TIME. Which is right is a question for Aye.
   - **Corner order:** Geometer's five points are the center and then (1,1), (0,1),
     (0,0), (1,0) in (u, v). We adopted it (item 1).
   - **Spacecraft vectors:** Geometer stores Saturn relative to the spacecraft, for the
     target's row too. Ours follow the memo: the spacecraft relative to each body.
   - **Target direction:** Geometer's target RA and DEC omit stellar aberration, though
     its pixel RA and DEC include it, so its target centers are 1.7 arcsec off its own
     pixel grid. That probably explains the 0.04-degree latitude and longitude
     differences. Ours include aberration in both.
   - **RAYHEIGHT:** Geometer's is negative on the disk and off by up to 120 km at a few
     time samples; ours agrees with a direct calculation to 0.2 km.
   - **Not comparable:** Geometer's solar hour angle and ring radii are empty, and its
     ring azimuth (PHI), RAM columns and SATURN_LOCAL_TIME have no counterpart here.
6. **File sizes:** the long products make large files, 156 MB for EUV2002_198_03_26
   (NZ 3232) and 226 MB for EUV2004_018_01_12 (NZ 1279, NT 11), against 1.5 MB for the
   Titan sample. The pilot run should estimate the total for the archive before the full
   run.
7. **Ring angles in the toy tests:** in the SPICE-free toy system OOPS masks the ring
   azimuth, emission, incidence, elevations, hour angle and phase, so those are checked
   only for consistency on a real product, with SPICE.
8. **CK gaps** (decided): the reconstructed CKs leave a few seconds uncovered where one
   file ends and the next begins: `12179_12184ra.bc` ends at 2012-07-01T23:59:56 UTC
   and `12184_12189ra.bc` starts at 2012-07-02T00:00:00, and the gap-fill CK doesn't
   cover the hole. A product that spanned one (EUV2012_183_21_03 and FUV2012_183_21_03
   in COUVIS_0040) failed with `SPICE(NOFRAMECONNECT)`. Now the pointing is
   interpolated across gaps of up to 10 s, and the samples inside longer gaps are NaN
   (see `pointing.py`). Neither is flagged in the file. The pilot run should count
   the products with bridged and masked gaps; the manifest could record them. Aye
   should know.
9. **OOPS console output:** OOPS prints `Limb.intercept did not converge` warnings (for
   2 of 1.3 million rays in the smoke test) to standard output, not through `logging`,
   so they reach the console but not the `--log` file.
