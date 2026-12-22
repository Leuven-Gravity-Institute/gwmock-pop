# Published Populations

gwmock-pop pins four published population products by digest, and draws from any
of them with the same seeded draw: a Poisson count per class over the span, rows
sampled without replacement, and merger times uniform in the span.

| Product                                                                                                                                 | Entries                      | Classes                                                                                               |
| --------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------- | ----------------------------------------------------------------------------------------------------- |
| Einstein Telescope design-comparison catalogues (ET document 18321)                                                                     | `COBA_CATALOGUES`            | binary neutron stars, binary black holes                                                              |
| [Dupletsa et al. 2026](https://arxiv.org/abs/2607.27311), [Zenodo 21682194](https://zenodo.org/records/21682194) (CC BY 4.0)            | `DUPLETSA2026_CATALOGUES`    | binary neutron stars, Pop I/II binary black holes, Pop III binary black holes, primordial black holes |
| Black hole + neutron star mergers from Iorio et al. 2023's SEVN run, [Zenodo 24127546](https://zenodo.org/records/24127546) (CC BY 4.0) | `IORIO2023_NSBH`             | black hole + neutron star mergers                                                                     |
| Dupletsa et al. 2026's primordial black holes at 0.43 times their rate density, [Zenodo 25008073](https://zenodo.org/records/25008073)  | `DUPLETSA2026_PBH_RATE_X043` | primordial black holes                                                                                |

```python
from gwmock_pop.catalogue import DUPLETSA2026_CATALOGUES, IORIO2023_NSBH, draw_catalogue_population

draw = draw_catalogue_population(
    seed=1,
    span_seconds=30 * 86400,
    catalogues=(*DUPLETSA2026_CATALOGUES, IORIO2023_NSBH),
)
draw.parameters["detector_frame_mass_1"], draw.population_class
```

Dupletsa et al.'s binary neutron stars and the black hole + neutron star mergers
come from the same SEVN run (Iorio et al. 2023, fiducial model, common-envelope
efficiency 1), turned into mergers by the same method, so the two classes share
their normalisation.

## Drawing the sky position and orientation

A catalogue row also fixes the source's sky position, inclination, polarisation
angle and coalescence phase. When the catalogues are public and the drawn data
are analysed without the truth, an event matched to its row would give these
away. With `draw_orientation=True`, each row's five angles are drawn from the
seed instead: isotropic sky, inclination uniform in $\cos\iota$, polarisation
angle and phase uniform. The catalogue's values for them are not used.

```python
draw = draw_catalogue_population(
    seed=1,
    span_seconds=30 * 86400,
    catalogues=(*DUPLETSA2026_CATALOGUES, IORIO2023_NSBH),
    draw_orientation=True,
)
```

The angles are drawn once, after every class's rows and merger times, so the
rows, masses, spins, distances and times are those of the draw without the
option, bit for bit. The draw records the option in `draw.draw_orientation`, and
the command line's provenance records it as `draw_orientation`.

## The Dupletsa et al. Zenodo record

The record publishes its four population files in one archive, `injections.zip`.
gwmock-pop downloads the archive once, checks it against its pinned SHA-256, and
extracts each file beside it, checking it against the file's own pinned SHA-256.

The files use two layouts, which gwmock-pop reads into its own names and units
(see [Catalogue Layouts](../api/catalogue/layouts.md)):

- `BNSs.hdf5` and `BBHs_from_POP3.hdf5` are pandas frames in gwfish's names.
  Neither pandas nor h5py is needed to read them.
- `BBHs.h5` and `PBHs.h5` are flat datasets in gwfast's names, with distances in
  Gpc.

What the reading decides:

- **Masses**: the binary-neutron-star file gives the detector-frame chirp mass
  and the mass ratio; the source-frame masses are derived from them and the
  redshift.
- **Spins**: binary neutron stars carry aligned, signed spins. The binary black
  holes of `BBHs.h5` carry Cartesian components, read as stored. The Pop III and
  primordial black holes give spins as angles, converted to components at 2 Hz
  with detector-frame masses, as LALSimulation converts them. 2 Hz is the
  frequency `BBHs.h5`'s own components were computed at; the record does not
  state one for the other files.
- **Rates**: every file is one year of mergers, as the paper's Table 2 counts
  them. The coalescence times inside the files are not used. `PBHs.h5` spreads
  its rows over ten years, but the paper and its source give its 1.92 million
  mergers per year.
- **Tides**: binary neutron stars carry the record's tidal deformabilities, from
  the PCP(BSK24) equation of state. To use another equation of state, recompute
  them from the masses (see
  [Tidal Deformabilities from an Equation of State](equation_of_state.md)).

## Black hole + neutron star mergers

[Zenodo 24127546](https://zenodo.org/records/24127546) holds one year of black
hole + neutron star mergers, 39,027 of them out to redshift 15. They were made
by [Population Synthesis](population_synthesis.md) from the merging black hole +
neutron star binaries of Iorio et al. (2023). The file is in the draw's own
columns and is read as is. Its spins are aligned, uniform in (−0.05, 0.05). The
black holes' tidal deformability is zero, and the neutron stars' is from
PCP(BSK24). The record's README documents every step and the checks run on it,
and the file carries its provenance.

## In a gwmock configuration

`CataloguePopulation` makes the same draw from a gwmock configuration, so no
population file has to be written first. Name it as the population backend and
list the catalogues by their Zenodo DOI (or record), file and SHA-256:

```yaml
population:
    backend: gwmock_pop.simulators:CataloguePopulation
    source-type: bbh
    arguments:
        start_time: 1419724818
        end_time: 1422387218
        seed: 1101
        draw_orientation: true
        classes: [BBH, PBH]
        catalogues:
            - doi: 10.5281/zenodo.21682194
              archive:
                  file: injections.zip
                  sha256: ad6c1d0a1b2bf9de42c909ac8125a04d459d16be7eb1b8974a7636a268141dba
              file: injections/BNSs.hdf5
              sha256: 643c30e213ef1e63df5f685719fcc4c3fcd2c876cedd64ad7c2b59e75e65895b
            - doi: 10.5281/zenodo.21682194
              archive:
                  file: injections.zip
                  sha256: ad6c1d0a1b2bf9de42c909ac8125a04d459d16be7eb1b8974a7636a268141dba
              file: injections/BBHs.h5
              sha256: ee830ee8212f3c7109d2a08f52ffca58e6cd66ffd7fd5a06764009ee32d6d5fd
            - doi: 10.5281/zenodo.21682194
              archive:
                  file: injections.zip
                  sha256: ad6c1d0a1b2bf9de42c909ac8125a04d459d16be7eb1b8974a7636a268141dba
              file: injections/BBHs_from_POP3.hdf5
              sha256: 9bc491430b29f0f64512f9117c40c291d36750a14eb2961718a21f8a78038074
            - doi: 10.5281/zenodo.25008073
              file: PBHs_rate_x0.43.h5
              sha256: 846be86cab9e9289f8fb5ec0ce0050f1c0de81bda8e2d9be8ae66ae17e184431
            - doi: 10.5281/zenodo.24127546
              file: nsbh_iorio2023_F_alpha1.h5
              sha256: 91057e685e5298a9f3b5d5611d41f414e9e10fc25d50f777b285b0afd23c50ac
```

- **Catalogues.** Each entry names a Zenodo file by `doi` (or `record`), `file`
  and `sha256`. A file the record publishes inside an archive also names the
  `archive` (its `file` and `sha256`), and `file` is then the member's path in
  it. A pinned catalogue can instead be named as `catalogue: <name>`, such as
  `catalogue: dupletsa2026_bbh`. An entry whose digest is a pinned catalogue's
  is read with the pinned entry, and refused if its record or file differs from
  the pin. Any other file must also give `source_class` and `layout` (and
  `spin_reference_frequency`, in Hz, when its spins are angles). Its tides are
  drawn when it gives both components' deformabilities, and are zero when it
  gives none; a file giving only one of the two, or only gwfast's combined
  `LambdaTilde` and `deltaLambda`, is refused.
- **One draw, several streams.** The catalogues are drawn in the order listed,
  from one seeded generator, so the list and its order are part of the
  population. To split one draw into streams, list every catalogue of the draw
  in each stream and name the stream's classes in `classes`. Above, the BBH
  stream keeps the Pop I/II, Pop III and primordial black holes; a BNS stream
  with the same list and `classes: [BNS]` holds the neutron stars of the same
  draw.
- **Downloads.** Each file is downloaded once into the cache (`cache_dir`, else
  `$GWMOCK_POP_CACHE_DIR`, else `$XDG_CACHE_HOME/gwmock-pop`, else
  `~/.cache/gwmock-pop`) and checked against its SHA-256 before every use. A run
  whose files are all cached needs no network; `offline: true` refuses it.
- **Checks when the configuration is read.** A DOI that is not a Zenodo DOI, a
  record Zenodo does not have, a file the record does not publish, an unknown
  layout and a class no catalogue holds are refused before anything is drawn.
- **Merger times** are uniform between `start_time` and `end_time`, in GPS
  seconds. The other settings are those of `draw_catalogue_population`:
  `draw_orientation`, `rate_multiplier` and `allow_replacement`.
