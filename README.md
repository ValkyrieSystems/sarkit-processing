<div align="center">

<img src="https://raw.githubusercontent.com/ValkyrieSystems/sarkit/main/docs/source/_static/sarkit_logo.png" width=200>

[![PyPI - Version](https://img.shields.io/pypi/v/sarkit-processing)](https://pypi.org/project/sarkit-processing/)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/sarkit-processing)
[![PyPI - License](https://img.shields.io/pypi/l/sarkit-processing)](./LICENSE)
[![SPEC 0 — Minimum Supported Dependencies](https://img.shields.io/badge/SPEC-0-green?labelColor=%23004811&color=%235CA038)](https://scientific-python.org/specs/spec-0000/)
<br>
[![Tests](https://github.com/ValkyrieSystems/sarkit-processing/actions/workflows/tests.yml/badge.svg)](https://github.com/ValkyrieSystems/sarkit-processing/actions/workflows/tests.yml)

</div>

**sarkit-processing** is a suite of Synthetic Aperture Radar (SAR)-related tools in Python developed and maintained by
Valkyrie Systems Corporation to provide higher-level processing capability built atop
[`sarkit`](https://github.com/valkyriesystems/sarkit).
It contains related functionality that is commonly used but not defined explicitly in the NGA SAR standards.

The repository provides reusable functionality for SAR signal processing, image coordinate transformations, sub-image creation, SICD alias removal as well as metadata calculations, and general-purpose utilities. Capabilities are organized into modules to provide a consistent and extensible interface for integrating SAR processing functionality into applications and workflows.

## Install
`sarkit-processing` can be installed using pip:

```sh
$ python -m pip install sarkit-processing
```

`sarkit-processing` can also be installed using conda and the conda-forge channel:

```sh
$ conda install --channel conda-forge sarkit-processing
```

## License
This repository is licensed under the [MIT license](./LICENSE).

## Features

### Command-line Interface Tools

Many of `sarkit-processing`'s tools are run on the command line.
The available tools are discoverable via a single entrypoint:

```console
  $ sarkit-processing --help
  $ skp --help  # abbreviated form
  ```

Tools may be invoked from this common entrypoint. The following are equivalent:

```console
$ sarkit-processing sicd_alias /path/to/insicd.nitf /path/to/outsicd.nitf
$ skp sicd_alias /path/to/insicd.nitf /path/to/outsicd.nitf
```

Directly accessing URLs is possible when [`smart_open`](https://pypi.org/project/smart-open/) is installed.

### Coordinate Conversion
Convert from one coordinate system to another; including SICD coordinate systems. 

Many coordinate transformations are available, including common conversions like `latlon` <-> `ecef` and `rowcol` <-> `xrowycol` for SICD.

Common coordinate formats like WKT (Well-known text) and GeoJSON are also supported.

```console
$ skp coords --from-cs latlonhae --to-cs ecef --output-format WKT " 33.483584 -112.07323 360"
POINT Z (-2001229.5606394173 -4935047.557830189 3499014.4562986284)
```

Or from GeoJSON, 

`target.json`:
```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "properties": {
        "name": "Washington Monument",
        "category": "Monument"
      },
      "geometry": {
        "type": "Point",
        "coordinates": [-77.035263, 38.8895, -18.2]
      }
    },
    {
      "type": "Feature",
      "properties": {
        "name": "Smithsonian National Air and Space Museum",
        "category": "Museum"
      },
      "geometry": {
        "type": "Point",
        "coordinates": [-77.0199, 38.8882, -21.7]
      }
    }
  ]
}
```

```console
$ skp coords --from-cs latlonhae --to-cs ecef --output-format WKT target.json
GEOMETRYCOLLECTION Z (POINT Z (1117340.8481669305 901242.3763320491 -6193639.905395007), POINT Z (1118661.5816576714 902265.7802872311 -6193251.4911865825))
```

When additional metadata is provided, SICD coordinate systems are also available:

```console
$ skp coords --from-cs rowcol --to-cs xrowycol --sicd http://umbra-open-data-catalog.s3.amazonaws.com/sar-data/tasks/ad%20hoc/Washington%2C%20DC/672ad2cf-2ba7-4774-a4f4-023c0767bef8/2023-04-30-14-49-27_UMBRA-05/2023-04-30-14-49-27_UMBRA-05_SICD.nitf --output-format WKT "5000 3000"
POINT (-520.9147876426222 -1846.4846680952548)
```

### SICD Sub-image Creation
Create a SICD sub-image given an input SICD file and a (row, col) or 4-value bounding box [first_row, first_col, last_row, last_col].

```console
$ skp sicd_chip /data/2023-03-07-01-33-43_UMBRA-05.sicd /data/2023-03-07-01-33-43_UMBRA-05_subimage.sicd bounding_box.txt
```

`bounding_box.txt`
```text
POLYGON((7300 3100, 7300 4005, 7890 4005, 7890 3100, 7300 3100))
```

![sicd](docs/images/sicd.jpg)

![sicd_subimage](docs/images/sicd_subimage.jpg)

### SICD Alias Removal
  Clean up PRF alias energy from a SICD using an iterative approach. The user is given the option to specify the PRF zones to search as well as a threshold to designate aliased energy. Other options are available.

![prealias_sicd](docs/images/prealias.jpg)

![postalias_sicd](docs/images/postalias.jpg)

```console
$ skp sicd_alias /data/2024-05-03T02:10:09_Umbra-06.sicd /data/2024-05-03T02:10:09_Umbra-06_alias.sicd
```

### Python API

* calculate SAR-relevant atmospheric parameters
* perform metadata computations
* convert SICD signal arrays from one pixel type to another
* apply an image-domain phase polynomial to reduce a SICD's DeltaKCOAPoly of the requested dimension to a constant of 0
