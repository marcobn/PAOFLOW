"""Shared by the benchmarks: their data archives, the reading of Quantum ESPRESSO output and the
style of the figures.

The data of a benchmark (``<benchmark>/data``) are not in the repository. They are one archive,
``<benchmark>-vN.tar.gz`` of the GitHub release ``benchmarks``, pinned by its checksum in
``data.json``. :func:`data_folder` downloads and extracts it when ``data`` is missing.

Usage: python common.py pack <benchmark> <version>
    writes <benchmark>/<benchmark>-v<version>.tar.gz from <benchmark>/data and pins it in
    data.json; upload it with gh release upload benchmarks <archive> --repo marcobn/PAOFLOW
"""

import hashlib
import json
import sys
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent
PINS = ROOT / 'data.json'
DATA_URL = 'https://github.com/marcobn/PAOFLOW/releases/download/benchmarks/'
IMAGES = ROOT.parent / '_static/images/benchmarks'
HARTREE = 27.211386245988  # eV


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data_folder(benchmark: str) -> Path:
    """``<benchmark>/data``, extracted from its pinned archive when it is missing."""
    folder = ROOT / benchmark / 'data'
    if folder.is_dir():
        return folder
    pin = json.loads(PINS.read_text())[benchmark]
    archive = ROOT / benchmark / pin['file']
    if not archive.is_file():
        print(f'Downloading {DATA_URL + pin["file"]}')
        urllib.request.urlretrieve(DATA_URL + pin['file'], archive)
    if sha256(archive) != pin['sha256']:
        raise ValueError(f'{archive} does not match the checksum in data.json')
    with tarfile.open(archive, 'r:gz') as tar:
        tar.extractall(ROOT / benchmark, filter='data')
    return folder


def pack(benchmark: str, version: int) -> Path:
    """Write the archive of ``<benchmark>/data`` and pin it in ``data.json``."""
    archive = ROOT / benchmark / f'{benchmark}-v{version}.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        tar.add(ROOT / benchmark / 'data', arcname='data')
    pins = json.loads(PINS.read_text()) if PINS.is_file() else {}
    pins[benchmark] = {'file': archive.name, 'sha256': sha256(archive)}
    PINS.write_text(json.dumps(pins, indent=1, sort_keys=True) + '\n')
    return archive


# ---- Quantum ESPRESSO output ----
def band_structure(xml: Path) -> ET.Element:
    return ET.parse(xml).getroot().find('output/band_structure')


def reference_energy(xml: Path) -> float:
    """Zero of the PAOFLOW energies (eV): fermi_energy, or highestOccupiedLevel without smearing."""
    bs = band_structure(xml)
    node = bs.find('fermi_energy')
    if node is None:
        node = bs.find('highestOccupiedLevel')
    return float(node.text) * HARTREE


def eigenvalues(xml: Path) -> np.ndarray:
    """Eigenvalues (eV, absolute), shape (nk, nbnd)."""
    return HARTREE * np.array(
        [ks.find('eigenvalues').text.split() for ks in band_structure(xml).iter('ks_energies')],
        dtype=float,
    )


# ---- Figures: PAOFLOW in blue, the other code in vermillion ----
BLUE, SKY, VERMILLION, BLACK = '#004488', '#56B4E9', '#D55E00', '#000000'
plt.rcParams.update({'font.size': 9, 'axes.linewidth': 0.8, 'savefig.dpi': 150})


def save(fig: plt.Figure, name: str, dpi: int = 150) -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / name, bbox_inches='tight', dpi=dpi)
    plt.close(fig)


if __name__ == '__main__' and sys.argv[1:2] == ['pack']:
    print(pack(sys.argv[2], int(sys.argv[3])))
