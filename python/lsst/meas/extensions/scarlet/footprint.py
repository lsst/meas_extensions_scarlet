# This file is part of meas_extensions_scarlet.
#
# Developed for the LSST Data Management System.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Deprecated location of the functions for converting between afw and
scarlet footprints.
"""

__all__ = []

import warnings
from typing import Any

from . import convert

# Functions that moved to `lsst.meas.extensions.scarlet.convert`.
_MOVED_TO_CONVERT = (
    "afwFootprintToScarlet",
    "scarletFootprintToAfw",
    "scarletModelToHeavy",
    "scarletFootprintsToPeakCatalog",
)


def __getattr__(name: str) -> Any:
    if name in _MOVED_TO_CONVERT:
        warnings.warn(
            f"`lsst.meas.extensions.scarlet.footprint.{name}` is deprecated; use "
            f"`lsst.meas.extensions.scarlet.convert.{name}` instead. "
            "Will be removed after v31.",
            FutureWarning,
            stacklevel=2,
        )
        return getattr(convert, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
