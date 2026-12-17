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

"""Tests for ``lsst.meas.extensions.scarlet.convert``."""

import unittest
import warnings

import lsst.meas.extensions.scarlet as mes
import lsst.utils.tests


class TestDeprecatedLocations(lsst.utils.tests.TestCase):
    """Tests for the deprecated names in ``utils`` and ``footprint``."""

    def test_moved_names_warn_and_forward(self):
        moved = {
            mes.utils: ("scarletBoxToBBox", "bboxToScarletBox", "buildObservation"),
            mes.footprint: (
                "afwFootprintToScarlet",
                "scarletFootprintToAfw",
                "scarletModelToHeavy",
                "scarletFootprintsToPeakCatalog",
            ),
        }
        for module, names in moved.items():
            for name in names:
                with self.subTest(module=module.__name__, name=name):
                    with self.assertWarnsRegex(FutureWarning, f"convert.{name}.*removed after v31"):
                        func = getattr(module, name)
                    self.assertIs(func, getattr(mes.convert, name))

    def test_unknown_name_raises(self):
        for module in (mes.utils, mes.footprint):
            with self.assertRaises(AttributeError):
                module.notAFunction

    def test_remaining_names_do_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertIsNotNone(mes.utils.computeNearestPsf)


def setup_module(module):
    lsst.utils.tests.init()


class MemoryTester(lsst.utils.tests.MemoryTestCase):
    pass


if __name__ == "__main__":
    lsst.utils.tests.init()
    unittest.main()
