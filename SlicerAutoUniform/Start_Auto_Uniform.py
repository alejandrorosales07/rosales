"""Application-owned startup script; participant directories contain data only."""

from pathlib import Path
import qt, slicer


def start():
    if not hasattr(slicer.modules, "autouniform"):
        slicer.util.errorDisplay(
            "Rosales could not be loaded. Add the AutoUniform folder in Settings > Modules > Additional module paths, then restart Slicer."
        )
        return
    expected = (
        Path(__file__).resolve().parent / "AutoUniform" / "AutoUniform.py"
    ).resolve()
    actual = Path(slicer.util.modulePath("AutoUniform")).resolve()
    if actual != expected:
        slicer.util.errorDisplay(
            "Slicer found another Rosales / legacy Auto Uniform installation. In Edit → Application Settings → Modules → Additional module paths, remove older AutoUniform entries and add this folder, then restart:\n"
            + str(expected.parent)
            + "\n\nCurrently loaded:\n"
            + str(actual)
        )
        return
    from AutoUniformLib._version import __version__
    from AutoUniformLib.experience import APP_NAME

    slicer.util.selectModule("AutoUniform")
    window = slicer.util.mainWindow()
    if window:
        window.setWindowTitle(APP_NAME + " " + __version__ + " · 3D Slicer")


qt.QTimer.singleShot(0, start)
