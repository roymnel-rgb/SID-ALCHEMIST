import time

import pytest


def test_import_edit_export_through_the_window(song, tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from sidalchemist.gui.main import MainWindow
    app = QApplication.instance() or QApplication([])
    w = MainWindow()

    def wait():
        while w.task.isRunning():
            app.processEvents()
            time.sleep(0.05)
        for _ in range(10):
            app.processEvents()

    w.separation.setCurrentIndex(w.separation.findData("hpss"))
    w.input.setText(str(song[0]))
    w.import_text()
    wait()
    assert w.export_button.isEnabled() and w.voice_table.rowCount() == 6
    before = w.project.remix.copy()
    w.voice_table.cellWidget(1, 2).setCurrentText("Triangle Bass")
    w.rerender()
    wait()
    assert w.project.arrangement.voices[1].instrument.name == "Triangle Bass"
    assert not (before == w.project.remix[:, :before.shape[1]]).all()
    w.ab.setCurrentIndex(1)
    assert w.player.current == "original"
    from PySide6.QtWidgets import QFileDialog
    target = tmp_path / "gui.mp3"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(target), "MP3 320 kbps (*.mp3)"))
    w.export_dialog()
    assert target.stat().st_size > 100_000
    w.close()
