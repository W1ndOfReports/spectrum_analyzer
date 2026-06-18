import sys
import csv
import os
from datetime import datetime
import numpy as np
from PyQt5 import QtWidgets, QtCore

app = QtWidgets.QApplication(sys.argv)

import pyqtgraph as pg
from rtlsdr import RtlSdr

# Настройки по умолчанию
CENTER_FREQ = 103.6e6
SAMPLE_RATE = 2.4e6
GAIN = 40
FFT_SIZE = 1024
WATERFALL_ROWS = 80
AVG_COUNT = 4
THRESHOLD_DB = -60.0

PRESETS = {
    "FM":    103.6e6,
    "Авиа":  119.0e6,
    "Метео": 403.2e6,
    "ADS-B": 1090.0e6,
}

STYLE = """
QWidget { font-size: 10px; }
QPushButton { padding: 2px 4px; font-size: 10px; }
QDoubleSpinBox, QSpinBox { font-size: 10px; }
QLabel { font-size: 10px; }
"""

class SpectrumAnalyzer(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Анализатор спектра — RTL-SDR V4")
        self.setFixedSize(480, 320)

        self.sdr = RtlSdr()
        self.sdr.sample_rate = SAMPLE_RATE
        self.sdr.center_freq = CENTER_FREQ
        self.sdr.gain = GAIN

        self.waterfall_data = np.full((WATERFALL_ROWS, FFT_SIZE), -100.0)
        self.avg_buffer = []
        self.max_hold = np.full(FFT_SIZE, -120.0)
        self.max_hold_enabled = False
        self.recording = False
        self.csv_file = None
        self.csv_writer = None

        self.setStyleSheet(STYLE)
        self._build_ui()

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update)
        self.timer.start(50)

    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QVBoxLayout(central)
        main_layout.setSpacing(2)
        main_layout.setContentsMargins(2, 2, 2, 2)

        # 
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setFixedHeight(320)

        # Вкладка: Спектр 
        tab1 = QtWidgets.QWidget()
        tab1_layout = QtWidgets.QVBoxLayout(tab1)
        tab1_layout.setSpacing(2)
        tab1_layout.setContentsMargins(2, 2, 2, 2)

        row1 = QtWidgets.QHBoxLayout()
        row1.setSpacing(3)
        self.freq_input = QtWidgets.QDoubleSpinBox()
        self.freq_input.setRange(0.1, 1700.0)
        self.freq_input.setValue(CENTER_FREQ / 1e6)
        self.freq_input.setSingleStep(0.1)
        self.freq_input.setFixedWidth(75)
        self.freq_input.setFixedHeight(22)
        self.freq_input.valueChanged.connect(self.on_freq_changed)
        row1.addWidget(self.freq_input)

        for name, freq in PRESETS.items():
            btn = QtWidgets.QPushButton(name)
            btn.setFixedWidth(42)
            btn.setFixedHeight(22)
            btn.clicked.connect(lambda checked, f=freq: self.freq_input.setValue(f / 1e6))
            row1.addWidget(btn)

        row1.addStretch()

        self.peak_label = QtWidgets.QLabel("Пик: —")
        self.peak_label.setStyleSheet("color: #0055cc; font-weight: bold; font-size: 10px;")
        row1.addWidget(self.peak_label)
        tab1_layout.addLayout(row1)

        # Спектр
        self.spectrum_plot = pg.PlotWidget()
        self.spectrum_plot.setLabel('left', 'дБ', size='8pt')
        self.spectrum_plot.setLabel('bottom', 'МГц', size='8pt')
        self.spectrum_plot.setYRange(-100, -20)
        self.spectrum_plot.showGrid(x=True, y=True, alpha=0.3)
        self.spectrum_curve = self.spectrum_plot.plot(pen=pg.mkPen('cyan', width=1))
        self.maxhold_curve = self.spectrum_plot.plot(pen=pg.mkPen('red', width=1))
        self.threshold_line = pg.InfiniteLine(
            pos=THRESHOLD_DB, angle=0,
            pen=pg.mkPen('yellow', width=1, style=QtCore.Qt.DashLine)
        )
        self.spectrum_plot.addItem(self.threshold_line)
        self.peak_marker = self.spectrum_plot.plot(
            pen=None, symbol='o', symbolBrush='red', symbolSize=6
        )
        self.spectrum_plot.setMouseEnabled(x=False, y=False)
        self.spectrum_plot.getViewBox().setMenuEnabled(False)
        tab1_layout.addWidget(self.spectrum_plot, stretch=2)

        # Водопад
        self.waterfall_widget = pg.PlotWidget()
        self.waterfall_widget.setXLink(self.spectrum_plot)
        self.waterfall_img = pg.ImageItem()
        self.waterfall_widget.addItem(self.waterfall_img)
        cmap = pg.colormap.get('inferno')
        self.waterfall_img.setColorMap(cmap)
        self.waterfall_img.setLevels([-100, -20])
        self.waterfall_widget.setMouseEnabled(x=False, y=False)
        self.waterfall_widget.getViewBox().setMenuEnabled(False)
        tab1_layout.addWidget(self.waterfall_widget, stretch=1)

        self.tabs.addTab(tab1, "Спектр")

        # Вкладка: Настройки 
        tab2 = QtWidgets.QWidget()
        tab2_layout = QtWidgets.QVBoxLayout(tab2)
        tab2_layout.setSpacing(6)
        tab2_layout.setContentsMargins(6, 6, 6, 6)

        # Усиление
        g1 = QtWidgets.QHBoxLayout()
        g1.addWidget(QtWidgets.QLabel("Усиление:"))
        self.gain_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.gain_slider.setRange(0, 50)
        self.gain_slider.setValue(GAIN)
        self.gain_slider.valueChanged.connect(self.on_gain_changed)
        g1.addWidget(self.gain_slider)
        self.gain_label = QtWidgets.QLabel(f"{GAIN} дБ")
        self.gain_label.setFixedWidth(40)
        g1.addWidget(self.gain_label)
        tab2_layout.addLayout(g1)

        # Порог
        g2 = QtWidgets.QHBoxLayout()
        g2.addWidget(QtWidgets.QLabel("Порог:"))
        self.threshold_spin = QtWidgets.QDoubleSpinBox()
        self.threshold_spin.setRange(-120, 0)
        self.threshold_spin.setValue(THRESHOLD_DB)
        self.threshold_spin.setSingleStep(1.0)
        self.threshold_spin.setFixedWidth(70)
        self.threshold_spin.valueChanged.connect(lambda v: self.threshold_line.setValue(v))
        g2.addWidget(self.threshold_spin)
        g2.addWidget(QtWidgets.QLabel("дБ"))
        g2.addStretch()
        tab2_layout.addLayout(g2)

        # Усреднение
        g3 = QtWidgets.QHBoxLayout()
        g3.addWidget(QtWidgets.QLabel("Усреднение:"))
        self.avg_spin = QtWidgets.QSpinBox()
        self.avg_spin.setRange(1, 16)
        self.avg_spin.setValue(AVG_COUNT)
        self.avg_spin.setFixedWidth(50)
        g3.addWidget(self.avg_spin)
        g3.addStretch()
        tab2_layout.addLayout(g3)

        # Max Hold
        g4 = QtWidgets.QHBoxLayout()
        self.maxhold_btn = QtWidgets.QPushButton("Max Hold: ВЫКЛ")
        self.maxhold_btn.setCheckable(True)
        self.maxhold_btn.setFixedWidth(130)
        self.maxhold_btn.clicked.connect(self.toggle_max_hold)
        g4.addWidget(self.maxhold_btn)
        btn_reset = QtWidgets.QPushButton("Сброс")
        btn_reset.setFixedWidth(60)
        btn_reset.clicked.connect(self.reset_max_hold)
        g4.addWidget(btn_reset)
        g4.addStretch()
        tab2_layout.addLayout(g4)

        # Запись CSV
        g5 = QtWidgets.QHBoxLayout()
        self.record_btn = QtWidgets.QPushButton("● Запись CSV")
        self.record_btn.setFixedWidth(110)
        self.record_btn.setStyleSheet("color: white; background-color: #555;")
        self.record_btn.clicked.connect(self.toggle_recording)
        g5.addWidget(self.record_btn)
        self.record_label = QtWidgets.QLabel("выкл")
        g5.addWidget(self.record_label)
        g5.addStretch()
        tab2_layout.addLayout(g5)

        # Загрузка диапазона
        g6 = QtWidgets.QHBoxLayout()
        self.occupancy_label = QtWidgets.QLabel("Загрузка: — %")
        self.occupancy_label.setStyleSheet("color: #0055cc; font-weight: bold;")
        g6.addWidget(self.occupancy_label)
        g6.addStretch()
        tab2_layout.addLayout(g6)

        tab2_layout.addStretch()
        self.tabs.addTab(tab2, "Настройки")

        main_layout.addWidget(self.tabs)

    def compute_spectrum(self, samples):
        window = np.hanning(len(samples))
        windowed = samples * window
        fft = np.fft.fftshift(np.abs(np.fft.fft(windowed, FFT_SIZE)))
        power_db = 20 * np.log10(fft / FFT_SIZE + 1e-10)
        return power_db

    def update(self):
        try:
            samples = self.sdr.read_samples(FFT_SIZE * 4)
            power_db = self.compute_spectrum(samples[:FFT_SIZE])

            self.avg_buffer.append(power_db)
            avg_count = self.avg_spin.value()
            if len(self.avg_buffer) > avg_count:
                self.avg_buffer.pop(0)
            averaged = np.mean(self.avg_buffer, axis=0)

            freq_mhz = (np.fft.fftshift(np.fft.fftfreq(FFT_SIZE, 1 / SAMPLE_RATE))
                        + self.sdr.center_freq) / 1e6

            self.spectrum_curve.setData(freq_mhz, averaged)

            if self.max_hold_enabled:
                self.max_hold = np.maximum(self.max_hold, averaged)
                self.maxhold_curve.setData(freq_mhz, self.max_hold)

            threshold = self.threshold_spin.value()
            above = averaged > threshold
            if np.any(above):
                peak_idx = np.argmax(averaged)
                self.peak_marker.setData([freq_mhz[peak_idx]], [averaged[peak_idx]])
                self.peak_label.setText(
                    f"Пик: {freq_mhz[peak_idx]:.2f} МГц {averaged[peak_idx]:.0f}дБ"
                )
            else:
                self.peak_marker.setData([], [])
                self.peak_label.setText("Пик: —")

            occupancy = np.sum(above) / FFT_SIZE * 100
            self.occupancy_label.setText(f"Загрузка: {occupancy:.1f}%")

            if self.recording and self.csv_writer:
                timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                peak_freq = freq_mhz[np.argmax(averaged)]
                peak_power = float(np.max(averaged))
                self.csv_writer.writerow([
                    timestamp,
                    f"{self.sdr.center_freq/1e6:.3f}",
                    f"{peak_freq:.3f}",
                    f"{peak_power:.1f}",
                    f"{occupancy:.1f}"
                ])

            self.waterfall_data = np.roll(self.waterfall_data, 1, axis=0)
            self.waterfall_data[0] = averaged
            self.waterfall_img.setImage(
                self.waterfall_data.T,
                rect=pg.QtCore.QRectF(freq_mhz[0], 0, freq_mhz[-1] - freq_mhz[0], WATERFALL_ROWS)
            )

        except Exception as e:
            print(f"Ошибка: {e}")

    def toggle_recording(self):
        if not self.recording:
            filename = f"spectrum_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            self.csv_file = open(filename, 'w', newline='', encoding='utf-8')
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow(["Время", "Центр (МГц)", "Пик (МГц)", "Уровень (дБ)", "Загрузка (%)"])
            self.recording = True
            self.record_btn.setText("■ Стоп")
            self.record_btn.setStyleSheet("color: white; background-color: #cc0000;")
            self.record_label.setText(filename)
        else:
            self.recording = False
            if self.csv_file:
                self.csv_file.close()
                self.csv_file = None
                self.csv_writer = None
            self.record_btn.setText("● Запись CSV")
            self.record_btn.setStyleSheet("color: white; background-color: #555;")
            self.record_label.setText("выкл")

    def toggle_max_hold(self, checked):
        self.max_hold_enabled = checked
        self.maxhold_btn.setText(f"Max Hold: {'ВКЛ' if checked else 'ВЫКЛ'}")
        if not checked:
            self.maxhold_curve.setData([], [])

    def reset_max_hold(self):
        self.max_hold = np.full(FFT_SIZE, -120.0)
        self.maxhold_curve.setData([], [])

    def on_freq_changed(self, value):
        self.sdr.center_freq = value * 1e6

    def on_gain_changed(self, value):
        self.sdr.gain = value
        self.gain_label.setText(f"{value} дБ")

    #Реализация команд для управления с помощью терминала

    def process_command(self):
        cmd_file = '/tmp/analyzer_cmd'
        if not os.path.exists(cmd_file):
            return
        try:
            with open(cmd_file, 'r') as f:
                cmd = f.read().strip()
            os.remove(cmd_file)

            if cmd.startswith('freq:'):
                freq = float(cmd.split(':')[1])
                self.freq_input.setValue(freq)
            elif cmd.startswith('preset:'):
                name = cmd.split(':')[1]
                if name in PRESETS:
                    self.freq_input.setValue(PRESETS[name] / 1e6)
            elif cmd.startswith('gain:'):
                gain = int(cmd.split(':')[1])
                self.gain_slider.setValue(gain)
            elif cmd == 'record:start':
                if not self.recording:
                    self.toggle_recording()
            elif cmd == 'record:stop':
                if self.recording:
                    self.toggle_recording()
            elif cmd == 'maxhold:on':
                self.maxhold_btn.setChecked(True)
                self.toggle_max_hold(True)
            elif cmd == 'maxhold:off':
                self.maxhold_btn.setChecked(False)
                self.toggle_max_hold(False)
            elif cmd == 'maxhold:reset':
                self.reset_max_hold()
            elif cmd.startswith('threshold:'):
                val = float(cmd.split(':')[1])
                self.threshold_spin.setValue(val)
            print(f"Команда выполнена: {cmd}")
        except Exception as e:
            print(f"Ошибка команды: {e}")

    def closeEvent(self, event):
        self.timer.stop()
        self.cmd_timer.stop()
        if self.recording and self.csv_file:
            self.csv_file.close()
        self.sdr.close()
        event.accept()


if __name__ == '__main__':
    pg.setConfigOptions(antialias=True)
    window = SpectrumAnalyzer()

    # Таймер для обработки SSH команд
    window.cmd_timer = QtCore.QTimer()
    window.cmd_timer.timeout.connect(window.process_command)
    window.cmd_timer.start(500)

    window.setWindowFlags(QtCore.Qt.FramelessWindowHint)
    window.showNormal()
    window.move(0, 0)
    sys.exit(app.exec_())
