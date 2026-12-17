import sys

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QFrame,
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from boids import config, plot
from boids.entities import boids_initialize
from boids.config import ACCEPTABLE_RANGES


class BoidsApplication(QMainWindow):
    """PySide6 application for the boids simulation."""

    def __init__(self):
        super().__init__()
        self.frame = 0

        self.setWindowTitle("Boids Simulation")
        self.resize(1500, 900)

        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #171923;
                color: #e2e8f0;
            }

            QPushButton {
                background-color: #2d3748;
                border: none;
                border-radius: 6px;
                padding: 10px;
                color: white;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #4a5568;
            }

            QFrame#controlPanel {
                background-color: #202532;
                border-radius: 10px;
            }

            QSlider::groove:horizontal {
                background: #394150;
                height: 5px;
                border-radius: 2px;
            }

            QSlider::handle:horizontal {
                background: #3b82f6;
                width: 14px;
                margin: -5px 0;
                border-radius: 7px;
            }
        """)

        self.__initialize_ui()

        # Initialize the existing Matplotlib visualization.
        plot.boids_plot_initialize(
            fig=self.canvas.figure,
            ax=self.canvas.figure.add_subplot(
                111,
                projection="3d",
            ),
        )

        self.canvas.draw()

        # Animation timer.
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.__animate)
        self.timer.start(10)

    def __initialize_ui(self):
        """Create the application layout."""

        central = QWidget()
        self.setCentralWidget(central)

        layout = QHBoxLayout(central)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(15)

        # Visualization.
        self.figure = Figure(
            facecolor="#171923",
            tight_layout=True,
        )

        self.canvas = FigureCanvasQTAgg(self.figure)

        layout.addWidget(self.canvas, stretch=5)

        # Control panel.
        panel = QFrame()
        panel.setObjectName("controlPanel")
        panel.setFixedWidth(280)

        controls = QVBoxLayout(panel)
        controls.setContentsMargins(20, 20, 20, 20)
        controls.setSpacing(15)

        title = QLabel("SIMULATION CONTROLS")
        title.setStyleSheet("font-size: 16px; font-weight: bold;")
        controls.addWidget(title)

        self.sliders = {}

        parameters = [
            "avoidance_weight",
            "alignment_weight",
            "cohesion_weight",
            "chase_weight",
            "flee_weight",
            "vision_range",
            "vision_angle",
            "danger_radius",
        ]

        for name in parameters:
            minimum, maximum = ACCEPTABLE_RANGES[name]
            default = config.boids_settings[name]

            scale = 100 if isinstance(default, float) else 1

            self.__add_slider(
                controls,
                name,
                int(minimum * scale),
                int(maximum * scale),
                scale,
                int(default * scale),
            )

        controls.addStretch()

        self.play_button = QPushButton("⏸  Pause")
        self.play_button.clicked.connect(self.__toggle_play)
        controls.addWidget(self.play_button)

        reset_button = QPushButton("↻  Reset")
        reset_button.clicked.connect(self.__reset)
        controls.addWidget(reset_button)

        self.status_label = QLabel("Frame: 0")
        controls.addWidget(self.status_label)

        layout.addWidget(panel)

    def __add_slider(
        self,
        layout,
        name,
        minimum,
        maximum,
        scale,
        default,
    ):
        """Add a labelled parameter slider."""

        header = QHBoxLayout()

        label = QLabel(name)
        value_label = QLabel(str(default / scale))

        header.addWidget(label)
        header.addStretch()
        header.addWidget(value_label)

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(default)

        def on_value_changed(value, name=name, scale=scale):
            config.boids_settings[name] = value / scale
            value_label.setText(f"{config.boids_settings[name]:.2f}")

        slider.valueChanged.connect(on_value_changed)

        layout.addLayout(header)
        layout.addWidget(slider)

        self.sliders[name] = slider

    def __animate(self):
        """Advance the simulation and refresh the plot."""
        plot.boids_plot_animate(self.frame)

        self.canvas.draw_idle()

        self.frame += 1
        self.status_label.setText(f"Frame: {self.frame}")

    def __toggle_play(self):
        """Toggle simulation playback."""

        if self.timer.isActive():
            self.timer.stop()
            self.play_button.setText("▶  Play")
        else:
            self.timer.start(10)
            self.play_button.setText("⏸  Pause")

    def __reset(self):
        """Reset the simulation."""

        self.timer.stop()

        boids_initialize()

        self.frame = 0
        self.timer.start(10)
        self.play_button.setText("⏸  Pause")

    def closeEvent(self, event):
        self.timer.stop()
        event.accept()


def boids_app_show():
    """Launch the PySide6 application."""

    app = QApplication.instance()

    if app is None:
        app = QApplication(sys.argv)

    window = BoidsApplication()
    window.show()

    return app.exec()
