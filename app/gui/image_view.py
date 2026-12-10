from __future__ import annotations

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QImage, QPainter, QPixmap, QResizeEvent, QWheelEvent
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView


class ImageView(QGraphicsView):
    view_changed = Signal(float, float, float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._fit_scale = 1.0
        self._relative_zoom = 1.0
        self._image_center = QPointF(0.5, 0.5)
        self._synchronizing = False
        self.setBackgroundBrush(Qt.GlobalColor.black)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setRenderHints(
            self.renderHints()
            | QPainter.RenderHint.SmoothPixmapTransform
            | QPainter.RenderHint.Antialiasing
        )

    @property
    def has_image(self) -> bool:
        return self._pixmap_item is not None

    @property
    def relative_zoom(self) -> float:
        return self._relative_zoom

    def set_image(
        self, image: QImage | None, placeholder_text: str = "Select a photograph"
    ) -> None:
        self._scene.clear()
        self._pixmap_item = None
        if image is None or image.isNull():
            self.resetTransform()
            self._fit_scale = 1.0
            self._relative_zoom = 1.0
            self._image_center = QPointF(0.5, 0.5)
            placeholder = self._scene.addText(placeholder_text)
            self._scene.setSceneRect(placeholder.boundingRect())
            self.centerOn(placeholder)
            return
        self._pixmap_item = self._scene.addPixmap(QPixmap.fromImage(image))
        self._scene.setSceneRect(self._pixmap_item.boundingRect())
        self.fit_to_window()

    def fit_to_window(self) -> None:
        if self._pixmap_item is None:
            return
        bounds = self._pixmap_item.boundingRect()
        viewport = self.viewport().size()
        if bounds.width() <= 0 or bounds.height() <= 0:
            return
        self._fit_scale = min(
            max(1, viewport.width()) / bounds.width(),
            max(1, viewport.height()) / bounds.height(),
        )
        self.set_relative_view(1.0, 0.5, 0.5)

    def set_relative_view(self, zoom: float, center_x: float, center_y: float) -> None:
        if self._pixmap_item is None:
            return
        self._relative_zoom = min(200.0, max(0.05, zoom))
        self._image_center = QPointF(
            min(1.0, max(0.0, center_x)), min(1.0, max(0.0, center_y))
        )
        self.resetTransform()
        self.scale(
            self._fit_scale * self._relative_zoom,
            self._fit_scale * self._relative_zoom,
        )
        bounds = self._pixmap_item.boundingRect()
        self.centerOn(
            bounds.width() * self._image_center.x(),
            bounds.height() * self._image_center.y(),
        )

    def zoom_to_actual_pixels(self) -> None:
        if self._pixmap_item is not None:
            self.set_relative_view(
                1.0 / self._fit_scale,
                self._image_center.x(),
                self._image_center.y(),
            )
            self._emit_view_changed()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._pixmap_item is None:
            event.ignore()
            return
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self.set_relative_view(
            self._relative_zoom * factor,
            self._image_center.x(),
            self._image_center.y(),
        )
        self._emit_view_changed()
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        super().mouseMoveEvent(event)
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._emit_view_changed()

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        self._emit_view_changed()

    def resizeEvent(self, event: QResizeEvent) -> None:
        previous_zoom = self._relative_zoom
        center = self._current_center()
        super().resizeEvent(event)
        if self._pixmap_item is not None:
            bounds = self._pixmap_item.boundingRect()
            viewport = self.viewport().size()
            self._fit_scale = min(
                max(1, viewport.width()) / bounds.width(),
                max(1, viewport.height()) / bounds.height(),
            )
            self.set_relative_view(previous_zoom, center.x(), center.y())

    def _current_center(self) -> QPointF:
        if self._pixmap_item is None:
            return self._image_center
        point = self.mapToScene(self.viewport().rect().center())
        bounds = self._pixmap_item.boundingRect()
        return QPointF(
            point.x() / bounds.width() if bounds.width() else 0.5,
            point.y() / bounds.height() if bounds.height() else 0.5,
        )

    def _emit_view_changed(self) -> None:
        if self._synchronizing or self._pixmap_item is None:
            return
        center = self._current_center()
        self._image_center = center
        self.view_changed.emit(
            self._relative_zoom, center.x(), center.y()
        )

