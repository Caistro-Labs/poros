import QtQuick

// Poros's mark, the Caistro arch, on its 13 by 10 pixel grid (the CLI's half-block drawing of
// brand/mark.svg): two pillars with a one-pixel slit, a stepped arch under them, filled as one
// outline. At a whole ``px`` its edges fall on whole pixels (the bar); at a fraction it is smoothed
// like the text beside it (the panel's heading, whose cap height it matches).
Canvas {
  id: mark

  property real px: 1
  property color color: "#FF6B35"
  // each pillar's outline, in grid units (caistro.svg)
  readonly property var pillars: [
    [[0, 0], [6, 0], [6, 5], [5, 5], [5, 6], [3, 6], [3, 7], [2, 7], [2, 10], [0, 10]],
    [[7, 0], [13, 0], [13, 10], [11, 10], [11, 7], [10, 7], [10, 6], [8, 6], [8, 5], [7, 5]]]

  implicitWidth: 13 * px
  implicitHeight: 10 * px
  width: implicitWidth
  height: implicitHeight
  onPxChanged: requestPaint()
  onColorChanged: requestPaint()

  onPaint: {
    var c = getContext("2d")
    c.reset()
    c.fillStyle = color
    c.beginPath()
    pillars.forEach(function(outline) {
      outline.forEach(function(p, i) {
        if (i) c.lineTo(p[0] * px, p[1] * px); else c.moveTo(p[0] * px, p[1] * px)
      })
      c.closePath()
    })
    c.fill()
  }
}
