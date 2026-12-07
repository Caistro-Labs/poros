import QtQuick

// Poros's mark, ▛▜, on whole pixels: a bar over two legs, each a quarter of the width, with
// Geist Mono's proportions (a quadrant is 300 by 650 units) rounded to the pixel grid.
Item {
  id: mark

  property int leg: 3
  property color color: "#FF6B35"
  readonly property int half: Math.round(leg * 13 / 6)

  implicitWidth: leg * 4
  implicitHeight: half * 2

  Rectangle { width: mark.leg * 4; height: mark.half; color: mark.color }
  Rectangle { y: mark.half; width: mark.leg; height: mark.half; color: mark.color }
  Rectangle { x: mark.leg * 3; y: mark.half; width: mark.leg; height: mark.half; color: mark.color }
}
