import QtQuick

// Poros's mark, the Caistro arch, on its 13 by 10 pixel grid (the CLI's half-block drawing of
// brand/mark.svg): two pillars with a one-pixel slit, a stepped arch under them. Whole pixels
// only, so it stays crisp at any scale.
Item {
  id: mark

  property int px: 1
  property color color: "#FF6B35"

  implicitWidth: 13 * px
  implicitHeight: 10 * px

  Repeater {
    // [row, first column, columns] of each filled run
    model: [[0, 0, 6], [0, 7, 6], [1, 0, 6], [1, 7, 6], [2, 0, 6], [2, 7, 6], [3, 0, 6], [3, 7, 6],
            [4, 0, 6], [4, 7, 6], [5, 0, 5], [5, 8, 5], [6, 0, 3], [6, 10, 3], [7, 0, 2],
            [7, 11, 2], [8, 0, 2], [8, 11, 2], [9, 0, 2], [9, 11, 2]]
    Rectangle {
      required property var modelData
      x: modelData[1] * mark.px
      y: modelData[0] * mark.px
      width: modelData[2] * mark.px
      height: mark.px
      color: mark.color
      antialiasing: false
    }
  }
}
