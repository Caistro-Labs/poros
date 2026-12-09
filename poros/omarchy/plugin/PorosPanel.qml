import QtQuick
import QtQuick.Controls as QQC
import qs.Commons
import qs.Commons as Commons

// The panel: the run as its loss over its steps, with Stop and Open in terminal; a new run
// (folded away while a run is shown); the last runs. Every figure, colour and command is
// Poros.qml's (host); this file lays them out on a 4 px grid in one radius family: controls
// take host.radius, the model list host.radius + 4 around rows of host.radius.
Column {
  id: sheet

  required property var host
  readonly property var run: host.run
  readonly property bool typing: dataField.activeFocus || stepsField.activeFocus || menu.opened
  readonly property int control: Style.space(32)
  property bool unfolded: false
  readonly property bool formShown: !run || unfolded

  spacing: 0

  component Words: Text {
    textFormat: Text.PlainText
    color: sheet.host.dim
    font.family: sheet.host.mono
    font.pixelSize: Style.font.body
    elide: Text.ElideRight
  }
  component Figure: Words { color: sheet.host.ink }
  component Rule: Rectangle { width: sheet.width; height: 1; color: sheet.host.line }
  component Gap: Item { width: 1 }
  component Hit: MouseArea { anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor }
  component Fade: ColorAnimation { duration: 150; easing.type: Easing.OutCubic }
  // a control's face, in the shell's own state fills and borders
  component Well: Rectangle {
    property bool hot: false
    property bool focused: false
    radius: sheet.host.radius
    color: sheet.host.fill(focused, hot)
    border.width: Style.controlBorderWidth(focused, hot)
    border.color: sheet.host.edge(focused, hot)
    Behavior on color { Fade {} }
  }
  component Button: Item {
    id: button
    property alias text: label.text
    property bool primary: false  // the accent: the one action that starts
    property bool busy: false
    signal clicked()
    implicitWidth: label.implicitWidth + Style.space(32)
    implicitHeight: sheet.control
    activeFocusOnTab: enabled
    Keys.onReturnPressed: clicked()
    Keys.onSpacePressed: clicked()
    Rectangle {  // keyboard focus: a ring 2 px out, in the theme's text colour
      visible: button.activeFocus
      anchors.fill: parent
      anchors.margins: -3
      radius: sheet.host.radius + 3
      color: "transparent"
      border.color: Qt.rgba(sheet.host.ink.r, sheet.host.ink.g, sheet.host.ink.b, 0.5)
    }
    Well {
      id: face
      anchors.fill: parent
      hot: hit.containsMouse && button.enabled
      readonly property bool lit: button.primary && button.enabled
      readonly property color fill: sheet.host.accent
      color: lit ? (hot ? Qt.tint(fill, Qt.rgba(1, 1, 1, 0.08)) : fill) : sheet.host.fill(false, hot)
      border.width: lit ? 0 : Style.controlBorderWidth(false, hot)
      scale: hit.pressed ? 0.96 : 1
      Behavior on scale { NumberAnimation { duration: 120; easing.type: Easing.OutCubic } }
      Words {
        id: label
        anchors.centerIn: parent
        color: !button.enabled ? sheet.host.faint : face.lit ? sheet.host.on(face.fill) : sheet.host.ink
        opacity: button.busy ? 0.6 : 1
      }
    }
    Hit {  // 40 px tall to the pointer
      id: hit
      anchors.topMargin: -4
      anchors.bottomMargin: -4
      enabled: button.enabled && !button.busy
      onClicked: { button.forceActiveFocus(); button.clicked() }  // a field's pending edit commits first
    }
  }
  component Field: QQC.TextField {
    id: field
    implicitHeight: sheet.control
    leftPadding: Style.space(12)
    rightPadding: Style.space(12)
    topPadding: 0
    bottomPadding: 0
    verticalAlignment: TextInput.AlignVCenter
    color: sheet.host.ink
    placeholderTextColor: sheet.host.dim
    selectionColor: Style.selectionFillFor(sheet.host.ink, sheet.host.accent)
    selectedTextColor: sheet.host.ink
    font.family: sheet.host.mono
    font.pixelSize: Style.font.body
    background: Well { hot: field.hovered; focused: field.activeFocus }
  }
  // the chevron and the check, drawn: a 1.5 px stroke on whole pixels
  component Stroke: Canvas {
    property var points: []
    property color color: sheet.host.dim
    onColorChanged: requestPaint()
    onPaint: {
      var c = getContext("2d")
      c.reset()
      c.lineWidth = 1.5
      c.lineCap = c.lineJoin = "round"
      c.strokeStyle = color
      c.beginPath()
      points.forEach(function(p, i) { if (i) c.lineTo(p[0], p[1]); else c.moveTo(p[0], p[1]) })
      c.stroke()
    }
  }
  // a row's hover: the shell's hover fill, 8 px past the row on each side
  component Shade: Rectangle {
    property bool hot: false
    anchors.fill: parent
    anchors.leftMargin: -Style.space(8)
    anchors.rightMargin: -Style.space(8)
    radius: sheet.host.radius
    color: hot ? sheet.host.fill(false, true) : "transparent"
    Behavior on color { Fade {} }
  }
  component Chevron: Stroke { width: 10; height: 6; points: [[1, 1], [5, 5], [9, 1]] }

  function shortModel(id) { return String(id || "").replace(/^.*\//, "") }
  function shortPath(p) { return String(p || "").replace(/^\/home\/[^\/]+/, "~") }
  function figure(x, unit) { return x === null || x === undefined ? "–" : Number(x).toPrecision(3) + (unit || "") }

  // ---- header: the mark, the name, the machine
  Item {
    width: sheet.width
    height: name.implicitHeight

    Mark {
      id: arch
      px: name.font.pixelSize * 0.722 / 10  // as tall as the capitals of "Poros" (Geist Pixel)
      color: sheet.host.brand
      y: name.y + name.baselineOffset - height
    }
    Text {
      id: name
      x: Math.round(arch.width + Style.space(8))
      text: "Poros"
      color: sheet.host.ink
      font.family: sheet.host.pixel
      font.pixelSize: Style.font.heading + 2
    }
    Words {
      anchors.right: parent.right
      anchors.baseline: name.baseline
      width: Math.min(implicitWidth, parent.width - name.x - name.width - Style.space(16))
      horizontalAlignment: Text.AlignRight
      readonly property var gpu: sheet.host.machine.gpu
      text: gpu ? gpu.name.replace(/^NVIDIA (GeForce )?/, "").replace(/ GPU$/, "")
                  + (gpu.free_gib !== null ? " · " + gpu.free_gib.toFixed(1) + " GiB free" : "")
                : (sheet.host.machine.reason || "")
    }
  }

  // ---- the run: its model and state, its loss and where it is, the curve over its steps
  Column {
    visible: !!sheet.run
    width: sheet.width
    spacing: 0

    Gap { height: Style.space(24) }
    Item {
      width: parent.width
      height: model.implicitHeight
      Figure { id: model; width: parent.width - state.width - Style.space(12); text: sheet.shortModel(sheet.run && sheet.run.model) }
      Words {
        id: state
        anchors.right: parent.right
        text: sheet.run ? ({ running: "training", succeeded: "trained", cancelled: "stopped", queued: "queued" })[sheet.run.state] || sheet.run.state : ""
        color: sheet.run && sheet.run.state === "failed" ? sheet.host.urgent : sheet.host.dim
      }
    }
    Gap { height: Style.space(16) }

    // the loss, large; the step and the time on the right, on the same baselines
    Item {
      width: parent.width
      height: lossLabel.y + lossLabel.height
      Figure { id: loss; text: sheet.figure(sheet.run && sheet.run.loss); font.pixelSize: Style.font.display }
      Words { id: lossLabel; anchors.top: loss.bottom; text: "loss" }
      Figure {
        anchors.right: parent.right
        anchors.baseline: loss.baseline
        font.pixelSize: Style.font.title
        text: sheet.run ? sheet.run.step + (sheet.run.total ? " / " + sheet.run.total : "") : ""
      }
      Words {
        anchors.right: parent.right
        anchors.baseline: lossLabel.baseline
        text: !sheet.run ? "" : sheet.host.live ? (sheet.run.eta ? sheet.run.eta + " left" : "steps")
                                               : (sheet.run.took ? "took " + sheet.run.took : "steps")
      }
    }
    Gap { height: Style.space(16) }

    // the curve over the run's whole length: its axis fills with the steps trained, the loss
    // falls toward it
    Item {
      id: chart
      width: parent.width
      height: Style.space(72)
      readonly property real done: sheet.run && sheet.run.total ? Math.min(1, sheet.run.step / sheet.run.total) : 1
      Canvas {
        id: curve
        width: Math.max(8, Math.round(parent.width * chart.done))
        height: parent.height - Style.space(8)
        readonly property var points: sheet.run ? sheet.run.losses : []
        readonly property color stroke: sheet.host.accent
        onPointsChanged: requestPaint()
        onWidthChanged: requestPaint()
        onStrokeChanged: requestPaint()
        onPaint: {
          var c = getContext("2d")
          c.reset()
          var p = points
          if (p.length < 2) return
          var hi = Math.max.apply(null, p) * 1.04
          var at = function(i) { return [2 + (width - 5) * i / (p.length - 1), 2 + (height - 4) * (1 - p[i] / hi)] }
          c.beginPath()
          p.forEach(function(v, i) { var q = at(i); if (i) c.lineTo(q[0], q[1]); else c.moveTo(q[0], q[1]) })
          c.lineJoin = c.lineCap = "round"
          c.strokeStyle = stroke
          c.lineWidth = 1.5
          c.stroke()
          var end = at(p.length - 1)  // where it is now
          c.beginPath()
          c.arc(end[0], end[1], 2.5, 0, 2 * Math.PI)
          c.fillStyle = stroke
          c.fill()
        }
      }
      Words {
        anchors.centerIn: parent
        visible: curve.points.length < 2
        text: sheet.run && sheet.run.state === "queued" ? "Waiting for the GPU" : "Starting"
      }
      Rectangle {
        anchors.bottom: parent.bottom
        width: parent.width
        height: 2
        radius: 1
        color: sheet.host.line
        Rectangle { width: Math.round(parent.width * chart.done); height: 2; radius: 1; color: sheet.host.accent }
      }
    }
    Gap { height: Style.space(16) }

    Item {
      width: parent.width
      height: sheet.control
      Words {
        anchors.verticalCenter: parent.verticalCenter
        text: sheet.run && sheet.run.peak_gib ? sheet.figure(sheet.run.peak_gib, " GiB") + " peak" : ""
      }
      Row {
        anchors.right: parent.right
        spacing: Style.space(8)
        Button {
          visible: sheet.host.live
          text: sheet.host.stoppingNow ? "Stopping" : "Stop"
          busy: sheet.host.stoppingNow
          onClicked: sheet.host.stop(sheet.run.id)
        }
        Button { text: "Open in terminal"; onClicked: sheet.host.openRun(sheet.run.id) }
      }
    }
    Gap { height: Style.space(20) }
    Rule {}
  }

  // ---- a new run: the model, the data, the steps; the check's word beside the start it offers
  Gap { height: Style.space(sheet.run ? 8 : 24) }
  Item {
    width: sheet.width
    height: sheet.run ? sheet.control : newRun.implicitHeight
    Shade { hot: fold.containsMouse }  // while a run is shown, the heading folds the form away
    Figure { id: newRun; anchors.verticalCenter: parent.verticalCenter; text: "New run" }
    Chevron {
      visible: !!sheet.run
      anchors.verticalCenter: parent.verticalCenter
      anchors.right: parent.right
      rotation: sheet.unfolded ? 180 : 0
    }
    Hit { id: fold; enabled: !!sheet.run; onClicked: sheet.unfolded = !sheet.unfolded }
  }

  Column {
    visible: sheet.formShown
    width: sheet.width
    spacing: 0
    opacity: visible ? 1 : 0
    Behavior on opacity { NumberAnimation { duration: 180; easing.type: Easing.OutCubic } }

    Gap { height: Style.space(16) }
    Grid {
      id: form
      columns: 2
      columnSpacing: Style.space(16)
      rowSpacing: Style.space(8)
      verticalItemAlignment: Grid.AlignVCenter
      readonly property real key: Style.space(48)
      readonly property real wide: sheet.width - key - columnSpacing

      Words { width: form.key; text: "Model" }
      Well {
        id: trigger
        width: form.wide
        height: sheet.control
        hot: pick.containsMouse
        focused: menu.opened
        Figure {
          anchors.verticalCenter: parent.verticalCenter
          x: Style.space(12)
          width: fitWord.x - x - Style.space(12)
          elide: Text.ElideMiddle
          text: sheet.shortModel(sheet.host.model) || "Loading models"
        }
        Words {
          id: fitWord
          anchors.verticalCenter: parent.verticalCenter
          anchors.right: chevron.left
          anchors.rightMargin: Style.space(12)
          text: sheet.host.fits[sheet.host.model] || ""
          color: text === "won't fit" ? sheet.host.urgent : sheet.host.dim
        }
        Chevron {
          id: chevron
          anchors.verticalCenter: parent.verticalCenter
          anchors.right: parent.right
          anchors.rightMargin: Style.space(12)
          rotation: menu.opened ? 180 : 0
          Behavior on rotation { NumberAnimation { duration: 150; easing.type: Easing.OutCubic } }
        }
        Hit { id: pick; onClicked: menu.opened ? menu.close() : menu.open() }

        // the list floats over the form like a command palette: a filter, then the models with
        // the fit of each, six rows before it scrolls
        QQC.Popup {
          id: menu
          y: trigger.height + Style.space(4)
          width: trigger.width
          padding: 4
          focus: true
          closePolicy: QQC.Popup.CloseOnEscape | QQC.Popup.CloseOnPressOutsideParent
          onOpened: {
            sheet.host.sweep = true
            list.currentIndex = list.model.findIndex(function(m) { return m.id === sheet.host.model })
            list.positionViewAtIndex(list.currentIndex, ListView.Contain)
            filter.forceActiveFocus()
          }
          onClosed: { sheet.host.sweep = false; filter.text = "" }
          enter: Transition { NumberAnimation { property: "opacity"; from: 0; to: 1; duration: 150; easing.type: Easing.OutCubic } }
          exit: Transition { NumberAnimation { property: "opacity"; to: 0; duration: 100; easing.type: Easing.OutCubic } }
          background: Rectangle {
            radius: sheet.host.radius + 4
            color: sheet.host.tone(0.04)  // opaque: the form never shows through
            border.color: Qt.tint(sheet.host.tone(0.04), sheet.host.line)
          }
          contentItem: Column {
            QQC.TextField {
              id: filter
              width: parent.width
              height: sheet.control
              leftPadding: Style.space(8)
              rightPadding: Style.space(8)
              color: sheet.host.ink
              placeholderText: "Filter models"
              placeholderTextColor: sheet.host.dim
              selectionColor: Style.selectionFillFor(sheet.host.ink, sheet.host.accent)
              font.family: sheet.host.mono
              font.pixelSize: Style.font.body
              background: Item {}
              Keys.onDownPressed: list.incrementCurrentIndex()
              Keys.onUpPressed: list.decrementCurrentIndex()
              Keys.onReturnPressed: if (list.currentItem) list.currentItem.choose()
            }
            Rectangle { x: -4; width: parent.width + 8; height: 1; color: sheet.host.line }
            Gap { height: 4 }
            ListView {
              id: list
              width: parent.width
              height: Math.min(contentHeight, sheet.control * 6)
              clip: true
              boundsBehavior: Flickable.StopAtBounds
              model: sheet.host.models.filter(function(m) { return m.id.toLowerCase().indexOf(filter.text.toLowerCase()) >= 0 })
              delegate: Rectangle {
                required property var modelData
                required property int index
                readonly property bool chosen: modelData.id === sheet.host.model
                readonly property string fit: sheet.host.fits[modelData.id] || ""
                function choose() { sheet.host.model = modelData.id; menu.close() }
                width: list.width
                height: sheet.control
                radius: sheet.host.radius
                color: ListView.isCurrentItem ? sheet.host.fill(false, true) : "transparent"
                Figure {
                  anchors.verticalCenter: parent.verticalCenter
                  x: Style.space(8)
                  width: note.x - x - Style.space(12)
                  elide: Text.ElideMiddle
                  text: sheet.shortModel(modelData.id)
                  color: parent.fit === "won't fit" ? sheet.host.dim : sheet.host.ink
                }
                Words {
                  id: note
                  anchors.verticalCenter: parent.verticalCenter
                  anchors.right: check.left
                  anchors.rightMargin: Style.space(12)
                  text: parent.fit || "–"  // one kind of word in this column: its check, once known
                }
                Stroke {
                  id: check
                  anchors.verticalCenter: parent.verticalCenter
                  anchors.right: parent.right
                  anchors.rightMargin: Style.space(8)
                  width: 10
                  height: 8
                  opacity: parent.chosen ? 1 : 0
                  color: sheet.host.accent
                  points: [[1, 4], [4, 7], [9, 1]]
                }
                Hit { onEntered: list.currentIndex = index; onClicked: parent.choose() }
              }
            }
          }
        }
      }

      Words { width: form.key; text: "Data" }
      Field {
        id: dataField
        width: form.wide
        placeholderText: "Path to a .jsonl file"
        text: sheet.shortPath(sheet.host.dataPath)
        onEditingFinished: sheet.host.dataPath = text.replace(/^~/, sheet.host.home)
      }

      // the newest other .jsonl files in the home folder, one click each
      Item { width: form.key; height: 1; visible: others.count > 0 }
      Row {
        visible: others.count > 0
        width: form.wide
        leftPadding: Style.space(12)
        spacing: Style.space(16)
        Repeater {
          id: others
          model: sheet.host.files.filter(function(f) { return f !== sheet.host.dataPath }).slice(0, 2)
          Words {
            required property var modelData
            readonly property string base: modelData.replace(/^.*\//, "")
            // its name, and its folder too where the name alone is the one in the field
            text: base === sheet.host.dataPath.replace(/^.*\//, "") ? modelData.split("/").slice(-2).join("/") : base
            color: fileHit.containsMouse ? sheet.host.ink : sheet.host.dim
            Behavior on color { Fade {} }
            Hit { id: fileHit; onClicked: sheet.host.dataPath = parent.modelData }
          }
        }
      }

      Words { width: form.key; text: "Steps" }
      Field {
        id: stepsField
        width: Style.space(112)
        placeholderText: sheet.host.verdict.steps ? "auto · " + sheet.host.verdict.steps : "auto"
        text: sheet.host.steps
        validator: IntValidator { bottom: 1; top: 1000000 }
        onTextEdited: sheet.host.steps = text  // cleared too: a validator holds back editingFinished
      }
    }

    // what the check says, across; under it the plan beside the start it offers
    Gap { height: Style.space(20) }
    Figure {
      width: sheet.width
      wrapMode: Text.WordWrap  // never cut: a confirmation's prompt is shown whole before its yes
      text: sheet.host.started || sheet.host.verdict.text || " "
      color: sheet.host.started || sheet.host.verdict.refused ? sheet.host.urgent
             : sheet.host.verdict.busy ? sheet.host.dim : sheet.host.ink
    }
    Gap { height: Style.space(8) }
    Item {
      width: sheet.width
      height: go.height
      Words {
        anchors.verticalCenter: parent.verticalCenter
        width: parent.width - go.width - Style.space(16)
        text: sheet.host.verdict.detail || ""
      }
      Button {
        id: go
        anchors.right: parent.right
        primary: true
        text: sheet.host.verdict.button || "Start"
        enabled: sheet.host.verdict.command !== ""
        busy: sheet.host.startingNow
        onClicked: sheet.host.start()
      }
    }
  }

  // ---- the last runs that ended; each opens in a terminal
  Column {
    visible: (sheet.host.now.recent || []).length > 0
    width: sheet.width
    spacing: 0

    Gap { height: Style.space(sheet.formShown ? 24 : 8) }
    Rule {}
    Gap { height: Style.space(20) }
    Words { text: "Recent" }
    Gap { height: Style.space(8) }
    Repeater {
      model: sheet.host.now.recent || []
      Item {
        required property var modelData
        width: sheet.width
        height: sheet.control
        Shade { hot: recentHit.containsMouse }
        Figure { anchors.verticalCenter: parent.verticalCenter; width: parent.width * 0.6; elide: Text.ElideMiddle; text: modelData.name }
        Words {
          anchors.verticalCenter: parent.verticalCenter
          x: parent.width * 0.64
          text: modelData.state
          color: modelData.state === "failed" ? sheet.host.urgent : sheet.host.dim
        }
        Figure { anchors.verticalCenter: parent.verticalCenter; anchors.right: parent.right; text: sheet.figure(modelData.loss) }
        Hit { id: recentHit; onClicked: sheet.host.openRun(modelData.id) }
      }
    }
  }
}
